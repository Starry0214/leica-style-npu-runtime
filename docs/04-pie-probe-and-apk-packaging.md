# 04 · 非 Root 子进程 PIE 探针与 APK 打包约束

在 Android 上适配新的 NPU/DSP 运行时，最容易踩的两个工程深坑是：**把探针写成 JNI 导致宿主进程污染/崩溃**，以及 **APK 注入 `.so` 时破坏 Stored 对齐导致全 App `System.loadLibrary` 挂掉**。

---

## 1. 为什么 NPU 探针必须是「子进程 PIE」而非 JNI

我们早期方案曾采用 JNI 线程加载目标 NPU 库，经审计后发现三条无法回避的硬伤：

1. **进程级 `setenv` 污染**：NPU/DSP 驱动常依赖 `ADSP_LIBRARY_PATH` 等环境变量；在宿主进程内调用 `setenv()` 会影响其他正常推理线程或 `posix_spawn` 出的子进程。
2. **崩溃无法隔离**：未签名 PD 拒绝、驱动 ABI 不匹配或非法内存访问触发的 `SIGSEGV` / `SIGABRT`，Java `try/catch` 完全拦不住，会直接打死相机主进程。
3. **FD 与工作线程泄漏**：FastRPC / NPU 驱动在 `Init` 时打开的设备 FD 和后台工作线程，在 `dlclose()` 后并不保证 100% 回收；而独立子进程退出后由内核彻底回收。

**结论**：将探针编译为 **AArch64 PIE 可执行文件**（`-fPIE -pie`），由 Java 侧 `ProcessBuilder` 启动（仅向子进程注入环境变量 + 超时 `destroyForcibly()`）。参考 [tools/npuprobe/npu_probe.c](../tools/npuprobe/npu_probe.c) 与 [NpuProbeRunner.java](../tools/npuprobe/NpuProbeRunner.java)。

---

## 2. 为什么必须伪装成 `lib*.so` 放进 `lib/arm64-v8a/`

- 在 `targetSdk >= 29` 的 Android 设备上，SELinux 明确禁止 `untrusted_app` 对私有数据目录（`filesDir`、`code_cache`）执行 `execve()`；
- 唯一合法的可执行落地位置是 APK 的 `lib/arm64-v8a/`（安装后映射到 `ApplicationInfo.nativeLibraryDir`，权限 `-rwxr-xr-x`）；
- 因此构建脚本 [build_npuprobe.ps1](../tools/npuprobe/build_npuprobe.ps1) / [build_npuprobe.sh](../tools/npuprobe/build_npuprobe.sh) 将 PIE 产物命名为 `libnpuprobe_exec.so`，并校验 ELF 头同时满足 `Type: DYN` 与 `PT_INTERP: /system/bin/linker64`。

---

## 3. `extractNativeLibs=false` 与 ZIP_STORED 硬约束

若宿主 APK 的 `AndroidManifest.xml` 声明了 `extractNativeLibs="false"`：
- Android linker 会直接对 APK 内的 `.so` 执行 `mmap`；
- **所有 `lib/**/*.so` 条目必须为未压缩的 `ZIP_STORED`（压缩方式 0），且经 `zipalign -p 4` 页对齐**；
- 任何重写 APK 时误把 `lib/*.so` 改成 `DEFLATED` 的脚本，都会导致全 App 所有 `System.loadLibrary` 全部失败。

**16KB 页大小设备（Android 15+ 新机型）**：
- 编译 native 二进制时需加 `-Wl,-z,max-page-size=16384`（构建脚本已提供 `-PageSize16K` / `--16k` 开关）；
- APK 对齐需使用 `zipalign -P 16 -f 4`。

**打包期自动化断言建议（G0 Gate）**：
1. 核对 APK 内所有 `lib/**/*.so` 均满足 `file_size == compress_size`（非 Stored 数 = 0）；
2. 执行 `zipalign -c -p 4 <apk>`（或 `-P 16`）返回 0；
3. 执行 `apksigner verify <apk>` 通过。
