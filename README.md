# Leica-Style NPU Runtime

> 面向 Android 端侧多平台风格迁移推理的**可插拔 NPU/GPU 路由框架**、**ONNX Runtime CPU/XNNPACK 通用回退实现**、**非 Root 子进程探针工具链**与**实测避坑文档**。

---

## 为什么开源这个项目？

目前我们的移动端风格迁移管线仅适配了特定高通 HTP 平台的 NPU 推理，在非高通或 HTP 不兼容设备上只能退回到**慢速的 ONNX Runtime CPU/XNNPACK 通用路线**（12MP 满幅端到端约 80–90 s，而 NPU 仅 ~1 s）。

为了打破单一硬件平台锁定，我们将**推理调度与路由层、通用 CPU/XNNPACK 参考实现、适配诊断工具链以及完整的工程参考文档**完整开源，欢迎社区开发者一起为更多平台贡献高速加速后端：

- 高通其他 HTP 架构（QNN SDK / V68 / V69 / V73 / V75 / V79 / V81 等）
- 联发科天玑 APU（NeuroPilot / TFLite / ORT EP）
- 三星 Exynos NPU / 麒麟 NPU / Google Tensor EdgeTPU
- 跨平台 GPU 路线（Vulkan / OpenCL / Kompute / MNN / NCNN）
- Android NNAPI（含算子白名单与静态量化校准方案）

---

## 目录结构

```text
├── LICENSE                                  # Apache-2.0 开源协议
├── NOTICE                                   # 版权与归属声明
├── models/                                  # 随库提供的 4 份 fp32 ONNX 模型与 SHA256 清单
│   ├── styletrans_low_864x1120.onnx         # 强光/偏暖场景风格迁移模型 (~15.0 MiB)
│   ├── styletrans_high_864x1120.onnx        # 常规/高感场景风格迁移模型 (~15.0 MiB)
│   ├── colorfix_544x544.onnx                # 48-Tile 高频融合模型 (~29.7 MiB)
│   ├── selfie_seg.onnx                      # 人像分割 mask 模型 (~245 KiB)
│   └── SHA256SUMS.txt                       # 完整性校验清单
├── runtime/src/main/java/io/leicart/style/
│   ├── StyleBackend.java                    # 统一加速后端接口（新增 NPU/GPU 后端请实现此接口）
│   ├── StyleRequest.java                    # 推理参数对象（styleId / lux / cct / progress）
│   ├── HardwareCaps.java                    # SoC 与 FastRPC 节点探测、flag 开关与熔断器
│   ├── StyleBackendRouter.java              # 多后端路由 + 超 4K 画布双线性色彩残差保护 + 自动回退
│   ├── RuntimeLogger.java                   # 可插拔日志接口（默认 Android Log）
│   ├── ProgressCallback.java                # 分阶段进度回调
│   ├── backends/
│   │   └── ExampleNpuBackend.java           # 社区新增 NPU 后端的骨架模板
│   └── ort/
│       ├── StyleOrtBackend.java             # 通用 ORT CPU/XNNPACK 后端适配器
│       ├── StyleOrtExecutor.java            # 完整三阶段参考执行器（含 48-tile 行双缓冲与旋转对齐）
│       ├── StyleOrtTileWorker.java          # Colorfix 无锁行内并发工作线程
│       ├── TileWorkerPool.java              # 有界条带工作池
│       ├── TileThreadFactory.java           # 后台高优先级线程工厂
│       └── OrtModelAssets.java              # 按需原子解压与可选 SHA-256 校验守卫
├── tools/
│   ├── npuprobe/
│   │   ├── npu_probe.c                      # 独立子进程 PIE 探针（隔离 env / 防 SIGSEGV 杀宿主）
│   │   ├── build_npuprobe.ps1               # Windows NDK 交叉编译脚本（支持 -PageSize16K）
│   │   ├── build_npuprobe.sh                # Linux/macOS NDK 交叉编译脚本（支持 --16k）
│   │   └── NpuProbeRunner.java              # Java 侧子进程启动器与输出日志限流
│   ├── ortbench/
│   │   └── OrtBench.java                    # 真机零编译依赖 ORT 性能基准探针
│   ├── convert_ort_fp16.py                  # FP32 -> FP16 (keep_io_types=True) ONNX 转换工具
│   └── gen_dummy_models.py                  # 契约等价的轻量 Dummy ONNX 生成器（无权重即可联调）
└── docs/
    ├── 01-pipeline-and-tensor-spec.md       # 三阶段管线、张量形状、量化域与旋转规范
    ├── 02-adding-new-npu-backend.md         # 新增 NPU/GPU 后端适配指南与 PR 验收标准
    ├── 03-android-ort-cpu-pitfalls.md       # Android ORT CPU 实测避坑（后台慢 28x / int8 慢 10x）
    ├── 04-pie-probe-and-apk-packaging.md    # 非 Root 子进程 PIE 探针与 Stored/16KB 页打包约束
    └── 05-npu-vs-neon-analysis.md           # 定量账本：什么该上 NPU、什么应留在 CPU NEON
```

---

## 快速上手

### 1. 准备 ONNX 模型

仓库 [models/](models/) 目录已直接内置完整的 4 份标准 fp32 ONNX 模型（`styletrans_low_864x1120.onnx`、`styletrans_high_864x1120.onnx`、`colorfix_544x544.onnx`、`selfie_seg.onnx`，共约 60 MiB），可直接用于新 NPU 后端的数值一致性（ΔE76）对拍与真机测速。

若只需轻量占位模型做 CI 单元测试，也可用脚本生成同 shape 的极简模型：

```bash
pip install onnx numpy
python -X utf8 tools/gen_dummy_models.py --out-dir ./dummy_models
```

将模型推送到设备（或放入测试 App 的 `assets/ort_models/`），即可跑通完整的 `StyleBackendRouter`、`StyleOrtExecutor` 和 `OrtBench` 链路。

### 2. 编译独立 NPU/DSP 子进程探针

```powershell
# Windows (PowerShell)
$env:ANDROID_NDK_HOME = "C:\path\to\android-ndk-r27c"
pwsh -NoProfile -File tools/npuprobe/build_npuprobe.ps1

# Linux / macOS
ANDROID_NDK_HOME=/path/to/android-ndk bash tools/npuprobe/build_npuprobe.sh
```

将生成的 `tools/npuprobe/out/libnpuprobe_exec.so` 以 **`ZIP_STORED`** 方式打入 APK 的 `lib/arm64-v8a/`，调用 `NpuProbeRunner.runAsync(...)` 即可在隔离进程内检测设备节点、目标库 `dlopen` 与符号完整性。

### 3. 注册你的 NPU 后端

```java
StyleBackendRouter.registerAccelerator(new YourNpuBackend());
boolean ok = StyleBackendRouter.apply(context, mutableArgb8888Bitmap, new StyleRequest(styleId, lux, cct, callback));
```

---

## 合规与免责声明

- 本仓库包含自研推理调度框架、ONNX Runtime 通用 CPU/XNNPACK 参考实现、诊断/基准工具链、工程文档及 4 份 fp32 ONNX 模型；
- **不包含**任何第三方厂商闭源原生库（`.so`）；
- 本仓库代码与文档采用 [Apache License 2.0](LICENSE) 开源，提交 PR 时请勿附带闭源厂商 `.so` 二进制文件。
