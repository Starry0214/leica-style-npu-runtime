# 02 · 新增 NPU / GPU 后端适配指南（贡献者手册）

本仓库的核心目标是打破单一高通 HTP 平台锁定，为其他芯片平台（联发科 APU/NeuroPilot、高通其他 HTP 架构、三星 Exynos NPU、麒麟、Google Tensor、通用 Vulkan/OpenCL/NNAPI 等）建立可插拔的高速推理后端。

---

## 1. 接入步骤（4 步完成）

1. **参考骨架**：复制 [ExampleNpuBackend.java](../runtime/src/main/java/io/leicart/style/backends/ExampleNpuBackend.java) 到 `runtime/src/main/java/io/leicart/style/backends/<your_backend>/`。
2. **实现 `StyleBackend` 接口**：
   - `name()`：返回唯一短名（如 `mtk-neuropilot`、`qnn-htp-v75`、`vulkan-kompute`）。
   - `isAvailable(Context)`：快速检测硬件节点/系统库/Runtime 可用性，**绝不抛异常**。
   - `maxNativeLongSide()` / `maxNativeShortSide()`：若底层图有固定画布上限（例如 `4096×3072`），直接声明；路由器会自动对超大图执行**缩放推理 + 双线性色彩残差回叠**，无需在后端重复造轮子。
   - `apply(Context, Bitmap, StyleRequest)`：就地修改可变 `ARGB_8888` Bitmap；任何初始化或推理失败均返回 `false`，由 `StyleBackendRouter` 触发熔断并无感回退到 `StyleOrtBackend`。
3. **注册后端**：
   ```java
   StyleBackendRouter.registerAccelerator(new YourNpuBackend());
   ```
4. **跑通端到端验证**：
   - 仓库 `models/` 已随库提供完整的 4 份标准 fp32 ONNX 模型（含 `selfie_seg.onnx`），可直接用于与 `StyleOrtExecutor` 对拍数值一致性（ΔE76）和真机测速；
   - 若仅需在 CI 中做轻量接口测试，也可用 `python -X utf8 tools/gen_dummy_models.py --out-dir ./dummy_models` 生成同 shape 极简占位模型。

---

## 2. 推荐先做「子进程探针」验证

在把新 NPU 驱动/SDK 直接集成进宿主进程之前，强烈建议先用 [tools/npuprobe](../tools/npuprobe/) 验证：
- 目标设备节点（如 `/dev/fastrpc-cdsp`、`/dev/apusys`、`/dev/mali0`）在普通 app 权限下是否可读写；
- 目标 `.so` 能否在非 root / SELinux Enforcing 环境下成功 `dlopen` 与 `dlsym`；
- NPU 初始化/执行会不会触发未签名 PD 拒绝或驱动级 `SIGSEGV`。

---

## 3. PR 验收标准

提交新后端 PR 时，请在描述中附上以下实测信息：

| 验收项 | 要求 |
|---|---|
| **目标硬件与系统** | SoC 型号、Android 版本、是否需要 root（优先支持非 root） |
| **数值一致性** | 相对 `StyleOrtExecutor`（fp32 参考实现）的同图 `ΔE76`（目标：`mean < 1.5`，无色偏、无 tile 接缝） |
| **性能对比** | 端到端耗时（Stage A + Stage B 48-tile），对比同机 `OrtBench` CPU 4 线程基线 |
| **稳定性与回退** | 连续跑 10 次无内存/FD/线程泄漏；故意传入坏模型或不支持尺寸时能安全返回 `false` 并回退到 CPU |
| **合规性** | **严禁**提交任何闭源厂商 `.so` 二进制文件（如需外部 SDK，请在文档中注明官方获取方式） |
