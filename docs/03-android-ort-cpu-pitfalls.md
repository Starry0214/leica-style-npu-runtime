# 03 · Android 端侧 ONNX Runtime CPU/XNNPACK 实测避坑指南

本文总结我们在旗舰 ARM64 Android 设备（8 核、512 MB maxHeap）上实测 `styletrans_low_864x1120.onnx`（fp32，~15.7 MB，~241 GMAC）时踩过的关键性能坑，供使用 `StyleOrtExecutor` 或 `OrtBench` 的开发者避坑。

---

## 1. 切后台会导致耗时虚高 ~28×（最隐蔽的测速坑）

- **实测现象**：同一组 `thr4` 配置下，warmup 出现 **154,043 ms** 异常值；将其拉回前台（`am start`）后，连续三次 timed 立刻恢复至 **6,678 / 6,800 / 6,866 ms**。
- **根因**：Android 将退到后台的 App 线程调度至受限 cgroup / 小核降频。
- **工程对策**：
  - 跑 `OrtBench` 或做真机耗时对比时，**必须保持 App 在前台亮屏**；
  - 若产品需要在拍照后于后台执行慢速 CPU 回退推理，必须挂 **ForegroundService + 通知**，不可赌后台不被限速。

---

## 2. 线程数不是越多越好：4 线程优于默认 8 线程

同机真机实测（1 warmup + 3 timed）：

| 线程配置 | Session Load | Run 1 / 2 / 3 (ms) | 中位数 | 抖动 |
|---|---:|---|---:|---:|
| 默认（8 核全开） | 311 ms | 8179 / 6680 / 7798 | **7,798 ms** | ±1.50 s（大） |
| **4 线程（`setIntraOpNumThreads(4)`）** | 228 ms | 6678 / 6800 / 6866 | **6,800 ms** | **±0.19 s（稳）** |

- **原因**：大小核架构上把线程池开满会触发小核拖尾、核间竞争与热降频。
- **XNNPACK 专属配置**：启用 XNNPACK EP 时，必须按 ORT 官方要求设置：
  - `session.intra_op.allow_spinning = "0"`
  - `session.inter_op.allow_spinning = "0"`
  - XNNPACK 内部 `intra_op_num_threads = 4`，而 ORT CPU 侧 `setIntraOpNumThreads(1)`，避免两套线程池互相抢核（已在 `StyleOrtExecutor.buildSessionOptionsFull` 中落实）。

---

## 3. 警惕动态 INT8 量化陷阱（反慢 10.2×）

桌面 16 逻辑核实测 `onnxruntime.quantization.quantize_dynamic`：

| 模型形态 | 体积 | Load | 推理中位数 | 对比 |
|---|---:|---:|---:|---|
| **FP32（原始）** | 15.73 MB | 531 ms | **3,306 ms** | 1.0× |
| **INT8（`quantize_dynamic`）** | 4.80 MB | 1,123 ms | **33,665 ms** | **慢 10.2×** |

- **原因**：`quantize_dynamic` 会把 Conv 拆成 `ConvInteger` + 动态激活量化，ORT CPU 侧缺乏对应高效内核。
- **正确方向**：
  - 在 ARMv8.2+ 上优先尝试 **FP16（`keep_io_types=True`）+ XNNPACK**（见 [tools/convert_ort_fp16.py](../tools/convert_ort_fp16.py)）；
  - 若必须走 INT8，应使用**静态 QDQ（QuantizeLinear/DequantizeLinear）+ 代表性数据集校准**，切勿使用 `quantize_dynamic`。

---

## 4. 零编译依赖反射调用与内存控制

- `StyleOrtExecutor` 与 `OrtBench` 均通过反射调用 `ai.onnxruntime.*`，无需在编译期强绑定特定版本的 ORT AAR；
- 在 512 MB maxHeap 设备上，12MP 管线需**严格串行**（关闭 Stage A `styletrans` Session 后再创建 Stage B `colorfix` Session），并复用 `DirectByteBuffer`（~11.07 MiB + ~3.69 MiB），可稳定避免 OOM。
- NNAPI EP 在部分机型上容易对特定算子报错或输出全零/NaN，因此 `StyleOrtExecutor` 默认关闭 NNAPI，且在通过 `ort_nnapi_on.flag` 开启时自带**输出合理性检查 + 进程内熔断回退到 XNNPACK/CPU**。
