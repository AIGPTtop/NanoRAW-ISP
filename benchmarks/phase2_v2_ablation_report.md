# Phase 2 v2 增进版消融实验报告（纯 2K 无压缩训练集 + 双域监督 NanoRAW）

- **训练集**：完整 `DIV2K_train_HR` 800 张 2K 无压缩图均匀裁切 9600 个 Patch（每轮采样 3200 个）
- **严格隔离验证集**：`DIV2K_valid_HR` 后 20 张 (`0881~0900`，`512×512` 中心裁切)
- **推理设备**：`GeForce RTX 3090`

## 1. High-ISO 主消融对照表 (精度 + 计算量 + 真实硬件延迟)

| 方法 | 物理噪声+VST | 监督域 / 架构 | 硬件友好 | Params (K) | 1080P GFLOPs | FP32 / FP16 (ms) | RAW PSNR / SSIM | sRGB PSNR / SSIM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No Denoise | - | - | - | - | - | - | **23.05** / 0.6380 | **13.65** / 0.2836 |
| RAW Bilateral | - | - | - | - | - | - | **25.45** / 0.7646 | **16.10** / 0.3525 |
| RAW NLM | - | - | - | - | - | - | **27.05** / 0.8609 | **18.61** / 0.4432 |
| NAFNet-Lite (RAW Only) | ❌ | Linear / NAF (40ep) | ❌ (含LayerNorm) | 478.3 | 78.47 | 50.70 / 80.16 | **32.11** / 0.9429 | **23.26** / 0.6975 |
| NAFNet-Lite (+NoiseMap) | 线性NoiseMap | Linear / NAF (40ep) | ❌ (含LayerNorm) | 479.5 | 79.66 | 50.86 / 79.93 | **32.14** / 0.9435 | **23.35** / 0.6986 |
| NanoRAW-v2 (Linear Loss) | ✅ (精确VST) | Linear / Dense 4-lvl (40ep) | ✅ (RepConv) | 753.1 | 68.74 | 10.35 / 8.98 | **31.70** / 0.9387 | **23.07** / 0.6874 |
| NanoRAW-v2 (+FiLM) | ✅ (精确VST) | Linear + FiLM (40ep) | ✅ (RepConv) | 755.5 | 69.09 | 12.41 / 10.15 | **31.51** / 0.9367 | **22.90** / 0.6824 |
| NanoRAW-Plus (Lite14+Dual) | ✅ (精确VST) | Linear+VST / Lite14 (60ep) | ✅ (RepConv) | 1244.5 | 71.96 | 12.54 / 10.21 | **32.08** / 0.9433 | **23.52** / 0.7063 |
| NanoRAW-v2 (Dense+Dual) | ✅ (精确VST) | Linear+VST / Dense (60ep) | ✅ (RepConv) | 753.1 | 68.74 | 10.35 / 8.98 | **32.01** / 0.9422 | **23.45** / 0.7024 |

## 2. 跨 ISO 泛化能力对比（含训练外 OOD 极暗光场景，RAW PSNR / dB）

| 方法 | Low ISO (shot=0.001) | Mid ISO (shot=0.004) | High ISO (shot=0.010) | **OOD Extreme (shot=0.018)** |
| :--- | :---: | :---: | :---: | :---: |
| No Denoise | 32.58 | 27.03 | 23.05 | **20.98** |
| RAW Bilateral | 34.62 | 30.55 | 25.45 | **22.66** |
| RAW NLM | 32.42 | 31.40 | 27.05 | **23.27** |
| NAFNet-Lite (RAW Only) | 37.84 | 34.49 | 32.11 | **30.63** |
| NAFNet-Lite (+NoiseMap) | 37.92 | 34.50 | 32.14 | **30.79** |
| NanoRAW-v2 (Linear Loss) | 37.47 | 34.05 | 31.70 | **30.32** |
| NanoRAW-v2 (+FiLM) | 37.37 | 33.90 | 31.51 | **30.07** |
| NanoRAW-Plus (Lite14+Dual) | 37.78 | 34.40 | 32.08 | **30.54** |
| NanoRAW-v2 (Dense+Dual) | 37.78 | 34.37 | 32.01 | **30.66** |

## 3. RepConv 多分支重参数化等价性与加速验证

| 模型 | 融合前后 Max Diff | 1080P GFLOPs (融合前 → 后) | 1080P GPU FP32 (ms) | 512×512 CPU (ms) |
| :--- | :---: | :---: | :---: | :---: |
| NanoRAW-v2 (Linear Loss) | `7.15e-07` | 75.70 → **68.74** | 15.44 → **10.25** | 52.22 → **68.65** |
| NanoRAW-v2 (+FiLM) | `8.94e-07` | 76.05 → **69.09** | 17.58 → **12.37** | 78.76 → **100.74** |
| NanoRAW-Plus (Lite14+Dual) | `5.66e-07` | 78.51 → **71.96** | 17.30 → **12.54** | 342.80 → **540.85** |
| NanoRAW-v2 (Dense+Dual) | `8.34e-07` | 75.70 → **68.74** | 15.52 → **10.32** | 62.69 → **52.14** |

## 4. 生成图表

- `benchmarks/phase2_v2_visual_compare.png`
- `benchmarks/phase2_v2_pareto_curve.png`