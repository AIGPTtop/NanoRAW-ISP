# Phase 3 INT8 量化掉点分析、敏感层混合精度与 QAT 修复报告

- **校准集**：`DIV2K_train_HR` 前 64 张（覆盖 `Low / Mid / High` 三档 ISO，与验证集严格隔离）
- **验证集**：`DIV2K_valid_HR` 后 20 张（`0881~0900`，High-ISO `shot=0.010, read=0.0035`）
- **ONNX 导出数值对齐误差**：`NAFNet-Lite` = `1.19e-07`，`NanoRAW-v2` = `2.98e-07`，`QAT 还原模型` = `2.98e-07`

## 1. 架构原生抗量化能力对比（PTQ ConvOnly MinMax，无微调）

| 模型架构 | 特性 | FP32 RAW (dB) | INT8-PTQ RAW (dB) | 量化掉点 ΔPSNR | 结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `NAFNet-Lite (+NoiseMap)` | 含 `LayerNorm2d + SimpleGate` | 32.14 | 32.06 | `-0.08 dB` | `ConvOnly` 仅量化普通卷积，`LayerNorm`/门控仍留 FP32，故掉点小但端侧部署受阻 |
| `NanoRAW-v2 (Dense+Dual)` | 精确 VST + `LeakyReLU` + `RepConv` | 32.01 | 31.58 | `-0.43 dB` | 主干全由 `Conv` 构成（全量参与量化），浅层长尾高动态输入引发 PTQ 掉点，经 Top-4 保护即可压至 `-0.06 dB` |

## 2. `NanoRAW-v2` 量化演进全链路对照（体积 / 延迟 / 精度）

| 部署版本 | 模型体积 (压缩比) | ORT CPU 延迟 (512×512) | RAW PSNR / SSIM | sRGB PSNR / SSIM | 相对 FP32 掉点 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FP32 ONNX (Deployed) | 2.89 MB (1.00×) | 33.3 ms | **32.01** / 0.9422 | **23.45** / 0.7024 | `+0.00 dB` |
| INT8-PTQ (Full MinMax) | 0.82 MB (3.52×) | 29.4 ms | **31.51** / 0.9350 | **22.88** / 0.6429 | `-0.50 dB` |
| INT8-PTQ (Conv MinMax) | 0.81 MB (3.58×) | 34.6 ms | **31.58** / 0.9361 | **22.96** / 0.6499 | `-0.43 dB` |
| INT8-PTQ (Conv Percentile 99.9%) | 0.81 MB (3.58×) | 35.9 ms | **31.69** / 0.9376 | **23.07** / 0.6598 | `-0.32 dB` |
| INT8-Hybrid (Top-4 敏感层 FP32) | 0.85 MB (3.40×) | 44.5 ms | **31.96** / 0.9416 | **23.38** / 0.6950 | `-0.06 dB` |
| **INT8-QAT+Hybrid (Ours 最终部署)** | 0.85 MB (3.40×) | 37.1 ms | **31.94** / 0.9416 | **23.33** / 0.6924 | `-0.07 dB` |

## 3. 逐层 INT8 量化敏感度 Top-10 Conv 节点（5 张验证集扫描）

> 总计扫描 `32` 个 Conv 节点，最终混合精度保护 Top-4：`enc1.0.rep1.fused_conv, intro.fused_conv, enc1.0.rep2.fused_conv, dec1.0.rep1.fused_conv`。

| 排名 | PyTorch 模块路径 | ONNX 节点名 | 单层 INT8 掉点 (dB) | 保护策略 |
| :---: | :--- | :--- | :---: | :---: |
| 1 | `enc1.0.rep1.fused_conv` | `Conv_24` | `+0.0793` | ✅ 保持 FP32 |
| 2 | `intro.fused_conv` | `Conv_23` | `+0.0693` | ✅ 保持 FP32 |
| 3 | `enc1.0.rep2.fused_conv` | `Conv_26` | `+0.0151` | ✅ 保持 FP32 |
| 4 | `dec1.0.rep1.fused_conv` | `Conv_106` | `+0.0125` | ✅ 保持 FP32 |
| 5 | `dec1.0.rep2.fused_conv` | `Conv_108` | `+0.0078` | INT8 量化 |
| 6 | `ending` | `Conv_116` | `+0.0069` | INT8 量化 |
| 7 | `up1.0` | `Conv_103` | `+0.0046` | INT8 量化 |
| 8 | `down1` | `Conv_34` | `+0.0042` | INT8 量化 |
| 9 | `dec2.0.rep2.fused_conv` | `Conv_95` | `+0.0009` | INT8 量化 |
| 10 | `down2` | `Conv_45` | `+0.0008` | INT8 量化 |

## 4. 导出文件与可视化

- ONNX 模型目录：`exported_onnx/`
- 敏感度与演进图：`benchmarks/phase3_sensitivity.png`
- 视觉对比图：`benchmarks/phase3_quant_visual.png`