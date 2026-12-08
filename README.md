# NanoRAW-ISP

面向端侧影像部署的 **物理噪声感知 RAW 域轻量化 AI-ISP + 传统色彩/HDR 后处理 + INT8 量化修复 + Agentic 自动调优** 全链路参考项目。

## 目录结构

```text
NanoRAW-ISP/
├── configs/                 # 传感器物理参数、ISP 与后续训练/量化配置
├── data/                    # 物理逆 ISP (Unprocessing) 与泊松-高斯噪声建模
├── traditional_isp/         # 传统 ISP 管线 (BLC/DPC/Malvar/AWB/CCM/ACES/USM) + 3A 评价
├── models/                  # 轻量化 AI-ISP 网络 (Phase 2)
├── quantization/            # STE 伪量化与混合精度 QAT 工具 (Phase 3)
├── agent_tuner/             # NR-IQA 诊断与 Agentic 自动调优闭环 (Phase 4)
├── exported_onnx/           # 导出及量化 ONNX 模型产出
├── scripts/                 # 训练、量化与端到端评测脚本
└── benchmarks/              # 自动生成的对比图与 Benchmark 报告
```

## 当前已完成阶段

### Phase 1（物理噪声建模 + 向量化传统 ISP + 3A 基线）

已实现核心能力：
- **物理逆 ISP (`data/unprocess.py`)**：严格实现 sRGB 逆 Gamma → 逆 Smoothstep 色调映射 → 逆 CCM → 逆白平衡 → RGGB Bayer 采样与 14-bit ADC 量化，支持泊松-高斯噪声注入与像素级 Noise-Level Map 生成。
- **向量化/JIT 传统 ISP (`traditional_isp/pipeline.py`)**：包含 BLC、RGGB 分通道 8 邻域孤立极值 DPC、Malvar 5×5 向量化去马赛克、Numba JIT 并行去马赛克、RAW 域双边滤波/NLM 降噪、Gray-World/White-Patch AWB、CCM、ACES/Reinhard/Smoothstep 色调映射、sRGB Gamma 与亮度通道 USM 锐化。
- **3A 评价指标 (`traditional_isp/metrics_3a.py`)**：AE 曝光误差/过欠曝率、AWB 色偏角、AF Tenengrad/Laplacian 清晰度及 PSNR/SSIM。

### Phase 2（轻量物理噪声感知 AI-ISP + 双域监督 `NanoRAW-Net v2 / Plus` + 消融实验）

已实现核心能力与突破：
- **纯 2K 无压缩数据管线 (`scripts/prepare_div2k_patches.py`, `data/raw_dataset.py`)**：将完整 `DIV2K_train_HR`（800 张 2K 图）构建为 9600 个高清 Patch 内存映射缓存；`DIV2K_valid_HR` 后 20 张 (`0881~0900`) 严格隔离作为跨 ISO 评测基准。
- **物理 VST + 双域监督 + 芯片友好重参数化 (`models/nanoraw_net.py`)**：
  - 针对去掉 `LayerNorm2d` 后高动态线性 RAW 暗部特征坍缩问题，引入可逆 **Sqrt 方差稳定变换（VST）** 与解析误差传播噪声图 $\sigma_z = \sigma_x / (2\sqrt{x + \epsilon})$；
  - 针对逆平方变换引起的暗部梯度衰减，在 `train_phase2.py` 中引入 **`Linear + VST` 双域联合监督**；
  - 结合 `NanoRAWLiteBlock` / `NanoRAWBlock`（稠密 `RepConv3x3` 无损折叠融合，严格 FP32 误差 `6.26e-07 ~ 7.75e-07`），消除 `LayerNorm2d` 归约瓶颈。
- **核心消融实测结论（20 张严格隔离 2K 验证图，High-ISO）**：
  - **`NanoRAW-Plus (Lite14+Dual)`**：RAW PSNR **`32.08 dB`**（相对传统 `RAW NLM` `27.05 dB` 提升 **+5.03 dB**）、**sRGB 域 PSNR 达全场第一 `23.52 dB` / SSIM `0.7063`**（超越 `NAFNet-Lite +NoiseMap` 的 `23.35 dB`），且 1080P GFLOPs 降至 **`71.96`**（低于基线 `79.66`），RTX 3090 FP16 单帧仅 **`10.20 ms`**（提速 **7.9×**）；
  - **`NanoRAW-v2 (Dense+Dual)`**：`68.74 GFLOPs @ 1080P`，FP16 仅 **`8.97 ms`（111 FPS，提速 8.9×）**，RAW `32.01 dB` / sRGB `23.45 dB`，`OOD Extreme` 极暗光达 **`30.66 dB`**。

### Phase 3（ONNX 导出 + INT8 PTQ 掉点排查 + 混合精度与 STE QAT 修复）

已实现核心能力与量化成果（`quantization/fake_quant.py`, `scripts/quantize_phase3.py`）：
- **ONNX 导出一致性**：重参数化融合后的 `NanoRAW-v2` 导出 ONNX（`opset=13`），与 PyTorch FP32 最大误差仅 **`2.98e-07`**。
- **PTQ 掉点定位与逐层敏感度分析**：直接全算子 INT8 PTQ 导致 RAW PSNR 从 `32.01 dB` 掉至 `31.51 dB`（`-0.50 dB`），sRGB 从 `23.45 dB` 掉至 `22.88 dB`；采用 `Percentile 99.9%` 校准压制长尾噪声离群值后恢复至 `31.69 dB`。扫描 32 个 `Conv` 节点定位出全分辨率浅层（`enc1.0.rep1`、`intro`、`enc1.0.rep2`、`dec1.0.rep1`）最为敏感。
- **混合精度 + STE QAT 修复**：仅保护 Top-4 浅层 Conv 为 FP32、其余 28 层全量 INT8，并经 6 Epochs 双域 STE QAT 微调，最终模型 **`nanoraw_v2_int8_qat_hybrid.onnx`** 体积从 **`2.89 MB` 压缩至 `0.85 MB`（`3.40×`）**，High-ISO RAW PSNR 达 **`31.94 dB`（仅掉 `-0.07 dB`）**、`INT8-Hybrid` 达 **`31.96 dB`（仅掉 `-0.06 dB`）**。

### Phase 4（端到端 RAW→INT8 ONNX→ISP 联调 + Agentic 闭环自动调优）

已实现核心能力与实测成果（`agent_tuner/`, `scripts/run_e2e.py`, `scripts/run_phase4_demo.py`）：
- **NR-IQA 多维无参考诊断 (`agent_tuner/iqa_diag.py`)**：联合 AE 均值/过欠曝率、AWB R/G 与 B/G 偏差、动态范围 `p95-p05`、Tenengrad 清晰度与 3x3 MAD 高频噪声 / 边缘过冲（`edge_overshoot`），输出 `0~100` 综合评分与可读中文诊断。
- **ReAct 闭环调优与安全护栏 (`agent_tuner/isp_tools.py`, `agent_tuner/tuner_agent.py`)**：复用去马赛克缓存 `rgb_cam` 实现毫秒级后端增量渲染；支持 OpenAI-Compatible VLM Tool Calling 与本地确定性 `PhysicalFeedbackPolicy`（阻尼系数控制 + `Best-State Rollback` 回滚护栏）双模切换。
- **三大劣化场景与端到端实测（`DIV2K_valid_HR` 隔离验证图，14-bit 高 ISO RAW）**：
  - 夜景欠曝+青绿偏色（`0883.png`）：`64.76 → 93.31`（**`+28.55` 分**，2 轮达标）；
  - 室内暖黄+低对比发灰（`0885.png`）：`57.87 → 97.70`（**`+39.83` 分**，4 轮达标）；
  - 强光过曝+过锐振铃（`0888.png`）：`64.57 → 96.30`（**`+31.73` 分**，5 轮达标）；
  - 单帧 `512×512` 前向推理（BLC+DPC+INT8-QAT ONNX+Malvar+Backend）平均 **`148.83 ms`**，多轮闭环平均 **`500.65 ms`**。

## 核心可视化成果一览

![End-to-End Pipeline](benchmarks/e2e_final_output.png)

<details>
<summary>点击展开 Phase 2 帕累托曲线、Phase 3 敏感度分析与 Phase 4 三场景闭环对比图</summary>

- **Phase 2 v2 1080P 延迟-画质帕累托前沿**：
  ![Phase 2 Pareto](benchmarks/phase2_v2_pareto_curve.png)
- **Phase 3 32 层逐层量化敏感度定位**：
  ![Phase 3 Sensitivity](benchmarks/phase3_sensitivity.png)
- **Phase 4 三大劣化场景 Agentic 闭环修复对比**：
  ![Phase 4 Tuning](benchmarks/phase4_agentic_tuning.png)

</details>

## 环境安装与快速运行

```bash
pip install -r requirements.txt

# 如 DIV2K 数据集不在 ./datasets/DIV2K 或 ../datasets/DIV2K，可通过环境变量指定：
# export DIV2K_DIR=/path/to/DIV2K

# Phase 1: 传统 ISP 管线与性能基准
python scripts/run_phase1_demo.py

# Phase 2 v2: 准备 2K Patch 缓存、双域监督训练与统一评测
python scripts/prepare_div2k_patches.py
python scripts/train_phase2.py --exp_name v2_exp5_nanoraw_plus --arch v2 --block_type lite --use_noise_map --dual_vst_loss --use_div2k_patches --epochs 60 --lr 1.5e-3
python scripts/eval_phase2_v2.py

# Phase 3: ONNX 导出、PTQ/敏感度扫描、混合精度与 QAT 量化部署
python scripts/quantize_phase3.py

# Phase 4: 端到端全链路推理 & 三场景 Agentic 闭环实验
python scripts/run_e2e.py
python scripts/run_phase4_demo.py
```

各阶段详细评测报告与图表位于 `benchmarks/`：
- [Phase 1 基准报告](benchmarks/phase1_benchmark.md)（`phase1_isp_stages.png` / `phase1_denoise_baseline.png`）
- [Phase 2 v2 消融报告](benchmarks/phase2_v2_ablation_report.md)（`phase2_v2_visual_compare.png` / `phase2_v2_pareto_curve.png`）
- [Phase 3 量化报告](benchmarks/phase3_quant_report.md)（`phase3_sensitivity.png` / `phase3_quant_visual.png`，导出模型位于 `exported_onnx/`）
- [Phase 4 闭环调优报告](benchmarks/phase4_agentic_report.md)（`e2e_final_output.png` / `phase4_agentic_tuning.png` / `phase4_convergence_curve.png`）

详见面试技术复盘与问答指南：[INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md)。
