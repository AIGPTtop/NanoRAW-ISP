# NanoRAW-ISP 技术复盘与 DJI 影像算法面试指南

> 本指南所有数据均严格取自项目 `benchmarks/` 下的实测 Benchmark 报告，可直接用于大疆（DJI）影像算法工程师岗位简历深挖、项目介绍与技术问答。

---

## 1. 电梯演讲（90 秒项目总览）

> “为了系统性打通端侧 RAW-to-sRGB 影像全链路，我设计并实现了 **NanoRAW-ISP**，涵盖物理退化建模、传统向量化 ISP、芯片友好型 AI RAW 去噪、INT8 混合精度 QAT 量化与 Agentic 闭环自动调优四个阶段。
>
> 在传统前端，我基于物理 Unprocessing 构造 14-bit 泊松-高斯 RAW 数据，并针对普通中值 DPC 误伤边缘、纯 Python 去马赛克过慢（1048.82 ms）的痛点，实现了 8 邻域孤立极值 DPC 与 Malvar 向量化去马赛克（**3.14 ms，提速 333.7×**）。
>
> 在 AI 去噪核心模块，我发现学术界常见的 `NAFNet-Lite` 在高动态 RAW 域依赖 `LayerNorm2d`，导致 RTX 3090 实测耗时高达 **50.86 ms**（FP16 反而慢至 **79.93 ms**）。为了去掉 `LayerNorm2d` 且不让暗部特征坍缩，我引入 **可逆 Sqrt 方差稳定变换（VST）+ 解析噪声误差传播图 + Linear/VST 双域联合监督 + RepConv3x3 结构重参数化**，使 `NanoRAW-v2` 在 1080P 下实测仅 **`8.98 ms`（FP16 约 111 FPS，提速 5.7×）**，高 ISO RAW PSNR 达 **`32.01 dB`**（比传统 NLM 高 **+4.96 dB**）；`NanoRAW-Plus` 在 sRGB 域更是拿下 **`23.52 dB`** 全场最优。
>
> 在量化部署阶段，全算子 INT8 PTQ 掉点 `-0.50 dB`；通过 Percentile 99.9% 校准与 32 层逐层敏感度扫描，我定位到浅层高分辨率 Conv 对噪声最敏感，仅保护 Top-4 浅层为 FP32 并辅以 6 Epoch 双域 STE QAT，最终模型体积从 **2.89 MB 压至 0.85 MB（3.40×）**，掉点压控在 **`-0.07 dB`（31.94 dB）**。
>
> 最后，我将 INT8-QAT ONNX 模型接入传统 ISP，构建了基于多维无参考 IQA 与物理阻尼+最优回滚护栏的 **Agentic 自动调优闭环**，在欠曝青绿、暖黄发灰、过曝过锐三大劣化场景下，2~5 轮自动将综合画质分提升 **`+28.55 ~ +39.83` 分（均达 93+ 分）**。”

---

## 2. 全链路实测量化总表（面试速查）

| 阶段 | 核心对比基准 / 方案 | 关键实测指标 |
|---|---|---|
| **Phase 1: 物理建模 & 传统 ISP** | Unprocessing Roundtrip（无 Bayer / 含 Malvar+Smoothstep） | 144.84 dB / 24.85~35.29 dB |
| | `512×512` Demosaic 加速比（Naive / Numba JIT / Malvar Vec） | `1048.82 ms` (1.0×) → `25.78 ms` (40.7×) → **`3.14 ms` (333.7×)** |
| | High-ISO 基线 (`ADE_val_00000015`, RAW / sRGB PSNR) | No Denoise `23.58 / 14.82` → Bilateral `25.59 / 17.59` → NLM `26.50 / 19.07` |
| **Phase 2 v2: 1080P AI-ISP 消融** | `DIV2K_valid_HR` 20 张隔离验证（`0881~0900`, High-ISO） | Traditional RAW NLM：`27.05 dB` / sRGB `18.61 dB` |
| | `NAFNet-Lite (+NoiseMap)` (`479.5K, 79.66 GFLOPs`) | RAW `32.14 dB` / sRGB `23.35 dB` \| RTX 3090 FP32/FP16: **`50.86 / 79.93 ms`** |
| | `NanoRAW-v2 (Dense+Dual)` (`753.1K, 68.74 GFLOPs`) | RAW **`32.01 dB`** / sRGB **`23.45 dB`** \| OOD 极暗光 **`30.66 dB`** \| FP32/FP16: **`10.35 / 8.98 ms`** |
| | `NanoRAW-Plus (Lite14+Dual)` (`1244.5K, 71.96 GFLOPs`) | RAW **`32.08 dB`** / sRGB **`23.52 dB`**（全场最高）\| FP32/FP16: **`12.54 / 10.21 ms`** |
| **Phase 3: ONNX + INT8 量化** | `NanoRAW-v2` ONNX 导出一致性（`opset=13`） | PyTorch FP32 vs ONNX 最大误差 **`2.98e-07`** |
| | INT8 PTQ 全算子 MinMax vs Conv-Only MinMax vs Pct 99.9% | `32.01 dB (2.89 MB)` → `31.51 dB (-0.50)` → `31.58 dB (-0.43)` → `31.69 dB (-0.32)` |
| | Top-4 FP32 Hybrid / **INT8-QAT + Hybrid** | `31.96 dB (-0.06 dB)` / **`31.94 dB (-0.07 dB)`**，体积 **`0.85 MB (3.40×)`** |
| **Phase 4: E2E & Agentic 闭环** | 512×512 端到端单帧前向均值（BLC+DPC+INT8 ONNX+Demosaic+Backend） | **`148.83 ms`**（其中 INT8-QAT ORT CPU `56.42 ms`、Malvar `7.23 ms`） |
| | 三大劣化场景 Agentic 闭环（5 轮内，含 IQA+重渲染） | S1: `64.76→93.31 (+28.55)`；S2: `57.87→97.70 (+39.83)`；S3: `64.57→96.30 (+31.73)` |

---

## 3. 核心技术深挖与高频面试 Q&A

### Q1：为什么不在 sRGB 域直接做去噪，而要费力先做 `Unprocessing` 到 RAW 域？
- **物理噪声独立性**：传感器原始信号处的噪声严格服从 **空间不相关且通道独立** 的泊松-高斯混合模型 $\sigma^2(x) = \lambda_{\text{shot}} \cdot x + \sigma_{\text{read}}^2$。一旦经过 Demosaic 空间插值、CCM 颜色矩阵线性耦合和非线性 Gamma/ACES 色调映射，噪声会被放大、空间相关化、并且呈现极其复杂的非对称长尾分布。
- **工程验证**：在 `NanoRAW-ISP` 端到端脚本实测中，不做 RAW 域去噪直接过传统 ISP，高光与暗部色噪会在 Demosaic 阶段交叉扩散成彩色伪影；在 RAW 域做去噪后再 Demosaic，RAW PSNR 从 `22.69 dB` 提升至 `29.44 dB`（全验证集均值 `23.05 → 32.08 dB`），sRGB 增益更为显著（`13.65 → 23.52 dB`，**+9.87 dB**）。

### Q2：传统 ISP 阶段遇到过哪些工程细节坑？你是如何定位与修复的？
1. **DPC 误伤纹理边缘（Edge Erosion）**：最初使用普通“3×3 中值滤波绝对差阈值”检测坏点，实测会误伤图像中约 **3.7%** 的高频锐利边缘像素，导致后续清晰度下降。**解法**：改用 RGGB 同色子通道内的 **8 邻域孤立极值判据**——仅当中心像素严格大于全部 8 个同色邻域（或严格小于全部 8 邻域）且最小绝对差超过阈值时，才判定为孤立热点/死点并替换。
2. **NLM 计算复杂度与工程提速**：使用 `cv2` / `skimage` NLM 耗时高达 `589.42 ms`；同时纯 Python 循环版 Malvar 去马赛克耗时 `1048.82 ms`。通过 OpenCV `filter2D` 向量化实现 Malvar 5×5 梯度核，将 `512×512` Demosaic 压缩到 **`3.14 ms`（333.7× 提速）**；另写 `@numba.njit(parallel=True)` 作为嵌入式 C/DSP 移植验证参考（`25.78 ms`）。

### Q3：为什么 `NAFNet-Lite` 在 FLOPs 相近的情况下比 `NanoRAW-v2` 慢 5~8 倍？如何做到去掉 `LayerNorm2d` 不坍缩？
- **访存与硬件瓶颈拆解**：`NAFNet-Lite` 的 `79.66 GFLOPs` 虽与 `NanoRAW-v2 (68.74 GFLOPs)` 相差不到 15%，但它在每个分辨率层高频穿插 **Channel-wise `LayerNorm2d`**（需要对特征图做全通道均值/方差归约，属于 Memory-bound 算子，且在 FP16 下易触发频繁高精度归约回退，导致 RTX 3090 上 FP16 反而从 `50.86 ms` 劣化到 `79.93 ms`），外加大量深度可分离卷积 + `SimpleGate` 逐元素乘法拆分了算子融合机会。
- **去掉 `LayerNorm2d` 的物理替代方案**：
  1. 线性 RAW 信号动态范围极大且绝大多数像素集中在低亮度暗部（`0.0~0.08`），纯 Conv 去掉 LN 后暗部激活微弱、梯度极易坍缩；
  2. 我引入可微可逆 **Sqrt 方差稳定变换（VST）**：$z = \sqrt{x + \epsilon} - \sqrt{\epsilon}$，利用一阶泰勒误差传播将输入噪声标准差显式映射到 VST 域：$\sigma_z = \frac{\sigma_x}{2\sqrt{x + \epsilon}}$。VST 不仅把异方差泊松噪声转化为近似同方差高斯噪声（极大降低无 BN/LN 卷积的分布漂移），还把暗部动态范围大幅拉伸；
  3. **双域联合监督修复暗部梯度衰减**：仅在 VST 域算 L1 Loss 时，映射回线性域的梯度受导数 $2\sqrt{x+\epsilon}$ 衰减，暗部（$x \approx 0.01$）等效权重被削弱约 15 倍。在 `train_phase2.py` 中采用 **`Linear L1 + VST L1` 双域联合 Loss**，直接让同架构 `NanoRAW-v2` 验证 PSNR 从 `31.70 dB` 跃升至 `32.01 dB`（`+0.31 dB`），OOD 极暗光提升 `+0.34 dB`；
  4. **RepConv3x3 结构重参数化**：训练期使用 `3x3 Conv + 1x1 Conv + Identity` 三分支强化特征，部署前无损线性叠加为单 `3x3 Conv`，1080P FP32 耗时从 `15.52 ms` 降至 `10.32 ms`（FP16 **`8.98 ms`**）。
- **TF32 精度验证陷阱复盘**：最初在 RTX 3090（Ampere）验证 `switch_to_deploy()` 数值等价性时，出现约 `~1e-3` 的差异，一度误以为分支融合有 Bug；排查后确认是 PyTorch 在 Ampere 上默认开启 `cudnn.allow_tf32=True`（10-bit 尾数截断）导致的累加顺序差异，关闭 TF32 后最大绝对误差严格收敛到 **`5.66e-07 ~ 8.94e-07`**。

### Q4：INT8 量化为什么会掉 `-0.50 dB`？为什么 `NAFNet-Lite` PTQ 掉点更小而 `NanoRAW-v2` 必须做敏感度分析与 QAT？
- **现象对比**：同用 Conv-Only MinMax PTQ，`NAFNet-Lite` 仅掉 `-0.08 dB`（`32.14 → 32.06`），而 `NanoRAW-v2` 掉 `-0.43 dB`（`32.01 → 31.58`），全算子 PTQ 掉 `-0.50 dB`（`31.51`）。
- **两大根因**：
  1. **`NAFNet-Lite` 中 `LayerNorm2d`/`SimpleGate` 留在了 FP32**，每块内部自动做尺度归一化缓冲了量化截断误差；而 `NanoRAW-v2` 全骨干均为纯 `Conv` + `SiLU`/残差相加，动态范围直接逐层累积；
  2. **传感器 RAW 噪声的长尾离群值**：泊松-高斯脉冲噪声与高亮极端点拉宽了 `MinMax` 的量化 Scale，导致占画面 90% 的中暗部有效比特位宽严重浪费。通过切换 **`Percentile 99.9%` 裁剪校准**，无微调即直接挽回 `+0.11 dB`（`31.58 → 31.69 dB`）。
- **逐层敏感度定位与 QAT 修复**：
  - 对全网 32 个 `Conv` 节点逐一做“单层 INT8 其余 FP32”扰动扫描，发现 Top-4 敏感层全部位于 **全分辨率 Stage-1**（`enc1.0.rep1 +0.0793 dB`、`intro +0.0693 dB`、`enc1.0.rep2 +0.0151 dB`、`dec1.0.rep1 +0.0125 dB`），因为这是唯一直接接触高动态线噪并做最终像素重构的层；
  - 仅保留这 Top-4 卷积为 FP32（模型体积仅增加 `0.04 MB`），其余 28 层全部 INT8，再结合 6 Epochs **STE（直通估计器）QAT 双域微调**，最终模型 **`nanoraw_v2_int8_qat_hybrid.onnx`** 压缩 **`3.40×`（`2.89 MB → 0.85 MB`）**，高 ISO RAW PSNR 达 **`31.94 dB`（仅掉 `-0.07 dB`）**。
- **CPU Benchmark 辩证解释**：x86 非 VNNI CPU 上的 ONNX Runtime 运行 QDQ 图需插入 `QuantizeLinear / DequantizeLinear` 节点，所以 CPU 实测反而略慢于 FP32（`37.1 ms` vs `33.3 ms`）；而真实价值在于端侧权重压缩 **3.40×** 与映射至高通 HTP / 地平线 BPU / TensorRT 原生 INT8 指令集时消除了反量化开销。

### Q5：Phase 4 Agentic ISP 调优的工程落地价值在哪里？如何解决 VLM 调参慢、幻觉及振荡问题？
- **业务痛点映射**：无人机/运动相机进入极端跨场景（如逆光出洞、水下/树荫青偏、强反光过曝）时，传统固定经验参数表或单一灰世界规则容易同时失配（既偏色又欠曝且对比度塌陷），需要资深 ISP 工程师反复肉眼调参。
- **三大工程设计保证落地可用**：
  1. **架构解耦与状态缓存（提速关键）**：AI RAW 去噪与 Malvar Demosaic 是前端确定性模块，单帧只需跑一次；`ISPToolEnv` 缓存去马赛克后的线性 `rgb_cam`，每轮调参仅重跑 `AWB → CCM → ACES → Gamma → USM` 后端（单次 ~44 ms），实现 5 轮闭环 + NR-IQA 总耗时仅 **323 ~ 653 ms**；
  2. **多维 NR-IQA 物理指标校准**：除了常规 AE/AWB/DR，针对常规 Sobel Tenengrad 在丰富纹理上数值偏高（`0.13 ~ 0.31`）容易误判为“过锐化”的问题，引入 **`edge_overshoot`（99.5 分位高通残差）+ 3×3 MAD 噪声估计**，精确区分“真实纹理锐利”与“USM 振铃光晕”；
  3. **物理安全边界 + 阻尼控制 + `Best-State Rollback` 护栏**：支持接入 OpenAI-Compatible VLM（`urllib.request` 标准库零三方依赖）或本地确定性 `PhysicalFeedbackPolicy`（曝光/AWB 带 `0.72 / 0.75` 阻尼系数防过冲）；若某轮调整导致 IQA 综合分较历史最佳跌落 `> 0.5`，**立即回滚历史最优参数并将探索步长减半**，彻底杜绝 AI Agent“调崩画面”。

---

## 4. 后续可讨论的演进方向（展示系统视野）
1. **时域多帧 Burst RAW 对齐与融合**：利用 Phase 2 轻量化主干扩展 PCD/光流亚像素对齐模块，适配无人机夜景多帧合成与 Motion Ghosting 抑制；
2. **真实传感器 DNG 标定与迁移**：接入真实手机/无人机 RAW（提取 DNG `BlackLevel`、`WhiteLevel`、`AsShotNeutral`、`ColorMatrix` 与标定 `NoiseProfile`）做 Domain Adaptation 微调；
3. **NPU / TensorRT 真机端侧 Profiling**：将 `nanoraw_v2_int8_qat_hybrid.onnx` 进一步通过 `trtexec --int8` 或高通 SNPE/QNN 编译器验证真机 NPU 毫秒级推理吞吐。
