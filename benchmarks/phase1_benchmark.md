# Phase 1 传统 ISP 管线与物理噪声基线报告

- **测试图像**: `/public/zyh/resshift/testdata/RealSet65/ADE_val_00000015.jpg`
- **主评测分辨率**: `592x800` | **去马赛克对比分辨率**: `512x512`
- **噪声与坏点配置**: 泊松散粒噪声 `shot=0.008`、读出噪声 `read=0.0025`、坏点比例 `0.1%`（注入 479 个坏点）

## 1. 无噪物理闭环校验 (Unprocessing -> TraditionalISP)

| 验证模式 | PSNR (dB) | SSIM | 说明 |
| :--- | :---: | :---: | :--- |
| 真实增益 + 真实 CCM + Smoothstep 互逆 | **24.85** | **0.9178** | 验证 Bayer 相位、白平衡、CCM 与逆色调映射数学对齐正确 |

## 2. 高 ISO RAW 降噪基线定量对比

| 方法 | RAW 域 PSNR (dB) | RAW 域 SSIM | sRGB 域 PSNR (dB) | sRGB 域 SSIM | 单帧降噪耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 无降噪 (仅 BLC+DPC) | 23.58 | 0.7069 | 14.82 | 0.4466 | 0.00 |
| RAW Bilateral 双边滤波 | 25.59 | 0.8119 | 17.59 | 0.5237 | 17.54 |
| RAW NLM 非局部均值 | **26.50** | **0.8708** | **19.07** | **0.5772** | 589.42 |

## 3. 3A (AE / AWB / AF) 指标观察

| 方法 | AE 平均亮度 | AE 误差 | AWB 色偏角 (°) | AF Laplacian 方差 |
| :--- | :---: | :---: | :---: | :---: |
| Clean ISP 参考 | 0.6149 | 0.2025 | 4.12 | 0.449754 |
| 无降噪 (高频噪点拉高梯度) | 0.5967 | 0.1881 | 3.76 | 1.508754 |
| RAW Bilateral | 0.6087 | 0.1982 | 3.87 | 0.807917 |
| RAW NLM | 0.6139 | 0.2004 | 3.58 | 0.566390 |

## 4. 工程性能优化：去马赛克加速对比 (`512x512`)

| 实现方式 | 单帧耗时 (ms) | 加速比 |
| :--- | :---: | :---: |
| 纯 Python 双重循环 (`demosaic_naive_loop`) | 1048.82 | 1.0× |
| OpenCV 向量化 Malvar (`demosaic_malvar_vectorized`) | **3.14** | **333.7×** |
| Numba JIT 并行 (`demosaic_numba`) | **25.78** | **40.7×** |

## 5. 完整 TraditionalISP 逐模块耗时 Profiling (`592x800`, Bilateral 降噪)

| 模块 | 耗时 (ms) | 占比 |
| :--- | :---: | :---: |
| `blc` | 1.34 | 0.8% |
| `dpc` | 74.22 | 45.4% |
| `raw_denoise` | 17.54 | 10.7% |
| `demosaic` | 6.54 | 4.0% |
| `awb` | 7.26 | 4.4% |
| `ccm` | 10.98 | 6.7% |
| `tone_mapping` | 8.92 | 5.4% |
| `gamma` | 23.42 | 14.3% |
| `sharpen` | 13.43 | 8.2% |
| **总计 (`total`)** | **163.65** | **100.0%** |

## 6. 生成的可视化文件

- `benchmarks/phase1_isp_stages.png`
- `benchmarks/phase1_denoise_baseline.png`