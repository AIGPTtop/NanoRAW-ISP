"""物理逆 ISP (Unprocessing) 与传感器泊松-高斯噪声建模模块。

参考 Google CVPR 2019 《Unprocessing Images for Learned Raw Denoising》物理流程：
sRGB (uint8) -> 逆 Gamma -> 逆色调映射 -> 逆 CCM -> 逆白平衡 -> Bayer RGGB 采样
并支持泊松-高斯噪声注入、Noise-Level Map 构建以及坏点注入。
"""

from typing import Dict, Optional, Tuple
import numpy as np

# 默认相机色彩校正矩阵 (行和为 1.0)
DEFAULT_CCM = np.array(
    [
        [1.62, -0.45, -0.17],
        [-0.22, 1.44, -0.22],
        [0.04, -0.38, 1.34],
    ],
    dtype=np.float32,
)


def ensure_even_hw(img: np.ndarray) -> np.ndarray:
    """确保图像高度和宽度均为偶数，以保证 2x2 Bayer 阵列对齐。"""
    h, w = img.shape[:2]
    return img[: h - (h % 2), : w - (w % 2)]


def inverse_srgb_gamma(rgb_01: np.ndarray) -> np.ndarray:
    """标准 IEC 61966-2-1 sRGB 逆 Gamma 变换，将非线性 sRGB 还原为线性域。"""
    x = np.clip(rgb_01.astype(np.float32), 0.0, 1.0)
    linear = np.where(
        x <= 0.04045,
        x / 12.92,
        np.power((np.maximum(x, 0.04045) + 0.055) / 1.055, 2.4),
    )
    return linear.astype(np.float32)


def inverse_tone_mapping(rgb_lin: np.ndarray) -> np.ndarray:
    """Smoothstep 逆色调映射函数 (3y^2 - 2y^3 的解析反函数)。"""
    x = np.clip(rgb_lin.astype(np.float32), 0.0, 1.0)
    # 数值稳定性夹紧 [-1, 1] 防止 arcsin 出现 NaN
    inner = np.clip(1.0 - 2.0 * x, -1.0, 1.0)
    y = 0.5 - np.sin(np.arcsin(inner) / 3.0)
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def _apply_color_matrix(img_hwc: np.ndarray, mat_3x3: np.ndarray) -> np.ndarray:
    """对 (H, W, 3) 图像逐像素右乘 3x3 矩阵的转置 (等价于 M @ pixel)。"""
    return np.einsum("ij,hwj->hwi", mat_3x3.astype(np.float32), img_hwc.astype(np.float32))


def sample_bayer_rggb(rgb_hwc: np.ndarray) -> np.ndarray:
    """按 RGGB 排列从线性 3 通道图像采样出单通道 (H, W) Bayer RAW。"""
    h, w, _ = rgb_hwc.shape
    assert h % 2 == 0 and w % 2 == 0, f"Bayer 采样要求偶数宽高，当前为 {(h, w)}"
    bayer = np.zeros((h, w), dtype=np.float32)
    bayer[0::2, 0::2] = rgb_hwc[0::2, 0::2, 0]  # R
    bayer[0::2, 1::2] = rgb_hwc[0::2, 1::2, 1]  # Gr
    bayer[1::2, 0::2] = rgb_hwc[1::2, 0::2, 1]  # Gb
    bayer[1::2, 1::2] = rgb_hwc[1::2, 1::2, 2]  # B
    return bayer


def pack_rggb(bayer_hw: np.ndarray) -> np.ndarray:
    """将单通道 (H, W) Bayer RAW 打包为 4 通道 (4, H/2, W/2) RGGB 张量。"""
    h, w = bayer_hw.shape
    assert h % 2 == 0 and w % 2 == 0, f"pack_rggb 要求偶数宽高，当前为 {(h, w)}"
    r = bayer_hw[0::2, 0::2]
    gr = bayer_hw[0::2, 1::2]
    gb = bayer_hw[1::2, 0::2]
    b = bayer_hw[1::2, 1::2]
    return np.stack([r, gr, gb, b], axis=0).astype(np.float32)


def unpack_rggb(rggb_4hw: np.ndarray) -> np.ndarray:
    """将 4 通道 (4, H/2, W/2) RGGB 张量还原为单通道 (H, W) Bayer RAW。"""
    assert rggb_4hw.ndim == 3 and rggb_4hw.shape[0] == 4, f"期望形状 (4, H/2, W/2)，实际 {rggb_4hw.shape}"
    _, h2, w2 = rggb_4hw.shape
    bayer = np.zeros((h2 * 2, w2 * 2), dtype=np.float32)
    bayer[0::2, 0::2] = rggb_4hw[0]
    bayer[0::2, 1::2] = rggb_4hw[1]
    bayer[1::2, 0::2] = rggb_4hw[2]
    bayer[1::2, 1::2] = rggb_4hw[3]
    return bayer


def unprocess_srgb_to_raw(
    rgb_u8: np.ndarray,
    ccm: Optional[np.ndarray] = None,
    rgb_gain: Optional[float] = None,
    red_gain: Optional[float] = None,
    blue_gain: Optional[float] = None,
    black_level: int = 512,
    white_level: int = 16383,
    use_inv_tone: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """将标准 8-bit sRGB 图像逆向还原为物理线性 RGGB Bayer RAW。

    返回:
        raw_01: 归一化净 RAW (float32, [0, 1], shape=(H, W))
        raw_u16: 模拟传感器 14-bit ADC 量化值含黑电平 (uint16, shape=(H, W))
        meta: 包含真实逆变换参数的字典，供定量校验与 ISP 还原使用
    """
    if rng is None:
        rng = np.random.default_rng(42)

    img = ensure_even_hw(rgb_u8)
    rgb_01 = img.astype(np.float32) / 255.0

    # 1. 逆 sRGB Gamma
    lin = inverse_srgb_gamma(rgb_01)

    # 2. 逆色调映射
    if use_inv_tone:
        lin = inverse_tone_mapping(lin)

    # 3. 逆 CCM (相机域 <- sRGB 线性域)
    ccm_mat = DEFAULT_CCM if ccm is None else np.asarray(ccm, dtype=np.float32)
    inv_ccm = np.linalg.inv(ccm_mat).astype(np.float32)
    cam_lin = _apply_color_matrix(lin, inv_ccm)
    cam_lin = np.clip(cam_lin, 0.0, 1.0)

    # 4. 逆白平衡与曝光增益 (保证默认增益 >= 1.0 时逆缩放安全不饱和)
    r_g = float(rng.uniform(1.5, 2.2)) if red_gain is None else float(red_gain)
    b_g = float(rng.uniform(1.3, 1.9)) if blue_gain is None else float(blue_gain)
    g_rgb = float(rng.uniform(1.0, 1.15)) if rgb_gain is None else float(rgb_gain)

    gains = np.array([r_g, 1.0, b_g], dtype=np.float32) * g_rgb
    raw_rgb = np.clip(cam_lin / gains.reshape(1, 1, 3), 0.0, 1.0)

    # 5. Bayer RGGB 采样
    raw_01 = sample_bayer_rggb(raw_rgb)

    # 6. 映射到传感器量化域 (BLC + 14-bit 量化)
    span = float(white_level - black_level)
    raw_u16 = np.clip(np.round(raw_01 * span + black_level), 0, white_level).astype(np.uint16)

    meta = {
        "ccm": ccm_mat,
        "inv_ccm": inv_ccm,
        "rgb_gain": g_rgb,
        "red_gain": r_g,
        "blue_gain": b_g,
        "black_level": int(black_level),
        "white_level": int(white_level),
        "bayer_pattern": "RGGB",
        "use_inv_tone": bool(use_inv_tone),
    }
    return raw_01, raw_u16, meta


def add_poisson_gaussian_noise(
    clean_raw_01: np.ndarray,
    shot_noise: float,
    read_noise: float,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """向线性 RAW 注入物理标定的泊松-高斯噪声。

    噪声方差模型: sigma^2(x) = shot_noise * max(x, 0) + read_noise
    其中 shot_noise 对应散粒噪声系数 (随信号强度变化)，read_noise 对应读出噪声方差。

    返回:
        noisy_raw_01: 含噪 RAW (float32, 截断到 [0, 1])
        noise_map: 像素级噪声标准差估计图 (float32, shape=(H, W))
    """
    if rng is None:
        rng = np.random.default_rng()

    x = np.maximum(clean_raw_01.astype(np.float32), 0.0)
    # 泊松散粒噪声 + 高斯读出噪声合方差的高斯精确近似 (符合 Google Unprocessing / PMRID 建模)
    variance = float(shot_noise) * x + float(read_noise)
    std = np.sqrt(np.maximum(variance, 1e-12)).astype(np.float32)
    noise = rng.normal(loc=0.0, scale=1.0, size=x.shape).astype(np.float32) * std
    noisy = np.clip(x + noise, 0.0, 1.0).astype(np.float32)

    # 推理时仅可观测 noisy，据此计算像素级噪声先验标准差图
    noise_map = np.sqrt(float(shot_noise) * np.maximum(noisy, 0.0) + float(read_noise)).astype(np.float32)
    return noisy, noise_map


def inject_dead_pixels(
    raw_01: np.ndarray,
    ratio: float = 0.001,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """随机注入亮点(热像素)和暗点(死像素)，用于验证 DPC 模块有效性。"""
    if rng is None:
        rng = np.random.default_rng(123)

    out = raw_01.copy().astype(np.float32)
    mask = rng.random(raw_01.shape) < float(ratio)
    hot_mask = mask & (rng.random(raw_01.shape) >= 0.5)
    dead_mask = mask & (~hot_mask)

    out[hot_mask] = 1.0
    out[dead_mask] = 0.0
    return out, mask
