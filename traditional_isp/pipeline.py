"""传统 ISP 管线：BLC -> DPC -> 传统 RAW 降噪 -> 去马赛克 -> AWB -> CCM -> 色调映射 -> Gamma -> 锐化。

同时包含去马赛克的三种实现用于工程性能对比：
1. demosaic_naive_loop: 纯 Python 双重循环 (基准慢速参考)
2. demosaic_malvar_vectorized: 基于 Malvar-He-Cutler (2004) 5x5 梯度的 OpenCV 向量化实现
3. demosaic_numba: 基于 @numba.njit(parallel=True) 的即时编译并行实现
"""

import time
from typing import Any, Dict, Optional, Tuple
import cv2
import numba
import numpy as np
import yaml
from scipy.ndimage import median_filter
from skimage.restoration import denoise_nl_means

from data.unprocess import pack_rggb, unpack_rggb


def blc(raw_u16: np.ndarray, black_level: int = 512, white_level: int = 16383) -> np.ndarray:
    """黑电平校正 (BLC) 并归一化到 [0.0, 1.0]。"""
    span = float(white_level - black_level)
    out = (raw_u16.astype(np.float32) - float(black_level)) / span
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def dpc_vectorized(raw_01: np.ndarray, threshold: float = 0.15) -> np.ndarray:
    """坏点校正 (DPC)：在 RGGB 四个同色子通道内各自做 8 邻域孤立极值检测与中值替换。

    判据: 仅当中心像素严格高于(低于)全部 8 个同色邻域且最小绝对差大于 threshold 时判定为孤立坏点，
    避免像普通中值阈值法那样误伤正常锐利纹理边缘。
    """
    packed = pack_rggb(raw_01)
    corrected = np.empty_like(packed)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for c in range(4):
        ch = packed[c]
        pad = np.pad(ch, ((1, 1), (1, 1)), mode="reflect")
        h2, w2 = ch.shape
        neighbors = np.stack(
            [pad[1 + dy : 1 + dy + h2, 1 + dx : 1 + dx + w2] for dy, dx in offsets],
            axis=0,
        )
        n_min = np.min(neighbors, axis=0)
        n_max = np.max(neighbors, axis=0)
        is_isolated_hot = (ch - n_max) > threshold
        is_isolated_dead = (n_min - ch) > threshold
        is_bad = is_isolated_hot | is_isolated_dead
        med = median_filter(ch, size=3, mode="reflect")
        corrected[c] = np.where(is_bad, med, ch)
    return unpack_rggb(corrected)


def demosaic_naive_loop(raw_01: np.ndarray) -> np.ndarray:
    """纯 Python 双重循环双线性去马赛克 (RGGB)，仅用于对比向量化与 Numba 加速效果。"""
    h, w = raw_01.shape
    pad = np.pad(raw_01.astype(np.float32), ((1, 1), (1, 1)), mode="reflect")
    rgb = np.zeros((h, w, 3), dtype=np.float32)

    for y in range(h):
        py = y + 1
        y_even = (y & 1) == 0
        for x in range(w):
            px = x + 1
            x_even = (x & 1) == 0
            center = pad[py, px]
            if y_even and x_even:
                # R 位置
                r = center
                g = 0.25 * (pad[py - 1, px] + pad[py + 1, px] + pad[py, px - 1] + pad[py, px + 1])
                b = 0.25 * (pad[py - 1, px - 1] + pad[py - 1, px + 1] + pad[py + 1, px - 1] + pad[py + 1, px + 1])
            elif y_even and not x_even:
                # Gr 位置 (同行左右是 R，上下是 B)
                r = 0.5 * (pad[py, px - 1] + pad[py, px + 1])
                g = center
                b = 0.5 * (pad[py - 1, px] + pad[py + 1, px])
            elif not y_even and x_even:
                # Gb 位置 (上下是 R，同行左右是 B)
                r = 0.5 * (pad[py - 1, px] + pad[py + 1, px])
                g = center
                b = 0.5 * (pad[py, px - 1] + pad[py, px + 1])
            else:
                # B 位置
                r = 0.25 * (pad[py - 1, px - 1] + pad[py - 1, px + 1] + pad[py + 1, px - 1] + pad[py + 1, px + 1])
                g = 0.25 * (pad[py - 1, px] + pad[py + 1, px] + pad[py, px - 1] + pad[py, px + 1])
                b = center
            rgb[y, x, 0] = r
            rgb[y, x, 1] = g
            rgb[y, x, 2] = b

    return np.clip(rgb, 0.0, 1.0)


@numba.njit(parallel=True, fastmath=True, cache=True)
def _demosaic_numba_core(pad: np.ndarray, h: int, w: int) -> np.ndarray:
    """Numba JIT 并行梯度加权双线性去马赛克内核。"""
    rgb = np.empty((h, w, 3), dtype=np.float32)
    for y in numba.prange(h):
        py = y + 1
        y_even = (y & 1) == 0
        for x in range(w):
            px = x + 1
            x_even = (x & 1) == 0
            center = pad[py, px]
            if y_even and x_even:
                r = center
                g = 0.25 * (pad[py - 1, px] + pad[py + 1, px] + pad[py, px - 1] + pad[py, px + 1])
                b = 0.25 * (pad[py - 1, px - 1] + pad[py - 1, px + 1] + pad[py + 1, px - 1] + pad[py + 1, px + 1])
            elif y_even and not x_even:
                r = 0.5 * (pad[py, px - 1] + pad[py, px + 1])
                g = center
                b = 0.5 * (pad[py - 1, px] + pad[py + 1, px])
            elif not y_even and x_even:
                r = 0.5 * (pad[py - 1, px] + pad[py + 1, px])
                g = center
                b = 0.5 * (pad[py, px - 1] + pad[py, px + 1])
            else:
                r = 0.25 * (pad[py - 1, px - 1] + pad[py - 1, px + 1] + pad[py + 1, px - 1] + pad[py + 1, px + 1])
                g = 0.25 * (pad[py - 1, px] + pad[py + 1, px] + pad[py, px - 1] + pad[py, px + 1])
                b = center
            rgb[y, x, 0] = min(max(r, 0.0), 1.0)
            rgb[y, x, 1] = min(max(g, 0.0), 1.0)
            rgb[y, x, 2] = min(max(b, 0.0), 1.0)
    return rgb


def demosaic_numba(raw_01: np.ndarray) -> np.ndarray:
    """Numba JIT 并行去马赛克 (RGGB)。"""
    h, w = raw_01.shape
    pad = np.pad(raw_01.astype(np.float32), ((1, 1), (1, 1)), mode="reflect")
    return _demosaic_numba_core(pad, h, w)


# Malvar-He-Cutler (ICASSP 2004) 5x5 线性高频补偿卷积核
_MALVAR_G_AT_RB = np.array(
    [
        [0, 0, -1, 0, 0],
        [0, 0, 2, 0, 0],
        [-1, 2, 4, 2, -1],
        [0, 0, 2, 0, 0],
        [0, 0, -1, 0, 0],
    ],
    dtype=np.float32,
) / 8.0

_MALVAR_RB_AT_G_H = np.array(
    [
        [0, 0, 0.5, 0, 0],
        [0, -1, 0, -1, 0],
        [-1, 4, 5, 4, -1],
        [0, -1, 0, -1, 0],
        [0, 0, 0.5, 0, 0],
    ],
    dtype=np.float32,
) / 8.0

_MALVAR_RB_AT_G_V = _MALVAR_RB_AT_G_H.T.copy()

_MALVAR_RB_AT_BR = np.array(
    [
        [0, 0, -1.5, 0, 0],
        [0, 2, 0, 2, 0],
        [-1.5, 0, 6, 0, -1.5],
        [0, 2, 0, 2, 0],
        [0, 0, -1.5, 0, 0],
    ],
    dtype=np.float32,
) / 8.0


def demosaic_malvar_vectorized(raw_01: np.ndarray) -> np.ndarray:
    """Malvar-He-Cutler (2004) 5x5 梯度加权去马赛克（全向量化 OpenCV filter2D 实现）。"""
    raw = raw_01.astype(np.float32)
    h, w = raw.shape

    g_at_rb = cv2.filter2D(raw, cv2.CV_32F, _MALVAR_G_AT_RB, borderType=cv2.BORDER_REFLECT_101)
    rb_at_g_h = cv2.filter2D(raw, cv2.CV_32F, _MALVAR_RB_AT_G_H, borderType=cv2.BORDER_REFLECT_101)
    rb_at_g_v = cv2.filter2D(raw, cv2.CV_32F, _MALVAR_RB_AT_G_V, borderType=cv2.BORDER_REFLECT_101)
    rb_at_br = cv2.filter2D(raw, cv2.CV_32F, _MALVAR_RB_AT_BR, borderType=cv2.BORDER_REFLECT_101)

    r = np.empty((h, w), dtype=np.float32)
    g = np.empty((h, w), dtype=np.float32)
    b = np.empty((h, w), dtype=np.float32)

    # R 像素 (偶行偶列)
    r[0::2, 0::2] = raw[0::2, 0::2]
    g[0::2, 0::2] = g_at_rb[0::2, 0::2]
    b[0::2, 0::2] = rb_at_br[0::2, 0::2]

    # Gr 像素 (偶行奇列: 左右是 R，上下是 B)
    r[0::2, 1::2] = rb_at_g_h[0::2, 1::2]
    g[0::2, 1::2] = raw[0::2, 1::2]
    b[0::2, 1::2] = rb_at_g_v[0::2, 1::2]

    # Gb 像素 (奇行偶列: 上下是 R，左右是 B)
    r[1::2, 0::2] = rb_at_g_v[1::2, 0::2]
    g[1::2, 0::2] = raw[1::2, 0::2]
    b[1::2, 0::2] = rb_at_g_h[1::2, 0::2]

    # B 像素 (奇行奇列)
    r[1::2, 1::2] = rb_at_br[1::2, 1::2]
    g[1::2, 1::2] = g_at_rb[1::2, 1::2]
    b[1::2, 1::2] = raw[1::2, 1::2]

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def denoise_raw_traditional(
    raw_01: np.ndarray,
    method: str = "bilateral",
    strength: float = 0.06,
) -> np.ndarray:
    """在 Bayer 4 通道上执行传统空间域降噪，避免跨色相滤波引发伪色。

    Args:
        method: 'bilateral' (双边滤波，保边性好) 或 'nlm' (非局部均值)
        strength: 降噪强度，建议范围 [0.02, 0.15]
    """
    packed = pack_rggb(raw_01)
    denoised = np.empty_like(packed)
    method = method.lower()

    if method == "bilateral":
        sigma_color = float(strength)
        for c in range(4):
            denoised[c] = cv2.bilateralFilter(
                packed[c].astype(np.float32),
                d=7,
                sigmaColor=sigma_color,
                sigmaSpace=3.0,
            )
    elif method == "nlm":
        # 使用 skimage float32 非局部均值保持线性 RAW 高精度
        h_param = float(strength) * 0.65
        for c in range(4):
            ch = packed[c].astype(np.float32)
            denoised[c] = denoise_nl_means(
                ch,
                h=h_param,
                fast_mode=True,
                patch_size=5,
                patch_distance=6,
                channel_axis=None,
            ).astype(np.float32)
    else:
        raise ValueError(f"不支持的传统降噪方法: {method}")

    return np.clip(unpack_rggb(denoised), 0.0, 1.0)


def awb_gray_world(rgb_lin: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float]]:
    """灰度世界自动白平衡，返回校正后图像及 (r_gain, b_gain)。"""
    means = np.mean(rgb_lin, axis=(0, 1)) + 1e-6
    r_gain = float(means[1] / means[0])
    b_gain = float(means[1] / means[2])
    return awb_apply_gains(rgb_lin, r_gain, b_gain), (r_gain, b_gain)


def awb_white_patch(rgb_lin: np.ndarray, top_percent: float = 1.0) -> Tuple[np.ndarray, Tuple[float, float]]:
    """白点/高光百分比自动白平衡。"""
    lum = 0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]
    thresh = np.percentile(lum, 100.0 - top_percent)
    mask = lum >= thresh
    if np.any(mask):
        ref = np.mean(rgb_lin[mask], axis=0) + 1e-6
    else:
        ref = np.mean(rgb_lin, axis=(0, 1)) + 1e-6
    r_gain = float(ref[1] / ref[0])
    b_gain = float(ref[1] / ref[2])
    return awb_apply_gains(rgb_lin, r_gain, b_gain), (r_gain, b_gain)


def awb_apply_gains(
    rgb_lin: np.ndarray,
    r_gain: float,
    b_gain: float,
    rgb_gain: float = 1.0,
) -> np.ndarray:
    """应用给定 R/B 白平衡增益与全局曝光增益。"""
    gains = np.array([r_gain, 1.0, b_gain], dtype=np.float32) * float(rgb_gain)
    return np.clip(rgb_lin.astype(np.float32) * gains.reshape(1, 1, 3), 0.0, 1.0)


def apply_ccm(rgb_lin: np.ndarray, ccm: np.ndarray) -> np.ndarray:
    """应用 3x3 色彩校正矩阵 (sRGB 线性域 <- 相机域)。"""
    mat = np.asarray(ccm, dtype=np.float32)
    out = np.einsum("ij,hwj->hwi", mat, rgb_lin.astype(np.float32))
    return np.clip(out, 0.0, 1.0)


def tone_mapping_aces(
    rgb_lin: np.ndarray,
    exposure_gain: float = 1.0,
    contrast: float = 1.0,
) -> np.ndarray:
    """ACES Filmic HDR 色调映射 (Narkowicz 经典近似公式)，支持曝光与对比度调节。"""
    x = np.maximum(rgb_lin.astype(np.float32) * float(exposure_gain), 0.0)
    if abs(contrast - 1.0) > 1e-4:
        # 围绕中灰 0.18 做幂次对比度微调，不破坏暗部和极高光端点
        x = 0.18 * np.power(np.maximum(x / 0.18, 1e-6), float(contrast))
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = (x * (a * x + b)) / (x * (c * x + d) + e)
    return np.clip(mapped, 0.0, 1.0).astype(np.float32)


def tone_mapping_reinhard(
    rgb_lin: np.ndarray,
    exposure_gain: float = 1.0,
    contrast: float = 1.0,
) -> np.ndarray:
    """Reinhard 全局色调映射。"""
    x = np.maximum(rgb_lin.astype(np.float32) * float(exposure_gain), 0.0)
    if abs(contrast - 1.0) > 1e-4:
        x = np.power(x, float(contrast))
    mapped = x / (1.0 + x)
    # 按端点归一化使白点尽可能充分利用动态范围
    white_scale = (1.0 + float(exposure_gain)) / max(float(exposure_gain), 1e-6)
    return np.clip(mapped * white_scale, 0.0, 1.0).astype(np.float32)


def tone_mapping_smoothstep(
    rgb_lin: np.ndarray,
    exposure_gain: float = 1.0,
    contrast: float = 1.0,
) -> np.ndarray:
    """Smoothstep S-Curve 色调映射 (与 inverse_tone_mapping 严格互逆)。"""
    x = np.clip(rgb_lin.astype(np.float32) * float(exposure_gain), 0.0, 1.0)
    if abs(contrast - 1.0) > 1e-4:
        x = np.clip(0.5 + (x - 0.5) * float(contrast), 0.0, 1.0)
    return np.clip(3.0 * x * x - 2.0 * x * x * x, 0.0, 1.0).astype(np.float32)


def apply_srgb_gamma(rgb_lin: np.ndarray) -> np.ndarray:
    """标准 IEC 61966-2-1 sRGB Gamma 编码。"""
    x = np.clip(rgb_lin.astype(np.float32), 0.0, 1.0)
    srgb = np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(np.maximum(x, 0.0031308), 1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def sharpen_usm(rgb_srgb: np.ndarray, amount: float = 0.4, sigma: float = 1.0) -> np.ndarray:
    """YCrCb 亮度通道反锐化掩模 (USM)，仅锐化亮度细节防止放大彩色噪点。"""
    if amount <= 1e-5:
        return np.clip(rgb_srgb, 0.0, 1.0).astype(np.float32)

    img_01 = np.clip(rgb_srgb.astype(np.float32), 0.0, 1.0)
    ycrcb = cv2.cvtColor(img_01, cv2.COLOR_RGB2YCrCb)
    y = ycrcb[..., 0]
    blur = cv2.GaussianBlur(y, ksize=(0, 0), sigmaX=float(sigma))
    y_sharp = np.clip(y + float(amount) * (y - blur), 0.0, 1.0)
    ycrcb[..., 0] = y_sharp
    out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


class TraditionalISP:
    """端到端可配置传统 ISP 处理器，支持参数动态覆盖与逐模块耗时 Profiling。"""

    def __init__(self, config_or_path: Optional[Any] = None) -> None:
        if isinstance(config_or_path, str):
            with open(config_or_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
        elif isinstance(config_or_path, dict):
            cfg = config_or_path
        else:
            cfg = {}

        sensor_cfg = cfg.get("sensor", {})
        isp_cfg = cfg.get("isp", {})

        self.black_level = int(sensor_cfg.get("black_level", 512))
        self.white_level = int(sensor_cfg.get("white_level", 16383))

        self.dpc_threshold = float(isp_cfg.get("dpc_threshold", 0.15))
        self.demosaic_method = str(isp_cfg.get("demosaic_method", "malvar"))
        self.awb_method = str(isp_cfg.get("awb_method", "gray_world"))
        self.tone_mapping_method = str(isp_cfg.get("tone_mapping", "aces"))
        self.exposure_gain = float(isp_cfg.get("exposure_gain", 1.0))
        self.tone_contrast = float(isp_cfg.get("tone_contrast", 1.0))
        self.sharpen_amount = float(isp_cfg.get("sharpen_amount", 0.4))
        self.sharpen_sigma = float(isp_cfg.get("sharpen_sigma", 1.0))
        self.ccm = np.array(
            isp_cfg.get(
                "ccm",
                [
                    [1.62, -0.45, -0.17],
                    [-0.22, 1.44, -0.22],
                    [0.04, -0.38, 1.34],
                ],
            ),
            dtype=np.float32,
        )

    def run(
        self,
        raw_input: np.ndarray,
        is_u16: bool = False,
        meta: Optional[Dict[str, Any]] = None,
        denoise_method: Optional[str] = None,
        denoise_strength: float = 0.06,
        override_params: Optional[Dict[str, Any]] = None,
        return_intermediates: bool = False,
    ) -> Dict[str, Any]:
        """执行完整 ISP 流水线并返回输出图像、逐阶段耗时与可选中间结果。"""
        params = dict(override_params or {})
        timings_ms: Dict[str, float] = {}
        intermediates: Dict[str, np.ndarray] = {}

        # 1. BLC
        t0 = time.perf_counter()
        if is_u16:
            bl = int(meta["black_level"]) if meta and "black_level" in meta else self.black_level
            wl = int(meta["white_level"]) if meta and "white_level" in meta else self.white_level
            raw_01 = blc(raw_input, black_level=bl, white_level=wl)
        else:
            raw_01 = np.clip(raw_input.astype(np.float32), 0.0, 1.0)
        timings_ms["blc"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["raw_blc"] = raw_01.copy()

        # 2. DPC
        t0 = time.perf_counter()
        raw_dpc = dpc_vectorized(raw_01, threshold=float(params.get("dpc_threshold", self.dpc_threshold)))
        timings_ms["dpc"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["raw_dpc"] = raw_dpc.copy()

        # 3. 可选 RAW 域传统降噪
        t0 = time.perf_counter()
        if denoise_method is not None and denoise_method != "none":
            raw_clean = denoise_raw_traditional(raw_dpc, method=denoise_method, strength=denoise_strength)
        else:
            raw_clean = raw_dpc
        timings_ms["raw_denoise"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["raw_denoised"] = raw_clean.copy()

        # 4. 去马赛克
        t0 = time.perf_counter()
        dm_method = str(params.get("demosaic_method", self.demosaic_method)).lower()
        if dm_method == "malvar":
            rgb_cam = demosaic_malvar_vectorized(raw_clean)
        elif dm_method == "numba":
            rgb_cam = demosaic_numba(raw_clean)
        elif dm_method == "naive":
            rgb_cam = demosaic_naive_loop(raw_clean)
        else:
            raise ValueError(f"未知去马赛克方法: {dm_method}")
        timings_ms["demosaic"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["demosaic"] = rgb_cam.copy()

        # 5. AWB 白平衡
        t0 = time.perf_counter()
        if "awb_r_gain" in params or "awb_b_gain" in params:
            r_g = float(params.get("awb_r_gain", 1.0))
            b_g = float(params.get("awb_b_gain", 1.0))
            rgb_g = float(params.get("rgb_gain", 1.0))
            rgb_wb = awb_apply_gains(rgb_cam, r_g, b_g, rgb_gain=rgb_g)
        elif meta is not None and "red_gain" in meta and "blue_gain" in meta and params.get("use_meta_gains", True):
            rgb_wb = awb_apply_gains(
                rgb_cam,
                float(meta["red_gain"]),
                float(meta["blue_gain"]),
                rgb_gain=float(meta.get("rgb_gain", 1.0)),
            )
        else:
            awb_m = str(params.get("awb_method", self.awb_method)).lower()
            if awb_m == "white_patch":
                rgb_wb, _ = awb_white_patch(rgb_cam)
            else:
                rgb_wb, _ = awb_gray_world(rgb_cam)
        timings_ms["awb"] = (time.perf_counter() - t0) * 1000.0

        # 6. CCM 色彩校正
        t0 = time.perf_counter()
        ccm_mat = meta["ccm"] if (meta is not None and "ccm" in meta and params.get("use_meta_ccm", True)) else self.ccm
        rgb_ccm = apply_ccm(rgb_wb, ccm_mat)
        timings_ms["ccm"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["awb_ccm"] = rgb_ccm.copy()

        # 7. HDR 色调映射
        t0 = time.perf_counter()
        tm_method = str(params.get("tone_mapping", self.tone_mapping_method)).lower()
        exp_gain = float(params.get("exposure_gain", self.exposure_gain))
        contrast = float(params.get("tone_contrast", self.tone_contrast))
        if tm_method == "aces":
            rgb_tm = tone_mapping_aces(rgb_ccm, exposure_gain=exp_gain, contrast=contrast)
        elif tm_method == "reinhard":
            rgb_tm = tone_mapping_reinhard(rgb_ccm, exposure_gain=exp_gain, contrast=contrast)
        elif tm_method == "smoothstep":
            rgb_tm = tone_mapping_smoothstep(rgb_ccm, exposure_gain=exp_gain, contrast=contrast)
        elif tm_method == "none":
            rgb_tm = np.clip(rgb_ccm * exp_gain, 0.0, 1.0)
        else:
            raise ValueError(f"未知色调映射方法: {tm_method}")
        timings_ms["tone_mapping"] = (time.perf_counter() - t0) * 1000.0

        # 8. sRGB Gamma 编码
        t0 = time.perf_counter()
        rgb_gamma = apply_srgb_gamma(rgb_tm)
        timings_ms["gamma"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["tm_gamma"] = rgb_gamma.copy()

        # 9. USM 亮度锐化
        t0 = time.perf_counter()
        sharp_amt = float(params.get("sharpen_amount", self.sharpen_amount))
        sharp_sig = float(params.get("sharpen_sigma", self.sharpen_sigma))
        rgb_out = sharpen_usm(rgb_gamma, amount=sharp_amt, sigma=sharp_sig)
        timings_ms["sharpen"] = (time.perf_counter() - t0) * 1000.0
        if return_intermediates:
            intermediates["final_rgb"] = rgb_out.copy()

        timings_ms["total"] = sum(timings_ms.values())
        return {
            "result_rgb": rgb_out,
            "timings_ms": timings_ms,
            "intermediates": intermediates,
        }
