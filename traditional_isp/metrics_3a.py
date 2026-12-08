"""3A 控制 (AE/AWB/AF) 评价指标与全参考图像质量评价 (PSNR/SSIM)。"""

from typing import Dict
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def eval_ae(rgb_srgb: np.ndarray, target_luma: float = 0.45) -> Dict[str, float]:
    """自动曝光 (AE) 指标评估：平均亮度、中心加权亮度、过曝/欠曝比例与目标误差。"""
    img = np.clip(rgb_srgb.astype(np.float32), 0.0, 1.0)
    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

    h, w = luma.shape
    y0, y1 = h // 4, 3 * h // 4
    x0, x1 = w // 4, 3 * w // 4
    center_luma = float(np.mean(luma[y0:y1, x0:x1]))
    mean_luma = float(np.mean(luma))
    over_exposed = float(np.mean(luma > 0.95))
    under_exposed = float(np.mean(luma < 0.05))

    return {
        "mean_luma": mean_luma,
        "center_luma": center_luma,
        "over_exposed_ratio": over_exposed,
        "under_exposed_ratio": under_exposed,
        "ae_error": abs(center_luma - target_luma),
    }


def eval_awb(rgb_srgb: np.ndarray) -> Dict[str, float]:
    """自动白平衡 (AWB) 指标评估：通道均值、R/G 与 B/G 偏离度、色偏角(度)。"""
    img = np.clip(rgb_srgb.astype(np.float32), 0.0, 1.0)
    mean_rgb = np.mean(img, axis=(0, 1)) + 1e-6
    r_m, g_m, b_m = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])

    rg_ratio = r_m / g_m
    bg_ratio = b_m / g_m

    # 与理想中性灰向量 [1, 1, 1] 的夹角 (角度制)
    gray_vec = np.array([1.0, 1.0, 1.0], dtype=np.float32) / np.sqrt(3.0)
    cur_vec = mean_rgb / (np.linalg.norm(mean_rgb) + 1e-8)
    cos_ang = float(np.clip(np.dot(cur_vec, gray_vec), -1.0, 1.0))
    color_cast_deg = float(np.degrees(np.arccos(cos_ang)))

    return {
        "mean_r": r_m,
        "mean_g": g_m,
        "mean_b": b_m,
        "rg_deviation": abs(rg_ratio - 1.0),
        "bg_deviation": abs(bg_ratio - 1.0),
        "color_cast_deg": color_cast_deg,
    }


def eval_af(rgb_srgb: np.ndarray) -> Dict[str, float]:
    """自动对焦/清晰度 (AF) 指标评估：Tenengrad 梯度均值与 Laplacian 方差。"""
    img = np.clip(rgb_srgb.astype(np.float32), 0.0, 1.0)
    gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_var = float(np.var(lap))

    return {
        "tenengrad": tenengrad,
        "laplacian_var": lap_var,
    }


def compute_psnr_ssim(
    img_pred: np.ndarray,
    img_gt: np.ndarray,
    data_range: float = 1.0,
) -> Dict[str, float]:
    """计算全参考 PSNR (dB) 与 SSIM，兼容 2D RAW 与 3D RGB 图像。"""
    pred = np.clip(img_pred.astype(np.float32), 0.0, data_range)
    gt = np.clip(img_gt.astype(np.float32), 0.0, data_range)

    psnr_val = float(peak_signal_noise_ratio(gt, pred, data_range=data_range))
    if gt.ndim == 2:
        ssim_val = float(structural_similarity(gt, pred, data_range=data_range))
    else:
        ssim_val = float(structural_similarity(gt, pred, data_range=data_range, channel_axis=-1))

    return {"psnr": psnr_val, "ssim": ssim_val}
