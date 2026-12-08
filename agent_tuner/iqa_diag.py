"""无参考图像质量评估（NR-IQA）与 3A/锐度/噪声物理诊断模块。"""

from typing import Any, Dict, List

import cv2
import numpy as np

from traditional_isp.metrics_3a import eval_ae, eval_af, eval_awb


def _estimate_hf_noise_mad(luma: np.ndarray) -> float:
    """使用 3x3 零均值高通核（Immerkaer 风格）与 MAD 估计高频残差/振铃强度。"""
    pad = np.pad(luma.astype(np.float32), ((1, 1), (1, 1)), mode="reflect")
    # 经典 3x3 离散噪声估计模板：中心 +4，四邻 -2，四角 +1，总和为 0
    resp = (
        4.0 * pad[1:-1, 1:-1]
        - 2.0 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])
        + (pad[:-2, :-2] + pad[:-2, 2:] + pad[2:, :-2] + pad[2:, 2:])
    )
    # 归一到标准差等价尺度：sqrt(sum(w^2)) = 6.0，再换算高斯 MAD 因子 1 / 0.6745
    med = float(np.median(resp))
    mad = float(np.median(np.abs(resp - med)))
    sigma_est = mad / (0.6745 * 6.0)
    return float(sigma_est)


def _compute_hsv_sat_mean(rgb_srgb: np.ndarray) -> float:
    """计算 sRGB 图像在 HSV 空间下的平均饱和度（避免依赖颜色空间转换版本差异）。"""
    c_max = np.max(rgb_srgb, axis=-1)
    c_min = np.min(rgb_srgb, axis=-1)
    sat = np.where(c_max > 1e-6, (c_max - c_min) / (c_max + 1e-6), 0.0)
    return float(np.mean(sat))


def diagnose_image_quality(rgb_srgb: np.ndarray) -> Dict[str, Any]:
    """
    对 8-bit/float32 [0, 1] sRGB 图像执行无参考画质诊断，返回指标明细、分项得分与中文问题列表。
    总分（composite_score）满分为 100.0：
      - 曝光均衡度（score_ae）：25 分
      - 白平衡中性度（score_awb）：25 分
      - 动态范围与对比度（score_dr）：20 分
      - 清晰度与细节（score_sharp）：15 分
      - 高频纯净度与色彩自然度（score_clean）：15 分
    """
    img = np.clip(rgb_srgb.astype(np.float32), 0.0, 1.0)
    ae = eval_ae(img, target_luma=0.45)
    awb = eval_awb(img)
    af = eval_af(img)

    luma = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    p05_luma = float(np.percentile(luma, 5))
    p95_luma = float(np.percentile(luma, 95))
    dynamic_range = float(max(0.0, p95_luma - p05_luma))
    luma_std = float(np.std(luma))
    hsv_sat_mean = _compute_hsv_sat_mean(img)
    hf_noise_est = _estimate_hf_noise_mad(luma)
    # 高频边缘过冲（USM 过度锐化会产生明显光晕，99.5 分位高频残差显著抬升）
    luma_blur = cv2.GaussianBlur(luma.astype(np.float32), (5, 5), 1.0)
    edge_overshoot = float(np.percentile(np.abs(luma - luma_blur), 99.5))

    # 1. 曝光得分（满分 25）：平均亮度贴近 0.44~0.45，同时惩罚严重高光/暗部溢出
    mean_luma = ae["mean_luma"]
    over_ratio = ae["over_exposed_ratio"]
    under_ratio = ae["under_exposed_ratio"]
    luma_err = abs(mean_luma - 0.44)
    luma_pen = min(19.0, max(0.0, luma_err - 0.03) * 68.0)
    clip_pen = min(10.0, max(0.0, over_ratio - 0.02) * 55.0 + max(0.0, under_ratio - 0.08) * 30.0)
    score_ae = float(max(0.0, 25.0 - luma_pen - clip_pen))

    # 2. 白平衡得分（满分 25）：R/G 与 B/G 偏差综合度量（允许自然场景微小固有色偏 <= 0.04）
    rg_dev = awb["rg_deviation"]
    bg_dev = awb["bg_deviation"]
    awb_dev = float(np.sqrt(rg_dev ** 2 + bg_dev ** 2))
    awb_excess = max(0.0, awb_dev - 0.04)
    score_awb = float(max(0.0, 25.0 - min(25.0, awb_excess * 56.0)))

    # 3. 动态范围与对比度得分（满分 20）：理想 p95-p05 落在 [0.55, 0.88]，亮度标准差 >= 0.17
    dr_low_pen = max(0.0, 0.56 - dynamic_range) * 42.0
    dr_high_pen = max(0.0, dynamic_range - 0.90) * 28.0
    std_pen = max(0.0, 0.16 - luma_std) * 45.0
    score_dr = float(max(0.0, 20.0 - min(20.0, dr_low_pen + dr_high_pen + std_pen)))

    # 4. 清晰度得分（满分 15）：Tenengrad（未归一化 Sobel）在 [0.05, 0.45] 为自然锐利，过低偏软，过高且伴随边缘过冲则过锐
    ten = af["tenengrad"]
    if ten < 0.045:
        sharp_pen = (0.045 - ten) / 0.045 * 10.0
    elif ten > 0.55 or edge_overshoot > 0.26:
        over_t = max(0.0, ten - 0.55) * 12.0 + max(0.0, edge_overshoot - 0.26) * 40.0
        sharp_pen = min(9.0, over_t)
    else:
        sharp_pen = 0.0
    score_sharp = float(max(0.0, 15.0 - sharp_pen))

    # 5. 高频纯净度与色彩自然度得分（满分 15）：惩罚过锐化引起的 MAD 高频噪声飙升、边缘光晕及极端饱和度
    noise_pen = max(0.0, hf_noise_est - 0.022) * 320.0 + max(0.0, edge_overshoot - 0.26) * 28.0
    sat_low_pen = max(0.0, 0.12 - hsv_sat_mean) * 25.0
    sat_high_pen = max(0.0, hsv_sat_mean - 0.65) * 30.0
    score_clean = float(max(0.0, 15.0 - min(15.0, noise_pen + sat_low_pen + sat_high_pen)))

    composite_score = float(score_ae + score_awb + score_dr + score_sharp + score_clean)

    # 生成可读的中文诊断问题描述
    issues: List[str] = []
    if mean_luma < 0.34:
        issues.append(f"整体曝光不足（mean_luma={mean_luma:.3f} < 0.34）")
    elif mean_luma > 0.62:
        issues.append(f"整体画面过曝（mean_luma={mean_luma:.3f} > 0.62）")
    if over_ratio > 0.05:
        issues.append(f"高光区域溢出严重（over_exposed_ratio={over_ratio * 100:.1f}%）")
    if under_ratio > 0.18:
        issues.append(f"暗部死黑比例过高（under_exposed_ratio={under_ratio * 100:.1f}%）")

    # 判断色偏方向
    mean_r, mean_g, mean_b = awb["mean_r"], awb["mean_g"], awb["mean_b"]
    if awb_dev > 0.08:
        cast_parts = []
        if mean_r < mean_g * 0.90:
            cast_parts.append("偏青/缺红")
        elif mean_r > mean_g * 1.12:
            cast_parts.append("偏暖红")
        if mean_b < mean_g * 0.90:
            cast_parts.append("偏黄/缺蓝")
        elif mean_b > mean_g * 1.12:
            cast_parts.append("偏冷蓝")
        cast_desc = "、".join(cast_parts) if cast_parts else "白平衡失衡"
        issues.append(f"色彩白平衡偏移：{cast_desc}（R/G={mean_r / max(mean_g, 1e-4):.2f}, B/G={mean_b / max(mean_g, 1e-4):.2f}）")

    if dynamic_range < 0.45 or luma_std < 0.14:
        issues.append(f"动态范围偏窄、对比度发灰（DR={dynamic_range:.3f}, std={luma_std:.3f}）")
    if ten < 0.040:
        issues.append(f"图像边缘锐度偏软（tenengrad={ten:.4f}）")
    if hf_noise_est > 0.026 or edge_overshoot > 0.26 or ten > 0.55:
        issues.append(
            f"高频振铃或过锐化噪声明显（hf_noise={hf_noise_est:.4f}, overshoot={edge_overshoot:.3f}）"
        )

    if not issues:
        issues.append("各项 3A 与画质指标处于理想均衡区间")

    return {
        "composite_score": round(composite_score, 2),
        "sub_scores": {
            "ae": round(score_ae, 2),
            "awb": round(score_awb, 2),
            "dr": round(score_dr, 2),
            "sharp": round(score_sharp, 2),
            "clean": round(score_clean, 2),
        },
        "mean_luma": round(mean_luma, 4),
        "center_luma": round(ae["center_luma"], 4),
        "over_exposed_ratio": round(over_ratio, 4),
        "under_exposed_ratio": round(under_ratio, 4),
        "mean_r": round(mean_r, 4),
        "mean_g": round(mean_g, 4),
        "mean_b": round(mean_b, 4),
        "rg_deviation": round(rg_dev, 4),
        "bg_deviation": round(bg_dev, 4),
        "awb_dev": round(awb_dev, 4),
        "color_cast_deg": round(awb["color_cast_deg"], 2),
        "p05_luma": round(p05_luma, 4),
        "p95_luma": round(p95_luma, 4),
        "dynamic_range": round(dynamic_range, 4),
        "luma_std": round(luma_std, 4),
        "hsv_sat_mean": round(hsv_sat_mean, 4),
        "tenengrad": round(ten, 5),
        "laplacian_var": round(af["laplacian_var"], 5),
        "hf_noise_est": round(hf_noise_est, 5),
        "edge_overshoot": round(edge_overshoot, 4),
        "issues": issues,
    }
