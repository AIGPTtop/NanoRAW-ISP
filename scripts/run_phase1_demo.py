"""Phase 1 端到端验证与基准测试脚本。

验证内容：
1. 物理逆 ISP (Unprocessing) + 传统 ISP 闭环还原精度检查
2. 高 ISO 泊松-高斯噪声 + 坏点注入下，传统 RAW 降噪基线对比 (无降噪 / Bilateral / NLM)
3. 性能优化 Benchmark: 去马赛克纯 Python 循环 vs OpenCV 向量化 vs Numba JIT，以及整条 ISP 逐模块耗时 Profiling
4. 生成可视化对比图与 Markdown 评测报告保存至 benchmarks/
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.unprocess import (
    ensure_even_hw,
    unprocess_srgb_to_raw,
    add_poisson_gaussian_noise,
    inject_dead_pixels,
)
from traditional_isp import (
    TraditionalISP,
    demosaic_naive_loop,
    demosaic_malvar_vectorized,
    demosaic_numba,
    eval_ae,
    eval_awb,
    eval_af,
    compute_psnr_ssim,
)


def find_sample_image() -> Path:
    """按优先级自动查找高分辨率测试图像（优先选取 >=512px 的自然图像）。"""
    from data.raw_dataset import resolve_div2k_root
    candidate_dirs = [
        resolve_div2k_root() / "DIV2K_valid_HR",
        Path(__file__).resolve().parents[1] / "samples",
    ]
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    fallback = None
    for d in candidate_dirs:
        if d.exists():
            imgs = sorted([p for p in d.rglob("*") if p.suffix.lower() in exts])
            for p in imgs:
                if fallback is None:
                    fallback = p
                arr = cv2.imread(str(p))
                if arr is not None and min(arr.shape[:2]) >= 512:
                    return p
    if fallback is not None:
        return fallback
    raise FileNotFoundError("未找到可用的测试图像目录，请先准备 DIV2K 或测试图像。")


def center_crop_even(img: np.ndarray, size: int) -> np.ndarray:
    """从图像中心裁切指定偶数尺寸区域，若原图略小则裁为最大偶数尺寸。"""
    h, w = img.shape[:2]
    target_h = min(h - (h % 2), size - (size % 2))
    target_w = min(w - (w % 2), size - (size % 2))
    y0 = (h - target_h) // 2
    x0 = (w - target_w) // 2
    return ensure_even_hw(img[y0 : y0 + target_h, x0 : x0 + target_w])


def render_bayer_preview(raw_01: np.ndarray) -> np.ndarray:
    """将单通道 RGGB RAW 映射为伪彩色马赛克可视化图（用于过程展示）。"""
    h, w = raw_01.shape
    vis = np.zeros((h, w, 3), dtype=np.float32)
    vis[0::2, 0::2, 0] = raw_01[0::2, 0::2]
    vis[0::2, 1::2, 1] = raw_01[0::2, 1::2]
    vis[1::2, 0::2, 1] = raw_01[1::2, 0::2]
    vis[1::2, 1::2, 2] = raw_01[1::2, 1::2]
    # 轻微提亮线性域以便直观显示
    return np.clip(np.power(vis, 1.0 / 2.2), 0.0, 1.0)


def save_stages_figure(
    orig_u8: np.ndarray,
    noise_map: np.ndarray,
    intermediates: Dict[str, np.ndarray],
    save_path: Path,
) -> None:
    """保存 8 子图 ISP 全链路中间状态可视化图。"""
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=150)
    orig_01 = orig_u8.astype(np.float32) / 255.0

    # 为线性域图像应用简单 2.2 Gamma 以便人眼观察
    demosaic_vis = np.clip(np.power(np.clip(intermediates["demosaic"], 0, 1), 1.0 / 2.2), 0, 1)
    awb_ccm_vis = np.clip(np.power(np.clip(intermediates["awb_ccm"], 0, 1), 1.0 / 2.2), 0, 1)

    panels = [
        ("1. Original sRGB (GT)", orig_01, None),
        ("2. Noisy Bayer RAW (Mosaic)", render_bayer_preview(intermediates["raw_blc"]), None),
        ("3. Poisson-Gaussian Noise Map", noise_map, "inferno"),
        ("4. After BLC + DPC", render_bayer_preview(intermediates["raw_dpc"]), None),
        ("5. Malvar Demosaic (Linear)", demosaic_vis, None),
        ("6. After AWB + CCM (Linear)", awb_ccm_vis, None),
        ("7. ACES ToneMap + sRGB Gamma", intermediates["tm_gamma"], None),
        ("8. Final Output (+Y USM Sharpen)", intermediates["final_rgb"], None),
    ]

    for ax, (title, img, cmap) in zip(axes.flat, panels):
        if cmap is not None:
            im = ax.imshow(img, cmap=cmap)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.imshow(np.clip(img, 0.0, 1.0))
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.suptitle("NanoRAW-ISP: End-to-End Physical Unprocessing & Traditional ISP Stages", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def save_denoise_comparison_figure(
    clean_srgb: np.ndarray,
    noisy_srgb: np.ndarray,
    bilateral_srgb: np.ndarray,
    nlm_srgb: np.ndarray,
    metrics: Dict[str, Dict[str, float]],
    save_path: Path,
) -> None:
    """保存原图 vs 带噪 vs Bilateral vs NLM 四联对比图（含 4x 局部细节放大）。"""
    h, w, _ = clean_srgb.shape
    crop_sz = max(96, min(h, w) // 5)
    cy, cx = h // 2 - crop_sz // 2, w // 2 - crop_sz // 2

    items = [
        ("Clean ISP Ref", clean_srgb, None),
        ("Noisy (No Denoise)", noisy_srgb, metrics["noisy_srgb"]),
        ("RAW Bilateral", bilateral_srgb, metrics["bilateral_srgb"]),
        ("RAW NLM", nlm_srgb, metrics["nlm_srgb"]),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=150)
    for idx, (label, img, m) in enumerate(items):
        ax_top = axes[0, idx]
        ax_bot = axes[1, idx]

        img_c = np.clip(img, 0.0, 1.0)
        ax_top.imshow(img_c)
        rect = patches.Rectangle((cx, cy), crop_sz, crop_sz, linewidth=2, edgecolor="lime", facecolor="none")
        ax_top.add_patch(rect)
        title = label if m is None else f"{label}\nPSNR: {m['psnr']:.2f} dB | SSIM: {m['ssim']:.4f}"
        ax_top.set_title(title, fontsize=11, fontweight="bold")
        ax_top.axis("off")

        zoom = img_c[cy : cy + crop_sz, cx : cx + crop_sz]
        ax_bot.imshow(zoom)
        ax_bot.set_title(f"{label} (Zoomed Crop)", fontsize=10)
        ax_bot.axis("off")

    plt.suptitle("Phase 1 Traditional RAW Denoising Baseline Comparison (High-ISO Poisson-Gaussian + 0.1% Dead Pixels)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg_path = PROJECT_ROOT / "configs" / "isp_default.yaml"
    bench_dir = PROJECT_ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)

    img_path = find_sample_image()
    print(f"[Info] 使用测试图像: {img_path}")
    bgr = cv2.imread(str(img_path))
    assert bgr is not None, f"读取图像失败: {img_path}"
    rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_1024 = center_crop_even(rgb_full, 1024)
    rgb_512 = center_crop_even(rgb_full, 512)
    h1024, w1024, _ = rgb_1024.shape
    h512, w512, _ = rgb_512.shape
    print(f"[Info] 主实验分辨率: {w1024}x{h1024}, 去马赛克 Benchmark 分辨率: {w512}x{h512}")

    isp = TraditionalISP(str(cfg_path))
    rng = np.random.default_rng(2026)

    # =====================================================================
    # 实验 1: 物理逆 ISP -> 正向 ISP 无噪数学闭环验证
    # =====================================================================
    clean_raw_01, clean_raw_u16, meta = unprocess_srgb_to_raw(rgb_1024, use_inv_tone=True, rng=rng)
    res_loop = isp.run(
        clean_raw_u16,
        is_u16=True,
        meta=meta,
        denoise_method=None,
        override_params={"tone_mapping": "smoothstep", "sharpen_amount": 0.0},
    )
    gt_01 = rgb_1024.astype(np.float32) / 255.0
    m_roundtrip = compute_psnr_ssim(res_loop["result_rgb"], gt_01)
    print(f"[Exp 1] 无噪物理闭环还原 -> PSNR: {m_roundtrip['psnr']:.2f} dB, SSIM: {m_roundtrip['ssim']:.4f}")

    # 默认 ACES 管线下的无噪参考输出，作为高噪降噪对比的公平基准
    res_clean_aces = isp.run(
        clean_raw_u16,
        is_u16=True,
        meta=meta,
        denoise_method=None,
        return_intermediates=True,
    )
    clean_srgb_ref = res_clean_aces["result_rgb"]

    # =====================================================================
    # 实验 2: 高 ISO 泊松-高斯噪声 + 0.1% 坏点下的传统降噪基线对比
    # =====================================================================
    shot_noise, read_noise = 0.008, 0.0025
    noisy_raw_01, noise_map = add_poisson_gaussian_noise(clean_raw_01, shot_noise=shot_noise, read_noise=read_noise, rng=rng)
    noisy_dead_raw_01, dead_mask = inject_dead_pixels(noisy_raw_01, ratio=0.001, rng=rng)

    # 量化到 14-bit ADC 模拟真实传感器输入
    span = float(meta["white_level"] - meta["black_level"])
    noisy_u16 = np.clip(np.round(noisy_dead_raw_01 * span + meta["black_level"]), 0, meta["white_level"]).astype(np.uint16)

    res_noisy = isp.run(noisy_u16, is_u16=True, meta=meta, denoise_method=None, return_intermediates=True)
    res_bilat = isp.run(noisy_u16, is_u16=True, meta=meta, denoise_method="bilateral", denoise_strength=0.06, return_intermediates=True)
    res_nlm = isp.run(noisy_u16, is_u16=True, meta=meta, denoise_method="nlm", denoise_strength=0.07, return_intermediates=True)

    # 分别统计 RAW 域与 sRGB 域指标
    m_raw_noisy = compute_psnr_ssim(res_noisy["intermediates"]["raw_denoised"], clean_raw_01)
    m_raw_bilat = compute_psnr_ssim(res_bilat["intermediates"]["raw_denoised"], clean_raw_01)
    m_raw_nlm = compute_psnr_ssim(res_nlm["intermediates"]["raw_denoised"], clean_raw_01)

    m_srgb_noisy = compute_psnr_ssim(res_noisy["result_rgb"], clean_srgb_ref)
    m_srgb_bilat = compute_psnr_ssim(res_bilat["result_rgb"], clean_srgb_ref)
    m_srgb_nlm = compute_psnr_ssim(res_nlm["result_rgb"], clean_srgb_ref)

    # 3A 指标评估
    ae_clean, awb_clean, af_clean = eval_ae(clean_srgb_ref), eval_awb(clean_srgb_ref), eval_af(clean_srgb_ref)
    ae_noisy, awb_noisy, af_noisy = eval_ae(res_noisy["result_rgb"]), eval_awb(res_noisy["result_rgb"]), eval_af(res_noisy["result_rgb"])
    ae_bilat, awb_bilat, af_bilat = eval_ae(res_bilat["result_rgb"]), eval_awb(res_bilat["result_rgb"]), eval_af(res_bilat["result_rgb"])
    ae_nlm, awb_nlm, af_nlm = eval_ae(res_nlm["result_rgb"]), eval_awb(res_nlm["result_rgb"]), eval_af(res_nlm["result_rgb"])

    print(f"[Exp 2] RAW 域 PSNR -> Noisy: {m_raw_noisy['psnr']:.2f} | Bilateral: {m_raw_bilat['psnr']:.2f} | NLM: {m_raw_nlm['psnr']:.2f}")
    print(f"[Exp 2] sRGB域 PSNR -> Noisy: {m_srgb_noisy['psnr']:.2f} | Bilateral: {m_srgb_bilat['psnr']:.2f} | NLM: {m_srgb_nlm['psnr']:.2f}")

    # =====================================================================
    # 实验 3: 去马赛克性能 Benchmark (512x512) + 整条 ISP 耗时 Profiling (1024x1024)
    # =====================================================================
    raw_512, _, _ = unprocess_srgb_to_raw(rgb_512, use_inv_tone=True, rng=rng)
    # Numba 预热编译，避免计入首次 JIT 编译耗时
    _ = demosaic_numba(raw_512)

    t0 = time.perf_counter()
    _ = demosaic_naive_loop(raw_512)
    t_naive_ms = (time.perf_counter() - t0) * 1000.0

    # 重复 5 次取平均测量稳定耗时
    t0 = time.perf_counter()
    for _ in range(5):
        _ = demosaic_malvar_vectorized(raw_512)
    t_malvar_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    t0 = time.perf_counter()
    for _ in range(5):
        _ = demosaic_numba(raw_512)
    t_numba_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    speedup_malvar = t_naive_ms / max(t_malvar_ms, 1e-6)
    speedup_numba = t_naive_ms / max(t_numba_ms, 1e-6)
    print(f"[Exp 3] Demosaic ({w512}x{h512}) -> Naive: {t_naive_ms:.2f} ms | Malvar Vec: {t_malvar_ms:.2f} ms ({speedup_malvar:.1f}x) | Numba JIT: {t_numba_ms:.2f} ms ({speedup_numba:.1f}x)")

    # =====================================================================
    # 保存图表与 Markdown 基准报告
    # =====================================================================
    stages_png = bench_dir / "phase1_isp_stages.png"
    denoise_png = bench_dir / "phase1_denoise_baseline.png"
    report_md = bench_dir / "phase1_benchmark.md"

    save_stages_figure(rgb_1024, noise_map, res_noisy["intermediates"], stages_png)
    save_denoise_comparison_figure(
        clean_srgb_ref,
        res_noisy["result_rgb"],
        res_bilat["result_rgb"],
        res_nlm["result_rgb"],
        {"noisy_srgb": m_srgb_noisy, "bilateral_srgb": m_srgb_bilat, "nlm_srgb": m_srgb_nlm},
        denoise_png,
    )

    timings = res_bilat["timings_ms"]
    md_lines = [
        "# Phase 1 传统 ISP 管线与物理噪声基线报告",
        "",
        f"- **测试图像**: `{img_path}`",
        f"- **主评测分辨率**: `{w1024}x{h1024}` | **去马赛克对比分辨率**: `{w512}x{h512}`",
        f"- **噪声与坏点配置**: 泊松散粒噪声 `shot={shot_noise}`、读出噪声 `read={read_noise}`、坏点比例 `0.1%`（注入 {int(dead_mask.sum())} 个坏点）",
        "",
        "## 1. 无噪物理闭环校验 (Unprocessing -> TraditionalISP)",
        "",
        "| 验证模式 | PSNR (dB) | SSIM | 说明 |",
        "| :--- | :---: | :---: | :--- |",
        f"| 真实增益 + 真实 CCM + Smoothstep 互逆 | **{m_roundtrip['psnr']:.2f}** | **{m_roundtrip['ssim']:.4f}** | 验证 Bayer 相位、白平衡、CCM 与逆色调映射数学对齐正确 |",
        "",
        "## 2. 高 ISO RAW 降噪基线定量对比",
        "",
        "| 方法 | RAW 域 PSNR (dB) | RAW 域 SSIM | sRGB 域 PSNR (dB) | sRGB 域 SSIM | 单帧降噪耗时 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| 无降噪 (仅 BLC+DPC) | {m_raw_noisy['psnr']:.2f} | {m_raw_noisy['ssim']:.4f} | {m_srgb_noisy['psnr']:.2f} | {m_srgb_noisy['ssim']:.4f} | {res_noisy['timings_ms']['raw_denoise']:.2f} |",
        f"| RAW Bilateral 双边滤波 | {m_raw_bilat['psnr']:.2f} | {m_raw_bilat['ssim']:.4f} | {m_srgb_bilat['psnr']:.2f} | {m_srgb_bilat['ssim']:.4f} | {res_bilat['timings_ms']['raw_denoise']:.2f} |",
        f"| RAW NLM 非局部均值 | **{m_raw_nlm['psnr']:.2f}** | **{m_raw_nlm['ssim']:.4f}** | **{m_srgb_nlm['psnr']:.2f}** | **{m_srgb_nlm['ssim']:.4f}** | {res_nlm['timings_ms']['raw_denoise']:.2f} |",
        "",
        "## 3. 3A (AE / AWB / AF) 指标观察",
        "",
        "| 方法 | AE 平均亮度 | AE 误差 | AWB 色偏角 (°) | AF Laplacian 方差 |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Clean ISP 参考 | {ae_clean['mean_luma']:.4f} | {ae_clean['ae_error']:.4f} | {awb_clean['color_cast_deg']:.2f} | {af_clean['laplacian_var']:.6f} |",
        f"| 无降噪 (高频噪点拉高梯度) | {ae_noisy['mean_luma']:.4f} | {ae_noisy['ae_error']:.4f} | {awb_noisy['color_cast_deg']:.2f} | {af_noisy['laplacian_var']:.6f} |",
        f"| RAW Bilateral | {ae_bilat['mean_luma']:.4f} | {ae_bilat['ae_error']:.4f} | {awb_bilat['color_cast_deg']:.2f} | {af_bilat['laplacian_var']:.6f} |",
        f"| RAW NLM | {ae_nlm['mean_luma']:.4f} | {ae_nlm['ae_error']:.4f} | {awb_nlm['color_cast_deg']:.2f} | {af_nlm['laplacian_var']:.6f} |",
        "",
        "## 4. 工程性能优化：去马赛克加速对比 (`512x512`)",
        "",
        "| 实现方式 | 单帧耗时 (ms) | 加速比 |",
        "| :--- | :---: | :---: |",
        f"| 纯 Python 双重循环 (`demosaic_naive_loop`) | {t_naive_ms:.2f} | 1.0× |",
        f"| OpenCV 向量化 Malvar (`demosaic_malvar_vectorized`) | **{t_malvar_ms:.2f}** | **{speedup_malvar:.1f}×** |",
        f"| Numba JIT 并行 (`demosaic_numba`) | **{t_numba_ms:.2f}** | **{speedup_numba:.1f}×** |",
        "",
        f"## 5. 完整 TraditionalISP 逐模块耗时 Profiling (`{w1024}x{h1024}`, Bilateral 降噪)",
        "",
        "| 模块 | 耗时 (ms) | 占比 |",
        "| :--- | :---: | :---: |",
    ]
    total_t = max(timings["total"], 1e-6)
    for k in ["blc", "dpc", "raw_denoise", "demosaic", "awb", "ccm", "tone_mapping", "gamma", "sharpen"]:
        v = timings[k]
        md_lines.append(f"| `{k}` | {v:.2f} | {v / total_t * 100:.1f}% |")
    md_lines.append(f"| **总计 (`total`)** | **{total_t:.2f}** | **100.0%** |")
    md_lines.extend([
        "",
        "## 6. 生成的可视化文件",
        "",
        "- `benchmarks/phase1_isp_stages.png`",
        "- `benchmarks/phase1_denoise_baseline.png`",
    ])

    report_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[Done] 报告已保存至: {report_md}")


if __name__ == "__main__":
    main()
