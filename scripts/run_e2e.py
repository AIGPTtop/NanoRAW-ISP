"""Phase 4 端到端全链路推理脚本：
14-bit 高 ISO 含噪坏点 RAW -> BLC -> DPC -> INT8-QAT ONNX 去噪 -> Malvar Demosaic -> Agentic ISP 自动闭环调优。
"""

import argparse
import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_tuner import AgenticISPTuner, ISPToolEnv
from data.raw_dataset import resolve_div2k_root
from data.unprocess import (
    add_poisson_gaussian_noise,
    ensure_even_hw,
    inject_dead_pixels,
    pack_rggb,
    unpack_rggb,
    unprocess_srgb_to_raw,
)
from scripts.quantize_phase3 import create_ort_session
from traditional_isp import (
    TraditionalISP,
    blc,
    compute_psnr_ssim,
    demosaic_malvar_vectorized,
    dpc_vectorized,
)


def load_center_crop_rgb(image_path: Path, crop_size: int = 512) -> np.ndarray:
    """读取图像并按偶数边界裁剪中心 crop_size x crop_size RGB 区域。"""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    if h < crop_size or w < crop_size:
        rgb = cv2.resize(rgb, (max(w, crop_size), max(h, crop_size)), interpolation=cv2.INTER_CUBIC)
        h, w, _ = rgb.shape
    y0 = (h - crop_size) // 2
    x0 = (w - crop_size) // 2
    crop = rgb[y0 : y0 + crop_size, x0 : x0 + crop_size]
    return ensure_even_hw(np.ascontiguousarray(crop))


def run_e2e_pipeline(
    image_path: Path,
    onnx_path: Path,
    config_path: Path,
    shot_noise: float = 0.010,
    read_noise: float = 0.0035,
    dead_ratio: float = 0.001,
    init_params: Dict[str, float] = None,
    mode: str = "auto",
    max_rounds: int = 5,
    seed: int = 42,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """执行单张图像的 14-bit RAW 到 Agentic ISP 成片全链路推理与分阶段耗时统计。"""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    black_level = int(cfg["sensor"]["black_level"])
    white_level = int(cfg["sensor"]["white_level"])
    dpc_thresh = float(cfg["isp"]["dpc_threshold"])

    rng = np.random.default_rng(seed)
    rgb_gt_u8 = load_center_crop_rgb(image_path, crop_size=512)
    rgb_gt_01 = rgb_gt_u8.astype(np.float32) / 255.0

    # 1. 物理退化逆向合成 14-bit 含噪含坏点 Bayer RAW
    clean_raw, _, meta = unprocess_srgb_to_raw(rgb_gt_u8, use_inv_tone=True, rng=rng)
    ccm_meta = meta["ccm"]
    noisy_raw_01, _ = add_poisson_gaussian_noise(clean_raw, shot_noise=shot_noise, read_noise=read_noise, rng=rng)
    corrupted_raw_01, _ = inject_dead_pixels(noisy_raw_01, ratio=dead_ratio, rng=rng)
    raw_u16 = np.round(
        np.clip(corrupted_raw_01, 0.0, 1.0) * (white_level - black_level) + black_level
    ).astype(np.uint16)

    # 创建 ONNX Runtime 会话并预热 1 次（剔除首次图优化冷启动）
    ort_sess = create_ort_session(onnx_path, num_threads=8)
    dummy_in = np.zeros((1, 8, 256, 256), dtype=np.float32)
    _ = ort_sess.run(None, {"input": dummy_in})

    timings: Dict[str, float] = {}

    # Stage 1: BLC 黑电平校正
    t0 = time.perf_counter()
    raw_blc = blc(raw_u16, black_level=black_level, white_level=white_level)
    timings["blc_ms"] = (time.perf_counter() - t0) * 1000.0

    # Stage 2: DPC 坏点校正
    t0 = time.perf_counter()
    raw_dpc = dpc_vectorized(raw_blc, threshold=dpc_thresh)
    timings["dpc_ms"] = (time.perf_counter() - t0) * 1000.0

    # Stage 3: NanoRAW-v2 INT8-QAT Hybrid ONNX 去噪
    t0 = time.perf_counter()
    # 按物理传感器方差模型由观测信号构造解析噪声图（4 通道 RGGB）
    noise_map_est = np.sqrt(np.maximum(raw_dpc, 0.0) * shot_noise + read_noise).astype(np.float32)
    x_8ch = np.concatenate([pack_rggb(raw_dpc), pack_rggb(noise_map_est)], axis=0)[None, ...].astype(np.float32)
    denoise_4ch = ort_sess.run(None, {"input": x_8ch})[0]
    raw_denoised = np.clip(unpack_rggb(denoise_4ch[0]), 0.0, 1.0)
    timings["denoise_onnx_ms"] = (time.perf_counter() - t0) * 1000.0

    # Stage 4: Malvar 向量化去马赛克
    t0 = time.perf_counter()
    rgb_cam_denoised = demosaic_malvar_vectorized(raw_denoised)
    timings["demosaic_ms"] = (time.perf_counter() - t0) * 1000.0

    # 传统未去噪基线对照（仅用于展示端到端去噪+调优提升）
    trad_isp = TraditionalISP(config_path)
    no_denoise_res = trad_isp.run(raw_dpc, is_u16=False, meta=meta, denoise_method=None)
    srgb_no_denoise = no_denoise_res["result_rgb"]

    # RAW 域 PSNR/SSIM（相对无噪 clean_raw）
    raw_metrics_noisy = compute_psnr_ssim(raw_dpc, clean_raw, data_range=1.0)
    raw_metrics_denoised = compute_psnr_ssim(raw_denoised, clean_raw, data_range=1.0)

    # Stage 5: 构建 ISPToolEnv 并执行 Agentic 闭环调优
    if init_params is None:
        init_params = {
            "exposure_gain": 0.52,
            "awb_r_gain": float(meta["red_gain"]) * 0.62,
            "awb_b_gain": float(meta["blue_gain"]) * 1.32,
            "tone_contrast": 0.76,
            "sharpen_amount": 0.22,
        }

    env = ISPToolEnv(rgb_cam=rgb_cam_denoised, ccm=ccm_meta, init_params=init_params)
    t0 = time.perf_counter()
    init_rgb, _ = env.evaluate()
    timings["backend_render_ms"] = (time.perf_counter() - t0) * 1000.0

    tuner = AgenticISPTuner(mode=mode, max_rounds=max_rounds, target_score=93.0)
    tune_res = tuner.tune(env)
    timings["agent_tuning_ms"] = tune_res.total_ms
    timings["forward_isp_ms"] = (
        timings["blc_ms"]
        + timings["dpc_ms"]
        + timings["denoise_onnx_ms"]
        + timings["demosaic_ms"]
        + timings["backend_render_ms"]
    )
    timings["e2e_total_ms"] = timings["forward_isp_ms"] + timings["agent_tuning_ms"]

    summary = {
        "image_name": image_path.name,
        "raw_noisy_psnr": raw_metrics_noisy["psnr"],
        "raw_noisy_ssim": raw_metrics_noisy["ssim"],
        "raw_denoised_psnr": raw_metrics_denoised["psnr"],
        "raw_denoised_ssim": raw_metrics_denoised["ssim"],
        "timings": timings,
        "tune_res": tune_res,
    }
    visuals = {
        "no_denoise": srgb_no_denoise,
        "init_miscalibrated": init_rgb,
        "agent_tuned": tune_res.best_rgb,
        "gt_srgb": rgb_gt_01,
    }
    return summary, visuals


def save_e2e_visual(summary: Dict[str, object], visuals: Dict[str, np.ndarray], out_path: Path) -> None:
    """保存端到端 4 联对比图（仅使用英文标注避免字体缺字）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tune_res = summary["tune_res"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.2), dpi=160)

    panels = [
        (
            visuals["no_denoise"],
            f"No AI Denoise (Traditional)\nRAW PSNR: {summary['raw_noisy_psnr']:.2f} dB",
        ),
        (
            visuals["init_miscalibrated"],
            (
                f"INT8-QAT + Initial ISP\nScore: {tune_res.init_score:.1f}/100 | "
                f"Luma: {tune_res.init_diag['mean_luma']:.2f}"
            ),
        ),
        (
            visuals["agent_tuned"],
            (
                f"INT8-QAT + Agentic Tuned\nScore: {tune_res.best_score:.1f}/100 "
                f"(+{tune_res.score_gain:.1f}) | RAW: {summary['raw_denoised_psnr']:.2f} dB"
            ),
        ),
        (
            visuals["gt_srgb"],
            f"Clean Reference sRGB\n({summary['image_name']} 512x512)",
        ),
    ]

    for ax, (img, title) in zip(axes, panels):
        ax.imshow(np.clip(img, 0.0, 1.0))
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.suptitle(
        "NanoRAW-ISP End-to-End Pipeline: 14-bit RAW -> INT8-QAT ONNX -> Agentic 3A/Tone Tuning",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="NanoRAW-ISP 端到端全链路推理与耗时剖析")
    parser.add_argument(
        "--image",
        type=Path,
        default=resolve_div2k_root() / "DIV2K_valid_HR/0883.png",
        help="输入测试图像路径",
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=PROJECT_ROOT / "exported_onnx/nanoraw_v2_int8_qat_hybrid.onnx",
        help="INT8-QAT 混合精度 ONNX 模型路径",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/isp_default.yaml",
        help="ISP 配置文件路径",
    )
    parser.add_argument("--shot", type=float, default=0.010, help="Shot 噪声系数")
    parser.add_argument("--read", type=float, default=0.0035, help="Read 噪声系数")
    parser.add_argument("--dead-ratio", type=float, default=0.001, help="坏点注入比例")
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "physical", "vlm"], help="Agent 策略模式")
    parser.add_argument("--max-rounds", type=int, default=5, help="最大闭环调优轮数")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "benchmarks/e2e_final_output.png",
        help="输出可视化对比图路径",
    )
    args = parser.parse_args()

    summary, visuals = run_e2e_pipeline(
        image_path=args.image,
        onnx_path=args.onnx,
        config_path=args.config,
        shot_noise=args.shot,
        read_noise=args.read,
        dead_ratio=args.dead_ratio,
        mode=args.mode,
        max_rounds=args.max_rounds,
    )
    save_e2e_visual(summary, visuals, args.output)

    t = summary["timings"]
    res = summary["tune_res"]
    print("=" * 72)
    print(f"[E2E 完成] 图像: {summary['image_name']} (512x512 14-bit RAW)")
    print(
        f"  RAW 去噪表现: {summary['raw_noisy_psnr']:.2f} dB (SSIM {summary['raw_noisy_ssim']:.4f}) "
        f"-> {summary['raw_denoised_psnr']:.2f} dB (SSIM {summary['raw_denoised_ssim']:.4f})"
    )
    print(
        f"  Agentic 调优: 初始 {res.init_score:.2f} -> 最优 {res.best_score:.2f} "
        f"(+{res.score_gain:.2f} 分, 轮数={len(res.records) - 1}, 回滚={res.rollback_count})"
    )
    print(f"  停止原因: {res.stop_reason}")
    print(f"  初始参数: {res.init_params}")
    print(f"  最优参数: {res.best_params}")
    print("-" * 72)
    print(
        f"  分阶段耗时 (ms): BLC={t['blc_ms']:.2f} | DPC={t['dpc_ms']:.2f} | "
        f"INT8-QAT ONNX={t['denoise_onnx_ms']:.2f} | Demosaic={t['demosaic_ms']:.2f} | "
        f"Backend Render={t['backend_render_ms']:.2f}"
    )
    print(
        f"  汇总耗时 (ms): 单帧前向 ISP={t['forward_isp_ms']:.2f} ms | "
        f"Agent 多轮闭环={t['agent_tuning_ms']:.2f} ms | 总耗时={t['e2e_total_ms']:.2f} ms"
    )
    print(f"  输出图像: {args.output}")
    print("=" * 72)


if __name__ == "__main__":
    main()
