"""Phase 4 实验脚本：三大典型劣化场景 Agentic ISP 闭环自动调优与全链路评测。

产出文件：
- benchmarks/phase4_agentic_report.md
- benchmarks/phase4_agentic_tuning.png
- benchmarks/phase4_convergence_curve.png
"""

import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
    inject_dead_pixels,
    pack_rggb,
    unpack_rggb,
    unprocess_srgb_to_raw,
)
from scripts.quantize_phase3 import create_ort_session
from scripts.run_e2e import load_center_crop_rgb
from traditional_isp import blc, compute_psnr_ssim, demosaic_malvar_vectorized, dpc_vectorized


VAL_DIR = resolve_div2k_root() / "DIV2K_valid_HR"
ONNX_PATH = PROJECT_ROOT / "exported_onnx/nanoraw_v2_int8_qat_hybrid.onnx"
CFG_PATH = PROJECT_ROOT / "configs/isp_default.yaml"
BENCH_DIR = PROJECT_ROOT / "benchmarks"


def define_scenarios() -> List[Dict[str, Any]]:
    """定义 3 个隔离验证集图像上的典型 ISP 参数失效/画质劣化场景。"""
    return [
        {
            "id": "S1",
            "title_cn": "场景 1：夜景欠曝 + 青绿偏色",
            "title_en": "S1: Underexposed & Cyan Cast (0883.png)",
            "image": VAL_DIR / "0883.png",
            "seed": 401,
            # 曝光明显不足、缺红偏青蓝、动态范围压缩
            "init_offset": lambda meta: {
                "exposure_gain": 0.44,
                "awb_r_gain": float(meta["red_gain"]) * 0.56,
                "awb_b_gain": float(meta["blue_gain"]) * 1.45,
                "tone_contrast": 0.72,
                "sharpen_amount": 0.16,
            },
        },
        {
            "id": "S2",
            "title_cn": "场景 2：室内暖黄偏色 + 低对比发灰",
            "title_en": "S2: Warm Yellow Cast & Flat Contrast (0885.png)",
            "image": VAL_DIR / "0885.png",
            "seed": 402,
            # 红增益过高、蓝增益不足（偏暖黄），对比度极低
            "init_offset": lambda meta: {
                "exposure_gain": 0.76,
                "awb_r_gain": float(meta["red_gain"]) * 1.45,
                "awb_b_gain": float(meta["blue_gain"]) * 0.54,
                "tone_contrast": 0.65,
                "sharpen_amount": 0.12,
            },
        },
        {
            "id": "S3",
            "title_cn": "场景 3：强光过曝溢出 + 过锐化振铃",
            "title_en": "S3: Overexposed & Over-Sharpened Ringing (0888.png)",
            "image": VAL_DIR / "0888.png",
            "seed": 403,
            # 高光严重过曝、色偏+过锐产生振铃噪声
            "init_offset": lambda meta: {
                "exposure_gain": 2.60,
                "awb_r_gain": float(meta["red_gain"]) * 1.30,
                "awb_b_gain": float(meta["blue_gain"]) * 0.74,
                "tone_contrast": 1.55,
                "sharpen_amount": 1.18,
            },
        },
    ]


def run_all_scenarios() -> List[Dict[str, Any]]:
    """对 3 个场景依次运行 INT8-QAT RAW 去噪 + Agentic 5 轮闭环自动调优。"""
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    black_level = int(cfg["sensor"]["black_level"])
    white_level = int(cfg["sensor"]["white_level"])
    dpc_thresh = float(cfg["isp"]["dpc_threshold"])

    shot_noise = 0.010
    read_noise = 0.0035
    dead_ratio = 0.001

    ort_sess = create_ort_session(ONNX_PATH, num_threads=8)
    _ = ort_sess.run(None, {"input": np.zeros((1, 8, 256, 256), dtype=np.float32)})

    results: List[Dict[str, Any]] = []
    for sc in define_scenarios():
        rng = np.random.default_rng(sc["seed"])
        rgb_gt_u8 = load_center_crop_rgb(sc["image"], crop_size=512)
        rgb_gt_01 = rgb_gt_u8.astype(np.float32) / 255.0

        clean_raw, _, meta = unprocess_srgb_to_raw(rgb_gt_u8, use_inv_tone=True, rng=rng)
        ccm_meta = meta["ccm"]
        noisy_raw_01, _ = add_poisson_gaussian_noise(
            clean_raw, shot_noise=shot_noise, read_noise=read_noise, rng=rng
        )
        corrupted_raw_01, _ = inject_dead_pixels(noisy_raw_01, ratio=dead_ratio, rng=rng)
        raw_u16 = np.round(
            np.clip(corrupted_raw_01, 0.0, 1.0) * (white_level - black_level) + black_level
        ).astype(np.uint16)

        t_blc0 = time.perf_counter()
        raw_blc = blc(raw_u16, black_level=black_level, white_level=white_level)
        blc_ms = (time.perf_counter() - t_blc0) * 1000.0

        t_dpc0 = time.perf_counter()
        raw_dpc = dpc_vectorized(raw_blc, threshold=dpc_thresh)
        dpc_ms = (time.perf_counter() - t_dpc0) * 1000.0

        t_dn0 = time.perf_counter()
        noise_map_est = np.sqrt(np.maximum(raw_dpc, 0.0) * shot_noise + read_noise).astype(np.float32)
        x_8ch = np.concatenate([pack_rggb(raw_dpc), pack_rggb(noise_map_est)], axis=0)[None, ...].astype(np.float32)
        denoise_4ch = ort_sess.run(None, {"input": x_8ch})[0]
        raw_denoised = np.clip(unpack_rggb(denoise_4ch[0]), 0.0, 1.0)
        denoise_ms = (time.perf_counter() - t_dn0) * 1000.0

        t_dm0 = time.perf_counter()
        rgb_cam = demosaic_malvar_vectorized(raw_denoised)
        demosaic_ms = (time.perf_counter() - t_dm0) * 1000.0

        raw_noisy_m = compute_psnr_ssim(raw_dpc, clean_raw, data_range=1.0)
        raw_dn_m = compute_psnr_ssim(raw_denoised, clean_raw, data_range=1.0)

        init_params = sc["init_offset"](meta)
        env = ISPToolEnv(rgb_cam=rgb_cam, ccm=ccm_meta, init_params=init_params)

        t_bk0 = time.perf_counter()
        _ = env.render()
        backend_ms = (time.perf_counter() - t_bk0) * 1000.0

        tuner = AgenticISPTuner(mode="auto", max_rounds=5, target_score=93.0)
        tune_res = tuner.tune(env)

        # 提取 Round 1 图像用于 3x4 对比展示
        r1_params = tune_res.records[1].params if len(tune_res.records) > 1 else tune_res.best_params
        r1_rgb = env.render(r1_params)

        results.append({
            "scenario": sc,
            "gt_srgb": rgb_gt_01,
            "r1_rgb": r1_rgb,
            "tune_res": tune_res,
            "raw_noisy_psnr": raw_noisy_m["psnr"],
            "raw_dn_psnr": raw_dn_m["psnr"],
            "timings": {
                "blc_ms": blc_ms,
                "dpc_ms": dpc_ms,
                "denoise_ms": denoise_ms,
                "demosaic_ms": demosaic_ms,
                "backend_ms": backend_ms,
                "agent_ms": tune_res.total_ms,
                "forward_ms": blc_ms + dpc_ms + denoise_ms + demosaic_ms + backend_ms,
            },
        })
    return results


def plot_tuning_grid(results: List[Dict[str, Any]], out_path: Path) -> None:
    """绘制 3x4 三场景多轮修复可视化对比图（英文标注避免缺字）。"""
    fig, axes = plt.subplots(3, 4, figsize=(18, 13.2), dpi=160)
    col_titles = [
        "Round 0: Miscalibrated ISP",
        "Round 1: After 1st Correction",
        "Final: Agentic Converged",
        "Clean Reference sRGB",
    ]

    for row_idx, item in enumerate(results):
        sc = item["scenario"]
        res = item["tune_res"]
        r1_rec = res.records[1] if len(res.records) > 1 else res.records[0]

        imgs = [
            (
                res.init_rgb,
                f"{sc['id']} Init | Score: {res.init_score:.1f}\n"
                f"Luma={res.init_diag['mean_luma']:.2f}, AWB_dev={res.init_diag['awb_dev']:.2f}",
            ),
            (
                item["r1_rgb"],
                f"Round 1 | Score: {r1_rec.score:.1f}\n"
                f"Luma={r1_rec.mean_luma:.2f}, AWB_dev={r1_rec.awb_dev:.2f}",
            ),
            (
                res.best_rgb,
                f"Best (Round {len(res.records) - 1}) | Score: {res.best_score:.1f} (+{res.score_gain:.1f})\n"
                f"Luma={res.best_diag['mean_luma']:.2f}, AWB_dev={res.best_diag['awb_dev']:.2f}",
            ),
            (
                item["gt_srgb"],
                f"{sc['title_en']}\nINT8 RAW PSNR: {item['raw_dn_psnr']:.2f} dB",
            ),
        ]

        for col_idx, (img, sub_t) in enumerate(imgs):
            ax = axes[row_idx, col_idx]
            ax.imshow(np.clip(img, 0.0, 1.0))
            title_str = f"{col_titles[col_idx]}\n{sub_t}" if row_idx == 0 else sub_t
            ax.set_title(title_str, fontsize=10, fontweight="bold")
            ax.axis("off")

    plt.suptitle(
        "Phase 4: Agentic ISP Closed-Loop Auto-Tuning Across 3 Challenging Degradation Scenarios",
        fontsize=14,
        fontweight="bold",
        y=1.005,
    )
    plt.tight_layout()
    plt.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def plot_convergence_curves(results: List[Dict[str, Any]], out_path: Path) -> None:
    """绘制 1x3 收敛轨迹图：IQA 综合得分、曝光亮度与白平衡偏移。"""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), dpi=160)
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    markers = ["o", "s", "^"]

    for idx, item in enumerate(results):
        sc = item["scenario"]
        recs = item["tune_res"].records
        rounds = [r.round_idx for r in recs]
        scores = [r.score for r in recs]
        lumas = [r.mean_luma for r in recs]
        awbs = [r.awb_dev for r in recs]
        label = f"{sc['id']} ({sc['image'].name})"

        axes[0].plot(rounds, scores, marker=markers[idx], color=colors[idx], linewidth=2.2, label=label)
        axes[1].plot(rounds, lumas, marker=markers[idx], color=colors[idx], linewidth=2.2, label=label)
        axes[2].plot(rounds, awbs, marker=markers[idx], color=colors[idx], linewidth=2.2, label=label)

    axes[0].axhline(80.0, color="gray", linestyle="--", linewidth=1.2, label="Pass Threshold (80.0)")
    axes[0].set_title("Composite IQA Score (0-100)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Tuning Round")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(25, 102)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=9)

    axes[1].axhline(0.44, color="gray", linestyle="--", linewidth=1.2, label="Target Luma (0.44)")
    axes[1].set_title("AE Convergence (Mean Luma)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Tuning Round")
    axes[1].set_ylabel("Mean Luminance")
    axes[1].set_ylim(0.0, 0.90)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=9)

    axes[2].axhline(0.04, color="gray", linestyle="--", linewidth=1.2, label="Neutral Band (<=0.04)")
    axes[2].set_title("AWB Convergence (Color Cast Dev)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Tuning Round")
    axes[2].set_ylabel("AWB Deviation")
    axes[2].set_ylim(0.0, 0.55)
    axes[2].grid(True, linestyle=":", alpha=0.6)
    axes[2].legend(fontsize=9)

    plt.suptitle("Agentic ISP Closed-Loop Convergence Analysis", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(results: List[Dict[str, Any]], out_path: Path) -> None:
    """生成 Phase 4 完整简体中文评测报告。"""
    avg_timings = {
        k: float(np.mean([r["timings"][k] for r in results]))
        for k in ["blc_ms", "dpc_ms", "denoise_ms", "demosaic_ms", "backend_ms", "agent_ms", "forward_ms"]
    }

    lines: List[str] = [
        "# Phase 4 Agentic ISP 闭环自动调优与端到端性能报告",
        "",
        "## 1. 测试配置与端到端链路",
        "- **测试图像**：严格隔离验证集 `DIV2K_valid_HR`（`0883.png`、`0885.png`、`0888.png`，中心 `512×512` 裁剪）。",
        "- **RAW 仿真退化**：14-bit Bayer RGGB（`black_level=512, white_level=16383`）+ 高 ISO 泊松-高斯噪声（`shot=0.010, read=0.0035`）+ `0.1%` 坏点。",
        "- **端到端链路**：`BLC -> DPC -> NanoRAW-v2 INT8-QAT Hybrid (ONNX Runtime) -> Malvar Demosaic -> ISPToolEnv + AgenticISPTuner`（最多 5 轮闭环，支持 `Best-State Rollback` 护栏）。",
        "",
        "## 2. 三大典型劣化场景闭环调优汇总表",
        "",
        "| 场景 | 验证图像 | INT8 RAW 去噪 PSNR (dB) | 初始得分 | 最优得分 | 分数增益 | 调优轮数 | 回滚次数 | 初始/最终 Mean Luma | 初始/最终 AWB 偏移 | 调优耗时 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for item in results:
        sc = item["scenario"]
        res = item["tune_res"]
        n_rounds = len(res.records) - 1
        lines.append(
            f"| {sc['title_cn']} | `{sc['image'].name}` | "
            f"{item['raw_noisy_psnr']:.2f} → **{item['raw_dn_psnr']:.2f}** | "
            f"{res.init_score:.2f} | **{res.best_score:.2f}** | **+{res.score_gain:.2f}** | "
            f"{n_rounds} | {res.rollback_count} | "
            f"{res.init_diag['mean_luma']:.3f} → {res.best_diag['mean_luma']:.3f} | "
            f"{res.init_diag['awb_dev']:.3f} → {res.best_diag['awb_dev']:.3f} | "
            f"{res.total_ms:.1f} |"
        )

    lines.extend([
        "",
        "## 3. 各场景逐轮 ReAct 参数演进与诊断轨迹",
        "",
    ])

    for item in results:
        sc = item["scenario"]
        res = item["tune_res"]
        lines.extend([
            f"### {sc['title_cn']}（`{sc['image'].name}`）",
            f"- **初始诊断问题**：{'；'.join(res.init_diag['issues'])}",
            f"- **收敛后诊断**：{'；'.join(res.best_diag['issues'])}",
            f"- **停止原因**：{res.stop_reason}",
            "",
            "| Round | 综合得分 | AE / AWB / DR / Sharp / Clean | Mean Luma | AWB Dev | DR | HF Noise | exposure | r_gain | b_gain | contrast | sharpen | 动作说明 |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for rec in res.records:
            sub = rec.sub_scores
            sub_str = f"{sub['ae']:.1f}/{sub['awb']:.1f}/{sub['dr']:.1f}/{sub['sharp']:.1f}/{sub['clean']:.1f}"
            p = rec.params
            lines.append(
                f"| {rec.round_idx} | **{rec.score:.2f}** | {sub_str} | "
                f"{rec.mean_luma:.3f} | {rec.awb_dev:.3f} | {rec.dynamic_range:.3f} | {rec.hf_noise_est:.4f} | "
                f"{p['exposure_gain']:.2f} | {p['awb_r_gain']:.2f} | {p['awb_b_gain']:.2f} | "
                f"{p['tone_contrast']:.2f} | {p['sharpen_amount']:.2f} | {rec.reason} |"
            )
        lines.append("")

    lines.extend([
        "## 4. 端到端全链路分阶段耗时剖析（512×512 均值，CPU ORT）",
        "",
        "| 管线阶段 | 平均耗时 (ms) | 占比说明 |",
        "|---|---:|---|",
        f"| 1. BLC 黑电平校正 | {avg_timings['blc_ms']:.2f} | RAW 前处理 |",
        f"| 2. DPC 坏点修复（向量化） | {avg_timings['dpc_ms']:.2f} | 8 邻域孤立极值检测 |",
        f"| 3. NanoRAW-v2 INT8-QAT Hybrid (ONNX) | {avg_timings['denoise_ms']:.2f} | 核心 AI RAW 去噪（CPU ORT） |",
        f"| 4. Malvar 向量化 Demosaic | {avg_timings['demosaic_ms']:.2f} | RGGB → 线性 RGB |",
        f"| 5. 传统 ISP 后端渲染（单次） | {avg_timings['backend_ms']:.2f} | AWB + CCM + ACES + Gamma + USM |",
        f"| **单帧前向推理小计** | **{avg_timings['forward_ms']:.2f}** | 无人工干预直接出图 |",
        f"| 6. Agentic 多轮闭环调优（含多轮重渲染+NR-IQA） | {avg_timings['agent_ms']:.2f} | 复用 Demosaic 缓存 `rgb_cam`，单轮仅重跑后端 |",
        f"| **端到端全链路总计** | **{avg_timings['forward_ms'] + avg_timings['agent_ms']:.2f}** | — |",
        "",
        "## 5. 可视化产物",
        "- [phase4_agentic_tuning.png](phase4_agentic_tuning.png)：三大劣化场景 Round 0 → Round 1 → 最终收敛对比。",
        "- [phase4_convergence_curve.png](phase4_convergence_curve.png)：综合画质得分、AE 平均亮度与 AWB 色偏收敛曲线。",
        "",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    results = run_all_scenarios()

    tuning_png = BENCH_DIR / "phase4_agentic_tuning.png"
    curve_png = BENCH_DIR / "phase4_convergence_curve.png"
    report_md = BENCH_DIR / "phase4_agentic_report.md"

    plot_tuning_grid(results, tuning_png)
    plot_convergence_curves(results, curve_png)
    write_markdown_report(results, report_md)

    print("=" * 72)
    print("[Phase 4 三场景闭环实验完成]")
    for item in results:
        sc = item["scenario"]
        res = item["tune_res"]
        print(
            f"  {sc['id']} ({sc['image'].name}): {res.init_score:.2f} -> {res.best_score:.2f} "
            f"(+{res.score_gain:.2f} 分, 轮数={len(res.records) - 1}, 回滚={res.rollback_count}, "
            f"耗时={res.total_ms:.1f} ms)"
        )
    print(f"  报告: {report_md}")
    print(f"  对比图: {tuning_png}")
    print(f"  收敛图: {curve_png}")
    print("=" * 72)


if __name__ == "__main__":
    main()
