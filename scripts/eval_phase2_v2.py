"""Phase 2 增进版 (v2) 统一评测与消融分析脚本。

对比纯 2K 无压缩训练集上的全部 6 组 AI 模型与 3 组传统基线：
1. v2_exp1_nafnet_raw       : NAFNet-Lite (RAW Only)
2. v2_exp2_nafnet_noise     : NAFNet-Lite (+NoiseMap)
3. v2_exp3_nanoraw_v2_nofilm: NanoRAW-Net v2 (Dense, Linear Loss)
4. v2_exp4_nanoraw_v2_film  : NanoRAW-Net v2 (+FiLM, Linear Loss)
5. v2_exp5_nanoraw_plus     : NanoRAW-Plus (Lite 14-blk, Dual VST Loss)
6. v2_exp6_nanoraw_v2_dual  : NanoRAW-Net v2 (Dense, Dual VST Loss)

在 20 张严格隔离的 DIV2K 验证图 (0881~0900) 上评测 Low / Mid / High / OOD Extreme 四档 ISO 的画质、GFLOPs 与真实硬件延迟。
"""

import copy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.raw_dataset import RAWValDataset
from data.unprocess import unpack_rggb
from models import NanoRAWNet, NanoRAWNetV2, count_parameters, estimate_macs
from traditional_isp import TraditionalISP, compute_psnr_ssim

V2_EXP_SPECS = [
    ("v2_exp1_nafnet_raw", "NAFNet-Lite (RAW Only)"),
    ("v2_exp2_nafnet_noise", "NAFNet-Lite (+NoiseMap)"),
    ("v2_exp3_nanoraw_v2_nofilm", "NanoRAW-v2 (Linear Loss)"),
    ("v2_exp4_nanoraw_v2_film", "NanoRAW-v2 (+FiLM)"),
    ("v2_exp5_nanoraw_plus", "NanoRAW-Plus (Lite14+Dual)"),
    ("v2_exp6_nanoraw_v2_dual", "NanoRAW-v2 (Dense+Dual)"),
]


def load_v2_model(exp_name: str, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """根据 checkpoint 配置加载 v1 或 v2 架构的最优权重（兼容 block_type）。"""
    ckpt_path = PROJECT_ROOT / "checkpoints" / exp_name / "best.pth"
    assert ckpt_path.exists(), f"未找到权重文件: {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
    if cfg.get("arch", "v1") == "v2":
        model = NanoRAWNetV2(
            use_noise_map=cfg["use_noise_map"],
            use_film=cfg["use_film"],
            channels=tuple(cfg["channels"]),
            enc_blocks=tuple(cfg["enc_blocks"]),
            mid_blocks=cfg["mid_blocks"],
            dec_blocks=tuple(cfg["dec_blocks"]),
            block_type=cfg.get("block_type", "dense"),
        )
    else:
        model = NanoRAWNet(
            use_noise_map=cfg["use_noise_map"],
            hw_friendly=cfg["hw_friendly"],
            width=cfg["width"],
            enc_blocks=tuple(cfg["enc_blocks"]),
            mid_blocks=cfg["mid_blocks"],
            dec_blocks=tuple(cfg["dec_blocks"]),
        )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def benchmark_latency(
    model: torch.nn.Module,
    input_shape: Tuple[int, int, int, int],
    device: torch.device,
    use_fp16: bool = False,
    warmup: int = 10,
    iters: int = 40,
) -> float:
    """精确测量单帧推理延迟 (ms)。"""
    model.eval()
    x = torch.randn(*input_shape, device=device, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(warmup):
            if device.type == "cuda" and use_fp16:
                with torch.cuda.amp.autocast():
                    _ = model(x)
            else:
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            if device.type == "cuda" and use_fp16:
                with torch.cuda.amp.autocast():
                    _ = model(x)
            else:
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
    return float(elapsed_ms)


def verify_repconv_equivalence(exp_name: str, device: torch.device) -> Dict[str, float]:
    """在严格 FP32 精度下校验 RepConv3x3 融合等价性，并测量融合前后加速效果。"""
    model_train, ckpt = load_v2_model(exp_name, device)
    in_ch = 8 if ckpt["config"]["use_noise_map"] else 4
    shape_test = (1, in_ch, 128, 128)
    shape_1080p = (1, in_ch, 540, 960)

    x_test = torch.rand(*shape_test, device=device)
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        out_before = model_train(x_test)

    _, gflops_before = estimate_macs(model_train, shape_1080p, device=device)

    model_deploy = copy.deepcopy(model_train)
    model_deploy.switch_to_deploy()
    model_deploy.to(device).eval()

    with torch.no_grad():
        out_after = model_deploy(x_test)
    max_diff = float(torch.max(torch.abs(out_before - out_after)).item())
    torch.backends.cudnn.allow_tf32 = prev_tf32
    assert max_diff < 1e-4, f"{exp_name} 重参数化融合误差过大: {max_diff}"

    lat_gpu_before = benchmark_latency(model_train, shape_1080p, device, use_fp16=False, warmup=8, iters=30)
    _, gflops_after = estimate_macs(model_deploy, shape_1080p, device=device)
    lat_gpu_after = benchmark_latency(model_deploy, shape_1080p, device, use_fp16=False, warmup=8, iters=30)

    cpu_shape = (1, in_ch, 256, 256)
    m_cpu_before = copy.deepcopy(model_train).cpu().eval()
    m_cpu_after = copy.deepcopy(model_deploy).cpu().eval()
    lat_cpu_before = benchmark_latency(m_cpu_before, cpu_shape, torch.device("cpu"), warmup=3, iters=10)
    lat_cpu_after = benchmark_latency(m_cpu_after, cpu_shape, torch.device("cpu"), warmup=3, iters=10)

    return {
        "max_diff": max_diff,
        "gflops_before": gflops_before,
        "gflops_after": gflops_after,
        "gpu_ms_before": lat_gpu_before,
        "gpu_ms_after": lat_gpu_after,
        "cpu_ms_before": lat_cpu_before,
        "cpu_ms_after": lat_cpu_after,
    }


def save_visual_compare(
    sample_panels: List[Tuple[str, np.ndarray, Any]],
    save_path: Path,
) -> None:
    """绘制 High-ISO 下 6 种方法的完整对比图（主图 + 局部放大）。"""
    ref_img = sample_panels[0][1]
    h, w, _ = ref_img.shape
    crop_sz = max(96, min(h, w) // 4)
    cy, cx = h // 2 - crop_sz // 2, w // 2 - crop_sz // 2

    fig, axes = plt.subplots(2, len(sample_panels), figsize=(22, 8.2), dpi=150)
    for idx, (label, img, m) in enumerate(sample_panels):
        ax_top = axes[0, idx]
        ax_bot = axes[1, idx]
        img_c = np.clip(img, 0.0, 1.0)
        ax_top.imshow(img_c)
        rect = patches.Rectangle((cx, cy), crop_sz, crop_sz, linewidth=2, edgecolor="lime", facecolor="none")
        ax_top.add_patch(rect)

        if m is None:
            ax_top.set_title(label, fontsize=10, fontweight="bold")
        else:
            ax_top.set_title(
                f"{label}\nsRGB: {m['srgb_psnr']:.2f} dB | RAW: {m['raw_psnr']:.2f} dB",
                fontsize=9.5,
                fontweight="bold",
            )
        ax_top.axis("off")

        ax_bot.imshow(img_c[cy : cy + crop_sz, cx : cx + crop_sz])
        ax_bot.set_title("Zoomed Detail", fontsize=9)
        ax_bot.axis("off")

    plt.suptitle("Phase 2 v2 High-ISO Visual Comparison (DIV2K Held-out Validation)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def save_pareto_and_iso_curves(
    results: Dict[str, Dict[str, Dict[str, float]]],
    efficiency: Dict[str, Dict[str, float]],
    save_path: Path,
) -> None:
    """绘制左图: 跨 ISO 泛化折线图; 右图: 1080P 延迟 vs High-ISO PSNR 帕累托图（防重叠）。"""
    iso_order = ["low", "mid", "high", "ood_extreme"]
    iso_labels = ["Low ISO", "Mid ISO", "High ISO", "OOD Extreme"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=150)

    plot_methods = [
        ("No Denoise", "--o", "gray"),
        ("RAW Bilateral", "--s", "#8c564b"),
        ("RAW NLM", "--^", "#7f7f7f"),
        ("NAFNet-Lite (RAW Only)", "-o", "#1f77b4"),
        ("NAFNet-Lite (+NoiseMap)", "-s", "#ff7f0e"),
        ("NanoRAW-v2 (Linear Loss)", "-^", "#2ca02c"),
        ("NanoRAW-Plus (Lite14+Dual)", "-P", "#9467bd"),
        ("NanoRAW-v2 (Dense+Dual)", "-D", "#d62728"),
    ]

    for name, style, color in plot_methods:
        ys = [results[iso][name]["raw_psnr"] for iso in iso_order]
        ax1.plot(iso_labels, ys, style, color=color, linewidth=1.9, markersize=6.5, label=name)

    ax1.set_title("Cross-ISO Generalization (RAW PSNR on 20 Held-out 2K Images)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("RAW PSNR (dB)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.8, loc="lower left")

    ai_specs = [
        ("NAFNet-Lite (RAW Only)", "#1f77b4", (-155, -36)),
        ("NAFNet-Lite (+NoiseMap)", "#ff7f0e", (-158, 18)),
        ("NanoRAW-v2 (Linear Loss)", "#2ca02c", (22, 6)),
        ("NanoRAW-v2 (+FiLM)", "#8c564b", (22, 2)),
        ("NanoRAW-Plus (Lite14+Dual)", "#9467bd", (22, 16)),
        ("NanoRAW-v2 (Dense+Dual)", "#d62728", (22, -32)),
    ]
    for name, color, offset in ai_specs:
        eff = efficiency[name]
        psnr_hi = results["high"][name]["raw_psnr"]
        lat_ms = eff["fp16_ms"]
        gflops = eff["gflops"]
        ax2.scatter(lat_ms, psnr_hi, s=gflops * 3.5, color=color, alpha=0.88, edgecolors="black", linewidth=1.1, zorder=4)
        ax2.annotate(
            f"{name}\n({gflops:.1f}G, {lat_ms:.2f}ms, {psnr_hi:.2f}dB)",
            xy=(lat_ms, psnr_hi),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.0,
            arrowprops=dict(arrowstyle="->", color="gray", lw=0.8),
        )

    ax2.set_title("1080P FP16 Latency vs High-ISO RAW PSNR (Top-Left is Ideal)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("1080P Single-Frame Latency (ms, lower is faster)", fontsize=10)
    ax2.set_ylabel("High-ISO RAW PSNR (dB, higher is better)", fontsize=10)
    ax2.margins(x=0.22, y=0.18)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    isp = TraditionalISP(str(PROJECT_ROOT / "configs" / "isp_default.yaml"))
    bench_dir = PROJECT_ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)

    # 1. RepConv 重参数化等价性与加速校验
    rep_stats: Dict[str, Dict[str, float]] = {}
    for exp_name in ["v2_exp3_nanoraw_v2_nofilm", "v2_exp4_nanoraw_v2_film", "v2_exp5_nanoraw_plus", "v2_exp6_nanoraw_v2_dual"]:
        rep_stats[exp_name] = verify_repconv_equivalence(exp_name, device)
        s = rep_stats[exp_name]
        print(
            f"[RepConv校验] {exp_name:28s} | MaxDiff={s['max_diff']:.2e} | "
            f"GFLOPs: {s['gflops_before']:.2f}->{s['gflops_after']:.2f} | "
            f"1080P GPU: {s['gpu_ms_before']:.2f}->{s['gpu_ms_after']:.2f}ms | "
            f"512x512 CPU: {s['cpu_ms_before']:.2f}->{s['cpu_ms_after']:.2f}ms"
        )

    # 2. 加载模型并统计部署态效率
    models_loaded: Dict[str, Tuple[torch.nn.Module, bool]] = {}
    efficiency: Dict[str, Dict[str, float]] = {}
    for exp_name, disp_name in V2_EXP_SPECS:
        model, ckpt = load_v2_model(exp_name, device)
        if ckpt["config"].get("hw_friendly", False):
            model.switch_to_deploy()
            model.to(device).eval()

        use_nm = bool(ckpt["config"]["use_noise_map"])
        in_ch = 8 if use_nm else 4
        shape_1080p = (1, in_ch, 540, 960)
        n_params = count_parameters(model)
        gmacs, gflops = estimate_macs(model, shape_1080p, device=device)
        fp32_ms = benchmark_latency(model, shape_1080p, device, use_fp16=False)
        fp16_ms = benchmark_latency(model, shape_1080p, device, use_fp16=True)

        models_loaded[disp_name] = (model, use_nm)
        efficiency[disp_name] = {
            "params_k": n_params / 1e3,
            "gmacs": gmacs,
            "gflops": gflops,
            "fp32_ms": fp32_ms,
            "fp16_ms": fp16_ms,
        }
        print(
            f"[Efficiency] {disp_name:30s} | Params={n_params/1e3:6.1f}K | "
            f"1080P GFLOPs={gflops:5.2f} | FP32={fp32_ms:5.2f}ms | FP16={fp16_ms:5.2f}ms"
        )

    # 3. 4 档 ISO 全量评测
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    sample_idx2_cache: Dict[str, Tuple[np.ndarray, Dict[str, float]]] = {}
    sample_idx2_ref: np.ndarray = np.empty(0)
    sample_idx2_trad: Dict[str, Tuple[np.ndarray, Dict[str, float]]] = {}
    method_names = ["No Denoise", "RAW Bilateral", "RAW NLM"] + [d for _, d in V2_EXP_SPECS]

    for iso_key in ["low", "mid", "high", "ood_extreme"]:
        val_ds = RAWValDataset(crop_size=512, iso_level=iso_key, seed=42)
        iso_accum = {mn: {"raw_psnr": [], "raw_ssim": [], "srgb_psnr": [], "srgb_ssim": []} for mn in method_names}

        for idx in range(len(val_ds)):
            item = val_ds[idx]
            clean_raw_01 = item["clean_raw_01"]
            noisy_raw_01 = item["noisy_raw_01"]
            meta = item["meta"]
            clean_srgb_ref = isp.run(clean_raw_01, is_u16=False, meta=meta, denoise_method=None)["result_rgb"]

            trad_outputs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            res_none = isp.run(noisy_raw_01, is_u16=False, meta=meta, denoise_method=None, return_intermediates=True)
            trad_outputs["No Denoise"] = (res_none["intermediates"]["raw_denoised"], res_none["result_rgb"])

            res_bil = isp.run(noisy_raw_01, is_u16=False, meta=meta, denoise_method="bilateral", denoise_strength=0.06, return_intermediates=True)
            trad_outputs["RAW Bilateral"] = (res_bil["intermediates"]["raw_denoised"], res_bil["result_rgb"])

            res_nlm = isp.run(noisy_raw_01, is_u16=False, meta=meta, denoise_method="nlm", denoise_strength=0.07, return_intermediates=True)
            trad_outputs["RAW NLM"] = (res_nlm["intermediates"]["raw_denoised"], res_nlm["result_rgb"])

            for mn, (pred_raw, pred_srgb) in trad_outputs.items():
                mr = compute_psnr_ssim(pred_raw, clean_raw_01)
                ms = compute_psnr_ssim(pred_srgb, clean_srgb_ref)
                iso_accum[mn]["raw_psnr"].append(mr["psnr"])
                iso_accum[mn]["raw_ssim"].append(mr["ssim"])
                iso_accum[mn]["srgb_psnr"].append(ms["psnr"])
                iso_accum[mn]["srgb_ssim"].append(ms["ssim"])
                if iso_key == "high" and idx == 2:
                    sample_idx2_trad[mn] = (pred_srgb, {"raw_psnr": mr["psnr"], "srgb_psnr": ms["psnr"]})

            if iso_key == "high" and idx == 2:
                sample_idx2_ref = clean_srgb_ref

            noisy_t = item["noisy"].unsqueeze(0).to(device)
            nmap_t = item["noise_map"].unsqueeze(0).to(device)
            for disp_name, (model, use_nm) in models_loaded.items():
                x_in = torch.cat([noisy_t, nmap_t], dim=1) if use_nm else noisy_t
                with torch.no_grad():
                    pred_4ch = torch.clamp(model(x_in), 0.0, 1.0)[0].cpu().numpy()
                pred_raw = unpack_rggb(pred_4ch)
                pred_srgb = isp.run(pred_raw, is_u16=False, meta=meta, denoise_method=None)["result_rgb"]

                mr = compute_psnr_ssim(pred_raw, clean_raw_01)
                ms = compute_psnr_ssim(pred_srgb, clean_srgb_ref)
                iso_accum[disp_name]["raw_psnr"].append(mr["psnr"])
                iso_accum[disp_name]["raw_ssim"].append(mr["ssim"])
                iso_accum[disp_name]["srgb_psnr"].append(ms["psnr"])
                iso_accum[disp_name]["srgb_ssim"].append(ms["ssim"])
                if iso_key == "high" and idx == 2:
                    sample_idx2_cache[disp_name] = (pred_srgb, {"raw_psnr": mr["psnr"], "srgb_psnr": ms["psnr"]})

        results[iso_key] = {mn: {k: float(np.mean(v)) for k, v in d.items()} for mn, d in iso_accum.items()}
        print(
            f"[Eval {iso_key:11s}] NLM={results[iso_key]['RAW NLM']['raw_psnr']:.2f} | "
            f"NAFNet+Noise={results[iso_key]['NAFNet-Lite (+NoiseMap)']['raw_psnr']:.2f} | "
            f"V2-Lin={results[iso_key]['NanoRAW-v2 (Linear Loss)']['raw_psnr']:.2f} | "
            f"Plus-Lite={results[iso_key]['NanoRAW-Plus (Lite14+Dual)']['raw_psnr']:.2f} | "
            f"V2-Dual={results[iso_key]['NanoRAW-v2 (Dense+Dual)']['raw_psnr']:.2f}"
        )

    # 自动挑选 v2_exp5 与 v2_exp6 中 High-ISO 平均表现更优者展示在六联对比图最后一列
    cand_a = "NanoRAW-Plus (Lite14+Dual)"
    cand_b = "NanoRAW-v2 (Dense+Dual)"
    best_ours = cand_a if results["high"][cand_a]["raw_psnr"] >= results["high"][cand_b]["raw_psnr"] else cand_b
    vis_panels = [
        ("Clean ISP Ref", sample_idx2_ref, None),
        ("No Denoise", sample_idx2_trad["No Denoise"][0], sample_idx2_trad["No Denoise"][1]),
        ("RAW Bilateral", sample_idx2_trad["RAW Bilateral"][0], sample_idx2_trad["RAW Bilateral"][1]),
        ("RAW NLM", sample_idx2_trad["RAW NLM"][0], sample_idx2_trad["RAW NLM"][1]),
        ("NAFNet-Lite (+Noise)", sample_idx2_cache["NAFNet-Lite (+NoiseMap)"][0], sample_idx2_cache["NAFNet-Lite (+NoiseMap)"][1]),
        (best_ours, sample_idx2_cache[best_ours][0], sample_idx2_cache[best_ours][1]),
    ]

    # 4. 保存图表与报告
    vis_png = bench_dir / "phase2_v2_visual_compare.png"
    pareto_png = bench_dir / "phase2_v2_pareto_curve.png"
    report_md = bench_dir / "phase2_v2_ablation_report.md"

    save_visual_compare(vis_panels, vis_png)
    save_pareto_and_iso_curves(results, efficiency, pareto_png)

    md_lines = [
        "# Phase 2 v2 增进版消融实验报告（纯 2K 无压缩训练集 + 双域监督 NanoRAW）",
        "",
        "- **训练集**：完整 `DIV2K_train_HR` 800 张 2K 无压缩图均匀裁切 9600 个 Patch（每轮采样 3200 个）",
        "- **严格隔离验证集**：`DIV2K_valid_HR` 后 20 张 (`0881~0900`，`512×512` 中心裁切)",
        f"- **推理设备**：`{torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}`",
        "",
        "## 1. High-ISO 主消融对照表 (精度 + 计算量 + 真实硬件延迟)",
        "",
        "| 方法 | 物理噪声+VST | 监督域 / 架构 | 硬件友好 | Params (K) | 1080P GFLOPs | FP32 / FP16 (ms) | RAW PSNR / SSIM | sRGB PSNR / SSIM |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    meta_flags = {
        "No Denoise": ("-", "-", "-"),
        "RAW Bilateral": ("-", "-", "-"),
        "RAW NLM": ("-", "-", "-"),
        "NAFNet-Lite (RAW Only)": ("❌", "Linear / NAF (40ep)", "❌ (含LayerNorm)"),
        "NAFNet-Lite (+NoiseMap)": ("线性NoiseMap", "Linear / NAF (40ep)", "❌ (含LayerNorm)"),
        "NanoRAW-v2 (Linear Loss)": ("✅ (精确VST)", "Linear / Dense 4-lvl (40ep)", "✅ (RepConv)"),
        "NanoRAW-v2 (+FiLM)": ("✅ (精确VST)", "Linear + FiLM (40ep)", "✅ (RepConv)"),
        "NanoRAW-Plus (Lite14+Dual)": ("✅ (精确VST)", "Linear+VST / Lite14 (60ep)", "✅ (RepConv)"),
        "NanoRAW-v2 (Dense+Dual)": ("✅ (精确VST)", "Linear+VST / Dense (60ep)", "✅ (RepConv)"),
    }

    for mn in method_names:
        r = results["high"][mn]
        nm_f, fl_f, hw_f = meta_flags[mn]
        if mn in efficiency:
            e = efficiency[mn]
            p_s = f"{e['params_k']:.1f}"
            g_s = f"{e['gflops']:.2f}"
            l_s = f"{e['fp32_ms']:.2f} / {e['fp16_ms']:.2f}"
        else:
            p_s = g_s = l_s = "-"
        md_lines.append(
            f"| {mn} | {nm_f} | {fl_f} | {hw_f} | {p_s} | {g_s} | {l_s} | "
            f"**{r['raw_psnr']:.2f}** / {r['raw_ssim']:.4f} | **{r['srgb_psnr']:.2f}** / {r['srgb_ssim']:.4f} |"
        )

    md_lines.extend([
        "",
        "## 2. 跨 ISO 泛化能力对比（含训练外 OOD 极暗光场景，RAW PSNR / dB）",
        "",
        "| 方法 | Low ISO (shot=0.001) | Mid ISO (shot=0.004) | High ISO (shot=0.010) | **OOD Extreme (shot=0.018)** |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for mn in method_names:
        md_lines.append(
            f"| {mn} | {results['low'][mn]['raw_psnr']:.2f} | {results['mid'][mn]['raw_psnr']:.2f} | "
            f"{results['high'][mn]['raw_psnr']:.2f} | **{results['ood_extreme'][mn]['raw_psnr']:.2f}** |"
        )

    md_lines.extend([
        "",
        "## 3. RepConv 多分支重参数化等价性与加速验证",
        "",
        "| 模型 | 融合前后 Max Diff | 1080P GFLOPs (融合前 → 后) | 1080P GPU FP32 (ms) | 512×512 CPU (ms) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for exp_name, disp in [
        ("v2_exp3_nanoraw_v2_nofilm", "NanoRAW-v2 (Linear Loss)"),
        ("v2_exp4_nanoraw_v2_film", "NanoRAW-v2 (+FiLM)"),
        ("v2_exp5_nanoraw_plus", "NanoRAW-Plus (Lite14+Dual)"),
        ("v2_exp6_nanoraw_v2_dual", "NanoRAW-v2 (Dense+Dual)"),
    ]:
        s = rep_stats[exp_name]
        md_lines.append(
            f"| {disp} | `{s['max_diff']:.2e}` | {s['gflops_before']:.2f} → **{s['gflops_after']:.2f}** | "
            f"{s['gpu_ms_before']:.2f} → **{s['gpu_ms_after']:.2f}** | "
            f"{s['cpu_ms_before']:.2f} → **{s['cpu_ms_after']:.2f}** |"
        )

    md_lines.extend([
        "",
        "## 4. 生成图表",
        "",
        "- `benchmarks/phase2_v2_visual_compare.png`",
        "- `benchmarks/phase2_v2_pareto_curve.png`",
    ])

    report_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[Done] Phase 2 v2 评测完成！报告已保存至: {report_md}")


if __name__ == "__main__":
    main()
