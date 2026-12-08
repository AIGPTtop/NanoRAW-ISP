"""Phase 2 统一评测与消融分析脚本。

功能:
1. 校验 RepConv3x3 switch_to_deploy() 融合前后等价性 (max_diff < 1e-4) 与加速效果
2. 在严格隔离的 20 张 DIV2K_valid_HR (0881~0900) 上对比传统方法与 4 个 AI 模型在 4 档 ISO 下的性能
3. 统计参数量、1080P GFLOPs 及 GPU FP32/FP16 单帧推理延迟
4. 自动产出 benchmarks/phase2_ablation_report.md、phase2_visual_compare.png、phase2_pareto_curve.png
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

from data.raw_dataset import ISO_PRESETS, RAWValDataset
from data.unprocess import unpack_rggb
from models import NanoRAWNet, count_parameters, estimate_macs
from traditional_isp import TraditionalISP, compute_psnr_ssim

EXP_SPECS = [
    ("exp1_nafnet_raw", "NAFNet-Lite (RAW Only)"),
    ("exp2_nafnet_noise", "NAFNet-Lite (+NoiseMap)"),
    ("exp3_nanoraw_rep", "NanoRAW-Net (Ours, w=32)"),
    ("exp4_nanoraw_tiny", "NanoRAW-Tiny (Ours, w=24)"),
]


def load_model(exp_name: str, device: torch.device) -> Tuple[NanoRAWNet, Dict[str, Any]]:
    """加载指定实验的最优权重并构造对应模型结构。"""
    ckpt_path = PROJECT_ROOT / "checkpoints" / exp_name / "best.pth"
    assert ckpt_path.exists(), f"未找到权重文件: {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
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


def verify_repconv_equivalence(
    exp_name: str,
    device: torch.device,
) -> Dict[str, float]:
    """验证 RepConv 重参数化融合前后的输出等价性与 1080P 延迟/计算量变化。"""
    model_train, ckpt = load_model(exp_name, device)
    in_ch = 8 if ckpt["config"]["use_noise_map"] else 4
    shape_test = (1, in_ch, 128, 128)
    shape_1080p = (1, in_ch, 540, 960)

    x_test = torch.rand(*shape_test, device=device)
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        out_before = model_train(x_test)

    params_before = count_parameters(model_train)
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
    params_after = count_parameters(model_deploy)
    _, gflops_after = estimate_macs(model_deploy, shape_1080p, device=device)
    lat_gpu_after = benchmark_latency(model_deploy, shape_1080p, device, use_fp16=False, warmup=8, iters=30)

    # 额外测量 CPU 上融合前后单帧耗时 (256x256 packed 对应 512x512 RAW)
    cpu_shape = (1, in_ch, 256, 256)
    m_cpu_before = copy.deepcopy(model_train).cpu().eval()
    m_cpu_after = copy.deepcopy(model_deploy).cpu().eval()
    lat_cpu_before = benchmark_latency(m_cpu_before, cpu_shape, torch.device("cpu"), warmup=3, iters=10)
    lat_cpu_after = benchmark_latency(m_cpu_after, cpu_shape, torch.device("cpu"), warmup=3, iters=10)

    return {
        "max_diff": max_diff,
        "params_before_k": params_before / 1e3,
        "params_after_k": params_after / 1e3,
        "gflops_before": gflops_before,
        "gflops_after": gflops_after,
        "gpu_ms_before": lat_gpu_before,
        "gpu_ms_after": lat_gpu_after,
        "cpu_ms_before": lat_cpu_before,
        "cpu_ms_after": lat_cpu_after,
    }


def save_visual_compare(
    sample_panels: List[Tuple[str, np.ndarray, Dict[str, float]]],
    save_path: Path,
) -> None:
    """绘制 High-ISO 下 6 种方法的完整对比图（主图 + 局部细节放大）。"""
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

    plt.suptitle("Phase 2 High-ISO Visual Comparison (Strict Held-out DIV2K Validation Sample)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def save_pareto_and_iso_curves(
    results: Dict[str, Dict[str, Dict[str, float]]],
    efficiency: Dict[str, Dict[str, float]],
    save_path: Path,
) -> None:
    """绘制左图: 跨 ISO 泛化折线图; 右图: 1080P 延迟 vs High-ISO PSNR 帕累托权衡图。"""
    iso_order = ["low", "mid", "high", "ood_extreme"]
    iso_labels = ["Low ISO", "Mid ISO", "High ISO", "OOD Extreme"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    plot_methods = [
        ("No Denoise", "--o", "gray"),
        ("RAW Bilateral", "--s", "#8c564b"),
        ("RAW NLM", "--^", "#7f7f7f"),
        ("NAFNet-Lite (RAW Only)", "-o", "#1f77b4"),
        ("NAFNet-Lite (+NoiseMap)", "-s", "#ff7f0e"),
        ("NanoRAW-Net (Ours, w=32)", "-D", "#d62728"),
        ("NanoRAW-Tiny (Ours, w=24)", "-*", "#2ca02c"),
    ]

    for name, style, color in plot_methods:
        ys = [results[iso][name]["raw_psnr"] for iso in iso_order]
        ax1.plot(iso_labels, ys, style, color=color, linewidth=2.0, markersize=7, label=name)

    ax1.set_title("Cross-ISO Generalization (RAW PSNR on 20 Held-out 2K Images)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("RAW PSNR (dB)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="lower left")

    # 右图: GPU FP16 1080P 延迟 vs High-ISO RAW PSNR (气泡大小代表参数量)
    ai_names = [disp for _, disp in EXP_SPECS]
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"]
    for name, color in zip(ai_names, colors):
        eff = efficiency[name]
        psnr_hi = results["high"][name]["raw_psnr"]
        lat_ms = eff["fp16_ms"]
        params_k = eff["params_k"]
        ax2.scatter(lat_ms, psnr_hi, s=params_k * 0.9, color=color, alpha=0.85, edgecolors="black", linewidth=1.2)
        ax2.annotate(
            f"{name}\n({params_k:.0f}K, {lat_ms:.2f}ms, {psnr_hi:.2f}dB)",
            xy=(lat_ms, psnr_hi),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8.5,
        )

    ax2.set_title("1080P GPU FP16 Latency vs High-ISO RAW PSNR", fontsize=11, fontweight="bold")
    ax2.set_xlabel("1080P Single-Frame Latency (ms, lower is faster)", fontsize=10)
    ax2.set_ylabel("High-ISO RAW PSNR (dB, higher is better)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    isp = TraditionalISP(str(PROJECT_ROOT / "configs" / "isp_default.yaml"))
    bench_dir = PROJECT_ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)

    # 1. 验证 RepConv 重参数化等价性与加速比
    rep_stats: Dict[str, Dict[str, float]] = {}
    for exp_name in ["exp3_nanoraw_rep", "exp4_nanoraw_tiny"]:
        rep_stats[exp_name] = verify_repconv_equivalence(exp_name, device)
        s = rep_stats[exp_name]
        print(
            f"[RepConv校验] {exp_name} | 融合最大误差: {s['max_diff']:.2e} | "
            f"1080P GPU: {s['gpu_ms_before']:.2f} -> {s['gpu_ms_after']:.2f} ms | "
            f"512x512 CPU: {s['cpu_ms_before']:.2f} -> {s['cpu_ms_after']:.2f} ms"
        )

    # 2. 加载全部模型 (对 RepConv 模型切换至 deploy 态)并测效率
    models_loaded: Dict[str, Tuple[NanoRAWNet, bool]] = {}
    efficiency: Dict[str, Dict[str, float]] = {}
    for exp_name, disp_name in EXP_SPECS:
        model, ckpt = load_model(exp_name, device)
        if ckpt["config"]["hw_friendly"]:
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
            f"[Efficiency] {disp_name:26s} | Params={n_params/1e3:6.1f}K | "
            f"1080P GFLOPs={gflops:5.2f} | FP32={fp32_ms:5.2f}ms | FP16={fp16_ms:5.2f}ms"
        )

    # 3. 在 4 档 ISO (各 20 张严格隔离验证图) 上全量评测
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    vis_panels: List[Tuple[str, np.ndarray, Any]] = []

    for iso_key in ["low", "mid", "high", "ood_extreme"]:
        val_ds = RAWValDataset(crop_size=512, iso_level=iso_key, seed=42)
        iso_accum: Dict[str, Dict[str, List[float]]] = {}
        method_names = ["No Denoise", "RAW Bilateral", "RAW NLM"] + [d for _, d in EXP_SPECS]
        for mn in method_names:
            iso_accum[mn] = {"raw_psnr": [], "raw_ssim": [], "srgb_psnr": [], "srgb_ssim": []}

        for idx in range(len(val_ds)):
            item = val_ds[idx]
            clean_raw_01 = item["clean_raw_01"]
            noisy_raw_01 = item["noisy_raw_01"]
            meta = item["meta"]

            # 干净 RAW 经过后端 ISP 的参考 sRGB
            clean_srgb_ref = isp.run(clean_raw_01, is_u16=False, meta=meta, denoise_method=None)["result_rgb"]

            # 3.1 传统对照组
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

            # 3.2 AI 模型组
            noisy_t = item["noisy"].unsqueeze(0).to(device)
            nmap_t = item["noise_map"].unsqueeze(0).to(device)
            ai_srgb_cache: Dict[str, Tuple[np.ndarray, Dict[str, float]]] = {}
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
                ai_srgb_cache[disp_name] = (pred_srgb, {"raw_psnr": mr["psnr"], "srgb_psnr": ms["psnr"]})

            # 选取 high ISO 下第 3 张图 (0883.png) 保存六联视觉对比
            if iso_key == "high" and idx == 2:
                vis_panels = [
                    ("Clean ISP Ref", clean_srgb_ref, None),
                    (
                        "No Denoise",
                        trad_outputs["No Denoise"][1],
                        {
                            "raw_psnr": iso_accum["No Denoise"]["raw_psnr"][-1],
                            "srgb_psnr": iso_accum["No Denoise"]["srgb_psnr"][-1],
                        },
                    ),
                    (
                        "RAW Bilateral",
                        trad_outputs["RAW Bilateral"][1],
                        {
                            "raw_psnr": iso_accum["RAW Bilateral"]["raw_psnr"][-1],
                            "srgb_psnr": iso_accum["RAW Bilateral"]["srgb_psnr"][-1],
                        },
                    ),
                    (
                        "RAW NLM",
                        trad_outputs["RAW NLM"][1],
                        {
                            "raw_psnr": iso_accum["RAW NLM"]["raw_psnr"][-1],
                            "srgb_psnr": iso_accum["RAW NLM"]["srgb_psnr"][-1],
                        },
                    ),
                    ("NAFNet-Lite (RAW)", ai_srgb_cache["NAFNet-Lite (RAW Only)"][0], ai_srgb_cache["NAFNet-Lite (RAW Only)"][1]),
                    ("NanoRAW-Net (Ours)", ai_srgb_cache["NanoRAW-Net (Ours, w=32)"][0], ai_srgb_cache["NanoRAW-Net (Ours, w=32)"][1]),
                ]

        results[iso_key] = {
            mn: {k: float(np.mean(v)) for k, v in d.items()} for mn, d in iso_accum.items()
        }
        print(
            f"[Eval {iso_key:11s}] NLM={results[iso_key]['RAW NLM']['raw_psnr']:.2f} | "
            f"NAFNet-Raw={results[iso_key]['NAFNet-Lite (RAW Only)']['raw_psnr']:.2f} | "
            f"NAFNet+Noise={results[iso_key]['NAFNet-Lite (+NoiseMap)']['raw_psnr']:.2f} | "
            f"NanoRAW-Net={results[iso_key]['NanoRAW-Net (Ours, w=32)']['raw_psnr']:.2f} | "
            f"NanoRAW-Tiny={results[iso_key]['NanoRAW-Tiny (Ours, w=24)']['raw_psnr']:.2f}"
        )

    # 4. 保存可视化图表与 Markdown 报告
    vis_png = bench_dir / "phase2_visual_compare.png"
    pareto_png = bench_dir / "phase2_pareto_curve.png"
    report_md = bench_dir / "phase2_ablation_report.md"

    save_visual_compare(vis_panels, vis_png)
    save_pareto_and_iso_curves(results, efficiency, pareto_png)

    md_lines = [
        "# Phase 2 轻量物理噪声感知 AI-ISP 消融实验报告",
        "",
        "- **训练集**：`DIV2K_valid_HR` 前 80 张 (`0801~0880`) + 本地 2000 张自然图（在线动态物理逆 ISP + 泊松-高斯噪声采样）",
        "- **严格隔离验证集**：`DIV2K_valid_HR` 后 20 张 (`0881~0900`，`512×512` 中心裁切)",
        f"- **推理设备**：`{torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}`",
        "",
        "## 1. High-ISO 主消融对照表 (RAW 域与 sRGB 域 + 模型效率)",
        "",
        "| 方法 | 物理噪声图 | 硬件友好 (去LN+Rep) | Params (K) | 1080P GFLOPs | FP32 / FP16 (ms) | RAW PSNR / SSIM | sRGB PSNR / SSIM |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    meta_flags = {
        "No Denoise": ("-", "-", "-", "-", "-"),
        "RAW Bilateral": ("-", "-", "-", "-", "-"),
        "RAW NLM": ("-", "-", "-", "-", "-"),
        "NAFNet-Lite (RAW Only)": ("❌", "❌ (含LayerNorm)", None, None, None),
        "NAFNet-Lite (+NoiseMap)": ("✅", "❌ (含LayerNorm)", None, None, None),
        "NanoRAW-Net (Ours, w=32)": ("✅", "✅ (去LN+RepConv)", None, None, None),
        "NanoRAW-Tiny (Ours, w=24)": ("✅", "✅ (去LN+RepConv)", None, None, None),
    }

    for mn in ["No Denoise", "RAW Bilateral", "RAW NLM"] + [d for _, d in EXP_SPECS]:
        r = results["high"][mn]
        nm_flag, hw_flag, p_s, g_s, l_s = meta_flags[mn]
        if mn in efficiency:
            e = efficiency[mn]
            p_s = f"{e['params_k']:.1f}"
            g_s = f"{e['gflops']:.2f}"
            l_s = f"{e['fp32_ms']:.2f} / {e['fp16_ms']:.2f}"
        md_lines.append(
            f"| {mn} | {nm_flag} | {hw_flag} | {p_s} | {g_s} | {l_s} | "
            f"**{r['raw_psnr']:.2f}** / {r['raw_ssim']:.4f} | **{r['srgb_psnr']:.2f}** / {r['srgb_ssim']:.4f} |"
        )

    md_lines.extend([
        "",
        "## 2. 跨 ISO 泛化能力对比（含训练外 OOD 极暗光场景，RAW PSNR / dB）",
        "",
        "| 方法 | Low ISO (shot=0.001) | Mid ISO (shot=0.004) | High ISO (shot=0.010) | **OOD Extreme (shot=0.018)** |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for mn in ["No Denoise", "RAW Bilateral", "RAW NLM"] + [d for _, d in EXP_SPECS]:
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
    for exp_name, disp in [("exp3_nanoraw_rep", "NanoRAW-Net (w=32)"), ("exp4_nanoraw_tiny", "NanoRAW-Tiny (w=24)")]:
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
        "- `benchmarks/phase2_visual_compare.png`",
        "- `benchmarks/phase2_pareto_curve.png`",
    ])

    report_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[Done] Phase 2 评测完成！报告已保存至: {report_md}")


if __name__ == "__main__":
    main()
