"""Phase 2 轻量化 AI-ISP 训练脚本（支持 AMP 混合精度、多卡独立消融实验）。"""

import argparse
import json
import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.raw_dataset import RAWTrainDataset, RAWValDataset, DIV2KPatchTrainDataset
from data.unprocess import unpack_rggb
from models import NanoRAWNet, NanoRAWNetV2, count_parameters
from traditional_isp.metrics_3a import compute_psnr_ssim


class CharbonnierEdgeLoss(nn.Module):
    """Charbonnier 像素损失 + 4 通道水平/垂直一阶梯度 L1 边缘损失。"""

    def __init__(self, eps: float = 1e-3, edge_weight: float = 0.05) -> None:
        super().__init__()
        self.eps_sq = eps * eps
        self.edge_weight = edge_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        charb = torch.mean(torch.sqrt(diff * diff + self.eps_sq))
        if self.edge_weight <= 0.0:
            return charb

        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
        edge_l1 = 0.5 * (torch.mean(torch.abs(dx_p - dx_t)) + torch.mean(torch.abs(dy_p - dy_t)))
        return charb + self.edge_weight * edge_l1


def set_seed(seed: int = 2026) -> None:
    """固定随机种子以保证各组消融实验初始化与学习率调度一致。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_ds: RAWValDataset,
    use_noise_map: bool,
    device: torch.device,
) -> Dict[str, float]:
    """在严格隔离的 20 张验证集上评估 RAW 域平均 PSNR 与 SSIM。"""
    model.eval()
    psnrs: List[float] = []
    ssims: List[float] = []
    for i in range(len(val_ds)):
        item = val_ds[i]
        noisy = item["noisy"].unsqueeze(0).to(device)
        if use_noise_map:
            nmap = item["noise_map"].unsqueeze(0).to(device)
            x_in = torch.cat([noisy, nmap], dim=1)
        else:
            x_in = noisy

        pred = torch.clamp(model(x_in), 0.0, 1.0)[0].cpu().numpy()
        pred_raw = unpack_rggb(pred)
        m = compute_psnr_ssim(pred_raw, item["clean_raw_01"])
        psnrs.append(m["psnr"])
        ssims.append(m["ssim"])

    return {
        "val_psnr": float(np.mean(psnrs)),
        "val_ssim": float(np.mean(ssims)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NanoRAW-ISP Phase 2 消融训练")
    parser.add_argument("--exp_name", type=str, required=True, help="实验名称")
    parser.add_argument("--arch", type=str, default="v1", choices=["v1", "v2"], help="网络架构版本")
    parser.add_argument("--block_type", type=str, default="dense", choices=["dense", "lite"], help="v2 残差块类型")
    parser.add_argument("--dual_vst_loss", action="store_true", help="启用 Linear + VST 双域联合监督损失")
    parser.add_argument("--use_noise_map", action="store_true", help="是否拼接 4 通道物理噪声图")
    parser.add_argument("--use_film", action="store_true", help="v2 架构是否启用多尺度 Noise-FiLM")
    parser.add_argument("--hw_friendly", action="store_true", help="v1 是否移除 LayerNorm 并使用 RepConv")
    parser.add_argument("--width", type=int, default=32, help="基础通道宽度")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="批大小")
    parser.add_argument("--lr", type=float, default=1.2e-3, help="初始学习率")
    parser.add_argument("--use_div2k_patches", action="store_true", help="是否使用纯 2K DIV2K 9600 Patch 缓存")
    parser.add_argument("--samples_per_epoch", type=int, default=3200, help="使用 DIV2K Patch 缓存时每轮采样数")
    parser.add_argument("--div2k_repeat", type=int, default=15, help="DIV2K 前80张每轮重复采样次数")
    parser.add_argument("--max_extra", type=int, default=1200, help="额外自然图最大采样张数")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader 进程数")
    parser.add_argument(
        "--save_dir",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints"),
        help="权重保存根目录",
    )
    args = parser.parse_args()

    # 限制单进程 PyTorch CPU 线程数，防止 4 卡并行训练时进程间 CPU 竞争
    torch.set_num_threads(2)
    set_seed(2026)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(args.save_dir) / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[{args.exp_name}] 启动训练 | arch={args.arch} | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}) "
        f"| use_noise_map={args.use_noise_map} | use_film={args.use_film} | hw_friendly={args.hw_friendly} | width={args.width}"
    )

    if args.use_div2k_patches:
        train_ds = DIV2KPatchTrainDataset(samples_per_epoch=args.samples_per_epoch)
    else:
        train_ds = RAWTrainDataset(
            patch_size=256,
            div2k_repeat=args.div2k_repeat,
            max_extra=args.max_extra,
            seed=2026,
        )
    val_ds = RAWValDataset(crop_size=512, iso_level="high", seed=42)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    if args.arch == "v2":
        if args.block_type == "lite":
            channels = (24, 48, 80, 128)
            enc_blocks = (1, 2, 2)
            mid_blocks = 4
            dec_blocks = (1, 2, 2)
        else:
            channels = (24, 48, 72, 96)
            enc_blocks = (1, 1, 1)
            mid_blocks = 2
            dec_blocks = (1, 1, 1)
        model = NanoRAWNetV2(
            use_noise_map=args.use_noise_map,
            use_film=args.use_film,
            channels=channels,
            enc_blocks=enc_blocks,
            mid_blocks=mid_blocks,
            dec_blocks=dec_blocks,
            block_type=args.block_type,
        ).to(device)
        ckpt_cfg = {
            "arch": "v2",
            "block_type": args.block_type,
            "use_noise_map": args.use_noise_map,
            "use_film": args.use_film,
            "hw_friendly": True,
            "channels": list(channels),
            "enc_blocks": list(enc_blocks),
            "mid_blocks": mid_blocks,
            "dec_blocks": list(dec_blocks),
        }
    else:
        enc_blocks = (1, 2) if args.hw_friendly else (2, 2)
        mid_blocks = 1 if args.hw_friendly else 2
        dec_blocks = (1, 2) if args.hw_friendly else (2, 2)
        model = NanoRAWNet(
            use_noise_map=args.use_noise_map,
            hw_friendly=args.hw_friendly,
            width=args.width,
            enc_blocks=enc_blocks,
            mid_blocks=mid_blocks,
            dec_blocks=dec_blocks,
        ).to(device)
        ckpt_cfg = {
            "arch": "v1",
            "use_noise_map": args.use_noise_map,
            "hw_friendly": args.hw_friendly,
            "width": args.width,
            "enc_blocks": list(enc_blocks),
            "mid_blocks": mid_blocks,
            "dec_blocks": list(dec_blocks),
        }

    n_params = count_parameters(model)
    print(f"[{args.exp_name}] 模型参数量: {n_params / 1e3:.2f} K | 训练样本/轮: {len(train_ds)} | 验证样本: {len(val_ds)}")

    criterion = CharbonnierEdgeLoss(eps=1e-3, edge_weight=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_psnr = -1.0
    history: List[Dict] = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        running_loss = 0.0
        n_steps = 0

        for batch in train_loader:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            if args.use_noise_map:
                nmap = batch["noise_map"].to(device, non_blocking=True)
                x_in = torch.cat([noisy, nmap], dim=1)
            else:
                x_in = noisy

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                pred = model(x_in)
                loss = criterion(pred, clean)
                if args.dual_vst_loss:
                    z_pred = torch.sqrt(torch.clamp(pred.float(), min=0.0) + 1e-4) - 0.01
                    z_clean = torch.sqrt(torch.clamp(clean.float(), min=0.0) + 1e-4) - 0.01
                    diff_z = z_pred - z_clean
                    vst_loss = torch.mean(torch.sqrt(diff_z * diff_z + 1e-6))
                    loss = loss + 0.5 * vst_loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"[{args.exp_name}] Epoch {epoch} 出现非有限 Loss: {loss.item()}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        avg_loss = running_loss / max(n_steps, 1)
        lr_now = float(optimizer.param_groups[0]["lr"])
        ep_sec = time.time() - ep_t0

        record = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "lr": lr_now,
            "epoch_sec": round(ep_sec, 2),
        }

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_m = evaluate_val(model, val_ds, args.use_noise_map, device)
            record.update(val_m)
            is_best = val_m["val_psnr"] > best_psnr
            if is_best:
                best_psnr = val_m["val_psnr"]
                torch.save(
                    {
                        "exp_name": args.exp_name,
                        "config": ckpt_cfg,
                        "epoch": epoch,
                        "best_psnr": best_psnr,
                        "val_ssim": val_m["val_ssim"],
                        "n_params": n_params,
                        "model_state_dict": model.state_dict(),
                    },
                    exp_dir / "best.pth",
                )
            print(
                f"[{args.exp_name}] Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.5f} | "
                f"val_psnr={val_m['val_psnr']:.2f} dB | val_ssim={val_m['val_ssim']:.4f} | "
                f"best={best_psnr:.2f} dB | {ep_sec:.1f}s"
            )
        else:
            print(f"[{args.exp_name}] Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.5f} | lr={lr_now:.2e} | {ep_sec:.1f}s")

        history.append(record)

    total_min = (time.time() - t_start) / 60.0
    with open(exp_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "exp_name": args.exp_name,
                "best_psnr": best_psnr,
                "total_minutes": round(total_min, 2),
                "history": history,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[{args.exp_name}] 训练结束！耗时 {total_min:.2f} min，最优验证 RAW PSNR: {best_psnr:.2f} dB")


if __name__ == "__main__":
    main()
