"""基于直通估计器 (STE) 的 INT8 伪量化感知训练 (QAT) 模块。

支持：
- FakeQuantWeightPerChannel: 权重 Per-Channel 对称 INT8 量化 ([-127, 127])
- FakeQuantActPerTensor: 激活 Per-Tensor 非对称 UINT8 量化 ([0, 255])，带分位数裁切与 EMA 统计
- QATConv2d / prepare_qat_model / convert_qat_to_float: 便捷包裹与无损恢复标准 Conv2d 导出 ONNX
"""

import copy
from typing import Iterable, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    """直通估计器 (Straight-Through Estimator): 前向四舍五入，反向梯度直通为 1。"""
    return x + (torch.round(x) - x).detach()


class FakeQuantWeightPerChannel(nn.Module):
    """权重 Per-Channel 对称 INT8 伪量化（对齐 ONNX Runtime QDQ Per-Channel 权重格式）。"""

    def __init__(self, num_channels: int, num_bits: int = 8) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.qmax = (1 << (num_bits - 1)) - 1  # 127

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        scale = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / float(self.qmax)
        w_scaled = w / scale
        w_q = torch.clamp(_ste_round(w_scaled), -self.qmax, self.qmax) * scale
        return w_q


class FakeQuantActPerTensor(nn.Module):
    """激活 Per-Tensor 非对称 UINT8 伪量化（带 0.1%~99.9% 分位数抑制极端噪点离群值）。"""

    def __init__(self, num_bits: int = 8, momentum: float = 0.05) -> None:
        super().__init__()
        self.qmax = (1 << num_bits) - 1  # 255
        self.momentum = float(momentum)
        self.register_buffer("running_min", torch.tensor(0.0))
        self.register_buffer("running_max", torch.tensor(1.0))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                flat = x.detach().reshape(-1)
                # 对大张量按等距步长采样至最多 65536 个点，避免 torch.quantile 元素上限限制与耗时
                if flat.numel() > 65536:
                    step = max(1, flat.numel() // 65536)
                    flat_sub = flat[::step]
                else:
                    flat_sub = flat
                cur_min = torch.quantile(flat_sub.float(), 0.001)
                cur_max = torch.quantile(flat_sub.float(), 0.999)
                if int(self.initialized.item()) == 0:
                    self.running_min.copy_(cur_min)
                    self.running_max.copy_(cur_max)
                    self.initialized.fill_(1)
                else:
                    self.running_min.mul_(1.0 - self.momentum).add_(cur_min * self.momentum)
                    self.running_max.mul_(1.0 - self.momentum).add_(cur_max * self.momentum)

        min_v = torch.min(self.running_min, torch.zeros_like(self.running_min))
        max_v = torch.max(self.running_max, torch.zeros_like(self.running_max))
        scale = (max_v - min_v).clamp(min=1e-6) / float(self.qmax)
        zp = torch.clamp(torch.round(-min_v / scale), 0.0, float(self.qmax))

        x_scaled = x / scale + zp
        x_q = (torch.clamp(_ste_round(x_scaled), 0.0, float(self.qmax)) - zp) * scale
        return x_q


class QATConv2d(nn.Module):
    """封装标准 Conv2d 的伪量化卷积层，训练后可无损还原为标准 nn.Conv2d。"""

    def __init__(
        self,
        conv: nn.Conv2d,
        quantize_act: bool = True,
        quantize_weight: bool = True,
    ) -> None:
        super().__init__()
        self.conv = copy.deepcopy(conv)
        self.act_fq: Optional[FakeQuantActPerTensor] = FakeQuantActPerTensor() if quantize_act else None
        self.weight_fq: Optional[FakeQuantWeightPerChannel] = (
            FakeQuantWeightPerChannel(conv.out_channels) if quantize_weight else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.act_fq(x) if self.act_fq is not None else x
        w_in = self.weight_fq(self.conv.weight) if self.weight_fq is not None else self.conv.weight
        return F.conv2d(
            x_in,
            w_in,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )

    def to_float_conv(self) -> nn.Conv2d:
        """提取微调后的权重与偏置，还原为纯净的标准 nn.Conv2d。"""
        out_conv = nn.Conv2d(
            in_channels=self.conv.in_channels,
            out_channels=self.conv.out_channels,
            kernel_size=self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
            bias=(self.conv.bias is not None),
            padding_mode=self.conv.padding_mode,
        ).to(self.conv.weight.device, dtype=self.conv.weight.dtype)
        with torch.no_grad():
            out_conv.weight.copy_(self.conv.weight)
            if self.conv.bias is not None and out_conv.bias is not None:
                out_conv.bias.copy_(self.conv.bias)
        return out_conv


def _is_excluded(full_name: str, exclude_patterns: Iterable[str]) -> bool:
    for pat in exclude_patterns:
        if pat and (full_name == pat or pat in full_name):
            return True
    return False


def prepare_qat_model(
    model: nn.Module,
    exclude_names: Optional[Iterable[str]] = None,
) -> Tuple[nn.Module, List[str]]:
    """将模型中不在排除列表内的 nn.Conv2d 替换为 QATConv2d，返回 (模型, 被量化层名列表)。"""
    excludes = list(exclude_names or [])
    targets = []

    for full_name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            if _is_excluded(full_name, excludes):
                continue
            parent_name, _, attr = full_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            targets.append((parent, attr, full_name, mod))

    quantized_names: List[str] = []
    for parent, attr, full_name, conv_mod in targets:
        setattr(parent, attr, QATConv2d(conv_mod, quantize_act=True, quantize_weight=True))
        quantized_names.append(full_name)

    return model, quantized_names


def convert_qat_to_float(model: nn.Module) -> nn.Module:
    """将全部 QATConv2d 还原为标准 nn.Conv2d，便于无缝导出干净 ONNX。"""
    targets = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, QATConv2d):
            parent_name, _, attr = full_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            targets.append((parent, attr, mod))

    for parent, attr, qat_mod in targets:
        setattr(parent, attr, qat_mod.to_float_conv())
    return model
