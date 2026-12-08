"""NanoRAW-Net 轻量化 RAW 域 AI-ISP 网络与重参数化模块。

支持消融开关配置:
- use_noise_map: True 时输入为 8 通道 [noisy_4ch, noise_map_4ch]，False 时仅输入 4 通道 noisy_4ch
- hw_friendly: True 时移除芯片不友好的 LayerNorm2d，并将空间卷积升级为可无损融合的 RepConv3x3
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """标准 2D 通道层归一化 (用于 NAFNet-Lite 基线对比)。"""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    """无非线性函数门控单元，将通道均分为两半做逐元素乘，对端侧量化极其友好。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SCA(nn.Module):
    """简化通道注意力 (Simplified Channel Attention)。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class HwChannelAttn(nn.Module):
    """有界硬件友好通道注意力：输出经 Sigmoid 缩放至 (0, 2)，彻底杜绝无 Norm 时的特征尺度漂移。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.act(self.fc(self.pool(x)))
        return x * (2.0 * gate)


class NoiseFiLM(nn.Module):
    """轻量多尺度噪声条件仿射调制 (Scale + Shift)，零初始化保证训练初态恒等映射。"""

    def __init__(self, in_noise_ch: int, feat_ch: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_noise_ch, feat_ch * 2, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat: torch.Tensor, noise_feat: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(noise_feat).chunk(2, dim=1)
        scale = 1.0 + torch.clamp(gamma, -0.5, 0.5)
        return feat * scale + beta


class RepConv3x3(nn.Module):
    """可重参数化 3x3 卷积块：训练态为 (3x3 + 1x1 + Identity) 多分支，部署态等价融合为单 3x3 卷积。"""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        groups: int = 1,
        deploy: bool = False,
        use_identity: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.groups = groups
        self.deploy = deploy
        self.has_identity = use_identity and (in_ch == out_ch) and (in_ch % groups == 0)

        if deploy:
            self.fused_conv = nn.Conv2d(
                in_ch, out_ch, kernel_size=3, padding=1, groups=groups, bias=True
            )
        else:
            self.conv3x3 = nn.Conv2d(
                in_ch, out_ch, kernel_size=3, padding=1, groups=groups, bias=True
            )
            self.conv1x1 = nn.Conv2d(
                in_ch, out_ch, kernel_size=1, padding=0, groups=groups, bias=True
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.fused_conv(x)
        out = self.conv3x3(x) + self.conv1x1(x)
        if self.has_identity:
            out = out + x
        return out

    def switch_to_deploy(self) -> None:
        """将多分支权重与偏置在数学上无损融合为单一 3x3 Conv2d。"""
        if self.deploy:
            return

        w3 = self.conv3x3.weight.data.clone()
        b3 = self.conv3x3.bias.data.clone()

        w1 = F.pad(self.conv1x1.weight.data, [1, 1, 1, 1])
        b1 = self.conv1x1.bias.data.clone()

        w_fused = w3 + w1
        b_fused = b3 + b1

        if self.has_identity:
            w_id = torch.zeros_like(w3)
            input_dim = self.in_ch // self.groups
            for i in range(self.in_ch):
                w_id[i, i % input_dim, 1, 1] = 1.0
            w_fused = w_fused + w_id

        fused = nn.Conv2d(
            self.in_ch,
            self.out_ch,
            kernel_size=3,
            padding=1,
            groups=self.groups,
            bias=True,
        ).to(w3.device, dtype=w3.dtype)
        fused.weight.data.copy_(w_fused)
        fused.bias.data.copy_(b_fused)

        self.fused_conv = fused
        del self.conv3x3
        del self.conv1x1
        self.deploy = True


class NAFBlockLite(nn.Module):
    """基线 NAFNet 轻量构建块（保留 LayerNorm2d 与标准 DWConv）。"""

    def __init__(self, c: int) -> None:
        super().__init__()
        dw_ch = c * 2
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = SimpleGate()
        self.sca = SCA(c)
        self.conv3 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, c * 2, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(c, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class NanoRAWBlock(nn.Module):
    """面向芯片部署的改进构建块：稠密 RepConv3x3 残差块 + LeakyReLU(0.1) + 有界通道注意力。"""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.rep1 = RepConv3x3(c, c, groups=1, use_identity=True)
        self.act1 = nn.LeakyReLU(0.1)
        # 块外已有 inp + x 残差跳连，末层 rep2 关闭内部 identity 避免未训练特征幅值指数放大
        self.rep2 = RepConv3x3(c, c, groups=1, use_identity=False)
        self.attn = HwChannelAttn(c)
        with torch.no_grad():
            self.rep2.conv3x3.weight.mul_(0.2)
            self.rep2.conv1x1.weight.mul_(0.2)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.rep1(inp))
        x = self.attn(self.rep2(x))
        return inp + x


class NanoRAWLiteBlock(nn.Module):
    """高能效重参数化残差块：RepConv3x3 + LeakyReLU(0.1) + Conv1x1 + 有界通道注意力（FLOPs 降至 55%）。"""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.rep1 = RepConv3x3(c, c, groups=1, use_identity=True)
        self.act1 = nn.LeakyReLU(0.1)
        self.conv2 = nn.Conv2d(c, c, kernel_size=1, bias=True)
        self.attn = HwChannelAttn(c)
        with torch.no_grad():
            self.conv2.weight.mul_(0.2)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.rep1(inp))
        x = self.attn(self.conv2(x))
        return inp + x


class NanoRAWNet(nn.Module):
    """3 级编解码轻量 RAW 降噪网络（残差输出加回带噪 RGGB 4 通道）。"""

    def __init__(
        self,
        use_noise_map: bool = True,
        hw_friendly: bool = True,
        width: int = 32,
        enc_blocks: Tuple[int, int] = (2, 2),
        mid_blocks: int = 2,
        dec_blocks: Tuple[int, int] = (2, 2),
    ) -> None:
        super().__init__()
        self.use_noise_map = use_noise_map
        self.hw_friendly = hw_friendly
        self.width = width
        self.in_ch = 8 if use_noise_map else 4

        block_cls = NanoRAWBlock if hw_friendly else NAFBlockLite
        if hw_friendly:
            self.intro = RepConv3x3(self.in_ch, width, groups=1)
        else:
            self.intro = nn.Conv2d(self.in_ch, width, kernel_size=3, padding=1, bias=True)

        # 编码器阶段 1 & 2
        self.enc1 = nn.Sequential(*[block_cls(width) for _ in range(enc_blocks[0])])
        self.down1 = nn.Conv2d(width, width * 2, kernel_size=2, stride=2, bias=True)

        self.enc2 = nn.Sequential(*[block_cls(width * 2) for _ in range(enc_blocks[1])])
        self.down2 = nn.Conv2d(width * 2, width * 4, kernel_size=2, stride=2, bias=True)

        # 瓶颈层
        self.middle = nn.Sequential(*[block_cls(width * 4) for _ in range(mid_blocks)])

        # 解码器阶段 2 & 1
        self.up2 = nn.Sequential(
            nn.Conv2d(width * 4, width * 8, kernel_size=1, bias=False),
            nn.PixelShuffle(2),
        )
        self.dec2 = nn.Sequential(*[block_cls(width * 2) for _ in range(dec_blocks[1])])

        self.up1 = nn.Sequential(
            nn.Conv2d(width * 2, width * 4, kernel_size=1, bias=False),
            nn.PixelShuffle(2),
        )
        self.dec1 = nn.Sequential(*[block_cls(width) for _ in range(dec_blocks[0])])

        self.ending = nn.Conv2d(width, 4, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向推理。x 形状为 (B, 4 or 8, H, W)，其中前 4 通道固定为带噪 RGGB。"""
        _, _, h, w = x.shape
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_in = x

        if self.hw_friendly:
            eps = 1e-4
            sqrt_eps = 0.01
            noisy_lin = torch.clamp(x_in[:, :4], min=0.0)
            z_noisy = torch.sqrt(noisy_lin + eps) - sqrt_eps
            if self.use_noise_map:
                feat_in = torch.cat([z_noisy, x_in[:, 4:] * 5.0], dim=1)
            else:
                feat_in = z_noisy
            feat = self.intro(feat_in)
        else:
            noisy_base = x_in[:, :4]
            feat = self.intro(x_in)

        e1 = self.enc1(feat)
        d1 = self.down1(e1)

        e2 = self.enc2(d1)
        d2 = self.down2(e2)

        mid = self.middle(d2)

        u2 = self.up2(mid) + e2
        out2 = self.dec2(u2)

        u1 = self.up1(out2) + e1
        out1 = self.dec1(u1)

        if self.hw_friendly:
            z_out = torch.clamp(z_noisy + self.ending(out1), min=0.0)
            z_shift = z_out + 0.01
            out = z_shift * z_shift - 1e-4
        else:
            out = noisy_base + self.ending(out1)

        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
        return out

    def switch_to_deploy(self) -> None:
        """递归将网络中所有 RepConv3x3 切换为部署融合态。"""
        for m in self.modules():
            if isinstance(m, RepConv3x3):
                m.switch_to_deploy()


class NanoRAWNetV2(nn.Module):
    """4 级硬件友好 U-Net AI-ISP：精确物理 VST 变换 + 多尺度 Noise-FiLM + 稠密 RepConv3x3。"""

    def __init__(
        self,
        use_noise_map: bool = True,
        use_film: bool = True,
        channels: Tuple[int, int, int, int] = (24, 48, 72, 96),
        enc_blocks: Tuple[int, int, int] = (1, 1, 1),
        mid_blocks: int = 2,
        dec_blocks: Tuple[int, int, int] = (1, 1, 1),
        block_type: str = "dense",
    ) -> None:
        super().__init__()
        self.use_noise_map = use_noise_map
        self.use_film = use_noise_map and use_film
        self.channels = channels
        self.block_type = block_type
        self.in_ch = 8 if use_noise_map else 4
        c1, c2, c3, c4 = channels
        blk_cls = NanoRAWLiteBlock if block_type == "lite" else NanoRAWBlock

        self.intro = RepConv3x3(self.in_ch, c1, groups=1)

        # 编码器 3 个阶段 (总下采样倍率 8)
        self.enc1 = nn.Sequential(*[blk_cls(c1) for _ in range(enc_blocks[0])])
        self.down1 = nn.Conv2d(c1, c2, kernel_size=2, stride=2, bias=True)

        self.enc2 = nn.Sequential(*[blk_cls(c2) for _ in range(enc_blocks[1])])
        self.down2 = nn.Conv2d(c2, c3, kernel_size=2, stride=2, bias=True)

        self.enc3 = nn.Sequential(*[blk_cls(c3) for _ in range(enc_blocks[2])])
        self.down3 = nn.Conv2d(c3, c4, kernel_size=2, stride=2, bias=True)

        # 瓶颈层
        self.middle = nn.Sequential(*[blk_cls(c4) for _ in range(mid_blocks)])

        # 解码器 3 个阶段
        self.up3 = nn.Sequential(
            nn.Conv2d(c4, c3 * 4, kernel_size=1, bias=False),
            nn.PixelShuffle(2),
        )
        self.dec3 = nn.Sequential(*[blk_cls(c3) for _ in range(dec_blocks[2])])

        self.up2 = nn.Sequential(
            nn.Conv2d(c3, c2 * 4, kernel_size=1, bias=False),
            nn.PixelShuffle(2),
        )
        self.dec2 = nn.Sequential(*[blk_cls(c2) for _ in range(dec_blocks[1])])

        self.up1 = nn.Sequential(
            nn.Conv2d(c2, c1 * 4, kernel_size=1, bias=False),
            nn.PixelShuffle(2),
        )
        self.dec1 = nn.Sequential(*[blk_cls(c1) for _ in range(dec_blocks[0])])

        if self.use_film:
            self.film_mid = NoiseFiLM(4, c4)
            self.film_d3 = NoiseFiLM(4, c3)
            self.film_d2 = NoiseFiLM(4, c2)
            self.film_d1 = NoiseFiLM(4, c1)

        self.ending = nn.Conv2d(c1, 4, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向推理。x 形状为 (B, 4 or 8, H, W)，前 4 通道为线性带噪 RGGB，后 4 通道为噪声标准差图。"""
        _, _, h, w = x.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_in = x

        # 1. 精确物理 VST 方差稳定变换及其一阶误差传播噪声图
        noisy_lin = torch.clamp(x_in[:, :4], min=0.0)
        denom = torch.sqrt(noisy_lin + 1e-4)
        z_noisy = denom - 0.01

        if self.use_noise_map:
            sigma_z = torch.clamp(x_in[:, 4:] / (2.0 * denom), 0.0, 2.0)
            feat_in = torch.cat([z_noisy, sigma_z], dim=1)
        else:
            sigma_z = None
            feat_in = z_noisy

        # 2. 4 级编解码特征提取
        feat = self.intro(feat_in)
        e1 = self.enc1(feat)
        d1 = self.down1(e1)

        e2 = self.enc2(d1)
        d2 = self.down2(e2)

        e3 = self.enc3(d2)
        d3 = self.down3(e3)

        if self.use_film and sigma_z is not None:
            s2 = F.avg_pool2d(sigma_z, kernel_size=2, stride=2)
            s4 = F.avg_pool2d(s2, kernel_size=2, stride=2)
            s8 = F.avg_pool2d(s4, kernel_size=2, stride=2)
            d3 = self.film_mid(d3, s8)
        else:
            s2 = s4 = None

        mid = self.middle(d3)

        u3 = self.up3(mid) + e3
        if self.use_film and s4 is not None:
            u3 = self.film_d3(u3, s4)
        out3 = self.dec3(u3)

        u2 = self.up2(out3) + e2
        if self.use_film and s2 is not None:
            u2 = self.film_d2(u2, s2)
        out2 = self.dec2(u2)

        u1 = self.up1(out2) + e1
        if self.use_film and sigma_z is not None:
            u1 = self.film_d1(u1, sigma_z)
        out1 = self.dec1(u1)

        # 3. VST 残差预测与解析逆变换还原线性 RAW
        z_out = torch.clamp(z_noisy + self.ending(out1), min=0.0)
        z_shift = z_out + 0.01
        out = z_shift * z_shift - 1e-4

        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
        return out

    def switch_to_deploy(self) -> None:
        """递归将网络中所有 RepConv3x3 切换为部署融合态。"""
        for m in self.modules():
            if isinstance(m, RepConv3x3):
                m.switch_to_deploy()


def count_parameters(model: nn.Module) -> int:
    """统计模型可学习参数总数。"""
    return sum(p.numel() for p in model.parameters())


def estimate_macs(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 8, 540, 960),
    device: torch.device = torch.device("cpu"),
) -> Tuple[float, float]:
    """通过前向 Hook 精确统计全部 Conv2d 的 MACs 与 FLOPs (返回 GMACs, GFLOPs)。"""
    total_macs = 0
    handles = []

    def _conv_hook(mod: nn.Conv2d, _inp, out: torch.Tensor) -> None:
        nonlocal total_macs
        b, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        c_in_per_group = mod.in_channels // mod.groups
        macs = b * h_out * w_out * c_out * c_in_per_group * k_h * k_w
        total_macs += int(macs)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(_conv_hook))

    was_training = model.training
    model.eval()
    dummy = torch.zeros(*input_shape, device=device, dtype=torch.float32)
    with torch.no_grad():
        _ = model(dummy)

    for h in handles:
        h.remove()
    if was_training:
        model.train()

    gmacs = total_macs / 1e9
    gflops = 2.0 * gmacs
    return gmacs, gflops
