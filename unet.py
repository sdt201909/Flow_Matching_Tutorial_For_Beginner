import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels, max_groups=8):
    groups = min(max_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class SinusoidalScalarEmbedding(nn.Module):
    """Sinusoidal embedding for scalar conditions such as t, r, and dt_base."""

    def __init__(self, dim=128, max_period=10000, scale=1.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        self.scale = scale

    def forward(self, value):
        if value.ndim == 2:
            value = value.squeeze(-1)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=value.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = value[:, None].float() * self.scale * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class TimeBlock(nn.Module):
    """Residual conv block with FiLM modulation from the condition embedding."""

    def __init__(self, in_ch, out_ch, emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(out_ch), out_ch)
        self.emb_proj = nn.Linear(emb_dim, 4 * out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def _modulate(self, h, scale, shift):
        return h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]

    def forward(self, x, emb):
        scale1, shift1, scale2, shift2 = self.emb_proj(emb).chunk(4, dim=1)
        h = self.conv1(x)
        h = self.norm1(h)
        h = self._modulate(h, scale1, shift1)
        h = F.silu(h)
        h = self.conv2(h)
        h = self.norm2(h)
        h = self._modulate(h, scale2, shift2)
        h = F.silu(h)
        return (h + self.skip(x)) / math.sqrt(2.0)


class SmallUNet(nn.Module):
    """Condition-aware UNet for MNIST-sized images.

    The one-step MNIST experiments are substantially harder than multi-step Flow
    Matching, so this network uses two resolution levels and optional label
    conditioning while remaining small enough for local MacBook runs.
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        base=32,
        emb_dim=128,
        cond_dim=1,
        cond_scale=1.0,
        zero_init_output=False,
        num_classes=None,
    ):
        super().__init__()
        self.cond_dim = cond_dim
        self.num_classes = num_classes
        self.scalar_embed = SinusoidalScalarEmbedding(emb_dim, scale=cond_scale)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim * emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.label_embed = nn.Embedding(num_classes, emb_dim) if num_classes is not None else None
        self.label_mlp = (
            nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, emb_dim))
            if num_classes is not None
            else None
        )

        self.in_conv = nn.Conv2d(in_channels, base, kernel_size=3, padding=1)
        self.down1 = TimeBlock(base, base, emb_dim)
        self.downsample1 = nn.Conv2d(base, base * 2, kernel_size=4, stride=2, padding=1)
        self.down2 = TimeBlock(base * 2, base * 2, emb_dim)
        self.downsample2 = nn.Conv2d(base * 2, base * 4, kernel_size=4, stride=2, padding=1)
        self.mid1 = TimeBlock(base * 4, base * 4, emb_dim)
        self.mid2 = TimeBlock(base * 4, base * 4, emb_dim)
        self.upsample2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=4, stride=2, padding=1)
        self.up2 = TimeBlock(base * 4, base * 2, emb_dim)
        self.upsample1 = nn.ConvTranspose2d(base * 2, base, kernel_size=4, stride=2, padding=1)
        self.up1 = TimeBlock(base * 2, base, emb_dim)

        out_conv = nn.Conv2d(base, out_channels, kernel_size=3, padding=1)
        if zero_init_output:
            nn.init.zeros_(out_conv.weight)
            nn.init.zeros_(out_conv.bias)
        self.out = nn.Sequential(
            nn.GroupNorm(_group_count(base), base),
            nn.SiLU(),
            out_conv,
        )

    def forward(self, x, *conds, labels=None):
        if len(conds) != self.cond_dim:
            raise ValueError(f"expected {self.cond_dim} conditions, got {len(conds)}")
        cond_emb = torch.cat([self.scalar_embed(cond) for cond in conds], dim=-1)
        emb = self.cond_mlp(cond_emb)
        if self.label_embed is not None:
            if labels is None:
                raise ValueError("labels must be provided when num_classes is set")
            emb = emb + self.label_mlp(self.label_embed(labels.long()))

        h0 = self.in_conv(x)
        h1 = self.down1(h0, emb)
        h2 = self.downsample1(h1)
        h2 = self.down2(h2, emb)
        h3 = self.downsample2(h2)
        h3 = self.mid1(h3, emb)
        h3 = self.mid2(h3, emb)
        h = self.upsample2(h3)
        h = self.up2(torch.cat([h, h2], dim=1), emb)
        h = self.upsample1(h)
        h = self.up1(torch.cat([h, h1], dim=1), emb)
        return self.out(h)


class SmallUNetVelocity(SmallUNet):
    """Backward-compatible one-time-condition UNet used by the first tutorial."""

    def __init__(self, base=32, emb_dim=128):
        super().__init__(
            in_channels=1,
            out_channels=1,
            base=base,
            emb_dim=emb_dim,
            cond_dim=1,
            cond_scale=1000.0,
        )
