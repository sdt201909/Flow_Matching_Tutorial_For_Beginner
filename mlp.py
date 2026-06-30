import math

import torch
import torch.nn as nn


class FourierScalarEmbedding(nn.Module):
    """Fourier features for coordinates such as 2D toy positions."""

    def __init__(self, dim=64, max_freq=64.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("dim must be even")
        freqs = torch.exp(torch.linspace(math.log(1.0), math.log(max_freq), dim // 2))
        self.register_buffer("freqs", freqs)

    def forward(self, value):
        if value.ndim == 1:
            value = value[:, None]
        angles = 2 * math.pi * value[..., None] * self.freqs
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return emb.flatten(start_dim=1)


class SinusoidalScalarEmbedding(nn.Module):
    """Reference-style sinusoidal embedding for scalar conditions."""

    def __init__(self, dim=64, max_period=10000.0, scale=1.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("dim must be even")
        self.dim = dim
        self.scale = scale
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, value):
        if value.ndim == 2 and value.shape[-1] == 1:
            value = value.squeeze(-1)
        args = value[:, None].float() * self.scale * self.freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class ResidualMLPBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x):
        return x + self.net(x)


class ConditionedMLP(nn.Module):
    """Small residual MLP for 2D flow fields with scalar conditions."""

    def __init__(
        self,
        x_dim=2,
        out_dim=2,
        cond_dim=1,
        hidden=256,
        embed_dim=64,
        depth=6,
        max_freq=64.0,
        x_embed_dim=0,
        x_embed_scale=4.0,
        cond_scale=1.0,
        zero_init_output=False,
    ):
        super().__init__()
        self.cond_dim = cond_dim
        self.x_embed_scale = x_embed_scale
        self.scalar_embed = SinusoidalScalarEmbedding(embed_dim, scale=cond_scale)
        self.x_embed = FourierScalarEmbedding(x_embed_dim, max_freq=max_freq) if x_embed_dim > 0 else None
        x_features = x_dim + (x_dim * x_embed_dim if x_embed_dim > 0 else 0)
        in_dim = x_features + cond_dim * embed_dim
        layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
        layers += [ResidualMLPBlock(hidden) for _ in range(depth)]
        out = nn.Linear(hidden, out_dim)
        if zero_init_output:
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)
        layers += [nn.LayerNorm(hidden), nn.SiLU(), out]
        self.net = nn.Sequential(*layers)

    def forward(self, x, *conds):
        if len(conds) != self.cond_dim:
            raise ValueError(f"expected {self.cond_dim} conditions, got {len(conds)}")
        emb = [self.scalar_embed(cond) for cond in conds]
        x_features = [x]
        if self.x_embed is not None:
            x_features.append(self.x_embed(x / self.x_embed_scale))
        return self.net(torch.cat([*x_features, *emb], dim=-1))


class VelocityMLP(ConditionedMLP):
    """Backward-compatible 2D velocity MLP conditioned only on time t."""

    def __init__(self, x_dim=2, hidden=256, time_dim=64, depth=6, x_embed_dim=0):
        super().__init__(
            x_dim=x_dim,
            out_dim=x_dim,
            cond_dim=1,
            hidden=hidden,
            embed_dim=time_dim,
            depth=depth,
            x_embed_dim=x_embed_dim,
        )
