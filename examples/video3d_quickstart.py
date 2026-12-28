# MIT License
# Copyright (c) 2026 patch-wiener-flow contributors

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from patch_wiener_flow import (
    PatchAdapter,
    PatchWienerPreconditioner,
    PreconditionedFlowModel,
    analytical_lmmse_mse,
    estimate_patch_moments,
    parseval_loss_gap,
)


def sample_synthetic_grf_videos(
    n_videos: int,
    channels: int = 3,
    frames: int = 4,
    height: int = 16,
    width: int = 16,
    alpha: float = 2.2,
    temporal_corr: float = 0.9,
    color_corr: float = 0.85,
    seed: int = 0,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    ft = np.fft.fftfreq(frames)[:, None, None] * frames
    fy = np.fft.fftfreq(height)[None, :, None] * height
    fx = np.fft.rfftfreq(width)[None, None, :] * width
    freq_sq = (ft / max(1.0 - temporal_corr, 0.1)) ** 2 + fy**2 + fx**2
    amp = (1.0 + freq_sq) ** (-0.25 * alpha)
    amp[0, 0, 0] = 0.0

    white = rng.standard_normal((n_videos, channels, frames, height, width))
    spec = np.fft.rfftn(white, axes=(-3, -2, -1)) * amp[None, None, :, :, :]
    videos = np.fft.irfftn(spec, s=(frames, height, width), axes=(-3, -2, -1))

    if channels > 1:
        c_mat = (1.0 - color_corr) * np.eye(channels) + color_corr * np.ones((channels, channels))
        eigvals, eigvecs = np.linalg.eigh(c_mat)
        c_sqrt = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-8))) @ eigvecs.T
        videos = np.einsum("ij,njthw->nithw", c_sqrt, videos)

    std = float(np.std(videos))
    if std > 0.0:
        videos = videos * (0.5 / std)
    return torch.from_numpy(videos.astype(np.float32))


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1))
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(t.dtype)


class TinyVideoDiT(nn.Module):
    def __init__(self, patch_dim: int, num_tokens: int, hidden_dim: int = 96, num_heads: int = 4) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.in_proj = nn.Linear(patch_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, hidden_dim) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.head = nn.Linear(hidden_dim, patch_dim)
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cond = self.time_mlp(timestep_embedding(t, self.hidden_dim))
        s1, sc1, g1, s2, sc2, g2 = self.ada(cond).chunk(6, dim=-1)
        x = self.in_proj(tokens) + self.pos_embed
        h = self.norm1(x) * (1.0 + sc1[:, None, :]) + s1[:, None, :]
        bsz, seq_len, dim = h.shape
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + g1[:, None, :] * self.proj(attn)
        h2 = self.norm2(x) * (1.0 + sc2[:, None, :]) + s2[:, None, :]
        x = x + g2[:, None, :] * self.mlp(h2)
        return self.head(self.final_norm(x))


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(0)
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Device: {device}")

    videos = sample_synthetic_grf_videos(n_videos=64, channels=3, frames=4, height=16, width=16, seed=7)
    adapter = PatchAdapter(layout="video3d", patch_size=(2, 4, 4))
    moments = estimate_patch_moments(videos, adapter=adapter, shrinkage="ledoit_wolf")
    num_tokens = (4 // 2) * (16 // 4) * (16 // 4)
    print(
        f"3D patch moments: dim={moments.dim}, tokens={num_tokens}, count={moments.count}, "
        f"kappa={moments.condition_number:,.1f}, shrinkage_delta={moments.shrinkage_delta:.4f}"
    )

    x_1 = videos[:16].to(device)
    gen = torch.Generator().manual_seed(99)
    x_0 = torch.randn(x_1.shape, generator=gen).to(device)
    t = torch.rand(x_1.shape[0], generator=gen).to(device)

    step0: dict[str, float] = {}
    for mode in ("none", "scalar_edm", "dct_2d", "cov_wiener"):
        torch.manual_seed(11)
        backbone = TinyVideoDiT(patch_dim=moments.dim, num_tokens=num_tokens).to(device)
        precond = PatchWienerPreconditioner.from_moments(moments, mode=mode, adapter=adapter).to(device)
        assert sum(p.numel() for p in precond.parameters()) == 0
        model = PreconditionedFlowModel(backbone, precond)
        with torch.no_grad():
            step0[mode] = float(model.compute_loss(x_1, x_0=x_0, t=t).item())
        print(f"  {mode:12s} | step-0 loss = {step0[mode]:.5f}")

    drop_pct = (1.0 - step0["cov_wiener"] / step0["none"]) * 100.0
    theo = float(analytical_lmmse_mse(moments.sigmas, np.linspace(0.0, 1.0, 101)).mean())
    print(f"  -> cov_wiener vs none step-0 drop: -{drop_pct:.1f}% (analytical LMMSE = {theo:.5f})")

    torch.manual_seed(11)
    backbone = TinyVideoDiT(patch_dim=moments.dim, num_tokens=num_tokens).to(device)
    precond = PatchWienerPreconditioner.from_moments(moments, mode="cov_wiener", adapter=adapter).to(device)
    model = PreconditionedFlowModel(backbone, precond)

    t_view = t.view(-1, 1, 1, 1, 1)
    x_t = (1.0 - t_view) * x_0 + t_view * x_1
    with torch.no_grad():
        gap = parseval_loss_gap(precond, x_t, t, model(x_t, t), x_1 - x_0)
    print(f"Parseval gap (video3d): abs_gap = {gap['abs_gap']:.2e}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    train_videos = videos.to(device)
    for step in range(1, 11):
        start = ((step - 1) * 16) % train_videos.shape[0]
        batch = train_videos[start : start + 16]
        opt.zero_grad(set_to_none=True)
        loss = model.compute_loss(batch)
        loss.backward()
        opt.step()

    with torch.no_grad():
        final_loss = float(model.compute_loss(x_1, x_0=x_0, t=t).item())
        pred = model(x_t, t)
        assert pred.shape == x_1.shape and torch.isfinite(pred).all()
    print(
        f"Eval loss: {step0['cov_wiener']:.5f} -> {final_loss:.5f} | "
        f"shape={tuple(pred.shape)} | elapsed={time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
