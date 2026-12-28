# MIT License
# Copyright (c) 2026 patch-wiener-flow contributors

from __future__ import annotations

import math
import time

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
    sample_grf_images,
)


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(t.dtype)


class TinyDiTBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))
        nn.init.zeros_(self.ada_ln[1].weight)
        nn.init.zeros_(self.ada_ln[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        bsz, seq_len, dim = h.shape
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + gate_msa[:, None, :] * self.proj(attn)
        h2 = self.norm2(x) * (1.0 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        return x + gate_mlp[:, None, :] * self.mlp(h2)


class TinyTokenDiT(nn.Module):
    def __init__(
        self,
        patch_dim: int = 48,
        num_tokens: int = 64,
        hidden_dim: int = 96,
        depth: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Linear(patch_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, hidden_dim) * 0.02)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList([TinyDiTBlock(hidden_dim, num_heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.head = nn.Linear(hidden_dim, patch_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cond = self.time_mlp(timestep_embedding(t, self.hidden_dim))
        h = self.in_proj(tokens) + self.pos_embed
        for block in self.blocks:
            h = block(h, cond)
        return self.head(self.final_norm(h))


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    device = select_device()
    print(f"Device: {device}")

    images = sample_grf_images(
        n_images=128,
        channels=3,
        height=32,
        width=32,
        alpha=2.0,
        color_corr=0.85,
        seed=42,
    )
    adapter = PatchAdapter(layout="image2d", patch_size=4)
    moments = estimate_patch_moments(images, adapter=adapter, shrinkage="ledoit_wolf")
    print(
        f"Estimated moments: dim={moments.dim}, count={moments.count}, "
        f"kappa={moments.condition_number:,.1f}, shrinkage_delta={moments.shrinkage_delta:.4f}"
    )

    x_1_eval = images[:32].to(device)
    g = torch.Generator().manual_seed(123)
    x_0_eval = torch.randn(x_1_eval.shape, generator=g).to(device)
    t_eval = torch.rand(x_1_eval.shape[0], generator=g).to(device)

    print("\nStep-0 initialization loss comparison (zero-initialized DiT head):")
    step0_losses: dict[str, float] = {}
    for mode in ("none", "scalar_edm", "cov_wiener"):
        torch.manual_seed(7)
        backbone = TinyTokenDiT(patch_dim=moments.dim, num_tokens=64).to(device)
        precond = PatchWienerPreconditioner.from_moments(moments, mode=mode, adapter=adapter).to(device)
        trainable_precond = sum(p.numel() for p in precond.parameters() if p.requires_grad)
        assert trainable_precond == 0, f"Expected 0 trainable params on preconditioner, got {trainable_precond}"
        model = PreconditionedFlowModel(backbone, precond)
        with torch.no_grad():
            loss_val = float(model.compute_loss(x_1_eval, x_0=x_0_eval, t=t_eval).item())
        step0_losses[mode] = loss_val
        print(f"  {mode:12s} | step-0 loss = {loss_val:.5f} | precond trainable params = {trainable_precond}")

    drop_pct = (1.0 - step0_losses["cov_wiener"] / step0_losses["none"]) * 100.0
    t_grid = torch.linspace(0.0, 1.0, 101).numpy()
    theo_cov = float(analytical_lmmse_mse(moments.sigmas, t_grid).mean())
    print(f"  -> cov_wiener vs none step-0 drop: -{drop_pct:.1f}% (analytical time-avg LMMSE = {theo_cov:.5f})")

    torch.manual_seed(7)
    backbone = TinyTokenDiT(patch_dim=moments.dim, num_tokens=64).to(device)
    precond = PatchWienerPreconditioner.from_moments(moments, mode="cov_wiener", adapter=adapter).to(device)
    model = PreconditionedFlowModel(backbone, precond)

    with torch.no_grad():
        t_view = t_eval.view(-1, 1, 1, 1)
        x_t_eval = (1.0 - t_view) * x_0_eval + t_view * x_1_eval
        pred_v_init = model(x_t_eval, t_eval)
        gap = parseval_loss_gap(precond, x_t_eval, t_eval, pred_v_init, x_1_eval - x_0_eval)
    print(f"\nParseval isometry check: abs_gap = {gap['abs_gap']:.2e}, rel_gap = {gap['rel_gap']:.2e}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    train_images = images.to(device)
    batch_size = 32
    num_steps = 15

    print(f"\nRunning {num_steps} AdamW training steps (cov_wiener, untouched Euclidean MSE):")
    losses: list[float] = []
    for step in range(1, num_steps + 1):
        start_idx = ((step - 1) * batch_size) % train_images.shape[0]
        batch = train_images[start_idx : start_idx + batch_size]
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss(batch)
        loss.backward()
        optimizer.step()
        val = float(loss.item())
        losses.append(val)
        if step in (1, 5, 10, num_steps):
            print(f"  step {step:2d}/{num_steps} | loss = {val:.5f}")

    with torch.no_grad():
        final_eval_loss = float(model.compute_loss(x_1_eval, x_0=x_0_eval, t=t_eval).item())
        pred_v_trained = model(x_t_eval, t_eval)
        assert pred_v_trained.shape == x_t_eval.shape
        assert torch.isfinite(pred_v_trained).all()

    elapsed = time.perf_counter() - t0
    print(
        f"\nEval loss: {step0_losses['cov_wiener']:.5f} -> {final_eval_loss:.5f} | "
        f"output shape = {tuple(pred_v_trained.shape)} | elapsed = {elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
