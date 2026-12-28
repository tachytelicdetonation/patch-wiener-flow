# Copyright (c) 2026 patch-wiener-flow contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
import time

import torch
import torch.nn as nn

from patch_wiener_flow.moments import (
    PatchCovarianceMoments,
    StreamingCovarianceEstimator,
)
from patch_wiener_flow.patchify import PatchAdapter
from patch_wiener_flow.preconditioner import (
    PatchWienerPreconditioner,
    PreconditionedFlowModel,
)
from patch_wiener_flow.synthetic import sample_grf_images


class _TinyDiTBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 4),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, shift2, scale2 = self.ada(cond).unsqueeze(1).chunk(4, dim=-1)
        h1 = self.norm1(x) * (1.0 + scale1) + shift1
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + attn_out
        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        return x + self.mlp(h2)


class _TinyDiTBackbone(nn.Module):
    def __init__(
        self,
        patch_dim: int,
        num_tokens: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        depth: int = 2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(patch_dim, hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, hidden_dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [_TinyDiTBlock(hidden_dim, num_heads) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, patch_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.hidden_dim = hidden_dim

    def _timestep_embedding(self, t: torch.Tensor) -> torch.Tensor:
        half = self.hidden_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / float(max(half - 1, 1))
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, z_in: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z_in) + self.pos_embed
        cond = self.time_mlp(self._timestep_embedding(t).to(dtype=h.dtype))
        for block in self.blocks:
            h = block(h, cond)
        return self.out_proj(self.final_norm(h))


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def benchmark_streaming_moments(
    adapter: PatchAdapter,
    n_images: int = 256,
    batch_size: int = 32,
) -> tuple[PatchCovarianceMoments, float, float]:
    images = sample_grf_images(
        n_images=n_images,
        channels=3,
        height=32,
        width=32,
        alpha=2.0,
        color_corr=0.85,
        seed=0,
    )
    est = StreamingCovarianceEstimator(dim=48, ridge_eps=1e-6, shrinkage="ledoit_wolf")
    t0 = time.perf_counter()
    for start in range(0, n_images, batch_size):
        tokens, _ = adapter.patchify(images[start : start + batch_size])
        est.update(tokens)
    moments = est.finalize(patch_shape=(4, 4), channels=3)
    elapsed_s = time.perf_counter() - t0
    patches_per_sec = float(moments.count) / max(elapsed_s, 1e-9)
    return moments, elapsed_s * 1000.0, patches_per_sec


def benchmark_modes_on_device(
    device: torch.device,
    moments: PatchCovarianceMoments,
    adapter: PatchAdapter,
    modes: tuple[str, ...],
    batch_size: int = 32,
    warmup_steps: int = 3,
    timed_steps: int = 6,
) -> list[dict[str, float | int | str]]:
    x_1 = sample_grf_images(
        n_images=batch_size,
        channels=3,
        height=32,
        width=32,
        alpha=2.0,
        color_corr=0.85,
        seed=42,
    ).to(device)
    gen = torch.Generator().manual_seed(43)
    x_0 = torch.randn(x_1.shape, generator=gen).to(device)
    t_eval = torch.rand(batch_size, generator=gen).to(device)

    results: list[dict[str, float | int | str]] = []
    baseline_ms: float | None = None
    baseline_step0: float | None = None

    for mode in modes:
        torch.manual_seed(7)
        backbone = _TinyDiTBackbone(patch_dim=48, num_tokens=64).to(device)
        precond = PatchWienerPreconditioner.from_moments(
            moments,
            mode=mode,
            adapter=adapter,
        ).to(device)
        model = PreconditionedFlowModel(backbone=backbone, preconditioner=precond)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        extra_params = sum(p.numel() for p in precond.parameters())

        with torch.no_grad():
            step0_loss = float(model.compute_loss(x_1, x_0=x_0, t=t_eval).item())

        for _ in range(warmup_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_loss(x_1, x_0=x_0, t=t_eval)
            loss.backward()
            optimizer.step()
        _sync(device)

        t0 = time.perf_counter()
        for _ in range(timed_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_loss(x_1, x_0=x_0, t=t_eval)
            loss.backward()
            optimizer.step()
        _sync(device)
        ms_per_step = (time.perf_counter() - t0) * 1000.0 / float(timed_steps)

        if baseline_ms is None:
            baseline_ms = ms_per_step
        if baseline_step0 is None:
            baseline_step0 = step0_loss

        overhead_pct = ((ms_per_step - baseline_ms) / max(baseline_ms, 1e-9)) * 100.0
        drop_pct = ((step0_loss - baseline_step0) / max(baseline_step0, 1e-9)) * 100.0
        results.append(
            {
                "mode": mode,
                "ms_per_step": ms_per_step,
                "overhead_pct": overhead_pct,
                "extra_params": extra_params,
                "step0_loss": step0_loss,
                "drop_pct": drop_pct,
            }
        )
    return results


def _print_table(device_label: str, rows: list[dict[str, float | int | str]]) -> None:
    print(f"\n=== Forward + Backward Microbenchmark ({device_label}, B=32, 3x32x32) ===")
    header = (
        f"{'Mode':<20} {'ms/step':>10} {'Overhead':>10} "
        f"{'Extra Params':>14} {'Step-0 Loss':>13} {'Step-0 Drop':>12}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        extra_str = f"+{int(row['extra_params'])}"
        print(
            f"{str(row['mode']):<20} "
            f"{float(row['ms_per_step']):>10.2f} "
            f"{float(row['overhead_pct']):>+9.2f}% "
            f"{extra_str:>14} "
            f"{float(row['step0_loss']):>13.5f} "
            f"{float(row['drop_pct']):>+11.2f}%"
        )


def main() -> None:
    adapter = PatchAdapter(layout="image2d", patch_size=4)
    moments, est_ms, patches_per_sec = benchmark_streaming_moments(adapter)
    print("=== Streaming Patch-Covariance Estimation (4x4x3, synthetic GRF) ===")
    print(
        f"Patches: {moments.count:,} | Elapsed: {est_ms:.2f} ms | "
        f"Throughput: {patches_per_sec:,.0f} patches/s | "
        f"Condition number: {moments.condition_number:,.1f}"
    )

    modes = ("none", "scalar_edm", "mallat_haar_3band", "dct_2d", "cov_wiener")
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for device in devices:
        rows = benchmark_modes_on_device(
            device=device,
            moments=moments,
            adapter=adapter,
            modes=modes,
        )
        _print_table(device.type.upper(), rows)


if __name__ == "__main__":
    main()
