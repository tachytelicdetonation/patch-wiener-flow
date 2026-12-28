# MIT License
# Copyright (c) 2026 patch-wiener-flow contributors

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn

from patch_wiener_flow import (
    PatchAdapter,
    PatchWienerPreconditioner,
    PreconditionedFlowModel,
    estimate_patch_moments,
    sample_grf_images,
)


class MockDiffusersDiT2D(nn.Module):
    def __init__(self, in_channels: int = 3, patch_size: int = 4, hidden_dim: int = 64, num_classes: int = 10) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.time_proj = nn.Linear(1, hidden_dim)
        self.class_embed = nn.Embedding(num_classes, hidden_dim)
        self.block = nn.Sequential(nn.GELU(), nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1), nn.GELU())
        self.out_proj = nn.ConvTranspose2d(hidden_dim, in_channels, kernel_size=patch_size, stride=patch_size)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        class_labels: torch.Tensor | None = None,
        return_dict: bool = True,
    ) -> SimpleNamespace | tuple[torch.Tensor]:
        h = self.patch_embed(hidden_states)
        cond = self.time_proj(timestep.float().view(-1, 1))
        if class_labels is not None:
            cond = cond + self.class_embed(class_labels)
        h = h + cond[:, :, None, None]
        sample = self.out_proj(self.block(h))
        if return_dict:
            return SimpleNamespace(sample=sample)
        return (sample,)


class DiffusersBackboneAdapter(nn.Module):
    def __init__(
        self,
        diffusers_model: nn.Module,
        adapter: PatchAdapter,
        spatial_shape: tuple[int, int, int],
        timestep_scale: float = 1000.0,
    ) -> None:
        super().__init__()
        self.diffusers_model = diffusers_model
        self.adapter = adapter
        self.spatial_shape = spatial_shape
        self.timestep_scale = timestep_scale

    def forward(self, tokens: torch.Tensor, t: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        bsz = tokens.shape[0]
        channels, height, width = self.spatial_shape
        ph, pw = self.adapter.patch_size
        meta = {
            "layout": "image2d",
            "shape": (bsz, channels, height, width),
            "grid": (height // ph, width // pw),
            "patch_size": (ph, pw),
            "channels": channels,
        }
        image_in = self.adapter.unpatchify(tokens, meta)
        out = self.diffusers_model(
            hidden_states=image_in,
            timestep=t * self.timestep_scale,
            return_dict=False,
            **kwargs,
        )
        sample = out[0] if isinstance(out, tuple) else out.sample
        out_tokens, _ = self.adapter.patchify(sample)
        return out_tokens


def main() -> None:
    torch.manual_seed(0)
    images = sample_grf_images(n_images=64, channels=3, height=32, width=32, alpha=2.0, seed=12)
    labels = torch.randint(0, 10, (16,))

    adapter = PatchAdapter(layout="image2d", patch_size=4)
    moments = estimate_patch_moments(images, adapter=adapter, shrinkage="ledoit_wolf")

    for mode in ("pixel_wiener", "cov_wiener"):
        torch.manual_seed(5)
        raw_dit = MockDiffusersDiT2D(in_channels=3, patch_size=4, hidden_dim=64, num_classes=10)
        wrapped_backbone = DiffusersBackboneAdapter(raw_dit, adapter=adapter, spatial_shape=(3, 32, 32))
        precond = PatchWienerPreconditioner.from_moments(moments, mode=mode, adapter=adapter)
        assert sum(p.numel() for p in precond.parameters()) == 0
        flow_model = PreconditionedFlowModel(wrapped_backbone, precond)

        batch = images[:16]
        loss = flow_model.compute_loss(batch, class_labels=labels)
        loss.backward()
        grad_norm = float(
            sum(p.grad.detach().float().pow(2).sum().item() for p in raw_dit.parameters() if p.grad is not None) ** 0.5
        )
        t = torch.linspace(0.0, 1.0, 16)
        pred_v = flow_model(batch, t, class_labels=labels)
        assert pred_v.shape == batch.shape and torch.isfinite(pred_v).all()
        print(
            f"mode={mode:12s} | loss={float(loss.item()):.5f} | grad_norm={grad_norm:.5f} | "
            f"precond_params={sum(p.numel() for p in precond.parameters())} | out_shape={tuple(pred_v.shape)}"
        )


if __name__ == "__main__":
    main()
