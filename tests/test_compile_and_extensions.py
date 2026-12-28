# MIT License
# Copyright (c) 2026 patch-wiener-flow contributors

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from patch_wiener_flow import (
    PatchAdapter,
    PatchWienerPreconditioner,
    PreconditionedFlowModel,
    analytical_lmmse_mse,
    estimate_patch_moments,
    make_powerlaw_covariance,
    parseval_loss_gap,
    sample_grf_images,
)


class _ZeroHeadTokenBackbone(nn.Module):
    def __init__(self, dim: int, hidden: int = 32, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        self.class_embed = nn.Embedding(num_classes, dim)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(
        self,
        tokens: torch.Tensor,
        t: torch.Tensor,
        class_labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.net(tokens) + 0.0 * t.view(-1, 1, 1)
        if class_labels is not None:
            out = out + 0.0 * self.class_embed(class_labels).unsqueeze(1)
        return out


@pytest.mark.parametrize("mode", ["cov_wiener", "scalar_edm", "dct_2d", "pixel_wiener"])
def test_torch_compile_forward_and_backward_parity(mode: str) -> None:
    torch.manual_seed(0)
    images = sample_grf_images(n_images=16, channels=3, height=16, width=16, alpha=2.0, seed=3)
    adapter = PatchAdapter(layout="image2d", patch_size=4)
    moments = estimate_patch_moments(images, adapter=adapter, shrinkage="ledoit_wolf")

    backbone_eager = _ZeroHeadTokenBackbone(dim=moments.dim)
    backbone_comp = _ZeroHeadTokenBackbone(dim=moments.dim)
    backbone_comp.load_state_dict(backbone_eager.state_dict())

    precond_eager = PatchWienerPreconditioner.from_moments(moments, mode=mode, adapter=adapter)
    precond_comp = PatchWienerPreconditioner.from_moments(moments, mode=mode, adapter=adapter)

    eager_model = PreconditionedFlowModel(backbone_eager, precond_eager)
    compiled_model = torch.compile(PreconditionedFlowModel(backbone_comp, precond_comp), backend="eager")

    x_1 = images[:4]
    x_0 = torch.randn_like(x_1)
    t = torch.tensor([0.0, 0.25, 0.75, 1.0], dtype=torch.float32)
    labels = torch.tensor([0, 1, 2, 3])
    t_view = t.view(-1, 1, 1, 1)
    x_t = (1.0 - t_view) * x_0 + t_view * x_1

    pred_eager = eager_model(x_t, t, class_labels=labels)
    pred_comp = compiled_model(x_t, t, class_labels=labels)
    torch.testing.assert_close(pred_comp, pred_eager, atol=1e-5, rtol=1e-5)

    loss_eager = eager_model.compute_loss(x_1, x_0=x_0, t=t, class_labels=labels)
    loss_comp = compiled_model.compute_loss(x_1, x_0=x_0, t=t, class_labels=labels)
    torch.testing.assert_close(loss_comp, loss_eager, atol=1e-5, rtol=1e-5)

    loss_eager.backward()
    loss_comp.backward()
    for p_e, p_c in zip(backbone_eager.parameters(), backbone_comp.parameters()):
        assert p_e.grad is not None and p_c.grad is not None
        torch.testing.assert_close(p_c.grad, p_e.grad, atol=1e-5, rtol=1e-5)


def test_video3d_end_to_end_preconditioning_and_boundaries() -> None:
    torch.manual_seed(42)
    patch_shape = (2, 4, 8)
    channels = 3
    cov = make_powerlaw_covariance(patch_shape=patch_shape, channels=channels, alpha=2.0, target_kappa=10_000.0)
    rng = np.random.default_rng(7)
    eigvals, eigvecs = np.linalg.eigh(cov)
    sqrt_cov = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-8))) @ eigvecs.T

    adapter = PatchAdapter(layout="video3d", patch_size=patch_shape)
    videos = torch.randn(12, channels, 4, 8, 16)
    tokens, meta = adapter.patchify(videos)
    flat = tokens.reshape(-1, tokens.shape[-1]).double().numpy()
    correlated = (flat @ sqrt_cov.T).reshape(tokens.shape)
    videos_corr = adapter.unpatchify(torch.from_numpy(correlated.astype(np.float32)), meta)

    moments = estimate_patch_moments(videos_corr, adapter=adapter, shrinkage="ledoit_wolf")
    assert moments.patch_shape == patch_shape
    assert moments.channels == channels

    for mode in ("cov_wiener", "dct_2d", "scalar_edm", "none"):
        precond = PatchWienerPreconditioner.from_moments(moments, mode=mode, adapter=adapter)
        assert sum(p.numel() for p in precond.parameters()) == 0
        backbone = _ZeroHeadTokenBackbone(dim=moments.dim)
        model = PreconditionedFlowModel(backbone, precond)

        x_1 = videos_corr[:2]
        x_0 = torch.randn_like(x_1)
        t = torch.tensor([0.3, 0.7], dtype=torch.float32)
        t_view = t.view(-1, 1, 1, 1, 1)
        x_t = (1.0 - t_view) * x_0 + t_view * x_1
        pred_v = model(x_t, t)
        assert pred_v.shape == x_1.shape
        assert torch.isfinite(pred_v).all()

        gap = parseval_loss_gap(precond, x_t, t, pred_v, x_1 - x_0)
        assert gap["abs_gap"] < 1e-5

    precond_cov = PatchWienerPreconditioner.from_moments(moments, mode="cov_wiener", adapter=adapter)
    zero_backbone = lambda z_in, _t: torch.zeros_like(z_in)
    x_1 = videos_corr[:2]
    x_0 = torch.randn_like(x_1)
    mu_tokens = torch.from_numpy(moments.mean.astype(np.float32)).view(1, 1, -1)
    _, meta_2 = adapter.patchify(x_1)
    mu_vid = adapter.unpatchify(mu_tokens.expand(2, meta_2["grid"][0] * meta_2["grid"][1] * meta_2["grid"][2], -1), meta_2)

    pred_t0 = precond_cov(zero_backbone, x_0, torch.zeros(2))
    pred_t1 = precond_cov(zero_backbone, x_1, torch.ones(2))
    torch.testing.assert_close(pred_t0, mu_vid - x_0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pred_t1, x_1, atol=1e-5, rtol=1e-5)
    assert float(analytical_lmmse_mse(moments.sigmas, 1.0)) == pytest.approx(1.0, abs=1e-12)
