# Copyright (c) 2026 patch-wiener-flow contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from patch_wiener_flow.diagnostics import analytical_lmmse_mse, parseval_loss_gap
from patch_wiener_flow.moments import (
    PatchCovarianceMoments,
    estimate_patch_moments,
)
from patch_wiener_flow.patchify import PatchAdapter
from patch_wiener_flow.preconditioner import (
    SUPPORTED_MODES,
    PatchWienerPreconditioner,
    PreconditionedFlowModel,
)
from patch_wiener_flow.synthetic import (
    make_powerlaw_covariance,
    sample_grf_images,
    sample_grf_patches,
)


class _ZeroBackbone(nn.Module):
    def forward(self, z_in: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(z_in)


class _TinyTokenBackbone(nn.Module):
    def __init__(self, dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim + 1, hidden)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(hidden, dim)

    def forward(
        self,
        z_in: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if z_in.ndim == 2:
            t_feat = t.to(dtype=z_in.dtype).reshape(-1, 1)
            h = torch.cat([z_in, t_feat], dim=-1)
        else:
            t_feat = t.to(dtype=z_in.dtype).reshape(-1, 1, 1).expand(-1, z_in.shape[1], 1)
            h = torch.cat([z_in, t_feat], dim=-1)
        out = self.out_proj(self.act(self.in_proj(h)))
        if cond is not None:
            out = out + cond.to(dtype=out.dtype)
        return out


def _make_sample_moments(
    patch_shape: tuple[int, ...] = (4, 4),
    channels: int = 3,
    target_kappa: float | None = None,
    mean_offset: float = 0.25,
    seed: int = 19,
) -> PatchCovarianceMoments:
    cov = make_powerlaw_covariance(
        patch_shape=patch_shape,
        channels=channels,
        alpha=2.0,
        target_kappa=target_kappa,
        ridge_eps=1e-6,
    )
    dim = cov.shape[0]
    rng = np.random.default_rng(seed)
    mean = rng.normal(loc=mean_offset, scale=0.3, size=dim)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 1e-6)
    eigvecs = eigvecs[:, order]
    sigmas = np.sqrt(eigvals)
    return PatchCovarianceMoments(
        mean=mean,
        cov=cov,
        eigvals=eigvals,
        eigvecs=eigvecs,
        basis=eigvecs.T.copy(),
        sigmas=sigmas,
        scalar_sigma=float(np.sqrt(np.mean(eigvals))),
        count=4096,
        patch_shape=patch_shape,
        channels=channels,
        ridge_eps=1e-6,
        shrinkage_delta=0.0,
    )


def test_zero_trainable_params_and_buffers_all_modes() -> None:
    expected_modes = {
        "cov_wiener",
        "scalar_edm",
        "dct_2d",
        "mallat_haar_3band",
        "xpred_jit",
        "pixel_wiener",
        "input_only",
        "none",
    }
    assert set(SUPPORTED_MODES) == expected_modes

    moments = _make_sample_moments()
    adapter = PatchAdapter(layout="image2d", patch_size=4)

    for mode in SUPPORTED_MODES:
        precond = PatchWienerPreconditioner.from_moments(
            moments,
            mode=mode,
            adapter=adapter,
        )
        assert list(precond.parameters()) == []
        assert sum(p.numel() for p in precond.parameters()) == 0
        buffers = dict(precond.named_buffers())
        assert "basis" in buffers
        assert "sigmas" in buffers
        assert "patch_mean" in buffers
        assert buffers["basis"].shape == (48, 48)
        assert buffers["sigmas"].shape == (48,)
        assert buffers["patch_mean"].shape == (48,)


@pytest.mark.parametrize(
    "mode",
    ["cov_wiener", "scalar_edm", "dct_2d", "mallat_haar_3band", "pixel_wiener"],
)
def test_boundary_t0_t1_coeffs_and_zero_backbone_lmmse(mode: str) -> None:
    moments = _make_sample_moments(mean_offset=0.6, seed=29)
    adapter = PatchAdapter(layout="image2d", patch_size=4)
    precond = PatchWienerPreconditioner.from_moments(
        moments,
        mode=mode,
        adapter=adapter,
    )

    c_in, c_skip, c_out = precond.wiener_coeffs(torch.tensor([0.0, 1.0]))
    sigmas = precond.sigmas.float()

    torch.testing.assert_close(c_in[0, 0], torch.ones_like(sigmas), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(c_skip[0, 0], -torch.ones_like(sigmas), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(c_out[0, 0], sigmas, atol=1e-6, rtol=1e-6)

    torch.testing.assert_close(c_in[1, 0], 1.0 / sigmas, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(c_skip[1, 0], torch.ones_like(sigmas), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(c_out[1, 0], torch.ones_like(sigmas), atol=1e-6, rtol=1e-6)

    zero_backbone = _ZeroBackbone()
    x_1 = sample_grf_images(n_images=4, channels=3, height=16, width=16, seed=41)
    gen = torch.Generator().manual_seed(42)
    x_0 = torch.randn(x_1.shape, generator=gen)

    t0 = torch.zeros(4)
    pred_v_t0 = precond.forward(zero_backbone, x_0, t0)
    mean_tokens = precond.patch_mean.view(1, 1, -1).expand(4, 16, 48)
    _, meta = adapter.patchify(x_0)
    mean_img = adapter.unpatchify(mean_tokens, meta)
    expected_v_t0 = mean_img - x_0
    torch.testing.assert_close(pred_v_t0, expected_v_t0, atol=1e-5, rtol=1e-5)

    t1 = torch.ones(4)
    pred_v_t1 = precond.forward(zero_backbone, x_1, t1)
    torch.testing.assert_close(pred_v_t1, x_1, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "mode",
    ["cov_wiener", "dct_2d", "mallat_haar_3band", "scalar_edm"],
)
def test_parseval_isometry_all_orthonormal_modes(mode: str) -> None:
    images = sample_grf_images(n_images=8, channels=3, height=16, width=16, seed=13)
    adapter = PatchAdapter(layout="image2d", patch_size=4)
    moments = estimate_patch_moments(images, adapter=adapter, shrinkage="ledoit_wolf")
    precond = PatchWienerPreconditioner.from_moments(
        moments,
        mode=mode,
        adapter=adapter,
    )
    backbone = _TinyTokenBackbone(dim=48)
    gen = torch.Generator().manual_seed(17)
    x_0 = torch.randn(images.shape, generator=gen)
    t = torch.rand(images.shape[0], generator=gen)
    t_view = t.view(-1, 1, 1, 1)
    x_t = (1.0 - t_view) * x_0 + t_view * images
    target_v = images - x_0
    pred_v = precond.forward(backbone, x_t, t)

    gap = parseval_loss_gap(precond, x_t, t, pred_v, target_v)
    assert gap["abs_gap"] < 1e-6
    assert gap["rel_gap"] < 1e-6


def test_lmmse_mse_exact_second_moment() -> None:
    moments = _make_sample_moments(mean_offset=0.4, seed=61)
    precond = PatchWienerPreconditioner.from_moments(moments, mode="cov_wiener")
    zero_backbone = _ZeroBackbone()
    dim = moments.dim
    n_samples = 256

    rng = np.random.default_rng(62)
    raw = rng.standard_normal((n_samples, 2 * dim))
    raw -= raw.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(raw, mode="reduced")
    z_joint = q * np.sqrt(float(n_samples))
    z_1 = z_joint[:, :dim]
    z_0 = z_joint[:, dim:]

    x_1_np = moments.mean[None, :] + (z_1 * moments.sigmas[None, :]) @ moments.basis
    x_1 = torch.from_numpy(x_1_np.astype(np.float32)).unsqueeze(1)
    x_0 = torch.from_numpy(z_0.astype(np.float32)).unsqueeze(1)

    t_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    for t_val in t_values:
        t_vec = torch.full((n_samples,), t_val, dtype=torch.float32)
        loss = precond.compute_loss(zero_backbone, x_1, x_0=x_0, t=t_vec).item()
        expected = float(analytical_lmmse_mse(moments.sigmas, t_val))
        assert abs(loss - expected) < 1e-6


def test_lmmse_mse_monte_carlo() -> None:
    moments = _make_sample_moments(mean_offset=0.3, seed=71)
    precond = PatchWienerPreconditioner.from_moments(moments, mode="cov_wiener")
    zero_backbone = _ZeroBackbone()

    n_samples = 250_000
    x_1_np = sample_grf_patches(
        n_samples=n_samples,
        cov=moments.cov,
        mean=moments.mean,
        seed=72,
    )
    rng = np.random.default_rng(73)
    x_0_np = rng.standard_normal((n_samples, moments.dim))

    x_1 = torch.from_numpy(x_1_np.astype(np.float32)).unsqueeze(1)
    x_0 = torch.from_numpy(x_0_np.astype(np.float32)).unsqueeze(1)

    for t_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        t_vec = torch.full((n_samples,), t_val, dtype=torch.float32)
        mc_loss = precond.compute_loss(zero_backbone, x_1, x_0=x_0, t=t_vec).item()
        expected = float(analytical_lmmse_mse(moments.sigmas, t_val))
        assert abs(mc_loss - expected) < 1e-3


@pytest.mark.parametrize("mode", SUPPORTED_MODES)
def test_all_modes_from_moments_and_preset_and_grad_flow(mode: str) -> None:
    moments = _make_sample_moments(seed=81)
    adapter = PatchAdapter(layout="image2d", patch_size=4)
    x_1 = sample_grf_images(n_images=4, channels=3, height=16, width=16, seed=82)
    gen = torch.Generator().manual_seed(83)
    x_0 = torch.randn(x_1.shape, generator=gen)
    t = torch.tensor([0.1, 0.35, 0.65, 0.9], dtype=torch.float32)

    for precond in (
        PatchWienerPreconditioner.from_moments(moments, mode=mode, adapter=adapter),
        PatchWienerPreconditioner.from_preset(
            mode,
            patch_shape=(4, 4),
            channels=3,
            adapter=adapter,
        ),
    ):
        backbone = _TinyTokenBackbone(dim=48)
        model = PreconditionedFlowModel(backbone=backbone, preconditioner=precond)

        x_t = (1.0 - t.view(-1, 1, 1, 1)) * x_0 + t.view(-1, 1, 1, 1) * x_1
        pred_v = model(x_t, t)
        assert pred_v.shape == x_1.shape
        assert torch.isfinite(pred_v).all()

        loss = model.compute_loss(x_1, x_0=x_0, t=t)
        assert loss.ndim == 0
        assert torch.isfinite(loss)
        loss.backward()

        grad_norm = sum(
            float(p.grad.abs().sum().item())
            for p in backbone.parameters()
            if p.grad is not None
        )
        assert grad_norm > 0.0
        assert list(precond.parameters()) == []


def test_preset_aliases_and_tier_sigmas() -> None:
    alias_map = {
        "haar_3band": "mallat_haar_3band",
        "dct": "dct_2d",
        "scalar": "scalar_edm",
        "xpred": "xpred_jit",
    }
    for alias, expected_mode in alias_map.items():
        precond = PatchWienerPreconditioner.from_preset(
            alias,
            patch_shape=(4, 4),
            channels=3,
        )
        assert precond.mode == expected_mode
        assert precond.dim == 48

    tier_sigmas = [1.8, 0.4, 0.15]
    precond_haar = PatchWienerPreconditioner.from_preset(
        "mallat_haar_3band",
        patch_shape=(4, 4),
        channels=3,
        sigmas=tier_sigmas,
    )
    unique_vals = sorted({round(float(v), 4) for v in precond_haar.sigmas.tolist()})
    assert unique_vals == [0.15, 0.4, 1.8]

    full_sigmas = np.linspace(0.2, 1.2, 48, dtype=np.float64)
    precond_full = PatchWienerPreconditioner.from_preset(
        "dct_2d",
        patch_shape=(4, 4),
        channels=3,
        sigmas=full_sigmas,
    )
    torch.testing.assert_close(
        precond_full.sigmas,
        torch.from_numpy(full_sigmas.astype(np.float32)),
        atol=1e-6,
        rtol=1e-6,
    )


def test_token_2d_3d_video3d_and_kwargs_passthrough() -> None:
    moments_2d = _make_sample_moments(patch_shape=(4, 4), channels=3, seed=91)
    precond_tok = PatchWienerPreconditioner.from_moments(moments_2d, mode="cov_wiener")
    backbone = _TinyTokenBackbone(dim=48)
    model = PreconditionedFlowModel(backbone=backbone, preconditioner=precond_tok)

    gen = torch.Generator().manual_seed(92)
    x_2d = torch.randn(4, 48, generator=gen)
    t = torch.rand(4, generator=gen)
    cond_2d = torch.full((4, 48), 0.1)
    out_2d = model(x_2d, t, cond=cond_2d)
    assert out_2d.shape == (4, 48)
    assert torch.isfinite(out_2d).all()

    x_3d = torch.randn(4, 9, 48, generator=gen)
    cond_3d = torch.full((4, 9, 48), 0.1)
    out_3d = model(x_3d, t, cond=cond_3d)
    assert out_3d.shape == (4, 9, 48)
    assert torch.isfinite(out_3d).all()
    loss_3d = model.compute_loss(x_3d, cond=cond_3d)
    assert torch.isfinite(loss_3d)

    moments_vid = _make_sample_moments(patch_shape=(2, 4, 4), channels=2, seed=93)
    vid_adapter = PatchAdapter(layout="video3d", patch_size=(2, 4, 4))
    precond_vid = PatchWienerPreconditioner.from_moments(
        moments_vid,
        mode="cov_wiener",
        adapter=vid_adapter,
    )
    vid_backbone = _TinyTokenBackbone(dim=64)
    vid_model = PreconditionedFlowModel(backbone=vid_backbone, preconditioner=precond_vid)
    video = torch.randn(2, 2, 4, 8, 8, generator=gen)
    t_vid = torch.tensor([0.2, 0.8])
    pred_vid = vid_model(video, t_vid)
    assert pred_vid.shape == video.shape
    assert torch.isfinite(pred_vid).all()
    loss_vid = vid_model.compute_loss(video, t=t_vid)
    loss_vid.backward()
    assert torch.isfinite(loss_vid)


def test_preconditioner_validation_errors() -> None:
    with pytest.raises(ValueError):
        PatchWienerPreconditioner(basis=np.eye(8), sigmas=np.ones(8), mode="unknown")

    with pytest.raises(ValueError):
        PatchWienerPreconditioner(basis=2.0 * np.eye(8), sigmas=np.ones(8))

    with pytest.raises(ValueError):
        PatchWienerPreconditioner(basis=np.eye(8), sigmas=np.ones(8), ridge_eps=0.0)

    moments_no_shape = _make_sample_moments(seed=95)
    moments_no_shape.patch_shape = None
    with pytest.raises(ValueError):
        PatchWienerPreconditioner.from_moments(moments_no_shape, mode="dct_2d")
    with pytest.raises(ValueError):
        PatchWienerPreconditioner.from_moments(moments_no_shape, mode="mallat_haar_3band")

    precond_no_adapter = PatchWienerPreconditioner.from_moments(
        _make_sample_moments(seed=96),
        mode="cov_wiener",
    )
    with pytest.raises(ValueError):
        precond_no_adapter.precondition_input(torch.randn(2, 3, 16, 16), torch.rand(2))


def test_autocast_bf16_fp16_and_direct_fp16_ill_conditioned() -> None:
    moments = _make_sample_moments(
        patch_shape=(4, 4),
        channels=3,
        target_kappa=390_236.0,
        seed=105,
    )
    adapter = PatchAdapter(layout="image2d", patch_size=4)
    x_1_cpu = sample_grf_images(n_images=4, channels=3, height=16, width=16, seed=106)
    gen = torch.Generator().manual_seed(107)
    x_0_cpu = torch.randn(x_1_cpu.shape, generator=gen)
    t_cpu = torch.tensor([0.0, 0.25, 0.75, 1.0], dtype=torch.float32)

    for mode in ("cov_wiener", "scalar_edm", "dct_2d", "mallat_haar_3band", "xpred_jit", "pixel_wiener"):
        for dtype in (torch.bfloat16, torch.float16):
            precond = PatchWienerPreconditioner.from_moments(
                moments,
                mode=mode,
                adapter=adapter,
            )
            backbone = _TinyTokenBackbone(dim=48)
            model = PreconditionedFlowModel(backbone=backbone, preconditioner=precond)

            with torch.autocast(device_type="cpu", dtype=dtype):
                x_t = (1.0 - t_cpu.view(-1, 1, 1, 1)) * x_0_cpu + t_cpu.view(-1, 1, 1, 1) * x_1_cpu
                pred_v = model(x_t, t_cpu)
                loss = model.compute_loss(x_1_cpu, x_0=x_0_cpu, t=t_cpu)

            assert torch.isfinite(pred_v).all()
            assert torch.isfinite(loss)
            loss.backward()
            for param in backbone.parameters():
                assert param.grad is not None
                assert torch.isfinite(param.grad).all()

    precond_fp16 = PatchWienerPreconditioner.from_moments(
        moments,
        mode="cov_wiener",
        adapter=adapter,
    )
    backbone_fp16 = _TinyTokenBackbone(dim=48).to(dtype=torch.float16)
    x_t_fp16 = (
        (1.0 - t_cpu.view(-1, 1, 1, 1)) * x_0_cpu + t_cpu.view(-1, 1, 1, 1) * x_1_cpu
    ).to(dtype=torch.float16)
    model_in, state = precond_fp16.precondition_input(x_t_fp16, t_cpu)
    assert model_in.dtype == torch.float16
    assert torch.isfinite(model_in).all()
    raw_out = backbone_fp16(model_in, t_cpu)
    pred_v_fp16 = precond_fp16.reconstruct_velocity(raw_out, state)
    assert pred_v_fp16.dtype == torch.float16
    assert torch.isfinite(pred_v_fp16).all()
    pred_v_fp16.float().pow(2).mean().backward()
    for param in backbone_fp16.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        precond_mps = PatchWienerPreconditioner.from_moments(
            moments,
            mode="cov_wiener",
            adapter=adapter,
        ).to(device)
        backbone_mps = _TinyTokenBackbone(dim=48).to(device)
        model_mps = PreconditionedFlowModel(backbone=backbone_mps, preconditioner=precond_mps)
        x_1_mps = x_1_cpu.to(device)
        x_0_mps = x_0_cpu.to(device)
        t_mps = t_cpu.to(device)

        with torch.autocast(device_type="mps", dtype=torch.float16):
            loss_mps = model_mps.compute_loss(x_1_mps, x_0=x_0_mps, t=t_mps)
        assert torch.isfinite(loss_mps)
        loss_mps.backward()
        for param in backbone_mps.parameters():
            assert param.grad is not None
            assert torch.isfinite(param.grad).all()
