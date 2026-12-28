# Copyright (c) 2026 patch-wiener-flow contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import torch
import torch.nn as nn

from patch_wiener_flow.diagnostics import (
    measure_jacobian_conditioning,
    mode_gradient_weights,
)
from patch_wiener_flow.moments import PatchCovarianceMoments
from patch_wiener_flow.preconditioner import PatchWienerPreconditioner
from patch_wiener_flow.synthetic import (
    SyntheticGRFConfig,
    make_powerlaw_covariance,
    sample_grf_images,
    sample_grf_patches,
)


def _moments_from_cov(
    cov: np.ndarray,
    patch_shape: tuple[int, ...] = (4, 4),
    channels: int = 3,
    ridge_eps: float = 1e-6,
) -> PatchCovarianceMoments:
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], ridge_eps)
    eigvecs = eigvecs[:, order]
    sigmas = np.sqrt(eigvals)
    return PatchCovarianceMoments(
        mean=np.zeros(cov.shape[0], dtype=np.float64),
        cov=cov,
        eigvals=eigvals,
        eigvecs=eigvecs,
        basis=eigvecs.T.copy(),
        sigmas=sigmas,
        scalar_sigma=float(np.sqrt(np.mean(eigvals))),
        count=1024,
        patch_shape=patch_shape,
        channels=channels,
        ridge_eps=ridge_eps,
        shrinkage_delta=0.0,
    )


def test_synthetic_grf_config_defaults_and_frozen() -> None:
    cfg = SyntheticGRFConfig()
    assert cfg.patch_shape == (4, 4)
    assert cfg.channels == 3
    assert cfg.alpha == 2.0
    assert cfg.target_kappa is None
    assert cfg.color_corr == 0.85
    assert cfg.ridge_eps == 1e-6
    assert cfg.seed == 0
    with pytest.raises(FrozenInstanceError):
        cfg.alpha = 3.0  # type: ignore[misc]


def test_make_powerlaw_covariance_target_kappa_390236() -> None:
    target_kappa = 390_236.0
    ridge_eps = 1e-6
    cov = make_powerlaw_covariance(
        patch_shape=(4, 4),
        channels=3,
        alpha=2.0,
        target_kappa=target_kappa,
        color_corr=0.85,
        ridge_eps=ridge_eps,
    )
    assert cov.shape == (48, 48)
    assert cov.dtype == np.float64
    assert np.max(np.abs(cov - cov.T)) < 1e-12

    eigvals = np.linalg.eigvalsh(cov)
    assert float(eigvals[0]) >= ridge_eps * (1.0 - 1e-9)
    kappa = float(eigvals[-1] / eigvals[0])
    assert abs(kappa - target_kappa) / target_kappa < 1e-4


def test_make_powerlaw_covariance_shapes_and_validation() -> None:
    cov_int = make_powerlaw_covariance(patch_shape=4, channels=3)
    cov_tuple = make_powerlaw_covariance(patch_shape=(4, 4), channels=3)
    np.testing.assert_allclose(cov_int, cov_tuple, atol=1e-14)

    cov_3d = make_powerlaw_covariance(patch_shape=(2, 2, 4), channels=2, target_kappa=500.0)
    assert cov_3d.shape == (32, 32)
    eigs_3d = np.linalg.eigvalsh(cov_3d)
    assert abs((eigs_3d[-1] / eigs_3d[0]) - 500.0) / 500.0 < 1e-4

    with pytest.raises(ValueError):
        make_powerlaw_covariance(patch_shape=(4, 4), channels=3, target_kappa=0.5)


def test_mode_gradient_weights_explosion_and_suppression() -> None:
    cov = make_powerlaw_covariance(
        patch_shape=(4, 4),
        channels=3,
        alpha=2.0,
        target_kappa=390_236.0,
        ridge_eps=1e-6,
    )
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    sigmas = np.sqrt(eigvals)

    w_eq_t0 = mode_gradient_weights(sigmas, 0.0, equalized_loss=True)
    w_mse_t0 = mode_gradient_weights(sigmas, 0.0, equalized_loss=False)

    assert w_eq_t0.shape == (48,)
    assert w_mse_t0.shape == (48,)
    assert float(w_eq_t0.max() / w_eq_t0.min()) > 1e5
    assert float(w_mse_t0[-1]) < 1e-4 * float(w_mse_t0[0])
    np.testing.assert_allclose(w_eq_t0 * w_mse_t0, 1.0, rtol=1e-6, atol=1e-6)

    t_grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    w_eq_grid = mode_gradient_weights(sigmas, t_grid, equalized_loss=True)
    w_mse_grid = mode_gradient_weights(sigmas, t_grid, equalized_loss=False)
    assert w_eq_grid.shape == (5, 48)
    assert w_mse_grid.shape == (5, 48)
    np.testing.assert_allclose(w_mse_grid[-1], 1.0, atol=1e-12)
    np.testing.assert_allclose(w_eq_grid[-1], 1.0, atol=1e-12)
    assert np.all(w_mse_grid <= 1.0 + eigvals[0] + 1e-12)


def test_equalized_loss_backward_gradient_explosion() -> None:
    cov = make_powerlaw_covariance(
        patch_shape=(4, 4),
        channels=3,
        alpha=2.0,
        target_kappa=390_236.0,
        ridge_eps=1e-6,
    )
    moments = _moments_from_cov(cov)
    precond = PatchWienerPreconditioner.from_moments(moments, mode="cov_wiener")

    class _LinearTokenBackbone(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.proj = nn.Linear(dim, dim, bias=False)

        def forward(self, z_in: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return self.proj(z_in)

    torch.manual_seed(123)
    backbone_mse = _LinearTokenBackbone(dim=48)
    backbone_eq = _LinearTokenBackbone(dim=48)
    backbone_eq.load_state_dict(backbone_mse.state_dict())

    x_1_np = sample_grf_patches(n_samples=64, cov=cov, seed=124)
    x_1 = torch.from_numpy(x_1_np.astype(np.float32)).unsqueeze(1)
    gen = torch.Generator().manual_seed(125)
    x_0 = torch.randn(x_1.shape, generator=gen)
    t_zero = torch.zeros(64, dtype=torch.float32)

    loss_mse = precond.compute_loss(
        backbone_mse,
        x_1,
        x_0=x_0,
        t=t_zero,
        equalized_loss=False,
    )
    loss_mse.backward()

    loss_eq = precond.compute_loss(
        backbone_eq,
        x_1,
        x_0=x_0,
        t=t_zero,
        equalized_loss=True,
    )
    loss_eq.backward()

    assert backbone_mse.proj.weight.grad is not None
    assert backbone_eq.proj.weight.grad is not None
    grad_mse_rows = backbone_mse.proj.weight.grad.norm(dim=1)
    grad_eq_rows = backbone_eq.proj.weight.grad.norm(dim=1)

    ratio_per_mode = grad_eq_rows / grad_mse_rows.clamp(min=1e-30)
    expected_ratio = 1.0 / (precond.sigmas.float().pow(2))
    torch.testing.assert_close(ratio_per_mode, expected_ratio, rtol=2e-2, atol=1e-2)
    assert float(ratio_per_mode[-1] / ratio_per_mode[0]) > 1e5
    assert float(grad_mse_rows[-1]) < 1e-4 * float(grad_mse_rows[0])

    grad_mse_clean = backbone_mse.proj.weight.grad.detach().clone()
    grad_eq_clean = backbone_eq.proj.weight.grad.detach().clone()

    x_1_noisy = x_1 + 0.1 * torch.randn(x_1.shape, generator=gen)
    backbone_mse.zero_grad()
    backbone_eq.zero_grad()
    precond.compute_loss(
        backbone_mse,
        x_1_noisy,
        x_0=x_0,
        t=t_zero,
        equalized_loss=False,
    ).backward()
    precond.compute_loss(
        backbone_eq,
        x_1_noisy,
        x_0=x_0,
        t=t_zero,
        equalized_loss=True,
    ).backward()
    total_grad_mse = float(backbone_mse.proj.weight.grad.norm().item())
    total_grad_eq = float(backbone_eq.proj.weight.grad.norm().item())
    assert total_grad_eq > 5.0 * total_grad_mse
    delta_grad_mse = float((backbone_mse.proj.weight.grad - grad_mse_clean).norm().item())
    delta_grad_eq = float((backbone_eq.proj.weight.grad - grad_eq_clean).norm().item())
    assert delta_grad_eq > 50.0 * delta_grad_mse
    noisy_tail_ratio = float(
        backbone_eq.proj.weight.grad[-1].norm().item()
        / max(backbone_mse.proj.weight.grad[-1].norm().item(), 1e-30)
    )
    assert noisy_tail_ratio > 1e4


def test_measure_jacobian_conditioning_cov_vs_scalar_vs_none() -> None:
    target_kappa = 390_236.0
    cov = make_powerlaw_covariance(
        patch_shape=(4, 4),
        channels=3,
        alpha=2.0,
        target_kappa=target_kappa,
        ridge_eps=1e-6,
    )
    moments = _moments_from_cov(cov)
    t_grid = np.linspace(0.0, 1.0, 11)

    pre_cov = PatchWienerPreconditioner.from_moments(moments, mode="cov_wiener")
    res_cov = measure_jacobian_conditioning(pre_cov, moments.sigmas, t_grid)
    assert set(res_cov.keys()) == {
        "t_grid",
        "raw_condition_number",
        "preconditioned_condition_number",
        "reduction_ratio",
    }
    np.testing.assert_allclose(res_cov["t_grid"], t_grid, atol=1e-12)
    assert abs(res_cov["raw_condition_number"][-1] - target_kappa) / target_kappa < 1e-3
    np.testing.assert_allclose(
        res_cov["preconditioned_condition_number"],
        np.ones_like(t_grid),
        atol=1e-5,
    )
    assert abs(res_cov["reduction_ratio"][-1] - target_kappa) / target_kappa < 1e-3

    pre_scalar = PatchWienerPreconditioner.from_moments(moments, mode="scalar_edm")
    res_scalar = measure_jacobian_conditioning(pre_scalar, moments.sigmas, t_grid)
    np.testing.assert_allclose(
        res_scalar["preconditioned_condition_number"],
        res_scalar["raw_condition_number"],
        rtol=1e-5,
    )
    np.testing.assert_allclose(res_scalar["reduction_ratio"], np.ones_like(t_grid), atol=1e-5)

    pre_none = PatchWienerPreconditioner.from_moments(moments, mode="none")
    res_none = measure_jacobian_conditioning(pre_none, moments.sigmas, t_grid)
    np.testing.assert_allclose(res_none["reduction_ratio"], np.ones_like(t_grid), atol=1e-12)


def test_sample_grf_patches_and_images_properties() -> None:
    cov = make_powerlaw_covariance(patch_shape=(2, 2), channels=2, alpha=1.8)
    mean = np.linspace(-0.2, 0.2, 8)
    p1 = sample_grf_patches(n_samples=512, cov=cov, mean=mean, seed=9)
    p2 = sample_grf_patches(n_samples=512, cov=cov, mean=mean, seed=9)
    p3 = sample_grf_patches(n_samples=512, cov=cov, mean=mean, seed=10)
    assert p1.shape == (512, 8)
    assert p1.dtype == np.float64
    np.testing.assert_array_equal(p1, p2)
    assert not np.array_equal(p1, p3)

    imgs_a = sample_grf_images(
        n_images=8,
        channels=3,
        height=24,
        width=40,
        alpha=2.0,
        color_corr=0.85,
        seed=15,
    )
    imgs_b = sample_grf_images(
        n_images=8,
        channels=3,
        height=24,
        width=40,
        alpha=2.0,
        color_corr=0.85,
        seed=15,
    )
    imgs_c = sample_grf_images(
        n_images=8,
        channels=3,
        height=24,
        width=40,
        alpha=2.0,
        color_corr=0.85,
        seed=16,
    )
    assert imgs_a.shape == (8, 3, 24, 40)
    assert imgs_a.dtype == torch.float32
    assert torch.isfinite(imgs_a).all()
    assert torch.equal(imgs_a, imgs_b)
    assert not torch.equal(imgs_a, imgs_c)
    assert 0.2 < float(imgs_a.std().item()) < 1.0

    spec = torch.fft.rfft2(imgs_a).abs().pow(2).mean(dim=(0, 1))
    low_freq_power = float(spec[:4, :4].mean().item())
    high_freq_power = float(spec[8:16, 12:].mean().item())
    assert low_freq_power > 5.0 * high_freq_power

    imgs_corr = sample_grf_images(
        n_images=16,
        channels=3,
        height=32,
        width=32,
        alpha=2.0,
        color_corr=0.95,
        seed=21,
    )
    imgs_uncorr = sample_grf_images(
        n_images=16,
        channels=3,
        height=32,
        width=32,
        alpha=2.0,
        color_corr=0.0,
        seed=21,
    )
    c0_hi, c1_hi = imgs_corr[:, 0].reshape(-1), imgs_corr[:, 1].reshape(-1)
    c0_lo, c1_lo = imgs_uncorr[:, 0].reshape(-1), imgs_uncorr[:, 1].reshape(-1)
    corr_hi = float(torch.corrcoef(torch.stack([c0_hi, c1_hi]))[0, 1].item())
    corr_lo = float(torch.corrcoef(torch.stack([c0_lo, c1_lo]))[0, 1].item())
    assert corr_hi > 0.8
    assert abs(corr_lo) < 0.2
