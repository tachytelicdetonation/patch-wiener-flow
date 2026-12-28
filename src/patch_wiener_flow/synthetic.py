# SPDX-License-Identifier: MIT
# Copyright (c) 2026 patch-wiener-flow contributors

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from .bases import dct_nd_patch_basis


@dataclass(frozen=True)
class SyntheticGRFConfig:
    patch_shape: tuple[int, ...] = (4, 4)
    channels: int = 3
    alpha: float = 2.0
    target_kappa: float | None = None
    color_corr: float = 0.85
    ridge_eps: float = 1e-6
    seed: int = 0


def make_powerlaw_covariance(
    patch_shape: int | tuple[int, ...] = (4, 4),
    channels: int = 3,
    alpha: float = 2.0,
    target_kappa: float | None = None,
    color_corr: float = 0.85,
    ridge_eps: float = 1e-6,
) -> np.ndarray:
    if isinstance(patch_shape, int):
        shape = (patch_shape, patch_shape)
    else:
        shape = tuple(int(v) for v in patch_shape)
    if len(shape) == 0 or any(v <= 0 for v in shape):
        raise ValueError(f"patch_shape entries must be positive ints, got {patch_shape}")
    if channels <= 0:
        raise ValueError(f"channels must be positive, got {channels}")
    if not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite, got {alpha}")
    if not math.isfinite(ridge_eps) or ridge_eps <= 0.0:
        raise ValueError(f"ridge_eps must be positive and finite, got {ridge_eps}")
    if channels > 1:
        lower = -1.0 / float(channels - 1)
        if not math.isfinite(color_corr) or color_corr <= lower or color_corr > 1.0:
            raise ValueError(f"color_corr must lie in ({lower}, 1.0], got {color_corr}")
    if target_kappa is not None:
        if not math.isfinite(target_kappa) or target_kappa < 1.0:
            raise ValueError(f"target_kappa must be finite and >= 1.0, got {target_kappa}")

    grids = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij")
    k_sq = np.zeros_like(grids[0], dtype=np.float64)
    for grid in grids:
        k_sq = k_sq + grid ** 2
    spatial_eigs = (1.0 + k_sq.reshape(-1)) ** (-0.5 * float(alpha))

    spatial_basis = dct_nd_patch_basis(shape, 1)
    cov_spatial = (spatial_basis.T * spatial_eigs[None, :]) @ spatial_basis
    cov_spatial = 0.5 * (cov_spatial + cov_spatial.T)

    if channels == 1:
        cov_chan = np.ones((1, 1), dtype=np.float64)
    else:
        cov_chan = (1.0 - float(color_corr)) * np.eye(channels, dtype=np.float64) + float(color_corr) * np.ones(
            (channels, channels), dtype=np.float64
        )

    cov = np.kron(cov_chan, cov_spatial)
    cov = 0.5 * (cov + cov.T)

    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], float(ridge_eps))
    eigvecs = eigvecs[:, order]

    if target_kappa is not None:
        dim = eigvals.shape[0]
        if dim == 1:
            if float(target_kappa) != 1.0:
                raise ValueError("Cannot achieve target_kappa > 1.0 for 1x1 covariance")
        else:
            mean_scale = float(np.mean(eigvals))
            log_e = np.log(eigvals)
            span = float(log_e[0] - log_e[-1])
            if span > 1e-12:
                u = (log_e - log_e[-1]) / span
            else:
                u = np.linspace(1.0, 0.0, dim, dtype=np.float64)
            raw_scaled = np.exp(u * math.log(float(target_kappa)))
            scale = mean_scale / float(np.mean(raw_scaled))
            scaled = raw_scaled * scale
            if float(scaled[-1]) < float(ridge_eps):
                scaled = raw_scaled * float(ridge_eps)
            eigvals = scaled

    cov = (eigvecs * eigvals[None, :]) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    return cov


def sample_grf_patches(
    n_samples: int,
    cov: np.ndarray,
    mean: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    if n_samples < 0:
        raise ValueError(f"n_samples must be non-negative, got {n_samples}")
    cov_arr = np.asarray(cov, dtype=np.float64)
    if cov_arr.ndim != 2 or cov_arr.shape[0] != cov_arr.shape[1] or cov_arr.shape[0] == 0:
        raise ValueError(f"cov must be a non-empty square 2D matrix, got shape {cov_arr.shape}")

    dim = cov_arr.shape[0]
    if mean is not None:
        mean_arr = np.asarray(mean, dtype=np.float64)
        if mean_arr.shape != (dim,):
            raise ValueError(f"mean must have shape ({dim},), got {mean_arr.shape}")
    else:
        mean_arr = None

    if n_samples == 0:
        return np.empty((0, dim), dtype=np.float64)

    cov_sym = 0.5 * (cov_arr + cov_arr.T)
    eigvals, eigvecs = np.linalg.eigh(cov_sym)
    eigvals = np.maximum(eigvals, 0.0)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(size=(n_samples, dim))
    samples = (z * np.sqrt(eigvals)[None, :]) @ eigvecs.T
    if mean_arr is not None:
        samples = samples + mean_arr[None, :]
    return np.asarray(samples, dtype=np.float64)


def sample_grf_images(
    n_images: int,
    channels: int = 3,
    height: int = 32,
    width: int = 32,
    alpha: float = 2.0,
    color_corr: float = 0.85,
    seed: int = 0,
) -> torch.Tensor:
    if n_images < 0:
        raise ValueError(f"n_images must be non-negative, got {n_images}")
    if channels <= 0 or height <= 0 or width <= 0:
        raise ValueError(f"channels, height, width must be positive, got {(channels, height, width)}")
    if not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite, got {alpha}")
    if channels > 1:
        lower = -1.0 / float(channels - 1)
        if not math.isfinite(color_corr) or color_corr <= lower or color_corr > 1.0:
            raise ValueError(f"color_corr must lie in ({lower}, 1.0], got {color_corr}")
    if n_images == 0:
        return torch.empty((0, channels, height, width), dtype=torch.float32)

    rng = np.random.default_rng(seed)
    white = rng.standard_normal(size=(n_images, channels, height, width))

    fy = np.fft.fftfreq(height, d=1.0)[:, None] * float(height)
    fx = np.fft.rfftfreq(width, d=1.0)[None, :] * float(width)
    amp = (1.0 + fy ** 2 + fx ** 2) ** (-0.5 * float(alpha))

    fft_white = np.fft.rfft2(white, axes=(-2, -1))
    field = np.fft.irfft2(fft_white * amp[None, None, :, :], s=(height, width), axes=(-2, -1))

    if channels > 1:
        c_mat = (1.0 - float(color_corr)) * np.eye(channels, dtype=np.float64) + float(color_corr) * np.ones(
            (channels, channels), dtype=np.float64
        )
        c_evals, c_evecs = np.linalg.eigh(c_mat)
        c_sqrt = (c_evecs * np.sqrt(np.maximum(c_evals, 0.0))[None, :]) @ c_evecs.T
        field = np.einsum("ij,njhw->nihw", c_sqrt, field)

    fx_full = np.fft.fftfreq(width, d=1.0)[None, :] * float(width)
    psd_full = (1.0 + fy ** 2 + fx_full ** 2) ** (-float(alpha))
    theo_std = math.sqrt(float(np.mean(psd_full)))
    field = field * (0.5 / max(theo_std, 1e-12))

    return torch.from_numpy(np.ascontiguousarray(field, dtype=np.float32))
