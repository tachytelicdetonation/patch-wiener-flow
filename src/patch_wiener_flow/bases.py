# Copyright (c) 2026 patch-wiener-flow contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def dct_1d_matrix(n: int) -> np.ndarray:
    n = _require_positive_int(n, "n")
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] *= math.sqrt(1.0 / n)
    mat[1:, :] *= math.sqrt(2.0 / n)
    return mat


def dct_nd_patch_basis(patch_shape: int | Sequence[int], channels: int) -> np.ndarray:
    channels = _require_positive_int(channels, "channels")
    if isinstance(patch_shape, int) and not isinstance(patch_shape, bool):
        p = _require_positive_int(patch_shape, "patch_shape")
        dims = (p, p)
    elif isinstance(patch_shape, Sequence) and not isinstance(patch_shape, (str, bytes)):
        if len(patch_shape) == 0:
            raise ValueError("patch_shape must be non-empty")
        dims = tuple(_require_positive_int(v, "patch_shape") for v in patch_shape)
    else:
        raise ValueError(f"patch_shape must be a positive int or sequence of positive ints, got {patch_shape!r}")

    spatial = dct_1d_matrix(dims[0])
    for axis_size in dims[1:]:
        spatial = np.kron(spatial, dct_1d_matrix(axis_size))
    return np.kron(np.eye(channels, dtype=np.float64), spatial).astype(np.float64, copy=False)


def haar_1d_matrix(n: int) -> np.ndarray:
    n = _require_positive_int(n, "n")
    if (n & (n - 1)) != 0:
        raise ValueError(f"Haar basis size must be a power of 2, got {n}")
    mat = np.zeros((n, n), dtype=np.float64)
    mat[0, :] = math.sqrt(1.0 / n)
    for r in range(1, n):
        level = r.bit_length() - 1
        pos = r - (1 << level)
        block = n >> level
        half = block >> 1
        val = math.sqrt(1.0 / block)
        start = pos * block
        mat[r, start : start + half] = val
        mat[r, start + half : start + block] = -val
    return mat


def mallat_haar_patch_basis(patch_size: int, channels: int) -> tuple[np.ndarray, np.ndarray]:
    channels = _require_positive_int(channels, "channels")
    h1 = haar_1d_matrix(patch_size)
    h2 = np.kron(h1, h1)
    tier_2d = np.array(
        [max(r.bit_length(), c.bit_length()) for r in range(patch_size) for c in range(patch_size)],
        dtype=np.int64,
    )
    basis = np.kron(np.eye(channels, dtype=np.float64), h2).astype(np.float64, copy=False)
    tiers = np.tile(tier_2d, channels)
    return basis, tiers


def canonicalize_eigenvectors(eigvecs: np.ndarray) -> np.ndarray:
    out = np.array(eigvecs, dtype=np.float64, copy=True)
    if out.ndim != 2:
        raise ValueError(f"eigvecs must be a 2D array, got shape {out.shape}")
    if out.shape[0] > 0 and out.shape[1] > 0:
        max_idx = np.argmax(np.abs(out), axis=0)
        col_idx = np.arange(out.shape[1])
        signs = np.sign(out[max_idx, col_idx])
        signs[signs == 0.0] = 1.0
        out *= signs[None, :]
    return out


def assert_orthonormal(basis: np.ndarray | torch.Tensor, atol: float = 1e-6) -> None:
    if isinstance(basis, torch.Tensor):
        arr = basis.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(basis, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(f"Basis must be a non-empty square 2D matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Basis contains non-finite values")
    eye = np.eye(arr.shape[0], dtype=np.float64)
    err_right = float(np.max(np.abs(arr @ arr.T - eye)))
    err_left = float(np.max(np.abs(arr.T @ arr - eye)))
    if err_right > atol or err_left > atol:
        raise ValueError(
            f"Basis is not orthonormal within atol={atol}: "
            f"max|BB^T - I|={err_right:.3e}, max|B^TB - I|={err_left:.3e}"
        )
