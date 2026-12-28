# Copyright (c) 2026 patch-wiener-flow contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from .bases import canonicalize_eigenvectors
from .patchify import PatchAdapter

MOMENTS_SCHEMA_VERSION = 1

_VALID_SHRINKAGE = ("none", "ledoit_wolf")


def _to_numpy_2d(patches: np.ndarray | torch.Tensor, dim: int) -> np.ndarray:
    if isinstance(patches, torch.Tensor):
        arr = patches.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(patches, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D (M, D) or 3D (B, N, D) patches, got shape {arr.shape}")
    if arr.shape[1] != dim:
        raise ValueError(f"Expected patch dimension {dim}, got {arr.shape[1]}")
    if arr.shape[0] > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("Input patches contain non-finite values")
    return arr


def _combine_centered_moments(
    count_a: int,
    mean_a: np.ndarray,
    m2_a: np.ndarray,
    v3_a: np.ndarray,
    s4_a: float,
    count_b: int,
    mean_b: np.ndarray,
    m2_b: np.ndarray,
    v3_b: np.ndarray,
    s4_b: float,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, float]:
    total = count_a + count_b
    na = float(count_a)
    nb = float(count_b)
    nt = float(total)

    delta = mean_b - mean_a
    mean = mean_a + delta * (nb / nt)
    da = mean_a - mean
    db = mean_b - mean

    m2 = m2_a + m2_b + (na * nb / nt) * np.outer(delta, delta)

    tr_a = float(np.trace(m2_a))
    tr_b = float(np.trace(m2_b))
    da2 = float(np.dot(da, da))
    db2 = float(np.dot(db, db))
    m2a_da = m2_a @ da
    m2b_db = m2_b @ db

    v3 = (
        v3_a
        + tr_a * da
        + 2.0 * m2a_da
        + (na * da2) * da
        + v3_b
        + tr_b * db
        + 2.0 * m2b_db
        + (nb * db2) * db
    )
    s4 = (
        s4_a
        + 4.0 * float(np.dot(v3_a, da))
        + 2.0 * tr_a * da2
        + 4.0 * float(np.dot(da, m2a_da))
        + na * da2 * da2
        + s4_b
        + 4.0 * float(np.dot(v3_b, db))
        + 2.0 * tr_b * db2
        + 4.0 * float(np.dot(db, m2b_db))
        + nb * db2 * db2
    )
    return total, mean, m2, v3, float(s4)


@dataclass
class PatchCovarianceMoments:
    mean: np.ndarray
    cov: np.ndarray
    eigvals: np.ndarray
    eigvecs: np.ndarray
    basis: np.ndarray
    sigmas: np.ndarray
    scalar_sigma: float
    count: int
    patch_shape: tuple[int, ...] | None = None
    channels: int | None = None
    ridge_eps: float = 1e-6
    shrinkage_delta: float = 0.0
    schema_version: int = MOMENTS_SCHEMA_VERSION

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    @property
    def condition_number(self) -> float:
        return float(self.eigvals[0] / self.eigvals[-1])

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        suffix = target.suffix.lower()

        if suffix == ".npz":
            has_patch_shape = self.patch_shape is not None
            patch_shape_arr = np.array(
                () if self.patch_shape is None else self.patch_shape,
                dtype=np.int64,
            )
            has_channels = self.channels is not None
            channels_val = -1 if self.channels is None else int(self.channels)
            np.savez(
                target,
                mean=np.asarray(self.mean, dtype=np.float64),
                cov=np.asarray(self.cov, dtype=np.float64),
                eigvals=np.asarray(self.eigvals, dtype=np.float64),
                eigvecs=np.asarray(self.eigvecs, dtype=np.float64),
                basis=np.asarray(self.basis, dtype=np.float64),
                sigmas=np.asarray(self.sigmas, dtype=np.float64),
                scalar_sigma=np.array(float(self.scalar_sigma), dtype=np.float64),
                count=np.array(int(self.count), dtype=np.int64),
                has_patch_shape=np.array(has_patch_shape, dtype=np.bool_),
                patch_shape=patch_shape_arr,
                has_channels=np.array(has_channels, dtype=np.bool_),
                channels=np.array(channels_val, dtype=np.int64),
                ridge_eps=np.array(float(self.ridge_eps), dtype=np.float64),
                shrinkage_delta=np.array(float(self.shrinkage_delta), dtype=np.float64),
                schema_version=np.array(int(self.schema_version), dtype=np.int64),
            )
            return target

        if suffix == ".pt":
            payload: dict[str, Any] = {
                "mean": torch.from_numpy(np.ascontiguousarray(self.mean, dtype=np.float64)),
                "cov": torch.from_numpy(np.ascontiguousarray(self.cov, dtype=np.float64)),
                "eigvals": torch.from_numpy(np.ascontiguousarray(self.eigvals, dtype=np.float64)),
                "eigvecs": torch.from_numpy(np.ascontiguousarray(self.eigvecs, dtype=np.float64)),
                "basis": torch.from_numpy(np.ascontiguousarray(self.basis, dtype=np.float64)),
                "sigmas": torch.from_numpy(np.ascontiguousarray(self.sigmas, dtype=np.float64)),
                "scalar_sigma": float(self.scalar_sigma),
                "count": int(self.count),
                "patch_shape": None if self.patch_shape is None else [int(v) for v in self.patch_shape],
                "channels": None if self.channels is None else int(self.channels),
                "ridge_eps": float(self.ridge_eps),
                "shrinkage_delta": float(self.shrinkage_delta),
                "schema_version": int(self.schema_version),
            }
            torch.save(payload, target)
            return target

        raise ValueError(f"Unsupported moments file extension {suffix!r}; expected '.npz' or '.pt'")

    @classmethod
    def load(cls, path: str | Path) -> PatchCovarianceMoments:
        source = Path(path)
        suffix = source.suffix.lower()

        if suffix == ".npz":
            with np.load(source, allow_pickle=False) as data:
                if "schema_version" not in data:
                    raise ValueError("Missing schema_version in moments file")
                version = int(data["schema_version"].item())
                if version != MOMENTS_SCHEMA_VERSION:
                    raise ValueError(
                        f"Unsupported moments schema_version {version}; expected {MOMENTS_SCHEMA_VERSION}"
                    )
                has_patch_shape = bool(data["has_patch_shape"].item())
                patch_shape = (
                    tuple(int(v) for v in data["patch_shape"].tolist()) if has_patch_shape else None
                )
                has_channels = bool(data["has_channels"].item())
                channels = int(data["channels"].item()) if has_channels else None
                return cls(
                    mean=np.array(data["mean"], dtype=np.float64, copy=True),
                    cov=np.array(data["cov"], dtype=np.float64, copy=True),
                    eigvals=np.array(data["eigvals"], dtype=np.float64, copy=True),
                    eigvecs=np.array(data["eigvecs"], dtype=np.float64, copy=True),
                    basis=np.array(data["basis"], dtype=np.float64, copy=True),
                    sigmas=np.array(data["sigmas"], dtype=np.float64, copy=True),
                    scalar_sigma=float(data["scalar_sigma"].item()),
                    count=int(data["count"].item()),
                    patch_shape=patch_shape,
                    channels=channels,
                    ridge_eps=float(data["ridge_eps"].item()),
                    shrinkage_delta=float(data["shrinkage_delta"].item()),
                    schema_version=version,
                )

        if suffix == ".pt":
            payload = torch.load(source, map_location="cpu", weights_only=True)
            if not isinstance(payload, dict) or "schema_version" not in payload:
                raise ValueError("Invalid moments checkpoint payload")
            version = int(payload["schema_version"])
            if version != MOMENTS_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported moments schema_version {version}; expected {MOMENTS_SCHEMA_VERSION}"
                )
            raw_patch_shape = payload["patch_shape"]
            patch_shape = None if raw_patch_shape is None else tuple(int(v) for v in raw_patch_shape)
            raw_channels = payload["channels"]
            channels = None if raw_channels is None else int(raw_channels)
            return cls(
                mean=payload["mean"].detach().cpu().to(torch.float64).numpy().copy(),
                cov=payload["cov"].detach().cpu().to(torch.float64).numpy().copy(),
                eigvals=payload["eigvals"].detach().cpu().to(torch.float64).numpy().copy(),
                eigvecs=payload["eigvecs"].detach().cpu().to(torch.float64).numpy().copy(),
                basis=payload["basis"].detach().cpu().to(torch.float64).numpy().copy(),
                sigmas=payload["sigmas"].detach().cpu().to(torch.float64).numpy().copy(),
                scalar_sigma=float(payload["scalar_sigma"]),
                count=int(payload["count"]),
                patch_shape=patch_shape,
                channels=channels,
                ridge_eps=float(payload["ridge_eps"]),
                shrinkage_delta=float(payload["shrinkage_delta"]),
                schema_version=version,
            )

        raise ValueError(f"Unsupported moments file extension {suffix!r}; expected '.npz' or '.pt'")


class StreamingCovarianceEstimator:
    def __init__(
        self,
        dim: int,
        ridge_eps: float = 1e-6,
        shrinkage: Literal["none", "ledoit_wolf"] = "none",
    ) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        if not math.isfinite(ridge_eps) or ridge_eps <= 0.0:
            raise ValueError(f"ridge_eps must be a finite positive float, got {ridge_eps!r}")
        if shrinkage not in _VALID_SHRINKAGE:
            raise ValueError(f"shrinkage must be one of {_VALID_SHRINKAGE}, got {shrinkage!r}")

        self.dim: int = int(dim)
        self.ridge_eps: float = float(ridge_eps)
        self.shrinkage: Literal["none", "ledoit_wolf"] = shrinkage
        self.count: int = 0
        self.mean: np.ndarray = np.zeros(self.dim, dtype=np.float64)
        self.m2: np.ndarray = np.zeros((self.dim, self.dim), dtype=np.float64)
        self._v3: np.ndarray = np.zeros(self.dim, dtype=np.float64)
        self._s4: float = 0.0

    def update(self, patches: np.ndarray | torch.Tensor) -> StreamingCovarianceEstimator:
        arr = _to_numpy_2d(patches, self.dim)
        n_b = int(arr.shape[0])
        if n_b == 0:
            return self

        mean_b = arr.mean(axis=0)
        centered = arr - mean_b[None, :]
        m2_b = centered.T @ centered
        sq_norms = np.einsum("ij,ij->i", centered, centered)
        v3_b = sq_norms @ centered
        s4_b = float(np.dot(sq_norms, sq_norms))

        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            self._v3 = v3_b
            self._s4 = s4_b
            return self

        self.count, self.mean, self.m2, self._v3, self._s4 = _combine_centered_moments(
            self.count,
            self.mean,
            self.m2,
            self._v3,
            self._s4,
            n_b,
            mean_b,
            m2_b,
            v3_b,
            s4_b,
        )
        return self

    def merge(self, other: StreamingCovarianceEstimator) -> StreamingCovarianceEstimator:
        if not isinstance(other, StreamingCovarianceEstimator):
            raise TypeError(f"Expected StreamingCovarianceEstimator, got {type(other).__name__}")
        if other.dim != self.dim:
            raise ValueError(f"Cannot merge estimators with different dims: {self.dim} vs {other.dim}")
        if other.count == 0:
            return self
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean.copy()
            self.m2 = other.m2.copy()
            self._v3 = other._v3.copy()
            self._s4 = other._s4
            return self

        self.count, self.mean, self.m2, self._v3, self._s4 = _combine_centered_moments(
            self.count,
            self.mean,
            self.m2,
            self._v3,
            self._s4,
            other.count,
            other.mean,
            other.m2,
            other._v3,
            other._s4,
        )
        return self

    def finalize(
        self,
        patch_shape: tuple[int, ...] | None = None,
        channels: int | None = None,
    ) -> PatchCovarianceMoments:
        if self.count == 0:
            raise ValueError("Cannot finalize StreamingCovarianceEstimator with zero samples")

        norm_patch_shape = None if patch_shape is None else tuple(int(v) for v in patch_shape)
        norm_channels = None if channels is None else int(channels)
        if norm_patch_shape is not None and norm_channels is not None:
            if math.prod(norm_patch_shape) * norm_channels != self.dim:
                raise ValueError(
                    f"patch_shape={norm_patch_shape} and channels={norm_channels} do not match dim={self.dim}"
                )

        n = float(self.count)
        cov = self.m2 / n
        cov = 0.5 * (cov + cov.T)

        shrinkage_delta = 0.0
        if self.shrinkage == "ledoit_wolf":
            mu_s = float(np.trace(cov) / self.dim)
            cov_frob2 = float(np.sum(cov * cov))
            beta2 = max(0.0, (self._s4 - n * cov_frob2) / (n * n))
            eye = np.eye(self.dim, dtype=np.float64)
            diff = cov - mu_s * eye
            gamma2 = float(np.sum(diff * diff))
            shrinkage_delta = float(np.clip(beta2 / gamma2, 0.0, 1.0)) if gamma2 > 1e-30 else 0.0
            cov = (1.0 - shrinkage_delta) * cov + shrinkage_delta * mu_s * eye
            cov = 0.5 * (cov + cov.T)

        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], self.ridge_eps)
        eigvecs = canonicalize_eigenvectors(eigvecs[:, order])
        basis = eigvecs.T.copy()
        sigmas = np.sqrt(eigvals)
        cov_pd = (eigvecs * eigvals[None, :]) @ eigvecs.T
        cov_pd = 0.5 * (cov_pd + cov_pd.T)
        scalar_sigma = float(np.sqrt(np.mean(eigvals)))

        return PatchCovarianceMoments(
            mean=self.mean.copy(),
            cov=cov_pd,
            eigvals=eigvals,
            eigvecs=eigvecs,
            basis=basis,
            sigmas=sigmas,
            scalar_sigma=scalar_sigma,
            count=self.count,
            patch_shape=norm_patch_shape,
            channels=norm_channels,
            ridge_eps=self.ridge_eps,
            shrinkage_delta=shrinkage_delta,
            schema_version=MOMENTS_SCHEMA_VERSION,
        )


def estimate_patch_moments(
    data: np.ndarray | torch.Tensor | Iterable[Any],
    adapter: PatchAdapter | None = None,
    ridge_eps: float = 1e-6,
    shrinkage: Literal["none", "ledoit_wolf"] = "none",
    patch_shape: tuple[int, ...] | None = None,
    channels: int | None = None,
) -> PatchCovarianceMoments:
    batches: Iterable[Any]
    if isinstance(data, (np.ndarray, torch.Tensor)):
        batches = (data,)
    else:
        batches = data

    estimator: StreamingCovarianceEstimator | None = None
    inferred_patch_shape: tuple[int, ...] | None = None
    inferred_channels: int | None = None

    for item in batches:
        if isinstance(item, (tuple, list)):
            if len(item) == 0:
                raise ValueError("Encountered empty batch tuple/list in data iterable")
            batch = item[0]
        else:
            batch = item

        if adapter is not None:
            tensor = batch if isinstance(batch, torch.Tensor) else torch.as_tensor(batch)
            patches, meta = adapter.patchify(tensor)
            if inferred_patch_shape is None and "patch_size" in meta:
                inferred_patch_shape = tuple(int(v) for v in meta["patch_size"])
            if inferred_channels is None and "channels" in meta:
                inferred_channels = int(meta["channels"])
        else:
            patches = batch

        if isinstance(patches, torch.Tensor):
            shape = tuple(patches.shape)
        else:
            patches = np.asarray(patches)
            shape = tuple(patches.shape)

        if len(shape) not in (2, 3):
            raise ValueError(f"Expected 2D or 3D patches, got shape {shape}")

        dim = int(shape[-1])
        if estimator is None:
            estimator = StreamingCovarianceEstimator(dim=dim, ridge_eps=ridge_eps, shrinkage=shrinkage)
        estimator.update(patches)

    if estimator is None or estimator.count == 0:
        raise ValueError("No patches provided to estimate_patch_moments")

    final_patch_shape = patch_shape if patch_shape is not None else inferred_patch_shape
    final_channels = channels if channels is not None else inferred_channels
    return estimator.finalize(patch_shape=final_patch_shape, channels=final_channels)
