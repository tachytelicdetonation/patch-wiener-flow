# SPDX-License-Identifier: MIT
# Copyright (c) 2026 patch-wiener-flow contributors

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bases import assert_orthonormal, dct_nd_patch_basis, mallat_haar_patch_basis
from .moments import PatchCovarianceMoments
from .patchify import PatchAdapter

SUPPORTED_MODES: tuple[str, ...] = (
    "cov_wiener",
    "scalar_edm",
    "dct_2d",
    "mallat_haar_3band",
    "xpred_jit",
    "pixel_wiener",
    "input_only",
    "none",
)

_WIENER_MODES: frozenset[str] = frozenset(
    ("cov_wiener", "scalar_edm", "dct_2d", "mallat_haar_3band", "pixel_wiener")
)

_PRESET_ALIASES: dict[str, str] = {
    "haar_3band": "mallat_haar_3band",
    "dct": "dct_2d",
    "scalar": "scalar_edm",
    "xpred": "xpred_jit",
}


@dataclass
class PreconditionerState:
    x_t: torch.Tensor
    patches: torch.Tensor
    meta: dict[str, Any]
    t: torch.Tensor
    z: torch.Tensor
    z_in: torch.Tensor
    c_in: torch.Tensor
    c_skip: torch.Tensor
    c_out: torch.Tensor
    input_dtype: torch.dtype
    was_2d: bool = False


class PatchWienerPreconditioner(nn.Module):
    basis: torch.Tensor
    sigmas: torch.Tensor
    patch_mean: torch.Tensor

    def __init__(
        self,
        basis: np.ndarray | torch.Tensor,
        sigmas: np.ndarray | torch.Tensor | float,
        patch_mean: np.ndarray | torch.Tensor | None = None,
        mode: str = "cov_wiener",
        ridge_eps: float = 1e-6,
        xpred_t_clamp: float = 0.05,
        adapter: PatchAdapter | None = None,
    ) -> None:
        super().__init__()
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")
        if not math.isfinite(ridge_eps) or ridge_eps <= 0.0:
            raise ValueError(f"ridge_eps must be positive and finite, got {ridge_eps}")
        if not math.isfinite(xpred_t_clamp) or xpred_t_clamp <= 0.0:
            raise ValueError(f"xpred_t_clamp must be positive and finite, got {xpred_t_clamp}")

        assert_orthonormal(basis, atol=1e-4)
        basis_t = torch.as_tensor(basis, dtype=torch.float32).detach().clone().contiguous()
        if basis_t.ndim != 2 or basis_t.shape[0] != basis_t.shape[1] or basis_t.shape[0] < 1:
            raise ValueError(f"basis must be a non-empty square 2D matrix, got shape {tuple(basis_t.shape)}")

        dim = int(basis_t.shape[0])
        device = basis_t.device
        sigma_min = math.sqrt(float(ridge_eps))

        if isinstance(sigmas, (int, float, np.integer, np.floating)):
            sigmas_val = float(sigmas)
            if not math.isfinite(sigmas_val) or sigmas_val < 0.0:
                raise ValueError(f"sigmas must be finite and non-negative, got {sigmas_val}")
            sigmas_t = torch.full((dim,), sigmas_val, dtype=torch.float32, device=device)
        else:
            raw_sigmas = torch.as_tensor(sigmas, dtype=torch.float32, device=device).detach().clone()
            if raw_sigmas.ndim == 0:
                sigmas_val = float(raw_sigmas.item())
                if not math.isfinite(sigmas_val) or sigmas_val < 0.0:
                    raise ValueError(f"sigmas must be finite and non-negative, got {sigmas_val}")
                sigmas_t = torch.full((dim,), sigmas_val, dtype=torch.float32, device=device)
            else:
                if raw_sigmas.ndim != 1 or raw_sigmas.shape[0] != dim:
                    raise ValueError(f"sigmas must have shape ({dim},), got {tuple(raw_sigmas.shape)}")
                if not torch.isfinite(raw_sigmas).all() or (raw_sigmas < 0.0).any():
                    raise ValueError("sigmas must be finite and non-negative")
                sigmas_t = raw_sigmas.contiguous()
        sigmas_t = sigmas_t.clamp(min=sigma_min)

        if patch_mean is None:
            mean_t = torch.zeros(dim, dtype=torch.float32, device=device)
        else:
            mean_t = torch.as_tensor(patch_mean, dtype=torch.float32, device=device).detach().clone().contiguous()
            if mean_t.ndim != 1 or mean_t.shape[0] != dim:
                raise ValueError(f"patch_mean must have shape ({dim},), got {tuple(mean_t.shape)}")
            if not torch.isfinite(mean_t).all():
                raise ValueError("patch_mean must be finite")

        self.register_buffer("basis", basis_t)
        self.register_buffer("sigmas", sigmas_t)
        self.register_buffer("patch_mean", mean_t)

        self.mode = mode
        self.ridge_eps = float(ridge_eps)
        self.sigma_min = sigma_min
        self.xpred_t_clamp = float(xpred_t_clamp)
        self.adapter = adapter
        self.dim = dim

    @classmethod
    def from_moments(
        cls,
        moments: PatchCovarianceMoments,
        mode: str = "cov_wiener",
        ridge_eps: float | None = None,
        xpred_t_clamp: float = 0.05,
        adapter: PatchAdapter | None = None,
    ) -> PatchWienerPreconditioner:
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")
        ridge = float(moments.ridge_eps if ridge_eps is None else ridge_eps)
        if not math.isfinite(ridge) or ridge <= 0.0:
            raise ValueError(f"ridge_eps must be positive and finite, got {ridge}")

        dim = moments.dim
        if mode in ("cov_wiener", "pixel_wiener", "input_only"):
            basis = np.asarray(moments.basis, dtype=np.float64)
            sigmas = np.asarray(moments.sigmas, dtype=np.float64)
            patch_mean = np.asarray(moments.mean, dtype=np.float64)
        elif mode == "scalar_edm":
            basis = np.eye(dim, dtype=np.float64)
            sigmas = np.full(dim, float(moments.scalar_sigma), dtype=np.float64)
            patch_mean = np.asarray(moments.mean, dtype=np.float64)
        elif mode == "dct_2d":
            if moments.patch_shape is None or moments.channels is None:
                raise ValueError("dct_2d mode requires moments.patch_shape and moments.channels")
            basis = dct_nd_patch_basis(moments.patch_shape, moments.channels)
            if basis.shape[0] != dim:
                raise ValueError(f"DCT basis dim {basis.shape[0]} does not match moments dim {dim}")
            cov = np.asarray(moments.cov, dtype=np.float64)
            var_diag = np.diag(basis @ cov @ basis.T)
            sigmas = np.sqrt(np.maximum(var_diag, ridge))
            patch_mean = np.asarray(moments.mean, dtype=np.float64)
        elif mode == "mallat_haar_3band":
            if moments.patch_shape is None or moments.channels is None:
                raise ValueError("mallat_haar_3band mode requires moments.patch_shape and moments.channels")
            if len(moments.patch_shape) != 2 or moments.patch_shape[0] != moments.patch_shape[1]:
                raise ValueError(
                    f"mallat_haar_3band requires square 2D patch_shape (p, p), got {moments.patch_shape}"
                )
            p = int(moments.patch_shape[0])
            c = int(moments.channels)
            basis, tiers = mallat_haar_patch_basis(p, c)
            if basis.shape[0] != dim:
                raise ValueError(f"Haar basis dim {basis.shape[0]} does not match moments dim {dim}")
            cov = np.asarray(moments.cov, dtype=np.float64)
            var_diag = np.diag(basis @ cov @ basis.T)
            sigmas = np.empty(dim, dtype=np.float64)
            for tier_id in np.unique(tiers):
                mask = tiers == tier_id
                tier_var = float(np.mean(var_diag[mask]))
                sigmas[mask] = math.sqrt(max(tier_var, ridge))
            patch_mean = np.asarray(moments.mean, dtype=np.float64)
        else:
            basis = np.eye(dim, dtype=np.float64)
            sigmas = np.ones(dim, dtype=np.float64)
            patch_mean = np.zeros(dim, dtype=np.float64)

        return cls(
            basis=basis,
            sigmas=sigmas,
            patch_mean=patch_mean,
            mode=mode,
            ridge_eps=ridge,
            xpred_t_clamp=xpred_t_clamp,
            adapter=adapter,
        )

    @classmethod
    def from_preset(
        cls,
        preset: str,
        patch_shape: int | tuple[int, ...] = (4, 4),
        channels: int = 3,
        sigmas: np.ndarray | Sequence[float] | float | None = None,
        patch_mean: np.ndarray | None = None,
        ridge_eps: float = 1e-6,
        xpred_t_clamp: float = 0.05,
        adapter: PatchAdapter | None = None,
    ) -> PatchWienerPreconditioner:
        mode = _PRESET_ALIASES.get(preset, preset)
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported preset {preset!r}; expected one of {SUPPORTED_MODES} or aliases {tuple(_PRESET_ALIASES)}")

        if isinstance(patch_shape, int):
            shape = (patch_shape, patch_shape)
        else:
            shape = tuple(int(v) for v in patch_shape)
        if len(shape) == 0 or any(v <= 0 for v in shape):
            raise ValueError(f"patch_shape entries must be positive ints, got {patch_shape}")
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")

        dim = int(channels) * math.prod(shape)

        if mode == "dct_2d":
            basis = dct_nd_patch_basis(shape, channels)
            tiers = None
        elif mode == "mallat_haar_3band":
            if len(shape) != 2 or shape[0] != shape[1]:
                raise ValueError(f"mallat_haar_3band requires square 2D patch_shape (p, p), got {shape}")
            basis, tiers = mallat_haar_patch_basis(shape[0], channels)
        else:
            basis = np.eye(dim, dtype=np.float64)
            tiers = None

        sigmas_resolved: np.ndarray | float
        if mode == "mallat_haar_3band":
            assert tiers is not None
            unique_tiers = np.unique(tiers)
            num_tiers = len(unique_tiers)
            if sigmas is None:
                defaults = [1.82, 0.39, 0.15]
                if num_tiers <= len(defaults):
                    tier_vals = np.asarray(defaults[:num_tiers], dtype=np.float64)
                else:
                    tier_vals = np.asarray(
                        defaults + [defaults[-1]] * (num_tiers - len(defaults)),
                        dtype=np.float64,
                    )
                tier_map = {int(tid): float(tier_vals[i]) for i, tid in enumerate(unique_tiers)}
                sigmas_resolved = np.asarray([tier_map[int(ti)] for ti in tiers], dtype=np.float64)
            elif isinstance(sigmas, (int, float, np.integer, np.floating)):
                sigmas_resolved = np.full(dim, float(sigmas), dtype=np.float64)
            else:
                arr = np.asarray(sigmas, dtype=np.float64)
                if arr.ndim == 0:
                    sigmas_resolved = np.full(dim, float(arr), dtype=np.float64)
                elif arr.ndim == 1 and arr.shape[0] == num_tiers:
                    tier_map = {int(tid): float(arr[i]) for i, tid in enumerate(unique_tiers)}
                    sigmas_resolved = np.asarray([tier_map[int(ti)] for ti in tiers], dtype=np.float64)
                elif arr.ndim == 1 and arr.shape[0] == dim:
                    sigmas_resolved = arr
                else:
                    raise ValueError(
                        f"sigmas for mallat_haar_3band must have length {num_tiers} (tiers) or {dim} (dim), got shape {arr.shape}"
                    )
        else:
            if sigmas is None:
                default_sigma = 1.0 if mode in ("none", "xpred_jit") else 0.5
                sigmas_resolved = np.full(dim, default_sigma, dtype=np.float64)
            elif isinstance(sigmas, (int, float, np.integer, np.floating)):
                sigmas_resolved = float(sigmas)
            else:
                sigmas_resolved = np.asarray(sigmas, dtype=np.float64)

        return cls(
            basis=basis,
            sigmas=sigmas_resolved,
            patch_mean=patch_mean,
            mode=mode,
            ridge_eps=ridge_eps,
            xpred_t_clamp=xpred_t_clamp,
            adapter=adapter,
        )

    def wiener_coeffs(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.sigmas.device
        with torch.autocast(device_type=device.type, enabled=False):
            tf = torch.as_tensor(t, device=device, dtype=torch.float32).reshape(-1, 1, 1)
            s = self.sigmas.float().clamp(min=self.sigma_min).view(1, 1, -1)
            s2 = s.pow(2)
            denom = (1.0 - tf).pow(2) + tf.pow(2) * s2
            inv_sqrt = torch.rsqrt(denom)
            c_in = inv_sqrt
            c_skip = (tf * s2 - (1.0 - tf)) / denom
            c_out = s * inv_sqrt
        return c_in, c_skip, c_out

    def precondition_input(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, PreconditionerState]:
        input_dtype = x_t.dtype
        was_2d = False
        if self.adapter is not None:
            patches, meta = self.adapter.patchify(x_t)
        elif x_t.ndim == 2:
            patches = x_t.unsqueeze(1)
            was_2d = True
            meta = {"layout": "tokens", "shape": tuple(x_t.shape), "was_2d": True}
        elif x_t.ndim == 3:
            patches = x_t
            meta = {"layout": "tokens", "shape": tuple(x_t.shape)}
        else:
            raise ValueError(
                f"Expected 2D or 3D tensor when adapter is None, got {x_t.ndim}D tensor with shape {tuple(x_t.shape)}"
            )

        if patches.shape[-1] != self.dim:
            raise ValueError(f"Patch dimension {patches.shape[-1]} does not match preconditioner dim {self.dim}")

        device = patches.device
        with torch.autocast(device_type=device.type, enabled=False):
            patches_f = patches.float()
            q_f = self.basis.to(device=device, dtype=torch.float32)
            mu_f = self.patch_mean.to(device=device, dtype=torch.float32).view(1, 1, -1)
            t_tensor = torch.as_tensor(t, device=device, dtype=torch.float32)
            t_f = t_tensor.reshape(-1, 1, 1)
            if t_f.shape[0] not in (1, patches_f.shape[0]):
                raise ValueError(
                    f"Timestep batch size {t_f.shape[0]} does not match input batch size {patches_f.shape[0]}"
                )
            c_in, c_skip, c_out = self.wiener_coeffs(t_f.reshape(-1))
            c_in = c_in.to(device=device)
            c_skip = c_skip.to(device=device)
            c_out = c_out.to(device=device)

            if self.mode == "none":
                z = patches_f @ q_f.T
                z_in = z
                model_in_f = z
            elif self.mode == "xpred_jit":
                z = patches_f
                z_in = patches_f
                model_in_f = patches_f
            elif self.mode == "input_only":
                z = (patches_f - t_f * mu_f) @ q_f.T
                z_in = z * c_in
                model_in_f = z_in
            elif self.mode == "pixel_wiener":
                z = (patches_f - t_f * mu_f) @ q_f.T
                z_in = z * c_in
                model_in_f = z_in @ q_f
            else:
                z = (patches_f - t_f * mu_f) @ q_f.T
                z_in = z * c_in
                model_in_f = z_in

        model_in = model_in_f.squeeze(1).to(dtype=input_dtype) if was_2d else model_in_f.to(dtype=input_dtype)
        state = PreconditionerState(
            x_t=x_t,
            patches=patches,
            meta=meta,
            t=t_tensor,
            z=z,
            z_in=z_in,
            c_in=c_in,
            c_skip=c_skip,
            c_out=c_out,
            input_dtype=input_dtype,
            was_2d=was_2d,
        )
        return model_in, state

    def reconstruct_velocity(self, raw_out: torch.Tensor, state: PreconditionerState) -> torch.Tensor:
        raw = raw_out.unsqueeze(1) if (state.was_2d and raw_out.ndim == 2) else raw_out
        if raw.shape != state.patches.shape:
            raise ValueError(f"raw_out shape {tuple(raw.shape)} does not match patches shape {tuple(state.patches.shape)}")

        device = raw.device
        with torch.autocast(device_type=device.type, enabled=False):
            raw_f = raw.float()
            q_f = self.basis.to(device=device, dtype=torch.float32)
            mu_f = self.patch_mean.to(device=device, dtype=torch.float32).view(1, 1, -1)

            if self.mode in ("none", "input_only"):
                out_patches = raw_f @ q_f
            elif self.mode == "xpred_jit":
                t_f = state.t.to(device=device, dtype=torch.float32).reshape(-1, 1, 1)
                denom = (1.0 - t_f).clamp(min=self.xpred_t_clamp)
                out_patches = (raw_f - state.patches.float()) / denom
            elif self.mode == "pixel_wiener":
                raw_z = raw_f @ q_f.T
                out_z = state.c_skip.float() * state.z.float() + state.c_out.float() * raw_z
                out_patches = mu_f + out_z @ q_f
            else:
                out_z = state.c_skip.float() * state.z.float() + state.c_out.float() * raw_f
                out_patches = mu_f + out_z @ q_f

        out_patches = out_patches.to(dtype=state.input_dtype)
        if self.adapter is not None:
            return self.adapter.unpatchify(out_patches, state.meta)
        if state.was_2d:
            return out_patches.squeeze(1)
        return out_patches

    def forward(
        self,
        backbone: Callable[..., torch.Tensor],
        x_t: torch.Tensor,
        t: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        model_in, state = self.precondition_input(x_t, t)
        raw_out = backbone(model_in, t, *args, **kwargs)
        return self.reconstruct_velocity(raw_out, state)

    def compute_loss(
        self,
        backbone: Callable[..., torch.Tensor],
        x_1: torch.Tensor,
        x_0: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        equalized_loss: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        batch_size = x_1.shape[0]
        device = x_1.device
        if x_0 is None:
            x_0 = torch.randn_like(x_1)
        if t is None:
            t_batch = torch.rand(batch_size, device=device, dtype=torch.float32)
        else:
            t_raw = torch.as_tensor(t, device=device, dtype=torch.float32)
            if t_raw.ndim == 0:
                t_batch = t_raw.expand(batch_size)
            elif t_raw.numel() == 1:
                t_batch = t_raw.reshape(1).expand(batch_size)
            else:
                t_batch = t_raw.reshape(-1)
                if t_batch.shape[0] != batch_size:
                    raise ValueError(
                        f"Timestep batch size {t_batch.shape[0]} does not match x_1 batch size {batch_size}"
                    )

        with torch.autocast(device_type=device.type, enabled=False):
            t_view = t_batch.reshape(-1, *([1] * (x_1.ndim - 1)))
            x_t = ((1.0 - t_view) * x_0.float() + t_view * x_1.float()).to(dtype=x_1.dtype)
            target_v = (x_1.float() - x_0.float()).to(dtype=x_1.dtype)

        model_in, state = self.precondition_input(x_t, t_batch)
        raw_out = backbone(model_in, t_batch, *args, **kwargs)

        if equalized_loss and self.mode in _WIENER_MODES:
            with torch.autocast(device_type=device.type, enabled=False):
                raw = raw_out.unsqueeze(1) if (state.was_2d and raw_out.ndim == 2) else raw_out
                q_f = self.basis.to(device=device, dtype=torch.float32)
                mu_f = self.patch_mean.to(device=device, dtype=torch.float32).view(1, 1, -1)
                raw_z = (raw.float() @ q_f.T) if self.mode == "pixel_wiener" else raw.float()
                if self.adapter is not None:
                    tv_patches, _ = self.adapter.patchify(target_v)
                elif state.was_2d:
                    tv_patches = target_v.unsqueeze(1)
                else:
                    tv_patches = target_v
                tv_z = (tv_patches.float() - mu_f) @ q_f.T
                r_target = (tv_z - state.c_skip.float() * state.z.float()) / state.c_out.float().clamp(min=1e-6)
                return F.mse_loss(raw_z, r_target)

        pred_v = self.reconstruct_velocity(raw_out, state)
        with torch.autocast(device_type=device.type, enabled=False):
            return F.mse_loss(pred_v.float(), target_v.float())


class PreconditionedFlowModel(nn.Module):
    def __init__(self, backbone: nn.Module, preconditioner: PatchWienerPreconditioner) -> None:
        super().__init__()
        self.backbone = backbone
        self.preconditioner = preconditioner

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.preconditioner(self.backbone, x_t, t, *args, **kwargs)

    def compute_loss(
        self,
        x_1: torch.Tensor,
        x_0: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        equalized_loss: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.preconditioner.compute_loss(
            self.backbone,
            x_1,
            x_0=x_0,
            t=t,
            equalized_loss=equalized_loss,
            *args,
            **kwargs,
        )
