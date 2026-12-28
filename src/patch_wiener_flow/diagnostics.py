# SPDX-License-Identifier: MIT
# Copyright (c) 2026 patch-wiener-flow contributors

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .preconditioner import PatchWienerPreconditioner


def _to_float64_array(value: float | Sequence[float] | np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().to(dtype=torch.float64).numpy()
    return np.asarray(value, dtype=np.float64)


def analytical_lmmse_mse(
    sigmas: np.ndarray | torch.Tensor,
    t: float | np.ndarray | torch.Tensor,
) -> np.ndarray:
    s = _to_float64_array(sigmas).reshape(-1)
    if s.size == 0 or not np.isfinite(s).all() or (s < 0.0).any():
        raise ValueError("sigmas must be a non-empty array of finite non-negative values")
    t_arr = _to_float64_array(t)
    if not np.isfinite(t_arr).all():
        raise ValueError("t must contain finite values")

    s2 = s ** 2
    t_exp = t_arr[..., None]
    denom = (1.0 - t_exp) ** 2 + (t_exp ** 2) * s2
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    per_mode = np.where(denom > 0.0, s2 / safe_denom, np.where(t_exp == 1.0, 1.0, 0.0))
    return np.asarray(np.mean(per_mode, axis=-1), dtype=np.float64)


def mode_gradient_weights(
    sigmas: np.ndarray | torch.Tensor,
    t: float | np.ndarray | torch.Tensor,
    equalized_loss: bool = False,
) -> np.ndarray:
    s = _to_float64_array(sigmas).reshape(-1)
    if s.size == 0 or not np.isfinite(s).all() or (s < 0.0).any():
        raise ValueError("sigmas must be a non-empty array of finite non-negative values")
    t_arr = _to_float64_array(t)
    if not np.isfinite(t_arr).all():
        raise ValueError("t must contain finite values")

    s2 = s ** 2
    t_exp = t_arr[..., None]
    denom = (1.0 - t_exp) ** 2 + (t_exp ** 2) * s2
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    c_out_sq = np.where(denom > 0.0, s2 / safe_denom, np.where(t_exp == 1.0, 1.0, 0.0))
    if equalized_loss:
        return np.asarray(1.0 / np.maximum(c_out_sq, 1e-30), dtype=np.float64)
    return np.asarray(c_out_sq, dtype=np.float64)


def measure_jacobian_conditioning(
    preconditioner: PatchWienerPreconditioner,
    sigmas: np.ndarray | torch.Tensor,
    t_grid: Sequence[float] | np.ndarray | torch.Tensor,
) -> dict[str, np.ndarray]:
    s_ref = _to_float64_array(sigmas).reshape(-1)
    if s_ref.shape != (preconditioner.dim,):
        raise ValueError(f"sigmas must have shape ({preconditioner.dim},), got {s_ref.shape}")
    if not np.isfinite(s_ref).all() or (s_ref <= 0.0).any():
        raise ValueError("sigmas must contain finite strictly positive values")

    t_arr = _to_float64_array(t_grid).reshape(-1)
    if t_arr.size == 0 or not np.isfinite(t_arr).all():
        raise ValueError("t_grid must be non-empty and finite")

    s_ref_sq = s_ref ** 2
    raw_kappa = np.empty(t_arr.shape[0], dtype=np.float64)
    pre_kappa = np.empty(t_arr.shape[0], dtype=np.float64)

    for idx, t_val in enumerate(t_arr):
        raw_eigs = (1.0 - t_val) ** 2 + (t_val ** 2) * s_ref_sq
        raw_kappa[idx] = float(np.max(raw_eigs) / np.min(raw_eigs))
        if preconditioner.mode in ("none", "xpred_jit"):
            pre_eigs = raw_eigs
        else:
            t_tensor = torch.tensor([float(t_val)], device=preconditioner.sigmas.device, dtype=torch.float32)
            c_in, _, _ = preconditioner.wiener_coeffs(t_tensor)
            c_in_np = c_in.detach().cpu().to(dtype=torch.float64).reshape(-1).numpy()
            pre_eigs = (c_in_np ** 2) * raw_eigs
        pre_kappa[idx] = float(np.max(pre_eigs) / np.min(pre_eigs))

    return {
        "t_grid": t_arr,
        "raw_condition_number": raw_kappa,
        "preconditioned_condition_number": pre_kappa,
        "reduction_ratio": raw_kappa / pre_kappa,
    }


def parseval_loss_gap(
    preconditioner: PatchWienerPreconditioner,
    x_t: torch.Tensor,
    t: torch.Tensor,
    pred_v: torch.Tensor,
    target_v: torch.Tensor,
) -> dict[str, float]:
    _ = (x_t, t)
    if pred_v.shape != target_v.shape:
        raise ValueError(f"pred_v shape {tuple(pred_v.shape)} does not match target_v shape {tuple(target_v.shape)}")

    device = pred_v.device
    with torch.autocast(device_type=device.type, enabled=False):
        pixel_mse = float(F.mse_loss(pred_v.float(), target_v.float()).item())
        if preconditioner.adapter is not None:
            pred_tokens, _ = preconditioner.adapter.patchify(pred_v)
            target_tokens, _ = preconditioner.adapter.patchify(target_v)
        elif pred_v.ndim == 2:
            pred_tokens = pred_v.unsqueeze(1)
            target_tokens = target_v.unsqueeze(1)
        elif pred_v.ndim == 3:
            pred_tokens = pred_v
            target_tokens = target_v
        else:
            raise ValueError(
                f"Expected 2D or 3D tensors when adapter is None, got shape {tuple(pred_v.shape)}"
            )

        q_f = preconditioner.basis.to(device=device, dtype=torch.float32)
        pred_rot = pred_tokens.float() @ q_f.T
        target_rot = target_tokens.float() @ q_f.T
        basis_mse = float(F.mse_loss(pred_rot, target_rot).item())

    abs_gap = abs(pixel_mse - basis_mse)
    rel_gap = abs_gap / max(pixel_mse, 1e-12)
    return {
        "pixel_mse": pixel_mse,
        "basis_mse": basis_mse,
        "abs_gap": abs_gap,
        "rel_gap": rel_gap,
    }
