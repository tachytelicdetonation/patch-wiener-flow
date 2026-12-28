# Copyright (c) 2026 patch-wiener-flow contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .bases import (
    assert_orthonormal,
    canonicalize_eigenvectors,
    dct_1d_matrix,
    dct_nd_patch_basis,
    haar_1d_matrix,
    mallat_haar_patch_basis,
)
from .diagnostics import (
    analytical_lmmse_mse,
    measure_jacobian_conditioning,
    mode_gradient_weights,
    parseval_loss_gap,
)
from .moments import (
    MOMENTS_SCHEMA_VERSION,
    PatchCovarianceMoments,
    StreamingCovarianceEstimator,
    estimate_patch_moments,
)
from .patchify import PatchAdapter
from .preconditioner import (
    SUPPORTED_MODES,
    PatchWienerPreconditioner,
    PreconditionedFlowModel,
    PreconditionerState,
)
from .synthetic import (
    SyntheticGRFConfig,
    make_powerlaw_covariance,
    sample_grf_images,
    sample_grf_patches,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PatchAdapter",
    "dct_1d_matrix",
    "dct_nd_patch_basis",
    "haar_1d_matrix",
    "mallat_haar_patch_basis",
    "canonicalize_eigenvectors",
    "assert_orthonormal",
    "MOMENTS_SCHEMA_VERSION",
    "PatchCovarianceMoments",
    "StreamingCovarianceEstimator",
    "estimate_patch_moments",
    "SUPPORTED_MODES",
    "PreconditionerState",
    "PatchWienerPreconditioner",
    "PreconditionedFlowModel",
    "analytical_lmmse_mse",
    "mode_gradient_weights",
    "measure_jacobian_conditioning",
    "parseval_loss_gap",
    "SyntheticGRFConfig",
    "make_powerlaw_covariance",
    "sample_grf_patches",
    "sample_grf_images",
]
