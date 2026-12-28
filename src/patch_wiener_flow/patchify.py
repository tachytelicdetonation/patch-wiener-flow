# Copyright (c) 2026 patch-wiener-flow contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import Any, Literal

import torch

_VALID_LAYOUTS = ("tokens", "image2d", "video3d")


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _normalize_patch_size(
    layout: Literal["tokens", "image2d", "video3d"],
    patch_size: int | tuple[int, ...],
) -> tuple[int, ...]:
    if layout == "tokens":
        if isinstance(patch_size, int) and not isinstance(patch_size, bool):
            return (_validate_positive_int(patch_size, "patch_size"),)
        if isinstance(patch_size, tuple):
            return tuple(_validate_positive_int(v, "patch_size") for v in patch_size)
        raise ValueError(f"patch_size must be an int or tuple of ints, got {patch_size!r}")

    expected_ndim = 2 if layout == "image2d" else 3
    if isinstance(patch_size, int) and not isinstance(patch_size, bool):
        p = _validate_positive_int(patch_size, "patch_size")
        return (p,) * expected_ndim
    if isinstance(patch_size, tuple) and len(patch_size) == expected_ndim:
        return tuple(_validate_positive_int(v, "patch_size") for v in patch_size)
    raise ValueError(
        f"For layout={layout!r}, patch_size must be a positive int or {expected_ndim}-tuple of positive ints, "
        f"got {patch_size!r}"
    )


class PatchAdapter:
    def __init__(
        self,
        layout: Literal["tokens", "image2d", "video3d"] = "image2d",
        patch_size: int | tuple[int, ...] = 4,
    ) -> None:
        if layout not in _VALID_LAYOUTS:
            raise ValueError(f"Unsupported layout {layout!r}; expected one of {_VALID_LAYOUTS}")
        self.layout: Literal["tokens", "image2d", "video3d"] = layout
        self.patch_size: tuple[int, ...] = _normalize_patch_size(layout, patch_size)

    def patchify(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(x).__name__}")

        if self.layout == "tokens":
            if x.ndim != 3:
                raise ValueError(f"Layout 'tokens' requires 3D tensor (B, N, D), got shape {tuple(x.shape)}")
            return x, {"layout": "tokens", "shape": tuple(x.shape)}

        if self.layout == "image2d":
            if x.ndim != 4:
                raise ValueError(f"Layout 'image2d' requires 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")
            b, c, h, w = x.shape
            ph, pw = self.patch_size
            if h % ph != 0 or w % pw != 0:
                raise ValueError(
                    f"Spatial shape ({h}, {w}) is not divisible by patch_size ({ph}, {pw})"
                )
            gh, gw = h // ph, w // pw
            tokens = (
                x.reshape(b, c, gh, ph, gw, pw)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(b, gh * gw, c * ph * pw)
            )
            meta: dict[str, Any] = {
                "layout": "image2d",
                "shape": (b, c, h, w),
                "grid": (gh, gw),
                "patch_size": (ph, pw),
                "channels": c,
            }
            return tokens, meta

        if x.ndim != 5:
            raise ValueError(f"Layout 'video3d' requires 5D tensor (B, C, T, H, W), got shape {tuple(x.shape)}")
        b, c, t, h, w = x.shape
        pt, ph, pw = self.patch_size
        if t % pt != 0 or h % ph != 0 or w % pw != 0:
            raise ValueError(
                f"Spatiotemporal shape ({t}, {h}, {w}) is not divisible by patch_size ({pt}, {ph}, {pw})"
            )
        gt, gh, gw = t // pt, h // ph, w // pw
        tokens = (
            x.reshape(b, c, gt, pt, gh, ph, gw, pw)
            .permute(0, 2, 4, 6, 1, 3, 5, 7)
            .reshape(b, gt * gh * gw, c * pt * ph * pw)
        )
        meta = {
            "layout": "video3d",
            "shape": (b, c, t, h, w),
            "grid": (gt, gh, gw),
            "patch_size": (pt, ph, pw),
            "channels": c,
        }
        return tokens, meta

    def unpatchify(self, tokens: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
        if not isinstance(tokens, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(tokens).__name__}")
        if tokens.ndim != 3:
            raise ValueError(f"Expected 3D token tensor (B, N, D), got shape {tuple(tokens.shape)}")
        meta_layout = meta.get("layout")
        if meta_layout != self.layout:
            raise ValueError(f"Metadata layout {meta_layout!r} does not match adapter layout {self.layout!r}")

        if self.layout == "tokens":
            expected_shape = tuple(meta["shape"])
            if tuple(tokens.shape) != expected_shape:
                raise ValueError(
                    f"Token shape {tuple(tokens.shape)} does not match expected shape {expected_shape}"
                )
            return tokens

        if self.layout == "image2d":
            shape = tuple(meta["shape"])
            gh, gw = meta["grid"]
            ph, pw = meta["patch_size"]
            c = int(meta["channels"])
            if len(shape) != 4:
                raise ValueError(f"Expected 4D metadata shape for 'image2d', got {shape}")
            b = int(shape[0])
            if (ph, pw) != self.patch_size:
                raise ValueError(f"Metadata patch_size {(ph, pw)} does not match adapter patch_size {self.patch_size}")
            if shape != (b, c, gh * ph, gw * pw):
                raise ValueError(f"Inconsistent 'image2d' metadata: {meta}")
            expected_tokens = (b, gh * gw, c * ph * pw)
            if tuple(tokens.shape) != expected_tokens:
                raise ValueError(
                    f"Token shape {tuple(tokens.shape)} does not match expected shape {expected_tokens}"
                )
            return (
                tokens.reshape(b, gh, gw, c, ph, pw)
                .permute(0, 3, 1, 4, 2, 5)
                .reshape(b, c, gh * ph, gw * pw)
            )

        shape = tuple(meta["shape"])
        gt, gh, gw = meta["grid"]
        pt, ph, pw = meta["patch_size"]
        c = int(meta["channels"])
        if len(shape) != 5:
            raise ValueError(f"Expected 5D metadata shape for 'video3d', got {shape}")
        b = int(shape[0])
        if (pt, ph, pw) != self.patch_size:
            raise ValueError(f"Metadata patch_size {(pt, ph, pw)} does not match adapter patch_size {self.patch_size}")
        if shape != (b, c, gt * pt, gh * ph, gw * pw):
            raise ValueError(f"Inconsistent 'video3d' metadata: {meta}")
        expected_tokens = (b, gt * gh * gw, c * pt * ph * pw)
        if tuple(tokens.shape) != expected_tokens:
            raise ValueError(
                f"Token shape {tuple(tokens.shape)} does not match expected shape {expected_tokens}"
            )
        return (
            tokens.reshape(b, gt, gh, gw, c, pt, ph, pw)
            .permute(0, 4, 1, 5, 2, 6, 3, 7)
            .reshape(b, c, gt * pt, gh * ph, gw * pw)
        )
