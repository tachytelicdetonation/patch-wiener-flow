# Copyright (c) 2026 patch-wiener-flow contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import numpy as np
import pytest
import torch

from patch_wiener_flow.bases import (
    assert_orthonormal,
    dct_1d_matrix,
    dct_nd_patch_basis,
    haar_1d_matrix,
    mallat_haar_patch_basis,
)
from patch_wiener_flow.patchify import PatchAdapter


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7, 8, 16])
def test_dct_1d_orthonormality_and_dc_row(n: int) -> None:
    mat = dct_1d_matrix(n)
    assert mat.dtype == np.float64
    assert mat.shape == (n, n)
    eye = np.eye(n, dtype=np.float64)
    assert np.max(np.abs(mat @ mat.T - eye)) < 1e-12
    assert np.max(np.abs(mat.T @ mat - eye)) < 1e-12
    np.testing.assert_allclose(mat[0], np.full(n, 1.0 / np.sqrt(n)), atol=1e-13)


@pytest.mark.parametrize("bad_n", [0, -1, -4])
def test_dct_1d_invalid_size(bad_n: int) -> None:
    with pytest.raises(ValueError):
        dct_1d_matrix(bad_n)


@pytest.mark.parametrize(
    ("patch_shape", "channels"),
    [
        ((8,), 2),
        (4, 3),
        ((4, 4), 3),
        ((4, 8), 3),
        ((2, 4, 6), 2),
    ],
)
def test_dct_nd_patch_basis_orthonormality_and_kronecker(
    patch_shape: int | tuple[int, ...],
    channels: int,
) -> None:
    basis = dct_nd_patch_basis(patch_shape, channels=channels)
    axes = (patch_shape, patch_shape) if isinstance(patch_shape, int) else patch_shape
    spatial_dim = int(np.prod(axes))
    total_dim = channels * spatial_dim

    assert basis.dtype == np.float64
    assert basis.shape == (total_dim, total_dim)
    eye = np.eye(total_dim, dtype=np.float64)
    assert np.max(np.abs(basis @ basis.T - eye)) < 1e-12
    assert np.max(np.abs(basis.T @ basis - eye)) < 1e-12

    spatial = dct_1d_matrix(axes[0])
    for ax in axes[1:]:
        spatial = np.kron(spatial, dct_1d_matrix(ax))

    for c_row in range(channels):
        r0 = c_row * spatial_dim
        r1 = r0 + spatial_dim
        for c_col in range(channels):
            k0 = c_col * spatial_dim
            k1 = k0 + spatial_dim
            block = basis[r0:r1, k0:k1]
            if c_row == c_col:
                np.testing.assert_allclose(block, spatial, atol=1e-13)
            else:
                np.testing.assert_allclose(block, 0.0, atol=1e-15)


def test_dct_nd_int_matches_square_tuple() -> None:
    np.testing.assert_array_equal(
        dct_nd_patch_basis(4, channels=3),
        dct_nd_patch_basis((4, 4), channels=3),
    )


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_haar_1d_orthonormality(n: int) -> None:
    h = haar_1d_matrix(n)
    assert h.dtype == np.float64
    assert h.shape == (n, n)
    eye = np.eye(n, dtype=np.float64)
    assert np.max(np.abs(h @ h.T - eye)) < 1e-12
    assert np.max(np.abs(h.T @ h - eye)) < 1e-12
    np.testing.assert_allclose(h[0], np.full(n, 1.0 / np.sqrt(n)), atol=1e-13)
    if n > 1:
        np.testing.assert_allclose(h[1:].sum(axis=1), 0.0, atol=1e-13)


@pytest.mark.parametrize("bad_n", [0, -2, 3, 5, 6, 12])
def test_haar_1d_non_power_of_two_raises(bad_n: int) -> None:
    with pytest.raises(ValueError):
        haar_1d_matrix(bad_n)


@pytest.mark.parametrize(
    ("patch_size", "expected_tier_counts"),
    [
        (2, {0: 1, 1: 3}),
        (4, {0: 1, 1: 3, 2: 12}),
        (8, {0: 1, 1: 3, 2: 12, 3: 48}),
    ],
)
@pytest.mark.parametrize("channels", [1, 3])
def test_mallat_haar_patch_basis_orthonormality_and_tiers(
    patch_size: int,
    expected_tier_counts: dict[int, int],
    channels: int,
) -> None:
    basis, tiers = mallat_haar_patch_basis(patch_size=patch_size, channels=channels)
    dim = channels * patch_size * patch_size
    assert basis.dtype == np.float64
    assert basis.shape == (dim, dim)
    assert tiers.dtype == np.int64
    assert tiers.shape == (dim,)

    eye = np.eye(dim, dtype=np.float64)
    assert np.max(np.abs(basis @ basis.T - eye)) < 1e-12
    assert np.max(np.abs(basis.T @ basis - eye)) < 1e-12

    spatial_tiers = np.array(
        [
            max(r.bit_length(), c.bit_length())
            for r in range(patch_size)
            for c in range(patch_size)
        ],
        dtype=np.int64,
    )
    expected_tiers = np.tile(spatial_tiers, channels)
    np.testing.assert_array_equal(tiers, expected_tiers)

    unique_tiers, counts = np.unique(tiers, return_counts=True)
    actual_counts = {int(t): int(cnt) for t, cnt in zip(unique_tiers, counts)}
    scaled_expected = {t: cnt * channels for t, cnt in expected_tier_counts.items()}
    assert actual_counts == scaled_expected


@pytest.mark.parametrize("bad_patch_size", [0, -4, 3, 5, 6, 10])
def test_mallat_haar_invalid_patch_size_raises(bad_patch_size: int) -> None:
    with pytest.raises(ValueError):
        mallat_haar_patch_basis(patch_size=bad_patch_size, channels=3)


def test_assert_orthonormal_valid_and_invalid() -> None:
    valid_np = dct_nd_patch_basis((4, 4), channels=2)
    assert_orthonormal(valid_np, atol=1e-12)
    assert_orthonormal(torch.from_numpy(valid_np), atol=1e-12)
    assert_orthonormal(torch.eye(8, dtype=torch.float32), atol=1e-6)

    with pytest.raises(ValueError):
        assert_orthonormal(2.0 * np.eye(4))

    perturbed = np.eye(4)
    perturbed[0, 1] = 1e-2
    with pytest.raises(ValueError):
        assert_orthonormal(perturbed, atol=1e-6)

    with pytest.raises(ValueError):
        assert_orthonormal(np.eye(4, 3))

    with pytest.raises(ValueError):
        assert_orthonormal(np.ones((4,)))

    with pytest.raises(ValueError):
        assert_orthonormal(np.zeros((2, 4, 4)))

    nan_mat = np.eye(4)
    nan_mat[0, 0] = np.nan
    with pytest.raises(ValueError):
        assert_orthonormal(nan_mat)

    inf_tensor = torch.eye(4)
    inf_tensor[1, 1] = float("inf")
    with pytest.raises(ValueError):
        assert_orthonormal(inf_tensor)


def test_patch_adapter_roundtrip_tokens() -> None:
    adapter = PatchAdapter(layout="tokens", patch_size=4)
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(3, 17, 48, generator=gen)
    tokens, meta = adapter.patchify(x)
    assert meta["layout"] == "tokens"
    assert meta["shape"] == (3, 17, 48)
    assert torch.equal(tokens, x)
    restored = adapter.unpatchify(tokens, meta)
    assert torch.equal(restored, x)


@pytest.mark.parametrize(
    ("shape", "patch_size", "expected_tokens_shape"),
    [
        ((2, 3, 32, 32), 4, (2, 64, 48)),
        ((2, 3, 24, 40), (4, 8), (2, 30, 96)),
    ],
)
def test_patch_adapter_roundtrip_image2d(
    shape: tuple[int, int, int, int],
    patch_size: int | tuple[int, int],
    expected_tokens_shape: tuple[int, int, int],
) -> None:
    adapter = PatchAdapter(layout="image2d", patch_size=patch_size)
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(*shape, generator=gen)
    tokens, meta = adapter.patchify(x)
    assert tokens.shape == expected_tokens_shape
    assert meta["layout"] == "image2d"
    assert meta["shape"] == shape

    ph, pw = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
    b, c, h, w = shape
    expected_tokens = (
        x.reshape(b, c, h // ph, ph, w // pw, pw)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(b, (h // ph) * (w // pw), c * ph * pw)
    )
    assert torch.equal(tokens, expected_tokens)

    restored = adapter.unpatchify(tokens, meta)
    assert torch.equal(restored, x)


@pytest.mark.parametrize(
    ("shape", "patch_size", "expected_tokens_shape"),
    [
        ((2, 3, 4, 16, 16), 4, (2, 16, 192)),
        ((2, 3, 6, 16, 24), (2, 4, 8), (2, 36, 192)),
    ],
)
def test_patch_adapter_roundtrip_video3d(
    shape: tuple[int, int, int, int, int],
    patch_size: int | tuple[int, int, int],
    expected_tokens_shape: tuple[int, int, int],
) -> None:
    adapter = PatchAdapter(layout="video3d", patch_size=patch_size)
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(*shape, generator=gen)
    tokens, meta = adapter.patchify(x)
    assert tokens.shape == expected_tokens_shape
    assert meta["layout"] == "video3d"
    assert meta["shape"] == shape

    restored = adapter.unpatchify(tokens, meta)
    assert torch.equal(restored, x)


def test_patch_adapter_errors() -> None:
    with pytest.raises(ValueError):
        PatchAdapter(layout="invalid", patch_size=4)

    with pytest.raises(ValueError):
        PatchAdapter(layout="image2d", patch_size=0)

    with pytest.raises(ValueError):
        PatchAdapter(layout="image2d", patch_size=(4, 4, 4))

    with pytest.raises(ValueError):
        PatchAdapter(layout="video3d", patch_size=(4, 4))

    img_adapter = PatchAdapter(layout="image2d", patch_size=(4, 8))
    with pytest.raises(ValueError):
        img_adapter.patchify(torch.randn(2, 3, 25, 40))
    with pytest.raises(ValueError):
        img_adapter.patchify(torch.randn(2, 3, 24, 36))
    with pytest.raises(ValueError):
        img_adapter.patchify(torch.randn(2, 16, 48))

    vid_adapter = PatchAdapter(layout="video3d", patch_size=(2, 4, 8))
    with pytest.raises(ValueError):
        vid_adapter.patchify(torch.randn(2, 3, 5, 16, 24))
    with pytest.raises(ValueError):
        vid_adapter.patchify(torch.randn(2, 3, 16, 24))

    tok_adapter = PatchAdapter(layout="tokens", patch_size=4)
    with pytest.raises(ValueError):
        tok_adapter.patchify(torch.randn(2, 3, 16, 16))
