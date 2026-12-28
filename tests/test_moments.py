# Copyright (c) 2026 patch-wiener-flow contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from patch_wiener_flow.bases import canonicalize_eigenvectors
from patch_wiener_flow.moments import (
    MOMENTS_SCHEMA_VERSION,
    PatchCovarianceMoments,
    StreamingCovarianceEstimator,
    estimate_patch_moments,
)
from patch_wiener_flow.patchify import PatchAdapter
from patch_wiener_flow.synthetic import (
    make_powerlaw_covariance,
    sample_grf_images,
    sample_grf_patches,
)


def _batch_mean_and_cov(patches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(patches, dtype=np.float64)
    mean = x.mean(axis=0)
    centered = x - mean
    cov = (centered.T @ centered) / float(x.shape[0])
    cov = 0.5 * (cov + cov.T)
    return mean, cov


def test_streaming_matches_batch_single_stream() -> None:
    dim = 48
    cov_true = make_powerlaw_covariance(
        patch_shape=(4, 4),
        channels=3,
        alpha=1.5,
        ridge_eps=1e-9,
    )
    rng = np.random.default_rng(101)
    mean_true = rng.normal(loc=0.3, scale=0.7, size=dim)
    patches = sample_grf_patches(n_samples=2048, cov=cov_true, mean=mean_true, seed=11)
    batch_mean, batch_cov = _batch_mean_and_cov(patches)

    est = StreamingCovarianceEstimator(dim=dim, ridge_eps=1e-12, shrinkage="none")
    est.update(patches[:13])
    est.update(patches[13:141].reshape(4, 32, dim))
    est.update(torch.from_numpy(patches[141:717]))
    est.update(torch.from_numpy(patches[717:1357].reshape(16, 40, dim)))
    est.update(patches[1357:])
    moments = est.finalize(patch_shape=(4, 4), channels=3)

    assert moments.count == 2048
    assert moments.dim == dim
    assert moments.patch_shape == (4, 4)
    assert moments.channels == 3
    assert moments.shrinkage_delta == 0.0
    assert moments.schema_version == MOMENTS_SCHEMA_VERSION == 1
    assert np.max(np.abs(moments.mean - batch_mean)) < 1e-12
    assert np.max(np.abs(moments.cov - batch_cov)) < 1e-12
    assert np.all(np.diff(moments.eigvals) <= 0.0)
    np.testing.assert_allclose(moments.basis, moments.eigvecs.T, atol=1e-14)
    np.testing.assert_allclose(moments.sigmas, np.sqrt(moments.eigvals), atol=1e-14)
    assert np.isclose(
        moments.scalar_sigma,
        float(np.sqrt(np.mean(moments.eigvals))),
        rtol=1e-14,
        atol=1e-14,
    )
    assert np.isclose(
        moments.condition_number,
        float(moments.eigvals[0] / moments.eigvals[-1]),
        rtol=1e-14,
        atol=1e-14,
    )


def test_streaming_merge_matches_batch_uneven_workers() -> None:
    dim = 48
    cov_true = make_powerlaw_covariance(
        patch_shape=(4, 4),
        channels=3,
        alpha=1.2,
        ridge_eps=1e-9,
    )
    mean_true = np.linspace(-0.5, 0.5, dim, dtype=np.float64)
    patches = sample_grf_patches(n_samples=2048, cov=cov_true, mean=mean_true, seed=23)
    batch_mean, batch_cov = _batch_mean_and_cov(patches)

    splits = [patches[:1], patches[1:18], patches[18:337], patches[337:]]
    workers = []
    for chunk in splits:
        worker = StreamingCovarianceEstimator(dim=dim, ridge_eps=1e-12, shrinkage="none")
        worker.update(chunk)
        workers.append(worker)

    merged_seq = StreamingCovarianceEstimator(dim=dim, ridge_eps=1e-12, shrinkage="none")
    for worker in workers:
        merged_seq.merge(worker)
    m_seq = merged_seq.finalize()

    left = StreamingCovarianceEstimator(dim=dim, ridge_eps=1e-12, shrinkage="none")
    left.update(splits[0]).merge(workers[1])
    right = StreamingCovarianceEstimator(dim=dim, ridge_eps=1e-12, shrinkage="none")
    right.update(splits[2]).merge(workers[3])
    m_tree = left.merge(right).finalize()

    for moments in (m_seq, m_tree):
        assert moments.count == 2048
        assert np.max(np.abs(moments.mean - batch_mean)) < 1e-12
        assert np.max(np.abs(moments.cov - batch_cov)) < 1e-12

    wrong_dim = StreamingCovarianceEstimator(dim=16, ridge_eps=1e-6)
    with pytest.raises(ValueError):
        merged_seq.merge(wrong_dim)


def test_ledoit_wolf_shrinkage_rank_deficient_and_pd_floor() -> None:
    dim = 48
    ridge_eps = 1e-6
    cov_true = make_powerlaw_covariance(
        patch_shape=(4, 4),
        channels=3,
        alpha=2.0,
        ridge_eps=ridge_eps,
    )
    patches = sample_grf_patches(n_samples=16, cov=cov_true, seed=31)

    est_none = StreamingCovarianceEstimator(dim=dim, ridge_eps=ridge_eps, shrinkage="none")
    est_none.update(patches)
    m_none = est_none.finalize(patch_shape=(4, 4), channels=3)

    est_lw = StreamingCovarianceEstimator(
        dim=dim,
        ridge_eps=ridge_eps,
        shrinkage="ledoit_wolf",
    )
    est_lw.update(patches)
    m_lw = est_lw.finalize(patch_shape=(4, 4), channels=3)

    assert m_none.shrinkage_delta == 0.0
    assert 0.0 < m_lw.shrinkage_delta <= 1.0
    assert m_lw.condition_number < m_none.condition_number
    for moments in (m_none, m_lw):
        assert float(moments.eigvals.min()) >= ridge_eps
        min_eigh = float(np.linalg.eigvalsh(moments.cov).min())
        assert min_eigh > 0.0
        assert min_eigh >= ridge_eps - 1e-12

    w1 = StreamingCovarianceEstimator(dim=dim, ridge_eps=ridge_eps, shrinkage="ledoit_wolf")
    w2 = StreamingCovarianceEstimator(dim=dim, ridge_eps=ridge_eps, shrinkage="ledoit_wolf")
    w3 = StreamingCovarianceEstimator(dim=dim, ridge_eps=ridge_eps, shrinkage="ledoit_wolf")
    w1.update(patches[:3])
    w2.update(patches[3:9])
    w3.update(patches[9:])
    m_lw_merged = w1.merge(w2).merge(w3).finalize(patch_shape=(4, 4), channels=3)

    assert abs(m_lw_merged.shrinkage_delta - m_lw.shrinkage_delta) < 1e-12
    assert np.max(np.abs(m_lw_merged.mean - m_lw.mean)) < 1e-12
    assert np.max(np.abs(m_lw_merged.cov - m_lw.cov)) < 1e-12
    assert np.max(np.abs(m_lw_merged.eigvals - m_lw.eigvals)) < 1e-12


def test_canonical_eigenvector_sign_stability() -> None:
    rng = np.random.default_rng(42)
    q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    q_orig = q.copy()
    canon_a = canonicalize_eigenvectors(q)
    np.testing.assert_array_equal(q, q_orig)

    signs = rng.choice([-1.0, 1.0], size=16)
    canon_b = canonicalize_eigenvectors(q * signs[None, :])
    np.testing.assert_allclose(canon_a, canon_b, atol=1e-15)

    for col in range(16):
        max_idx = int(np.argmax(np.abs(canon_a[:, col])))
        assert canon_a[max_idx, col] > 0.0

    cov_distinct = np.diag(np.geomspace(10.0, 0.1, 12))
    rot, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    cov_rot = rot @ cov_distinct @ rot.T
    patches = sample_grf_patches(n_samples=1024, cov=cov_rot, seed=55)

    m_fwd = StreamingCovarianceEstimator(dim=12, ridge_eps=1e-9).update(patches).finalize()
    perm = rng.permutation(patches.shape[0])
    m_perm = (
        StreamingCovarianceEstimator(dim=12, ridge_eps=1e-9)
        .update(patches[perm])
        .finalize()
    )
    np.testing.assert_allclose(m_fwd.eigvecs, m_perm.eigvecs, atol=1e-10)
    np.testing.assert_allclose(m_fwd.basis, m_perm.basis, atol=1e-10)


@pytest.mark.parametrize("suffix", [".npz", ".pt"])
@pytest.mark.parametrize(
    ("patch_shape", "channels"),
    [((4, 4), 3), (None, None)],
)
def test_serialization_roundtrip_npz_and_pt(
    tmp_path: Path,
    suffix: str,
    patch_shape: tuple[int, ...] | None,
    channels: int | None,
) -> None:
    cov_true = make_powerlaw_covariance(patch_shape=(4, 4), channels=3, alpha=2.0)
    patches = sample_grf_patches(n_samples=128, cov=cov_true, seed=71)
    moments = (
        StreamingCovarianceEstimator(dim=48, ridge_eps=1e-6, shrinkage="ledoit_wolf")
        .update(patches)
        .finalize(patch_shape=patch_shape, channels=channels)
    )

    out_path = tmp_path / f"moments{suffix}"
    saved_path = moments.save(out_path)
    assert saved_path == out_path
    assert out_path.exists()

    loaded = PatchCovarianceMoments.load(out_path)
    assert loaded.schema_version == MOMENTS_SCHEMA_VERSION == 1
    assert loaded.count == moments.count
    assert loaded.dim == moments.dim
    assert loaded.patch_shape == moments.patch_shape
    assert loaded.channels == moments.channels
    assert loaded.ridge_eps == moments.ridge_eps
    assert loaded.shrinkage_delta == moments.shrinkage_delta
    assert loaded.scalar_sigma == moments.scalar_sigma
    assert loaded.condition_number == moments.condition_number
    np.testing.assert_array_equal(loaded.mean, moments.mean)
    np.testing.assert_array_equal(loaded.cov, moments.cov)
    np.testing.assert_array_equal(loaded.eigvals, moments.eigvals)
    np.testing.assert_array_equal(loaded.eigvecs, moments.eigvecs)
    np.testing.assert_array_equal(loaded.basis, moments.basis)
    np.testing.assert_array_equal(loaded.sigmas, moments.sigmas)


def test_serialization_invalid_schema_and_suffix(tmp_path: Path) -> None:
    cov_true = make_powerlaw_covariance(patch_shape=(2, 2), channels=2, alpha=1.5)
    patches = sample_grf_patches(n_samples=64, cov=cov_true, seed=83)
    moments = (
        StreamingCovarianceEstimator(dim=8, ridge_eps=1e-6)
        .update(patches)
        .finalize(patch_shape=(2, 2), channels=2)
    )

    bad_suffix = tmp_path / "moments.json"
    with pytest.raises(ValueError):
        moments.save(bad_suffix)
    bad_suffix.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        PatchCovarianceMoments.load(bad_suffix)

    npz_path = tmp_path / "bad_schema.npz"
    moments.save(npz_path)
    with np.load(npz_path, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    payload["schema_version"] = np.array(99, dtype=np.int64)
    np.savez(npz_path, **payload)
    with pytest.raises(ValueError):
        PatchCovarianceMoments.load(npz_path)

    pt_path = tmp_path / "bad_schema.pt"
    moments.save(pt_path)
    pt_payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    pt_payload["schema_version"] = 99
    torch.save(pt_payload, pt_path)
    with pytest.raises(ValueError):
        PatchCovarianceMoments.load(pt_path)


def test_estimate_patch_moments_on_grf_images_and_labeled_batches() -> None:
    images = sample_grf_images(
        n_images=16,
        channels=3,
        height=16,
        width=16,
        alpha=2.0,
        color_corr=0.85,
        seed=7,
    )
    adapter = PatchAdapter(layout="image2d", patch_size=4)

    m_single = estimate_patch_moments(
        images,
        adapter=adapter,
        ridge_eps=1e-6,
        shrinkage="ledoit_wolf",
    )

    labeled_batches = [
        (images[:3], torch.zeros(3, dtype=torch.long)),
        (images[3:10], torch.ones(7, dtype=torch.long)),
        (images[10:], torch.full((6,), 2, dtype=torch.long)),
    ]
    m_batches = estimate_patch_moments(
        labeled_batches,
        adapter=adapter,
        ridge_eps=1e-6,
        shrinkage="ledoit_wolf",
    )

    assert m_single.count == 16 * 16
    assert m_single.dim == 48
    assert m_single.patch_shape == (4, 4)
    assert m_single.channels == 3
    assert m_batches.count == m_single.count
    assert m_batches.patch_shape == (4, 4)
    assert m_batches.channels == 3
    assert np.max(np.abs(m_batches.mean - m_single.mean)) < 1e-12
    assert np.max(np.abs(m_batches.cov - m_single.cov)) < 1e-12
    assert abs(m_batches.shrinkage_delta - m_single.shrinkage_delta) < 1e-12
