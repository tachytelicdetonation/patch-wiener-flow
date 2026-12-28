<img src="assets/icon.svg" width="64" height="64" alt="">

# patch-wiener-flow

[![CI](https://github.com/tachytelicdetonation/patch-wiener-flow/actions/workflows/ci.yml/badge.svg)](https://github.com/tachytelicdetonation/patch-wiener-flow/actions/workflows/ci.yml)
[![Interactive Explainer](https://img.shields.io/badge/Interactive-Explainer-0891b2)](https://tachytelicdetonation.github.io/patch-wiener-flow/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

**Exact patch-covariance Wiener preconditioning for flow-matching generative models — zero trainable parameters, zero extra FLOPs, Parseval-isometric Euclidean MSE.**

Natural image patches exhibit severe spectral anisotropy (on CIFAR-10 `4×4×3` patches, covariance condition number $\kappa = \lambda_1 / \lambda_{48} \approx 390{,}236$), while rectified-flow transport noise $x_0 \sim \mathcal{N}(0, I)$ is isotropic. `patch-wiener-flow` diagonalizes the empirical patch covariance once via streaming estimation, applies exact closed-form per-eigenmode Wiener preconditioning $(c_{\text{in}}^{(k)}, c_{\text{skip}}^{(k)}, c_{\text{out}}^{(k)})$, and wraps any token-space backbone (2D images, 3D video, or generic token flows) with **zero added trainable parameters**.

- **Zero trainable parameters & zero extra FLOPs**: frozen orthogonal basis and per-mode standard deviations registered as PyTorch buffers (`9.775M` params, `0.849` GFLOPs — identical to baseline `DiT-S`).
- **Exact unit-variance inputs & residuals**: whitens every patch eigenmode at every timestep $t \in [0, 1]$ and initializes the model at the exact per-eigenmode linear MMSE velocity at step 0 (`-75.2%` initial loss drop on CIFAR-10).
- **Parseval-isometric Euclidean MSE**: keeps training in untouched pixel/token velocity MSE (`equalized_loss=False`), avoiding the `>10⁵×` tail-mode gradient explosion of EDM's `1/c_out²` equalized loss (`-7.64` Clean-FID better than equalized loss).
- **Layout-agnostic**: first-class `PatchAdapter` for `"image2d"`, `"video3d"`, and `"tokens"`, plus streaming Chan-Golub-LeVeque covariance estimation with analytical Ledoit-Wolf shrinkage.

## Installation

```bash
pip install -e .
```

With `uv` and development/test dependencies:

```bash
uv pip install -e ".[dev]"
```

Requires Python `>= 3.10`, `torch >= 2.0`, and `numpy >= 1.24`.

## Quickstart

```python
import torch
from patch_wiener_flow import (
    PatchAdapter,
    PatchWienerPreconditioner,
    PreconditionedFlowModel,
    estimate_patch_moments,
    sample_grf_images,
)

images = sample_grf_images(n_images=128, channels=3, height=32, width=32, alpha=2.0, seed=42)

adapter = PatchAdapter(layout="image2d", patch_size=4)
moments = estimate_patch_moments(images, adapter=adapter, shrinkage="ledoit_wolf")
precond = PatchWienerPreconditioner.from_moments(moments, mode="cov_wiener", adapter=adapter)

model = PreconditionedFlowModel(backbone, precond)

loss = model.compute_loss(images[:16])
loss.backward()

t = torch.rand(16)
x_t = (1.0 - t.view(-1, 1, 1, 1)) * torch.randn_like(images[:16]) + t.view(-1, 1, 1, 1) * images[:16]
pred_v = model(x_t, t)
```

`backbone` is any `nn.Module` accepting `(z_in: (B, N, D), t: (B,))` and returning `(B, N, D)` (ideally with a zero-initialized output head so `F_theta = 0` starts at the exact analytical LMMSE velocity).

Run the complete standalone quickstart (synthetic GRF, zero downloads, runs in `< 5s` on CPU/MPS):

```bash
python examples/quickstart_dit.py
```

## Method in Three Equations

Given empirical patch mean $\mu \in \mathbb{R}^D$ and covariance $\Sigma = V \Lambda V^\top$, set orthonormal basis $Q = V^\top$ and per-mode standard deviations $\sigma_k = \sqrt{\max(\lambda_k, \varepsilon)}$. For linear flow $x_t = (1-t)x_0 + t x_1$ with velocity $v = x_1 - x_0$ and centered rotated patches $z = (x_t - t\mu) Q^\top$:

$$c_{\text{in}}^{(k)}(t) = \frac{1}{\sqrt{(1-t)^2 + t^2 \sigma_k^2}}, \qquad c_{\text{skip}}^{(k)}(t) = \frac{t\sigma_k^2 - (1-t)}{(1-t)^2 + t^2 \sigma_k^2}, \qquad c_{\text{out}}^{(k)}(t) = \frac{\sigma_k}{\sqrt{(1-t)^2 + t^2 \sigma_k^2}}$$

$$\hat{v}(x_t, t) = \mu + \Bigl(c_{\text{skip}}(t) \odot z + c_{\text{out}}(t) \odot F_\theta\bigl(c_{\text{in}}(t) \odot z,\, t\bigr)\Bigr) Q$$

Because $Q^\top Q = I$, Euclidean pixel MSE is strictly isometric to eigenmode MSE by Parseval's identity:

$$\|\hat{v} - v\|_2^2 = \|(\hat{v} - v) Q^\top\|_2^2 = \sum_{k=1}^{D} \bigl(c_{\text{out}}^{(k)}(t)\bigr)^2 \bigl(F_{\theta,k} - r_k^*\bigr)^2$$

Leaving the velocity MSE untouched (`equalized_loss=False`) naturally weights each eigenmode residual by $(c_{\text{out}}^{(k)})^2$, suppressing noise-floor tail modes instead of exploding their gradients by $1/(c_{\text{out}}^{(k)})^2$.

## Verified Empirical Results

All runs below used a controlled 180s NVIDIA L4 training budget, identical `9.775M` parameters (`9.798M` on 100-class CIFAR-100), `0.849` forward GFLOPs, 35-NFE Heun ODE sampling (`cfg=1.0`, `5000` samples), `0.0%` detected memorization, immutable `harness_sha256: 9b7dd6282121282c`, and `eval_version: 2.0.0`.

### 1. 11-Arm CIFAR-10 Ladder & Attribution (`seed=42`)

| Arm | Description | Clean-FID-5k ↓ | FD-DINOv2 ↓ | Test Flow Loss ↓ | Step-0 Init Loss |
| --- | --- | ---: | ---: | ---: | ---: |
| `dit_s` | Baseline DiT-S | 86.65 | 1428.13 | 0.17565 | 1.25484 |
| `haar_noprecond_dit` | Haar rotation only (no Wiener) | 83.36 | 1420.78 | 0.17526 | — |
| `xpred_dit` | JiT x-prediction | 76.81 | 1401.64 | 0.17675 | — |
| `haar_3band_inonly_dit` | Haar 3-band input scaling only | 72.04 | 1398.89 | 0.17356 | — |
| `haar_scalar_dit` | Haar + scalar EDM | 70.25 | 1383.55 | 0.17314 | — |
| `cov_dit_eq` | Cov Wiener + equalized `1/c_out²` loss | 67.71 | 1374.28 | 0.17275 | — |
| `pixel_scalar_dit` | Pixel scalar EDM | 67.33 | 1358.53 | 0.17259 | 0.79702 |
| `dct_dit` | 2D DCT Wiener | 64.13 | 1345.51 | 0.17120 | 0.42290 |
| `pixel_3band_dit` | Pixel-space 3-band Wiener | 64.08 | 1352.24 | 0.17171 | — |
| `haar_3band_dit` | Mallat Haar 3-band Wiener | 63.60 | 1339.32 | 0.17126 | 0.47374 |
| **`cov_dit`** | **Exact Patch-Cov Wiener (Euclidean MSE)** | **60.08** | **1318.30** | **0.17065** | **0.31180** |

Replacing untouched Euclidean MSE with equalized `1/c_out²` loss (`cov_dit_eq`) degrades Clean-FID-5k by **`+7.64`** (`60.08 → 67.71`), directly confirming the tail-mode gradient amplification mechanism.

### 2. 3-Seed CIFAR-10 Confirmation (`seeds 42, 43, 44`, mean ± std)

| Arm | Clean-FID-5k ↓ | Δ vs `dit_s` | FD-DINOv2 ↓ | Test Flow Loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| `dit_s` | 86.43 ± 0.46 | — | 1433.1 ± 5.0 | 0.17574 ± 0.00008 |
| `pixel_scalar_dit` | 65.75 ± 1.43 | −20.68 | 1357.5 ± 4.4 | 0.17236 ± 0.00020 |
| **`cov_dit`** | **60.43 ± 0.34** | **−26.00** | **1318.2 ± 2.3** | **0.17064 ± 0.00003** |

`cov_dit` improves over `pixel_scalar_dit` by **`-5.32` Clean-FID-5k** with zero seed overlap.

### 3. Zero-Shot Transfer on CIFAR-100 (`seed=42`, 100 classes)

| Arm | Clean-FID-5k ↓ | Δ vs `dit_s` | FD-DINOv2 ↓ | Test Flow Loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| `dit_s` | 87.12 | — | 1231.36 | 0.17735 |
| `pixel_scalar_dit` | 69.34 | −17.78 | 1179.76 | 0.17388 |
| **`cov_dit`** | **62.60** | **−24.52** | **1146.97** | **0.17138** |

`cov_dit` improves over `pixel_scalar_dit` by **`-6.74` Clean-FID-5k** zero-shot on 100 classes.

### 4. Step-0 Analytical & Empirical LMMSE Loss Drop (CIFAR-10)

| Arm | Step-0 Init Loss ↓ | Drop vs `dit_s` |
| --- | ---: | ---: |
| `dit_s` | 1.25484 | — |
| `pixel_scalar_dit` | 0.79702 | −36.5% |
| `haar_3band_dit` | 0.47374 | −62.2% |
| `dct_dit` | 0.42290 | −66.3% |
| **`cov_dit`** | **0.31180** | **−75.2%** |

## Explore, Benchmark & Test

- **Interactive Offline Explainer**: try the [live GitHub Pages explainer](https://tachytelicdetonation.github.io/patch-wiener-flow/) or open [`docs/explainer.html`](docs/explainer.html) directly in any browser over `file://` (100% self-contained, zero external dependencies) to explore `c_in`/`c_skip`/`c_out` curves, eigenmode gradient amplification, step-0 LMMSE loss, and the interactive empirical results dashboard.
- **2D Image DiT Quickstart**: `python examples/quickstart_dit.py` (synthetic GRF images, zero downloads, CPU/MPS).
- **3D Video Flow Quickstart**: `python examples/video3d_quickstart.py` (anisotropic `(2, 4, 4)` 3D spatiotemporal patches, zero downloads, CPU/MPS).
- **Diffusers / SiT Backbone Adapter**: `python examples/diffusers_adapter.py` (zero-dependency drop-in adapter for `diffusers`-style `hidden_states, timestep, class_labels` models).
- **Local CPU/MPS Microbenchmark**: `python benchmarks/microbench.py` (streaming moment throughput, forward+backward overhead across modes, parameter count verification).
- **Test Suite**: `pytest` (streaming vs. batch covariance `< 1e-12`, Ledoit-Wolf shrinkage, orthonormal bases, exact boundary identities, Parseval isometry, `bf16`/`fp16` autocast safety, `torch.compile` parity, and gradient amplification checks).

## Citation

If you use `patch-wiener-flow` in your research, please cite it (also available via [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{deshmukh2026patchwienerflow,
  author  = {Deshmukh, Tanmay},
  title   = {patch-wiener-flow: Exact Patch-Covariance Wiener Preconditioning for Flow-Matching Generative Models},
  year    = {2026},
  version = {0.1.0},
  license = {MIT},
  url     = {https://github.com/tachytelicdetonation/patch-wiener-flow}
}
```

## License

MIT License. See [`LICENSE`](LICENSE).
