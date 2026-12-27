# Gaussian Splatting for Microscopy

Also called: Gaussian Splatting for Microscopy Volumes, nD Gaussian splatting

## Overview
Gaussian Splatting for Microscopy decomposes an $n$-dimensional fluorescence microscopy volume into a mixture of oriented, anisotropic Gaussian primitives, optimizing them against the data to place representational capacity only where signal exists [S1, unofficial]. This enables interactive web visualization and significant compression by allowing direct GPU rasterization without voxel grids [S1, unofficial]. Unlike standard 3D Gaussian Splatting which uses view-dependent color, this method uses view-independent scalar amplitudes to represent intensity, diverging from the RGB opacity/color model [G]. It builds on [Domain-Specific Adaptations](5621-domain-specific-adaptations.md) [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A preprocessed, normalized $n$-dimensional microscopy volume $V: \mathbb{R}^D \rightarrow \mathbb{R}_{\ge 0}$ [S1, unofficial].
*   **Output:** A set of $K$ Gaussian splats, each defined by a center $\mu_k$, an amplitude $a_k$, and a Cholesky factor $L_k$ of the covariance matrix [S1, unofficial].

**Data Structures**
Each Gaussian splat $k$ stores:
*   $\mu_k \in \mathbb{R}^D$: The center position [S1, unofficial].
*   $a_k \in \mathbb{R}$: The amplitude (non-negative) [S1, unofficial].
*   $L_k \in \mathbb{R}^{D \times D}$: The lower-triangular Cholesky factor of the covariance $\Sigma_k = L_k L_k^\top$ [S1, unofficial]. This stores $D(D+1)/2$ elements (6 for 3D), guaranteeing positive-definiteness by construction [S1, unofficial].
*   Amplitudes are made non-negative by a softplus activation and are upper-bounded by a configurable maximum $a_{max}$ [S1, unofficial].

**Preprocessing**
1.  **Registration and Fusion:** Multi-view images (e.g., light-sheet) are registered and fused [S1, unofficial]. Deconvolution (e.g., ten iterations against the point-spread function) produces a single fused volume per timepoint [S1, unofficial].
2.  **Normalization:** Source volumes (stored as 16-bit integers or float32) are normalized to $[0, 1]$ using an affine map of the intensity range with dataset-specific outlier clipping [S1, unofficial].
    *   **Clipping Strategy:** Specific percentile clipping is applied based on dataset characteristics:
        *   Plain min-max: Kidney, Cells3D, Blastocyst, Tribolium, Mouse heart [S1, unofficial].
        *   1st–99.5th percentiles: OpenCell [S1, unofficial].
        *   1st–99.999th percentiles: C. elegans [S1, unofficial].
        *   0th–99.999th percentiles: Sparse Fly brain [S1, unofficial].
        *   0th–99.9th percentiles: Zebrafish, Drosophila [S1, unofficial].
        *   Neuromast channels: Background floors (105.99 and 103.89 grey levels) are subtracted, then clipped to 0th–99.9th percentiles [S1, unofficial].
    *   **Background Floor Handling:** For quality benchmarks, no floor suppression is applied [S1, unofficial]. For timing/compression benchmarks, automatic floor suppression subtracts a constant background pedestal before fitting to improve compression [S1, unofficial].

**Initialization**
Initial positions are seeded automatically from the volume using gradient-weighted samples of the volume’s edges, complemented by a coarse uniform grid [S1, unofficial].

**Optimization**
The parameters are optimized using the Adam optimizer [S1, unofficial]. The loss function is L1 with regularization on splat amplitudes and extents [S1, unofficial].
*   **Fixed-Pool Optimizer:** The number of splats $K$ is fixed during optimization [S1, unofficial]. Periodically, the least informative splats are relocated to regions of high reconstruction residual [S1, unofficial]. This acts as a fixed-pool analogue to the pruning-and-seeding cycle used in standard 3D Gaussian Splatting, keeping optimizer tensor shapes constant [S1, unofficial].
*   **Splat Budget Selection ($K$):** The optimal number of splats is determined by blind-spot cross-validation to balance PSNR and overfitting [S1, unofficial].
    1.  Mask 5% of voxels.
    2.  Replace masked voxels with donut-median neighbourhood values [S1, unofficial].
    3.  Score reconstruction on held-out voxels.
    4.  Stop fitting at the held-out PSNR peak to prevent overfitting noise [S1, unofficial]. If the peak is interior or cull-limited, use the peak or the point where cull holds count constant [S1, unofficial].
    *   *Note:* Blind-spot cross-validation assumes noise is independent across voxels [S1, unofficial]. On fused or deconvolved volumes, a held-out peak is not guaranteed [S1, unofficial]. Where a noise floor is estimable it caps the budget from above, since a fit above it reproduces noise, without locating an optimum [S1, unofficial].
*   **Fitting Strategy:** Fitting in a single pass reaches a higher training PSNR than a progressive residual-pass fitter at the same nominal budget on 15 of 17 volumes, at comparable cost [S1, unofficial].

**Rendering Formula**
The model prediction at voxel $x$ is:
$$ \hat{V}(x) = \sum_{k=1}^{K} a_k \exp\left(-\frac{1}{2} \|L_k^{-1} (x - \mu_k)\|^2\right) $$
where $\mu_k$ is the position, $a_k > 0$ is the amplitude, and $L_k$ is the Cholesky factor of the covariance [S1, unofficial].

**Viewer Evaluation**
The viewer uses a truncated Gaussian to ensure compact support:
$$ a_k \max\left(0, \exp\left(-\frac{1}{2} \|L_k^{-1} (x - \mu_k)\|^2\right) - \frac{c_T}{1 - c_T}\right) $$
with $c_T = \exp(-T/2)$ at $T = 2.75$ standard deviations [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)

def preprocess_volume(volume, dataset_name):
    if dataset_name == 'Neuromast':
        volume = np.clip(volume - 105.99, 0, None)
        v_min, v_max = np.percentile(volume, 0), np.percentile(volume, 99.9)
    elif dataset_name == 'OpenCell':
        v_min, v_max = np.percentile(volume, 1), np.percentile(volume, 99.5)
    elif dataset_name == 'C. elegans':
        v_min, v_max = np.percentile(volume, 1), np.percentile(volume, 99.999)
    elif dataset_name == 'Fly brain':
        v_min, v_max = np.percentile(volume, 0), np.percentile(volume, 99.999)
    elif dataset_name in ['Zebrafish', 'Drosophila']:
        v_min, v_max = np.percentile(volume, 0), np.percentile(volume, 99.9)
    else:
        v_min, v_max = np.min(volume), np.max(volume)
    return (volume - v_min) / (v_max - v_min)

def initialize_splats(volume, num_splats):
    D = volume.ndim
    gradients = np.stack(np.gradient(volume), axis=0)
    edge_strength = np.linalg.norm(gradients, axis=0)
    flat_strength = edge_strength.ravel()
    flat_strength /= flat_strength.sum()
    centers_flat = np.random.choice(flat_strength.size, size=num_splats // 2, p=flat_strength)
    centers = np.stack(np.unravel_index(centers_flat, volume.shape), axis=-1)
    grid_step = max(1, int(np.ceil(volume.shape[0] / (num_splats // 2) ** (1/D))))
    grid_coords = np.array(np.meshgrid(*[np.arange(0, s, grid_step) for s in volume.shape], indexing='ij')).reshape(D, -1).T
    centers = np.vstack([centers, grid_coords[:num_splats // 2]])
    L = np.eye(D)[np.newaxis, :, :] * 0.1
    L = np.tile(L, (num_splats, 1, 1))
    amplitudes = np.full(num_splats, np.mean(volume))
    return centers, amplitudes, L

def reconstruct_volume(params, shape):
    mu, a, L = params
    D = len(shape)
    coords = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing='ij'), axis=-1).reshape(-1, D)
    reconstructed = np.zeros(shape)
    c_T = np.exp(-2.75 / 2)
    threshold = c_T / (1 - c_T)
    for k in range(len(a)):
        diff = coords - mu[k]
        L_inv = np.linalg.inv(L[k])
        transformed_diff = diff @ L_inv.T
        dist_sq = np.sum(transformed_diff**2, axis=1)
        values = a[k] * np.maximum(0, np.exp(-0.5 * dist_sq) - threshold)
        np.add.at(reconstructed.ravel(), np.arange(len(values)), values)
    return reconstructed

def loss_function(predicted, target, amplitudes, L):
    l1 = np.mean(np.abs(predicted - target))
    amp_reg = np.mean(softplus(amplitudes))
    ext_reg = np.mean(np.sum(L, axis=(1, 2)))
    return l1 + 0.1 * amp_reg + 0.1 * ext_reg

def relocate_splats(mu, a, L, volume, reconstructed):
    residual = np.abs(volume - reconstructed)
    high_residual_idx = np.unravel_index(np.argmax(residual), residual.shape)
    least_idx = np.argmin(a)
    mu[least_idx] = np.array(high_residual_idx)
    return mu, a, L

def cross_validation_optimal_k(volume, k_candidates):
    best_k, best_psnr = None, -np.inf
    for k in k_candidates:
        mask = np.random.rand(*volume.shape) < 0.05
        masked_vol = volume.copy()
        for idx in np.argwhere(mask):
            slices = tuple(slice(max(0, i - 1), min(s, i + 2)) for i, s in zip(idx, volume.shape))
            masked_vol[tuple(idx)] = np.median(volume[slices].ravel())
        mu, a, L = initialize_splats(masked_vol, k)
        for _ in range(500):
            rec = reconstruct_volume((mu, a, L), volume.shape)
            loss = loss_function(rec, masked_vol, a, L)
            mu, a, L = relocate_splats(mu, a, L, masked_vol, rec)
        rec = reconstruct_volume((mu, a, L), volume.shape)
        held_out = ~mask
        mse = np.mean((rec[held_out] - volume[held_out])**2)
        psnr = 10 * np.log10(1.0 / mse) if mse > 0 else np.inf
        if psnr > best_psnr:
            best_psnr, best_k = psnr, k
    return best_k

def fit_microscopy_volume(volume, target_k):
    mu, a, L = initialize_splats(volume, target_k)
    for iteration in range(20000):
        rec = reconstruct_volume((mu, a, L), volume.shape)
        loss = loss_function(rec, volume, a, L)
        if iteration % 500 == 0:
            mu, a, L = relocate_splats(mu, a, L, volume, rec)
        # [G] Adam optimizer step on [mu, a, L] using gradients of loss
    return mu, a, L
```

## Subtopics

### Volumetric Gaussian Splatting (AVIS)
Focuses on volumetric data representation using Gaussians, differing in its specific handling of volume density and opacity compared to the scalar amplitude approach in microscopy [G]. [Link](1875-volumetric-gaussian-splatting-avis.md)

### UltraGauss Rendering
Optimizes rendering speed for large-scale Gaussian scenes, potentially differing in the culling and rasterization strategies used for microscopy volumes [G]. [Link](5170-ultragauss-rendering.md)

## Operating characteristics
*   **Time Complexity**: Fitting is the expensive side [S1, unofficial]. Convergence is rapid; at 2,000 iterations, training PSNR is within 0.5 dB of the 20,000-iteration value for 77 of 85 volume-capacity cells [S1, unofficial]. Adding capacity (more splats) outperforms adding iterations: 16K splats × 500 iterations beat 4K splats × 20,000 iterations by +3.03 dB average across 17 volumes at 10× fewer splat-iterations [S1, unofficial].
*   **Memory Complexity**: The representation is compact [S1, unofficial]. Median compression ratio is 99.3× (range 6–340×) across 17 volumes from 12 datasets [S1, unofficial]. For example, a Kidney nuclei volume (199 MB raw) is compressed to 18.4 MB (11× smaller) with 2.04M splats achieving 56.0 dB PSNR [S1, unofficial].
*   **Measured Performance**: On an NVIDIA RTX 3070 (8 GiB), median fitting time is 2.4 minutes per volume at a 32K budget [S1, unofficial]. Rendering maintains 60 FPS (16.7 ms budget) through $10^6$ elements at 720p HDR [S1, unofficial].
*   **Strengths**: Direct GPU rasterization without voxel grids; suitable for streaming and interactive web visualization; significant compression; fast convergence [S1, unofficial].
*   **Limitations**: Structures thinner than the local Gaussian scale (e.g., individual microtubules) blur; the representation is for looking, not measuring; fitting is asymmetric (expensive fitting, cheap viewing); blind-spot cross-validation may not find a clear peak on fused/deconvolved volumes [S1, unofficial].
*   **When to use**: Interactive web visualization of large nD microscopy volumes; sharing data via static file hosting; compression for storage [S1, unofficial].
*   **When not to use**: Tasks requiring precise voxel-level quantification or segmentation where the Gaussian approximation blurs sub-resolution structures [S1, unofficial].

## Background
The method was introduced in the Luxar framework, an open-source Python system for compiling multidimensional scientific data into compact archives for web visualization [S1, unofficial]. It adapts nD Gaussian splatting for microscopy, validating the approach on 17 volumes from 12 datasets spanning spinning-disk, confocal, light-sheet, and structured-illumination modalities [S1, unofficial]. The approach builds on the principle that fluorescence volumes can be represented as mixtures of anisotropic Gaussians, with the number of splats determined by blind-spot cross-validation to separate signal from noise [S1, unofficial]. It complements desktop tools like napari and Fiji, and voxel-pyramid web viewers like Neuroglancer and Viv [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
