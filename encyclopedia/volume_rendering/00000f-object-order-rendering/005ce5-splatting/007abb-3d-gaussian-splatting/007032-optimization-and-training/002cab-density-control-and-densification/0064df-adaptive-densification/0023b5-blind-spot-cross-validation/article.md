# Blind-Spot Cross-Validation

Also called: Blind-spot cross-validation for Gaussian splat model selection, blind-spot CV, blind-spot validation, luxar gsplat cal

## Overview
Blind-Spot Cross-Validation is a model selection procedure that determines the optimal number of Gaussians (splat budget) for a 3D Gaussian Splatting reconstruction without requiring noise-free ground truth references [S1, unofficial]. It identifies the point of diminishing returns where additional splats begin to memorize noise rather than signal by monitoring the divergence between training and held-out PSNR metrics [S1, unofficial]. Unlike standard cross-validation, it ensures the masked voxel's noise is unpredictable from its neighbors, guaranteeing that fitting the masked data lowers the held-out score if noise is being memorized [S1, unofficial].

## How it works
**Inputs:**
- Original 3D volume $V$ [S1, unofficial].
- Gaussian Splatting fitting parameters: conservative culling (99.9% amplitude retention), maximum iterations $N_{\text{max}} = 20,000$, early stopping patience $P = 500$, L1 loss, dynamic operations enabled [S1, unofficial].
- Masking seed: 42 (`numpy.RandomState`) [S1, unofficial].
- Masking fraction: 5% of voxels [S1, unofficial].

**Outputs:**
- Optimal splat count $K^*$ where held-out PSNR peaks [S1, unofficial].
- Classification of the held-out curve (peak, plateau, or signal-limited) [S1, unofficial].
- Estimated ensemble noise-floor PSNR ceiling [S1, unofficial].

**Data Structures:**
- Volume $V$: 3D array of voxel intensities [S1, unofficial].
- Mask $M$: Boolean 3D array of same shape as $V$, with 5% of entries set to `True` [S1, unofficial].
- Filled Volume $V_{\text{filled}}$: Copy of $V$ where masked voxels are replaced by the median of their 26 neighbors in a 3×3×3 donut (excluding the center voxel) [S1, unofficial].

**Steps:**
1. **Mask Generation:** Select 5% of voxels randomly using `numpy.RandomState` with seed 42 to generate mask $M$ [S1, unofficial].
2. **Volume Filling:** Create $V_{\text{filled}}$ by replacing each voxel $v$ where $M[v]$ is `True` with the median intensity of its 26 spatial neighbors in the 3×3×3 neighborhood excluding $v$ [S1, unofficial]. A stricter implementation excludes other held-out voxels from the median calculation, but this changes held-out PSNR by at most 0.25 dB and moves no optimum [S1, unofficial].
3. **Splat Sweep:** For each splat count $K$ in a geometrically spaced sequence (doubling from 1K to 512K, extended to 1M and 2M):
   a. Fit Gaussian splats to $V_{\text{filled}}$ using the specified fitting parameters [S1, unofficial].
   b. Compute Training PSNR ($PSNR_{\text{train}}$) on unmasked voxels against the original volume $V$ [S1, unofficial].
   c. Compute Held-out PSNR ($PSNR_{\text{held}}$) on masked voxels against the original volume $V$ (using pre-replacement values) [S1, unofficial].
   - PSNR is computed as $10 \log_{10} (1 / \text{MSE})$ on volumes normalized to $[0, 1]$ (equivalent to $10 \log_{10} (\text{MAX}^2 / \text{MSE})$ with $\text{MAX} = 1$); MSE is averaged over all voxels including background [S1, unofficial].
4. **Optimum Selection:** Identify $K^*$ as the splat count where $PSNR_{\text{held}}$ peaks [S1, unofficial].
5. **Classification:** Classify the held-out curve shape and estimate the noise-floor PSNR ceiling [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def blind_spot_cross_validation(volume, seed=42, mask_fraction=0.05,
                                max_splats=2000000, min_splats=1000):
    # 1. Mask Generation
    rng = np.random.RandomState(seed)
    mask = rng.random(volume.shape) < mask_fraction
    
    # 2. Volume Filling
    filled_volume = volume.copy()
    masked_indices = np.where(mask)
    offsets = [(dx, dy, dz) for dx in [-1, 0, 1] for dy in [-1, 0, 1] for dz in [-1, 0, 1]
               if not (dx == 0 and dy == 0 and dz == 0)]
    
    for i, j, k in zip(*masked_indices):
        neighbors = [volume[i+dx, j+dy, k+dz] for dx, dy, dz in offsets
                     if 0 <= i+dx < volume.shape[0] and 0 <= j+dy < volume.shape[1] and 0 <= k+dz < volume.shape[2]]
        filled_volume[i, j, k] = np.median(neighbors) if neighbors else volume[i, j, k]
        
    # 3. Splat Sweep
    # Geometrically spaced doubling from 1K to 512K, extended to 1M and 2M
    splat_counts = [1000 * (2**i) for i in range(10)]
    for ext in [1000000, 2000000]:
        if ext > splat_counts[-1]:
            splat_counts.append(ext)
            
    psnr_train_curve = []
    psnr_held_curve = []
    
    for k in splat_counts:
        # [G] Fit Gaussian splats to filled_volume using conservative culling (99.9% amplitude retention), 
        # 20,000 max iterations, early stopping patience 500, L1 loss, and dynamic operations enabled.
        splats = fit_gaussian_splats(filled_volume, k)
        
        # Normalize to [0, 1] for PSNR computation
        v_min, v_max = volume.min(), volume.max()
        norm_volume = (volume - v_min) / (v_max - v_min) if v_max != v_min else volume
        
        # Compute Training PSNR on unmasked voxels against original volume
        train_mask = ~mask
        train_voxels_orig = norm_volume[train_mask]
        train_voxels_rendered = render_splats(splats, train_mask, volume.shape)
        mse_train = np.mean((train_voxels_orig - train_voxels_rendered) ** 2)
        psnr_train = 10 * np.log10(1.0 / mse_train) if mse_train > 0 else float('inf')
        
        # Compute Held-out PSNR on masked voxels against original volume
        held_mask = mask
        held_voxels_orig = norm_volume[held_mask]
        held_voxels_rendered = render_splats(splats, held_mask, volume.shape)
        mse_held = np.mean((held_voxels_orig - held_voxels_rendered) ** 2)
        psnr_held = 10 * np.log10(1.0 / mse_held) if mse_held > 0 else float('inf')
        
        psnr_train_curve.append((k, psnr_train))
        psnr_held_curve.append((k, psnr_held))
        
    # 4. Optimum Selection
    best_idx = np.argmax([p for k, p in psnr_held_curve])
    optimal_k = psnr_held_curve[best_idx][0]
    
    # [G] Classify the held-out curve (peak, plateau, or signal-limited) and estimate the ensemble noise-floor PSNR ceiling.
    
    return optimal_k, psnr_train_curve, psnr_held_curve

def fit_gaussian_splats(volume, k):
    # [G] Standard Gaussian Splatting optimizer call.
    # Trains k Gaussians on `volume` with L1 loss, 99.9% amplitude culling,
    # max 20,000 iterations, patience 500, and dynamic operations enabled.
    return []

def render_splats(splats, mask, shape):
    # [G] Standard 3D Gaussian rasterizer call.
    # Projects the trained splats to a 3D volume of `shape` and extracts voxel values.
    return np.zeros(shape)
```

**Parameters:**
- Masking seed: 42 [S1, unofficial].
- Masking fraction: 5% of voxels [S1, unofficial].
- Filling method: Median of 26 neighbors in 3×3×3 donut [S1, unofficial].
- Splat sweep range: Geometrically spaced doubling from 1K to 512K, extended to 1M and 2M [S1, unofficial].
- Fitting constraints: Conservative culling (99.9% amplitude retention), 20,000 max iterations, early stopping patience 500 iterations, L1 loss, dynamic operations enabled [S1, unofficial].

**Edge Cases and Pitfalls:**
- If splat count exceeds the optimum, training PSNR continues to rise but held-out PSNR drops, indicating overfitting to noise [S1, unofficial].
- Correlated noise from processing (deconvolution, denoising) voids the blind-spot guarantee, allowing models to improve held-out scores by reproducing noise rather than signal [S1, unofficial].
- Strict filling (excluding other held-out voxels) changes held-out PSNR by at most 0.25 dB and moves no optimum compared to canonical filling [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The method requires fitting Gaussian splats for multiple splat counts (geometrically spaced doubling from 1K to 512K, extended to 1M and 2M), with each fit capped at 20,000 iterations and early stopping [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** On 17 volumes from 12 datasets and four modalities, the method yields a median 99-fold (6–340-fold) size reduction at 26–67 dB PSNR, in minutes per volume on one GPU [S1, unofficial].
- **Strengths:** Does not require noise-free references; identifies the signal-to-noise boundary; robust to strict filling variations [S1, unofficial].
- **Limitations:** Voided by correlated noise from processing (deconvolution, denoising); requires multiple fits for different splat counts [S1, unofficial].
- **When to use:** When determining the optimal splat budget for Gaussian Splatting without ground truth; when noise characteristics are unknown [S1, unofficial].
- **When not to use:** When the volume has been processed with deconvolution or denoising that correlates noise; when a noise-free reference is available (standard metrics may be more appropriate) [S1, unofficial].

## Background
Blind-Spot Cross-Validation was introduced in the Luxar paper (2026) for Gaussian splatting in microscopy and scalable interactive web visualization of multidimensional scientific data [S1, unofficial]. It is used to set the splat budget without noise-free references, enabling efficient compression and visualization of large 3D volumes [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
