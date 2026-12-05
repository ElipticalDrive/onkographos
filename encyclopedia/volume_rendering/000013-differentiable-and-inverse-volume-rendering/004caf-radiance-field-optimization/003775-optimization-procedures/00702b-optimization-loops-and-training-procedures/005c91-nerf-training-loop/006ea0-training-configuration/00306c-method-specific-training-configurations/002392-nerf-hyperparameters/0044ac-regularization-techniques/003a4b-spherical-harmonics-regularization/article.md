# Spherical Harmonics Regularization

Also called: SH coefficient masking, SH curriculum training, SH degree regularization

## Overview
Spherical Harmonics Regularization is a training strategy that restricts the maximum degree of Spherical Harmonics (SH) during the early stages of optimization to prevent high-frequency overfitting and stabilize geometry reconstruction [S1, S2]. It differs from general frequency regularization by applying a curriculum schedule directly to the SH coefficients of a voxel-based radiance field, allowing the model to learn diffuse (low-frequency) reflectance before view-dependent (high-frequency) details [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Voxel grid representation where each voxel stores opacity and SH coefficients for color/feature representation; current training epoch; maximum SH degree $D_{max}$ (typically 2 or 3) [S1, S2].
*   **Output:** Updated SH coefficients and voxel parameters after regularization is applied during training [S1, S2].

**Data Structures:**
*   **SH Coefficients:** Stored per voxel [S1, S2]. For degree $l$, there are $2l+1$ coefficients [G]. Total coefficients for degree $L$ is $(L+1)^2$ [G].
*   **Mask:** A binary or rate-based mask applied to coefficients based on their frequency order [S1].

**Steps:**
1.  **Initialize Masking:** At the start of training, restrict the SH degree used for color/feature representation to a low value (e.g., degree 0 or 1, effectively diffuse reflectance) [S2].
2.  **Apply SH Masking:** For degrees 2 and 3, apply a masking scheme that prevents high-frequency coefficients from being updated or contributes zero to the loss gradient [S1]. This forces the optimizer to focus on low-frequency, view-direction-invariant radiance first [S1].
3.  **Curriculum Schedule:** Gradually increase the allowable SH degree or decrease the masking rate as training progresses [S1, S2]. Specifically, decrease the rate of SH masking by $1/5$ per epoch during the early five epochs [S1]. After the early five epochs, update SH coefficients of all degrees with full rate (no masking) [S1].
4.  **Optimization:** Optimize the pipeline (voxel opacity, SH coefficients, white balance, CRF) with the regularized SH coefficients [S1].

**Formulas:**
The method does not add an explicit $\mathcal{L}_{reg}$ term to the loss; instead, masking is applied directly to the coefficient updates or gradients during optimization [S1]. The base optimization objective remains $\mathcal{L} = \mathcal{L}_{recon} + \dots$ [S1].

**Parameters:**
*   **Early Epochs:** 5 epochs [S1].
*   **Masking Decay Rate:** $1/5$ per epoch [S1].
*   **SH Degrees Masked:** Degrees 2 and 3 [S1].

**Edge Cases and Pitfalls:**
*   **Harsh Input Conditions:** The method is specifically designed to stabilize optimization in harsh input conditions (e.g., high dynamic range, limited views) [S1].
*   **High-Frequency Reflectance:** Glossy materials, where subtle view direction changes result in drastic reflectance ratio changes, are the primary target for this regularization [S1].
*   **Near-Camera Overfitting:** While this method addresses general high-frequency overfitting, near-camera floaters may require additional strategies like transmittance-based gradient scaling [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_sh_masking(sh_coeffs, epoch, mask_epochs=5):
    """
    Applies SH regularization based on curriculum learning.
    
    Args:
        sh_coeffs: List of lists of arrays. sh_coeffs[v][d] is an array of size 2*d+1 for degree d.
        epoch: Current training epoch (0-indexed).
        mask_epochs: Number of epochs for the masking schedule (default 5).
        
    Returns:
        Modified sh_coeffs with masking applied.
    """
    if epoch < mask_epochs:
        # Masking rate decreases by 1/5 per epoch: 1.0, 0.8, 0.6, 0.4, 0.2
        masking_rate = 1.0 - (epoch / mask_epochs)
        if masking_rate > 0:
            for v in range(len(sh_coeffs)):
                for d in range(2, len(sh_coeffs[v])):
                    # Zero out coefficients for degrees >= 2 during masked epochs
                    sh_coeffs[v][d] = sh_coeffs[v][d] * 0.0
    return sh_coeffs
```

## Operating characteristics
*   **Time Complexity:** Negligible additional computational cost during training [S2].
*   **Memory Complexity:** No additional memory overhead [S2].
*   **Performance:** Improves coarse geometry reconstruction and mitigates high-frequency overfitting [S2]. Stabilizes optimization in harsh input conditions [S1].
*   **Strengths:** Simple to implement, no extra computational cost, improves geometry accuracy [S2].
*   **Limitations:** Not a complete solution for near-camera floaters [S2].
*   **When to Use:** When training voxel-based radiance fields (e.g., Plenoxels) with limited views or harsh input conditions [S1, S2].
*   **When Not to Use:** When high-frequency view-dependent effects are critical from the start and sufficient data is available [S1].

## Background
*   **Origin:** Inspired by FreeNeRF and FourieRF, which use frequency regularization for positional encoding and Fourier coefficients respectively [S2]. Applied directly to SH coefficients in a voxel grid representation [S2].
*   **History:** Introduced in HDR-Plenoxels [S1] and F2Plenoxels [S2] to address overfitting and geometry inaccuracies in few-shot view synthesis.
*   **Usage:** Used in voxel-based radiance field optimization, particularly for few-shot view synthesis and high dynamic range scenes [S1, S2].

## Sources
[S1] HDR-Plenoxels: Self-Calibrating High Dynamic Range Radiance Fields, https://doi.org/10.1007/978-3-031-19824-3_23, fetched 2026-10-26
[S2] F2Plenoxels: fast voxel radiance fields without neural networks for few-shot view synthesis, https://doi.org/10.1007/s44443-026-00491-2, fetched 2026-10-26
