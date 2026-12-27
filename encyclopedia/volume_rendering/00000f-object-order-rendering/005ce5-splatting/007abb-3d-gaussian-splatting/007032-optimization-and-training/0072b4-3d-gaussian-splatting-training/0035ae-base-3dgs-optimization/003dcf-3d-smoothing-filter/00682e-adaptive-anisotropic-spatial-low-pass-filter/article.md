# Adaptive Anisotropic Spatial Low-Pass Filter
Also called: Adaptive Anisotropic 3D Low-Pass Filter

## Overview
This filter prevents artifacts such as holes caused by undersampling of high-frequency features in Gaussian radiance fields during deformation [S1]. It differs from fixed isotropic low-pass filters by adapting to varying spatial sampling intervals, thereby reducing blurring and preserving high-frequency signals [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The set of 3D Gaussians $\{G_i\}$ representing the radiance field, where each Gaussian $G_i$ is defined by mean $\mu_i$, covariance $\Sigma_i$, opacity $\alpha_i$, and spherical harmonics coefficients [S1].
*   **Output:** The same set of Gaussians, potentially with modified parameters or used as a regularization term during optimization [S1].

**Data Structures:**
*   **Gaussian:** Standard 3D Gaussian representation [S1].
*   **Covariance:** $\Sigma_i$ is a $3 \times 3$ symmetric positive-definite matrix [S1].

**Method:**
The filter is applied to handle high-frequency signals and varying sampling intervals during deformation [S1]. The core mechanism involves an adaptive anisotropic low-pass filter [S1].

1.  The sources do not specify the exact algorithmic steps or mathematical formulation for computing the sampling interval or applying the filter kernel [S1].
2.  The filter is applied during optimization to regularize Gaussian parameters based on the computed sampling interval [S1].

**Parameters:**
*   $\lambda_{lpf}$: The weight for the adaptive anisotropic 3D low-pass filter [S1].
    *   Typical value: $0.2$ [S1].
    *   This value is identical to the parameter used in Mip-Splatting [S1].

**Pitfalls:**
*   **Undersampling Artifacts:** Without this filter, optimization results exhibit artifacts such as holes due to undersampling of the original radiance field’s spatial signals [S1].
*   **Blurring:** Using a fixed isotropic low-pass filter causes blurring in regions where sampling intervals change due to deformation [S1].
*   **Performance:** In some regions, results without the low-pass filter are worse than the baseline [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_adaptive_anisotropic_lpf(gaussians, lambda_lpf=0.2):
    """
    Applies the adaptive anisotropic spatial low-pass filter.
    Note: The exact mathematical formulation and implementation steps
    are not provided in the sources [S1].
    """
    # The sources do not specify how to compute the sampling interval
    # or apply the anisotropic kernel [S1].
    return gaussians
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The method allows experiments to be executed on a single GPU with 8GB of VRAM [S1].
*   **Strengths:** Reduces the occurrence of artifacts (holes) and better preserves original spatial signals compared to no filter or fixed isotropic filters [S1].
*   **Limitations:** Requires careful parameter tuning ($\lambda_{lpf}$) and computation of sampling intervals during deformation [S1].
*   **When to use:** When dealing with deforming Gaussian radiance fields that contain high-frequency features and varying sampling intervals [S1].
*   **When not to use:** When the scene is static and sampling intervals do not change, a fixed isotropic filter might suffice, though the adaptive version is more robust [G].

## Background
*   **Origin:** The method is described in "As-Rigid-As-Possible Deformation of Gaussian Radiance Fields" [S1].
*   **History:** It was designed to address artifacts in Gaussian radiance fields during deformation, specifically holes caused by undersampling [S1].
*   **Usage:** Used in the optimization process of Gaussian radiance fields, particularly in conjunction with KNN (k=8 or 10) for deformation [S1].

## Subtopics

### 3D Smoothing Filter
A filter that prevents Gaussians from becoming smaller than the maximal sampling frequency induced by training images [9588-3d-smoothing-filter.md]. It serves as the parent method for this adaptive approach [G]. Choose it when static regularization is sufficient; choose this adaptive method when deformation causes varying sampling intervals [G].

### Mip-Splatting
A rendering method that uses a spatial low-pass filter with an identical weight parameter ($\lambda_{lpf} = 0.2$) [S1]. It sets apart from this method by using a fixed isotropic filter rather than an adaptive anisotropic one [S1]. Choose Mip-Splatting for static or uniformly sampled scenes; choose this method when deformation induces non-uniform sampling intervals [G].

## Sources
[S1] As-Rigid-As-Possible Deformation of Gaussian Radiance Fields, https://doi.org/10.1109/TVCG.2025.3555404, fetched 2026-10-30
