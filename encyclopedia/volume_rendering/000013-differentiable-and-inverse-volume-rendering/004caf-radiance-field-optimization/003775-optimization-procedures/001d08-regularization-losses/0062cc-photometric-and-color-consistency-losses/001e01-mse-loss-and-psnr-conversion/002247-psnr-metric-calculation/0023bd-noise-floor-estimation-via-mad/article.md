# Noise Floor Estimation via MAD

Also called: MAD-based noise estimation, Noise floor estimation

## Overview
Estimates the noise standard deviation $\sigma$ of a volume to determine the irreducible error floor, which is necessary for calculating the theoretical maximum PSNR [S1, unofficial]. It distinguishes itself from standard global variance by applying robust Median Absolute Deviation (MAD) estimators to high-frequency residuals, resisting bias from signal structures that would distort standard deviation calculations [S1, unofficial].

## How it works
**Inputs:** A 3D volume $V$ normalized to $[0, 1]$ [S1, unofficial].
**Outputs:** Noise standard deviation $\sigma$ and Noise Floor PSNR [S1, unofficial].

**Data Structures:**
*   $V$: Input volume array of shape $(D_x, D_y, D_z)$.
*   $R$: Residual array of the same shape as the Laplacian or Haar response.

**Steps:**

1.  **Compute Laplacian MAD Estimator:**
    *   Compute the $D$-dimensional discrete Laplacian response $L$ for each voxel [S1, unofficial].
    *   Calculate the Median Absolute Deviation of the response: $MAD_L = \text{median}(|L - \text{median}(L)|)$ [S1, unofficial].
    *   Estimate $\sigma_L = \frac{MAD_L}{0.6745 \times \sqrt{2D(2D+1)}}$ [S1, unofficial].

2.  **Compute Haar Finite-Difference MAD Estimator:**
    *   Compute diagonal second differences $d$ for each voxel per slice: $d_{y,x} = I_{y,x} - I_{y,x+1} - I_{y+1,x} + I_{y+1,x+1}$ [S1, unofficial].
    *   Calculate the MAD of the differences: $MAD_H = \text{median}(|d - \text{median}(d)|)$ [S1, unofficial].
    *   Estimate $\sigma_H = \frac{MAD_H}{0.6745 \times \sqrt{2}}$ [S1, unofficial].

3.  **Compute Background MAD Estimator (Conditional):**
    *   Identify background voxels as those with intensity below the 10th percentile of the volume's intensity distribution [S1, unofficial].
    *   If sufficient background voxels are present, calculate the MAD of these voxels as $\sigma_B$ [S1, unofficial].

4.  **Ensemble Estimate:**
    *   Collect all available estimates ($\sigma_L, \sigma_H, \sigma_B$) [S1, unofficial].
    *   The final noise standard deviation $\sigma$ is the median of the available estimates [S1, unofficial].

5.  **Calculate Noise Floor PSNR:**
    *   Compute the noise floor PSNR using the formula: $\text{PSNR} = 10 \log_{10}\left(\frac{1}{\sigma^2}\right)$ [S1, unofficial].

**Pitfalls:**
*   **Zero Estimation:** MAD estimators may return exactly zero for some volumes (e.g., Mouse heart nuclei), bounding nothing and indicating the model is signal-limited, not noise-limited [S1, unofficial].
*   **Signal Contamination:** If the volume contains significant high-frequency signal structures, the Laplacian and Haar estimators may overestimate noise [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def noise_floor_estimation(volume):
    """
    Estimates noise floor PSNR using MAD-based estimators.
    volume: np.ndarray, shape (Dx, Dy, Dz), normalized to [0, 1]
    """
    D = 3
    sigma_estimates = []
    
    # 1. Laplacian MAD Estimator
    # Compute 3D discrete Laplacian response L (6-neighbor standard kernel)
    L = np.zeros_like(volume)
    L[1:-1, 1:-1, 1:-1] = (
        volume[2:, 1:-1, 1:-1] + volume[:-2, 1:-1, 1:-1] +
        volume[1:-1, 2:, 1:-1] + volume[1:-1, :-2, 1:-1] +
        volume[1:-1, 1:-1, 2:] + volume[1:-1, 1:-1, :-2] -
        6 * volume[1:-1, 1:-1, 1:-1]
    )
    mad_l = np.median(np.abs(L - np.median(L)))
    sigma_l = mad_l / (0.6745 * np.sqrt(2 * D * (2 * D + 1)))
    sigma_estimates.append(sigma_l)
    
    # 2. Haar Finite-Difference MAD Estimator
    # Compute diagonal second differences d per slice
    # d[y, x] = I[y, x] - I[y, x+1] - I[y+1, x] + I[y+1, x+1]
    if volume.shape[1] > 1 and volume.shape[2] > 1:
        d = volume[:, :-1, :-1] - volume[:, :-1, 1:] - volume[:, 1:, :-1] + volume[:, 1:, 1:]
        mad_h = np.median(np.abs(d - np.median(d)))
        sigma_h = mad_h / (0.6745 * np.sqrt(2))
        sigma_estimates.append(sigma_h)
        
    # 3. Background MAD Estimator
    threshold = np.percentile(volume, 10)
    background_voxels = volume[volume < threshold]
    if len(background_voxels) > 0:
        mad_b = np.median(np.abs(background_voxels - np.median(background_voxels)))
        sigma_b = mad_b
        sigma_estimates.append(sigma_b)
        
    # 4. Ensemble Estimate
    if not sigma_estimates:
        return None, None
    sigma = np.median(sigma_estimates)
    
    # 5. Noise Floor PSNR
    if sigma == 0:
        return None, None
    psnr = 10 * np.log10(1 / (sigma ** 2))
    
    return sigma, psnr
```

## Subtopics

### [Noise Floor Estimation via MAD and Adaptive Thresholding](20183-noise-floor-estimation-via-mad-and-adaptive-thresholding.md)
Generates a soft [0,1] mask from a residual field, gated by a robust per-frame noise floor calculated from the median and MAD of valid residuals. It distinguishes itself from basic MAD estimation by introducing adaptive thresholding based on per-pixel noise statistics and spatial support filtering to isolate static background from dynamic foreground or noise. It builds on [Noise Floor Estimation via MAD](3105-noise-floor-estimation.md).

## Operating characteristics
Not given in the sources.

## Background
Originated in the context of evaluating Gaussian splatting models for microscopy data, where accurate noise estimation is crucial for comparing against compression baselines like H.265 [S1, unofficial]. The method adapts robust statistical estimators (Laplacian and Haar MAD) from image processing literature (Immerkær, Donoho & Johnstone) to 3D volumes [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
