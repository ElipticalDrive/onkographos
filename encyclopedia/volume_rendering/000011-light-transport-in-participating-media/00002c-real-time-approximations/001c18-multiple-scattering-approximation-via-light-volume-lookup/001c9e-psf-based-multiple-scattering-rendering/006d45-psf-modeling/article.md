# PSF Modeling

Also called: Fonction d’étalement du point, Gaussian Gain Calculation, PSF Estimation, Point Spread Function (PSF) Modeling

## Overview
PSF Modeling characterizes the spatial response of an imaging system to a point source (Dirac pulse) to quantify image sharpness and reconstruction precision [S1, unofficial]. In tomographic reconstruction, it estimates the precision of computed images [S1, unofficial].

## How it works
**Inputs:** Reconstructed images containing a Dirac pulse at known coordinates $(t_x, t_y)$ [S1, unofficial].
**Outputs:** PSF parameters ($F_{max}, \sigma_x, \sigma_y, d_x, d_y, B$) and Gaussian Gain $G(x,y)$ [S1, unofficial].

**Data Structures:**
*   **Image:** 2D array of pixel intensities [S1, unofficial].

**Steps:**
1.  **Acquire Point Source Data:** Reconstruct an image containing a single non-zero intensity pixel (Dirac pulse) at position $(t_x, t_y)$ [S1, unofficial].
2.  **Estimate Initial Standard Deviations:** Measure the Full Width at Half Maximum (FWHM) $H_x$ and $H_y$ along the x and y axes from the reconstructed image profile [S1, unofficial]. Calculate initial estimates:
    $$ \sigma_x = \frac{H_x}{2\sqrt{2\ln(2)}} $$
    $$ \sigma_y = \frac{H_y}{2\sqrt{2\ln(2)}} $$
3.  **Refine Parameters via Non-Linear Least Squares:** Use a Newton-Gauss iterative algorithm with separated data to fit the PSF model to the measured pixel intensities [S1, unofficial]. The model to fit is:
    $$ PSF(x, y) = F_{max} e^{-\frac{(x-t_x)^2}{2\sigma_x^2}} \cos(d_x(x-t_x)) e^{-\frac{(y-t_y)^2}{2\sigma_y^2}} \cos(d_y(y-t_y)) + B $$
    Where:
    *   $(t_x, t_y)$: Coordinates of the Dirac pulse center [S1, unofficial].
    *   $F_{max}$: Maximum intensity $f(t_x, t_y)$ [S1, unofficial].
    *   $\sigma_x, \sigma_y$: Spread shape parameters (standard deviations) [S1, unofficial].
    *   $B$: Background intensity [S1, unofficial].
    *   $d_x, d_y$: Frequency coefficients for positive/negative transitions [S1, unofficial].
4.  **Calculate Gaussian Gain:** For any point $(x, y)$, compute the sharpness gain:
    $$ G(x, y) = \frac{1}{\sigma_x(x, y)\sigma_y(x, y)} $$
    Higher gain indicates smaller standard deviations, less point spread, and higher sharpness [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def psf_model(x, y, F_max, sigma_x, d_x, sigma_y, d_y, B):
    """Separable PSF model: Gaussian envelope modulated by cosine, shifted by (tx, ty)."""
    gauss_x = np.exp(-((x - tx)**2) / (2 * sigma_x**2))
    gauss_y = np.exp(-((y - ty)**2) / (2 * sigma_y**2))
    cos_x = np.cos(d_x * (x - tx))
    cos_y = np.cos(d_y * (y - ty))
    return F_max * gauss_x * cos_x * gauss_y * cos_y + B

def estimate_fwhm_1d(profile):
    """Standard FWHM calculation [G]."""
    max_val = np.max(profile)
    half_max = max_val / 2.0
    # Find indices where profile crosses half_max
    crossings = np.where(np.diff(np.sign(profile - half_max)))[0]
    if len(crossings) >= 2:
        return crossings[1] - crossings[0]
    return 1.0  # Fallback

def estimate_psf_parameters(image, tx, ty):
    """Estimate PSF parameters from a reconstructed image containing a point source."""
    # 1. Extract ROI around the point source
    pad = 50
    roi = image[max(0, tx-pad):min(image.shape[0], tx+pad), 
                max(0, ty-pad):min(image.shape[1], ty+pad)]
    y_idx, x_idx = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
    x_coords = x_idx + max(0, tx-pad)
    y_coords = y_idx + max(0, ty-pad)
    
    # 2. Initial estimation of sigma using FWHM [G]
    x_profile = np.mean(roi, axis=0)
    y_profile = np.mean(roi, axis=1)
    H_x = estimate_fwhm_1d(x_profile)
    H_y = estimate_fwhm_1d(y_profile)
    sigma_x_init = H_x / (2 * np.sqrt(2 * np.log(2)))
    sigma_y_init = H_y / (2 * np.sqrt(2 * np.log(2)))
    
    # 3. Non-linear least squares fitting
    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()
    z_flat = roi.flatten()
    
    # Initial guess: [F_max, sigma_x, d_x, sigma_y, d_y, B]
    p0 = [np.max(roi), sigma_x_init, 0.1, sigma_y_init, 0.1, np.min(roi)]
    
    # Standard Gauss-Newton/Levenberg-Marquardt solver [G]
    from scipy.optimize import curve_fit
    popt, _ = curve_fit(psf_model, (x_flat, y_flat), z_flat, p0=p0)
    F_max, sigma_x, d_x, sigma_y, d_y, B = popt
    
    return {
        'F_max': F_max, 'sigma_x': sigma_x, 'sigma_y': sigma_y,
        'd_x': d_x, 'd_y': d_y, 'B': B, 'tx': tx, 'ty': ty
    }

def calculate_gaussian_gain(sigma_x, sigma_y):
    """Calculate Gaussian Gain G(x,y) = 1 / (sigma_x * sigma_y)."""
    return 1.0 / (sigma_x * sigma_y)
```

**Parameters & Typical Values:**
*   **Image Size:** 512x512 pixels [S1, unofficial].
*   **Gaussian Gain (Center):** 5.01 for Back Projection ($R^{-1}$); 8.39 for Fourier Reconstruction ($F_R$) [S1, unofficial].
*   **Step Size for PSF Variation Study:** 5 pixels [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Spatial Variability:** The PSF is not constant across the image [S1, unofficial]. Gain decreases near the edges of the circle of interest, becoming equivalent to Back Projection gain at the extremities [S1, unofficial]. This variability makes deconvolution difficult [S1, unofficial].

## Operating characteristics

## Background
The Point Spread Function (PSF) is a fundamental concept in imaging systems, describing the response to a point source (Dirac pulse) [S1, unofficial]. In tomographic reconstruction, it is used to estimate the sharpness and precision of computed images [S1, unofficial]. The specific parametric model combining Gaussian spread and cosine modulation was detailed in studies comparing Radon Back Projection ($R^{-1}$) and Fourier Reconstruction ($F_R$) [S1, unofficial].

## Sources
[S1] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)
