# Per-pixel SLM calibration via double-phase encoding

Also called: Double-phase LUT calibration, In-situ SLM calibration

## Overview
This method generates a per-pixel look-up table (LUT) for phase-only Spatial Light Modulators (SLMs) to correct non-linear voltage-to-phase responses and spatial non-uniformity, specifically for holograms using [Double Phase Coding](19088-double-phase-coding.md) [S1]. Unlike interferometry-based or diffraction-based calibration methods that yield global or coarse corrections, this technique produces a high-resolution per-pixel LUT by exploiting the interference properties inherent in double-phase encoding [S1]. It ensures accurate $1\pi$ phase offsets required for deep black in checkerboard gratings, eliminating model mismatch between separate calibration setups and the final display [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A phase-only SLM, a camera focused on the SLM surface, and a computer to control the SLM and capture images [S1].
*   **Output:** A per-pixel LUT mapping input digital values $k \in [0, 255]$ to calibrated phase values $\phi$, stored in GPU memory [S1].

**Data Structures:**
*   **Image Sequence:** A sequence of $N$ frames $I_k(x,y)$ where $k=0 \dots 255$ [S1]. Each frame has the resolution of the camera (e.g., 24 megapixels), which is later downsampled to the native SLM resolution [S1].
*   **LUT:** A 2D array `lut[x][y][k]` storing the calibrated phase for pixel $(x,y)$ at input $k$ [G].

**Steps:**

1.  **Pattern Generation:** For every $2 \times 2$ block of pixels on the SLM, configure the pixel values as follows for each sweep step $k$ from 0 to 255: Top-Right (TR) pixel: $0$ (Reference); Bottom-Left (BL) pixel: $0$ (Reference); Top-Left (TL) pixel: $k$; Bottom-Right (BR) pixel: $k$ [S1]. This creates a checkerboard-like pattern where active pixels (TL, BR) are driven by $k$ and reference pixels (TR, BL) are held at 0 [S1].

2.  **Image Capture:** Set the camera focus on the SLM surface [S1]. Capture the intensity of the entire frame for each $k \in [0, 255]$ [S1]. Let $I_k(x,y)$ denote the intensity at spatial coordinate $(x,y)$ in the $k$-th captured frame [S1]. The sources specify using high-resolution measurements (e.g., 24 megapixels) which are then downsampled to the native SLM resolution [S1].

3.  **Extrema Identification:** For each pixel location $(x,y)$, identify the minimum and maximum intensities observed across the sweep:
    $$ I_{\min}(x,y) = \min_{k} I_k(x,y) $$
    $$ I_{\max}(x,y) = \max_{k} I_k(x,y) $$
    Identify the frame index $k_{\min}(x,y)$ associated with $I_{\min}(x,y)$ [S1].

4.  **Phase Difference Calculation:** Calculate the intermediate angular difference $\theta_k(x,y)$ for each $k$ [S1]. This formula assumes the phase modulation range is $\ge 2\pi$ [S1]:
    $$ \theta_k(x,y) = 2 \cos^{-1} \left( \sqrt{\frac{I_k(x,y) - I_{\min}(x,y)}{I_{\max}(x,y) - I_{\min}(x,y)}} \right) $$
    Here, $\theta_k(x,y)$ represents the absolute angular difference in the polar coordinate between the reference pixel and the active pixel set to $k$ [S1].

5.  **Calibrated Phase Retrieval:** Compute the final phase $\phi_k(x,y)$ for each $k$ using $k_{\min}(x,y)$ to resolve the $2\pi$ ambiguity [S1]:
    $$
    \phi_k(x,y) =
    \begin{cases}
    \theta_k(x,y) & \text{if } k \le k_{\min}(x,y) \\
    2\pi - \theta_k(x,y) & \text{if } k > k_{\min}(x,y)
    \end{cases}
    $$
    This step ensures the phase curve is continuous and monotonic relative to the input voltage, handling the wrap-around at $2\pi$ [S1].

6.  **Smoothing and LUT Generation:** Fit a linear Generalized Additive Model (GAM) with a monotonic increasing constraint to the set of points $\{(k, \phi_k(x,y))\}_k$ for each pixel $(x,y)$ [S1]. This produces a smoothed phase curve [S1]. The resulting values form the per-pixel LUT [S1].

7.  **Deployment:** Load the LUT into GPU memory for fast inference during hologram rendering [S1]. Alternatively, a multi-layer perceptron (MLP) can be learned to approximate this mapping and applied as a $1 \times 1$ convolution to reduce memory consumption [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.interpolate import PchipInterpolator

def downsample_area_average(images, target_h, target_w):
    """Downsample images using area averaging to target resolution."""
    h, w = images.shape[1], images.shape[2]
    rh, rw = h // target_h, w // target_w
    # Reshape and average over blocks
    images_reshaped = images.reshape(images.shape[0], target_h, rh, target_w, rw)
    return images_reshaped.mean(axis=(2, 4))

def calibrate_slm(images, slm_width, slm_height):
    """
    images: np.array of shape (256, H, W) containing intensity frames I_k.
            H, W are camera resolution (e.g., 24MP).
    slm_width, slm_height: Native SLM resolution.
    """
    # 1. Downsample images to SLM resolution
    images_down = downsample_area_average(images, slm_height, slm_width)
    
    lut = np.zeros((slm_height, slm_width, 256))
    
    for y in range(slm_height):
        for x in range(slm_width):
            intensities = images_down[:, y, x] # Shape (256,)
            
            # 2. Identify extrema
            i_min = np.min(intensities)
            i_max = np.max(intensities)
            k_min = np.argmin(intensities)
            
            # Guard against zero denominator if i_max == i_min
            if i_max == i_min:
                lut[y, x, :] = 0
                continue

            phases = np.zeros(256)
            
            for k in range(256):
                i_k = intensities[k]
                
                # 3. Calculate theta
                val = (i_k - i_min) / (i_max - i_min)
                val = np.clip(val, 0.0, 1.0)
                
                theta = 2.0 * np.arccos(np.sqrt(val))
                
                # 4. Calculate phi
                if k <= k_min:
                    phi = theta
                else:
                    phi = 2 * np.pi - theta
                    
                phases[k] = phi
            
            # 5. Fit GAM with monotonic constraint
            # Sources specify a linear GAM with monotonic increasing constraint; exact algorithm not provided [G].
            # Using monotonic PCHIP interpolation as a standard fallback [G].
            k_vals = np.arange(256)
            try:
                monotonic_interp = PchipInterpolator(k_vals, phases)
                smoothed_phases = monotonic_interp(k_vals)
            except ValueError:
                # Fallback if PCHIP fails due to non-monotonic raw data
                smoothed_phases = phases
            
            lut[y, x, :] = smoothed_phases
            
    return lut
```

**Parameters:**
*   **Measurement Resolution:** 24 megapixels (high-resolution camera) [S1].
*   **Sweep Range:** 0 to 255 (8-bit depth) [S1].
*   **Phase Modulation Range:** Must be $\ge 2\pi$ at the operating wavelength for the intensity pattern to complete full cycles [S1].

**Edge Cases and Pitfalls:**
*   **Zero Contrast:** If $I_{\max} = I_{\min}$, the denominator in the $\theta$ calculation becomes zero [G]. This indicates a failure in phase modulation or camera saturation [G]. A guard is required [G].
*   **Wavelength Dependence:** The $2\pi$ assumption is valid only for the specific operating wavelength [S1]. Calibration is wavelength-specific [S1].

## Operating characteristics
*   **Time Complexity:** The calibration process is offline [S1]. It requires capturing 256 frames and performing per-pixel calculations [S1]. The fitting step (GAM) adds computational overhead but is done once [S1].
*   **Memory Complexity:** A full per-pixel LUT for an SLM with $N$ pixels and 256 levels requires $256 \times N$ entries [G]. For high-resolution SLMs, this is significant [S1]. The source suggests using an MLP as a $1 \times 1$ convolution to reduce memory consumption [S1].
*   **Strengths:** Produces a true per-pixel LUT, correcting spatial non-uniformity [S1]. It is in-situ, eliminating model mismatch between separate calibration setups and the display setup [S1]. It specifically addresses the $1\pi$ offset accuracy needed for deep black in double-phase encoding [S1].
*   **Limitations:** Requires a camera and optical setup [S1]. Not given in the sources. The GAM fitting adds complexity compared to simple lookup [G].
*   **When to use:** When high-fidelity color reproduction and deep black are required in holographic displays using double-phase encoding, and spatial non-uniformity is significant [S1].
*   **When not to use:** Not given in the sources.

## Background
This method was proposed in the context of end-to-end learning of 3D phase-only holograms for holographic displays [S1]. It addresses the limitation of existing interferometry-based or diffraction-based calibration methods, which cannot produce per-pixel LUTs [S1]. The technique leverages the specific properties of double-phase encoding, where deep black requires an accurate $1\pi$ offset in the checkerboard grating [S1]. By using the interference pattern generated by the double-phase encoding itself, the calibration becomes intrinsic to the display's operation [S1].

## Sources
[S1] End-to-end learning of 3D phase-only holograms for holographic display, https://www.nature.com/articles/s41377-022-00894-6, fetched 2026-10-29
