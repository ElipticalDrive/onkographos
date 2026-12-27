# Vector Field Generation from Image

Also called: Gradient-based Vector Field Synthesis, Image-derived Vector Field

## Overview
This method synthesizes a 2D vector field from a scalar input image to enable visualization techniques such as Line Integral Convolution (LIC) [S1]. It derives directionality by computing the gradient of a smoothed image and rotating the resulting vectors by 90 degrees [S1]. It builds on [Derived Field Computation](19553-derived-field-computation.md) and operates alongside [Scalar Field Functions](23563-scalar-field-functions.md) [G].

## How it works
**Inputs:** A 2D scalar image $I(x,y)$ of shape $(H, W)$ [G].
**Outputs:** A 2D vector field $\vec{V}(x,y) = (V_x, V_y)$ of shape $(H, W)$ [G].

**Data Structures:**
* Input: 2D array of shape $(H, W)$, type float32 or float64 [G].
* Output: Tuple of two 2D arrays $(V_x, V_y)$, shape $(H, W)$ [G].

**Steps:**
1. **Low-pass Filtering:** Apply a low-pass filter (e.g., Gaussian or box filter) to the input image $I$ to produce a smoothed image $I_{smooth}$ [S1].
2. **Gradient Computation:** Compute the spatial partial derivatives of $I_{smooth}$ with respect to $x$ and $y$ [G].
3. **Rotation:** Rotate the gradient vectors by 90 degrees to align them with intensity contours [S1]. The rotation transforms the gradient $(\partial I_{smooth}/\partial x, \partial I_{smooth}/\partial y)$ into $(-\partial I_{smooth}/\partial y, \partial I_{smooth}/\partial x)$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_vector_field_from_image(image: np.ndarray, filter_size: int = 3) -> tuple:
    # Low-pass filtering (box filter)
    kernel_sum = filter_size * filter_size
    pad = filter_size // 2
    smoothed = np.zeros_like(image)
    for i in range(pad, image.shape[0] - pad):
        for j in range(pad, image.shape[1] - pad):
            smoothed[i, j] = np.sum(image[i-pad:i+pad+1, j-pad:j+pad+1]) / kernel_sum
    # Gradient computation (central differences)
    grad_x = np.zeros_like(smoothed)
    grad_y = np.zeros_like(smoothed)
    grad_x[:, 1:-1] = (smoothed[:, 2:] - smoothed[:, :-2]) / 2.0
    grad_y[1:-1, :] = (smoothed[2:, :] - smoothed[:-2, :]) / 2.0
    # Rotation by 90 degrees
    Vx = -grad_y
    Vy = grad_x
    return Vx, Vy
```

**Parameters:**
* `filter_size`: Odd integer defining the kernel width for the low-pass filter. Not given in the sources [G].

**Edge Cases and Pitfalls:**
* **Flat Regions:** In regions where image intensity is constant, the gradient is zero, resulting in zero-magnitude vectors [G].
* **Boundary Conditions:** Gradient operators require consistent boundary handling (e.g., reflection or zero-padding) to prevent edge artifacts [G].

## Subtopics

### Potential Field Extrapolation
Derives horizontal magnetic field components ($B_x, B_y$) at a photospheric boundary ($z=0$) from an observed vertical field ($B_z$) under the assumption of a current-free (potential) field where $\vec{B} = -\nabla \phi$ and $\nabla^2 \phi = 0$ [S2, unofficial]. It operates in Fourier space rather than using spatial gradients, making it suitable for astrophysical magnetohydrodynamics where physical consistency with potential field models is required [S2, unofficial].

**Steps:**
1. Compute the 2D FFT of the vertical field: `bz_hat = np.fft.fft2(bz_2d)` [S2, unofficial].
2. Compute horizontal wavenumber arrays: `kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=pixel_size)`, `ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=pixel_size)` [S2, unofficial]. Create meshgrids `KX, KY` and magnitude `K = np.sqrt(KX**2 + KY**2)` [S2, unofficial].
3. Compute horizontal components in Fourier space: `bx_hat = -1j * (KX / K) * bz_hat`, `by_hat = -1j * (KY / K) * bz_hat` [S2, unofficial].
4. Recover spatial domain components via inverse FFT and take the real part: `bx = np.real(np.fft.ifft2(bx_hat))`, `by = np.real(np.fft.ifft2(by_hat))` [S2, unofficial].

**Formula:**
$\hat{\phi}(k_x, k_y) = \hat{B}_z(k_x, k_y) / k$, $\hat{B}_x = -i \cdot (k_x/k) \cdot \hat{B}_z$, $\hat{B}_y = -i \cdot (k_y/k) \cdot \hat{B}_z$, where $k = \sqrt{k_x^2 + k_y^2}$ [S2, unofficial].

**Pitfall:**
Regularize the DC wavenumber component ($k=0$) to avoid division by zero, e.g., `K[0, 0] = 1e-12`, consistent with the zero net magnetic flux assumption [S2, unofficial].

## Operating characteristics
* **Time Complexity:** Not given in the sources [G]. Standard spatial gradient methods run in $O(HW)$, while FFT-based variants run in $O(HW \log(HW))$ [G].
* **Memory Complexity:** $O(HW)$ to store the input, smoothed image, gradients, and output vectors [G].
* **Strengths:** Simple to implement; produces visually coherent flow fields from static images [S1].
* **Limitations:** The resulting field is tangent to intensity contours and does not represent physical flow unless the input image encodes velocity magnitude [G]. It does not enforce divergence-free constraints [G].

## Background
The method was introduced in the context of Line Integral Convolution (LIC) for visualizing vector fields [S1]. It leverages the fact that LIC can process an image using a vector field generated from the image itself, allowing fine-grained detail to be retained even in low-magnitude areas [S1]. The technique was presented in "Imaging vector fields using Line Integral Convolution" [S1].

## Sources
[S1] Imaging vector fields using Line Integral Convolution, https://digital.library.unt.edu/ark:/67531/metadc1399414/?q=vector field volume rendering, fetched 2026-10-28
[S2] VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, https://github.com/VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, fetched 2026-10-26 (unofficial)
