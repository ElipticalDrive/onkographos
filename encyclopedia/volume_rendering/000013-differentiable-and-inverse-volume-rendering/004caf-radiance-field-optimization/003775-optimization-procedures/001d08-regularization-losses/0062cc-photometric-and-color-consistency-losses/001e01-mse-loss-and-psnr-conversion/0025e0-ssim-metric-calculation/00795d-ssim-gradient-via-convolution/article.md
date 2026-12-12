# SSIM Gradient via Convolution

Also called: Efficient SSIM Gradient via FFT, Gradient of SSIM Loss with respect to Image Pixel, SSIM Loss Gradient Computation

## Overview
This method computes the gradient of the Structural Similarity Index Measure (SSIM) loss with respect to a single pixel $I_{i,j}$ of an input image, enabling differentiable optimization of rendered images against ground truth [S1]. It sets itself apart from naive pixel-wise differentiation by reformulating the gradient as a weighted sum of three convolutions, which allows for efficient computation via Fast Fourier Transform (FFT) [S1].

## How it works
**Inputs:**
- Input image $I$ of height $h$ and width $w$ [S1].
- Target (ground truth) image $\hat{I}$ of height $h$ and width $w$ [S1].
- Gaussian window $w_{m,n}$ with radius $r$, defined for $m,n \in \{-r, \dots, r\}$, summing to 1, and 0 otherwise [S1].
- SSIM constants $c_1 = k_1^2$ and $c_2 = k_2^2$ [S1]. For max intensity 1, $k_1 = 0.01$ and $k_2 = 0.03$, yielding $c_1 = 0.0001$ and $c_2 = 0.0009$ [S1].

**Outputs:**
- Gradient tensor $\frac{d\mathcal{L}_{SSIM}}{dI}$ of the same dimensions as $I$, where each element $\frac{d\mathcal{L}_{SSIM}}{dI_{i,j}}$ is the derivative of the SSIM loss with respect to pixel $(i,j)$ [S1].

**Data Structures:**
- Images $I$ and $\hat{I}$ are 2D arrays of shape $(h, w)$ [S1].
- Window $w$ is a 2D array of shape $(2r+1, 2r+1)$ [S1].
- Intermediate coefficient maps $E, F, G$ are 2D arrays of shape $(h, w)$ [S1].

**Steps:**

1. **Compute Local Statistics:**
   For each window position $(k,l)$ where $k \in \{1, \dots, h\}$ and $l \in \{1, \dots, w\}$, compute the local mean, variance, and covariance using convolution with the Gaussian window $w$ [S1].
   
   Local mean of $I$:
   $$ \mu_{I,k,l} = \sum_{m,n=-r}^r w_{m,n} I_{k+m,l+n} $$
   
   Local mean of $\hat{I}$:
   $$ \mu_{\hat{I},k,l} = \sum_{m,n=-r}^r w_{m,n} \hat{I}_{k+m,l+n} $$
   
   Local variance of $I$:
   $$ \sigma_{I,k,l}^2 = \sum_{m,n=-r}^r w_{m,n} I_{k+m,l+n}^2 - \mu_{I,k,l}^2 $$
   
   Local variance of $\hat{I}$:
   $$ \sigma_{\hat{I},k,l}^2 = \sum_{m,n=-r}^r w_{m,n} \hat{I}_{k+m,l+n}^2 - \mu_{\hat{I},k,l}^2 $$
   
   Local covariance:
   $$ \sigma_{I,k,l,\hat{I},k,l} = \sum_{m,n=-r}^r w_{m,n} I_{k+m,l+n} \hat{I}_{k+m,l+n} - \mu_{I,k,l} \mu_{\hat{I},k,l} $$

2. **Compute Intermediate Terms:**
   Calculate the four intermediate terms $A_{k,l}, B_{k,l}, C_{k,l}, D_{k,l}$ for each $(k,l)$ [S1]:
   $$ A_{k,l} = 2 \mu_{I,k,l} \mu_{\hat{I},k,l} + c_1 $$
   $$ B_{k,l} = 2 \sigma_{I,k,l,\hat{I},k,l} + c_2 $$
   $$ C_{k,l} = \mu_{I,k,l}^2 + \mu_{\hat{I},k,l}^2 + c_1 $$
   $$ D_{k,l} = \sigma_{I,k,l}^2 + \sigma_{\hat{I},k,l}^2 + c_2 $$

3. **Compute Coefficient Maps:**
   Calculate the coefficient maps $E, F, G$ for each $(k,l)$ [S1]:
   $$ E_{k,l} := \frac{2}{C_{k,l}^2 \cdot D_{k,l}^2} \left( C_{k,l} \cdot D_{k,l} \cdot \mu_{\hat{I},k,l} (B_{k,l} - A_{k,l}) - A_{k,l} \cdot B_{k,l} \cdot \mu_{I,k,l} (D_{k,l} - C_{k,l}) \right) $$
   $$ F_{k,l} := \frac{2}{C_{k,l}^2 \cdot D_{k,l}^2} \cdot A_{k,l} \cdot C_{k,l} \cdot D_{k,l} $$
   $$ G_{k,l} := \frac{2}{C_{k,l}^2 \cdot D_{k,l}^2} \cdot A_{k,l} \cdot B_{k,l} \cdot C_{k,l} $$

4. **Compute Gradient via Convolution:**
   The gradient with respect to pixel $(i,j)$ is given by [S1]:
   $$ \frac{d\mathcal{L}_{SSIM}}{dI_{i,j}} = \frac{1}{h \cdot w} \left( (E * w)_{i,j} + \hat{I}_{i,j} (F * w)_{i,j} - I_{i,j} (G * w)_{i,j} \right) $$
   where $*$ denotes 2D convolution. Note that the convolution operation here sums over the window indices [S1]. Specifically, for a map $M$ and window $w$, $(M * w)_{i,j} = \sum_{k,l} M_{k,l} w_{i-k,j-l}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.signal import convolve2d

def compute_ssim_gradient(I, I_hat, window_radius, c1=0.0001, c2=0.0009):
    """
    Computes the gradient of the SSIM loss with respect to the input image I.
    
    Args:
        I: Input image (h, w) numpy array.
        I_hat: Target image (h, w) numpy array.
        window_radius: Radius r of the Gaussian window.
        c1: SSIM constant 1.
        c2: SSIM constant 2.
        
    Returns:
        grad: Gradient tensor (h, w) numpy array.
    """
    h, w = I.shape
    
    # 1. Create Gaussian Window [G]
    size = 2 * window_radius + 1
    x = np.arange(-window_radius, window_radius + 1)
    y = np.arange(-window_radius, window_radius + 1)
    xx, yy = np.meshgrid(x, y)
    sigma = window_radius / 2.0  # [G] Standard Gaussian width assumption
    window = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    window = window / np.sum(window)  # Normalize to sum to 1 [S1]

    # 2. Compute Local Statistics via convolution
    # Boundary handling is implementation-dependent [G]
    mu_I = convolve2d(I, window, mode='same', boundary='fill', fillval=0)
    mu_I_hat = convolve2d(I_hat, window, mode='same', boundary='fill', fillval=0)
    mu_I_sq = convolve2d(I**2, window, mode='same', boundary='fill', fillval=0)
    mu_I_hat_sq = convolve2d(I_hat**2, window, mode='same', boundary='fill', fillval=0)
    mu_I_I_hat = convolve2d(I * I_hat, window, mode='same', boundary='fill', fillval=0)

    sigma_I_sq = mu_I_sq - mu_I**2
    sigma_I_hat_sq = mu_I_hat_sq - mu_I_hat**2
    sigma_I_I_hat = mu_I_I_hat - mu_I * mu_I_hat

    # 3. Compute Intermediate Terms
    A = 2 * mu_I * mu_I_hat + c1
    B = 2 * sigma_I_I_hat + c2
    C = mu_I**2 + mu_I_hat**2 + c1
    D = sigma_I_sq + sigma_I_hat_sq + c2

    # 4. Compute Coefficient Maps
    denom = C**2 * D**2
    E = (2 / denom) * (C * D * mu_I_hat * (B - A) - A * B * mu_I * (D - C))
    F = (2 / denom) * A * C * D
    G = (2 / denom) * A * B * C

    # 5. Compute Gradient via Convolution
    # Since the window is symmetric, convolution equals correlation [G]
    E_conv = convolve2d(E, window, mode='same', boundary='fill', fillval=0)
    F_conv = convolve2d(F, window, mode='same', boundary='fill', fillval=0)
    G_conv = convolve2d(G, window, mode='same', boundary='fill', fillval=0)

    grad = (1.0 / (h * w)) * (E_conv + I_hat * F_conv - I * G_conv)
    return grad
```

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** The convolution operation requires handling image boundaries [G]. The source does not specify the boundary condition, but standard implementations use 'symm' (symmetric padding) or 'fill' (zero padding) [G].
- **Division by Zero:** The terms $C_{k,l}$ and $D_{k,l}$ are in the denominator [S1]. The constants $c_1$ and $c_2$ are added to prevent division by zero when variances and means are zero [S1].
- **Window Symmetry:** The derivation assumes the window $w$ is symmetric for the convolution interpretation to hold directly with standard FFT-based convolution libraries [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Performance:** Not given in the sources [S1].
- **Strengths:** Efficient computation of SSIM gradients by reformulating the derivative into three convolutions [S1].
- **Limitations:** The method is specific to the SSIM loss function [S1].

## Background
The method is described in "RaySplats: Ray Tracing based Gaussian Splatting" [S1]. It provides an efficient way to compute the gradient of the SSIM loss [S1]. The reformulation into convolutions allows for the use of FFT, which is a standard technique for accelerating linear operations in signal processing [S1].

## Sources
[S1] RaySplats: Ray Tracing based Gaussian Splatting, https://arxiv.org/abs/2501.19196v1, fetched 2026-10-26
