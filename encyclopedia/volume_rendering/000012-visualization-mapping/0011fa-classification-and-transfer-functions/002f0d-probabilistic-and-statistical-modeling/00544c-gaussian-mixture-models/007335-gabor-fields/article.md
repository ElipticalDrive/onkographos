# Gabor Fields

Also called: Steerable Pyramid Decomposition, Volumetric Laplacian Pyramid [S1, S2]

## Overview
Gabor Fields represent a volumetric density field as a mixture of Gaussian and Gabor kernels (harmonically modulated Gaussians), structured as a low-pass base of zero-frequency Gaussians plus a residual of higher-frequency Gabor kernels [S1, S2]. This method solves the problem of efficient level-of-detail (LOD) and orientation-selective filtering in primitive-based volume rendering by enabling continuous spectral filtering through simple kernel pruning, avoiding the need for mipmaps, re-fitting, or extra storage [S1, S2]. Unlike Gaussian-based representations that require expensive energy-based optimizations for downsampling, Gabor Fields achieve LOD by removing kernels, preserving smooth transitions and reducing rendering time by up to ~1.4× at equal variance, while achieving ~2 dB higher PSNR at equal primitive count [S1, S2].

## How it works
**Inputs and Outputs:**
- Input: A set of Gabor kernels $\{K_i\}$ representing the volume, where each kernel is defined by its parameters [S1, S2].
- Output: A rendered image or transmittance integral, optionally filtered by frequency cutoff or orientation [S1, S2].

**Data Structures:**
Each Gabor kernel $K_i$ is defined by:
- Mean position $\boldsymbol{\mu}_i \in \mathbb{R}^3$ [S1, S2]
- Covariance matrix $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$ (symmetric positive definite) [S1, S2]
- Modulation frequency vector $\boldsymbol{\omega}_i \in \mathbb{R}^3$ [S1, S2]
- Amplitude coefficient $a_i \in \mathbb{R}$ (can be positive or negative) [S1, S2]

The density function for a single Gabor kernel is:
$$ K_i(\mathbf{x}) = a_i \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_i)^T \boldsymbol{\Sigma}_i^{-1} (\mathbf{x} - \boldsymbol{\mu}_i)\right) \cos(\boldsymbol{\omega}_i^T (\mathbf{x} - \boldsymbol{\mu}_i)) $$
A plain Gaussian is a special case where $\boldsymbol{\omega}_i = \mathbf{0}$ [S1].

**Steps:**
1. **Decomposition:** Represent the volume as a mixture of a low-pass base (Gaussians, $\boldsymbol{\omega} = \mathbf{0}$) and high-pass residuals (Gabor kernels, $\boldsymbol{\omega} \neq \mathbf{0}$) [S1, S2].
2. **Filtering/LOD:** To reduce frequency content, analytically compute the power spectrum of each kernel [S1, S2]. Remove kernels that do not contribute meaningfully to the desired cutoff frequency [S1, S2]. This is done by masking kernels before tracing [S1].
3. **Orientation Selectivity:** Split frequency bands into oriented, steerable sub-bands [S1, S2]. Mask kernels that cannot contribute to a specific ray direction (e.g., when the ray aligns with the wave direction, contributions cancel) [S1, S2].
4. **Rendering with Control Variates:**
   - Always trace and analytically integrate the Gaussian base (control variate) [S1].
   - Stochastically select which Gabor residuals to include at each sample based on a probability distribution [S1].
   - Use a power-law probability selection for residuals, parameterized by $\beta$, which trades high-frequency error for speed [S1].
   - For next-event estimation (NEE), trace against the Gaussian base only, skipping Gabor residuals [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def integrate_gaussian_base(ray_origin, ray_direction, gaussian_base):
    """
    Analytically integrate a Gaussian base along a ray.
    Computes the transmittance contribution of the low-pass Gaussian control variate.
    """
    # Standard analytical integral of a Gaussian along a ray parameter t
    # Integral from -inf to +inf of exp(-0.5 * (o + t*d - mu)^T Sigma^-1 (o + t*d - mu)) dt
    Sigma_inv = np.linalg.inv(gaussian_base['Sigma'])
    denom = ray_direction @ Sigma_inv @ ray_direction
    if denom <= 1e-12:
        return 0.0
    diff = ray_origin - gaussian_base['mu']
    # Precompute the quadratic form for the exponent
    exponent = -0.5 * diff @ (Sigma_inv - (Sigma_inv @ ray_direction @ ray_direction.T @ Sigma_inv) / denom) @ diff
    prefactor = np.sqrt(2.0 * np.pi / denom)
    return gaussian_base['amplitude'] * prefactor * np.exp(exponent)

def integrate_gabor_kernel(ray_origin, ray_direction, kernel):
    """
    Analytically integrate a Gabor kernel along a ray.
    Combines the Gaussian envelope integral with the cosine modulation term.
    """
    Sigma_inv = np.linalg.inv(kernel['Sigma'])
    denom = ray_direction @ Sigma_inv @ ray_direction
    if denom <= 1e-12:
        return 0.0
    diff = ray_origin - kernel['mu']
    # Gaussian envelope integral factor
    gauss_factor = np.sqrt(2.0 * np.pi / denom)
    exponent = -0.5 * diff @ (Sigma_inv - (Sigma_inv @ ray_direction @ ray_direction.T @ Sigma_inv) / denom) @ diff
    
    # Cosine modulation integral factor (standard result for Gaussian * cosine along a line)
    # Integral of exp(-0.5 * (x-mu)^T S^-1 (x-mu)) * cos(omega^T (x-mu)) dt
    # = exp(-0.5 * omega^T (S^-1 - S^-1 d d^T S^-1 / (d^T S^-1 d)) omega) * gauss_factor
    omega = kernel['omega']
    mod_exponent = -0.5 * omega @ (Sigma_inv - (Sigma_inv @ ray_direction @ ray_direction.T @ Sigma_inv) / denom) @ omega
    
    return kernel['amplitude'] * gauss_factor * np.exp(exponent) * np.cos(omega @ diff)

def sample_residuals(kernels, beta):
    """
    Sample Gabor residuals based on a power-law probability over frequency magnitude.
    """
    weights = np.array([np.linalg.norm(k['omega']) for k in kernels])
    weights = np.maximum(weights, 1e-8)
    weights = np.power(weights, beta)
    probabilities = weights / np.sum(weights)
    num_samples = max(1, len(kernels) // 2)
    indices = np.random.choice(len(kernels), size=num_samples, replace=False, p=probabilities)
    return indices

def render_gabor_field(ray_origin, ray_direction, kernels, gaussian_base, beta):
    """
    Render a ray through a Gabor Field using control variates.
    """
    # 1. Analytically integrate the Gaussian base (control variate)
    base_transmittance = integrate_gaussian_base(ray_origin, ray_direction, gaussian_base)
    
    # 2. Stochastically select Gabor residuals
    total_residuals = len(kernels)
    if total_residuals == 0:
        return base_transmittance
    
    # Power-law probability selection based on frequency magnitude
    selected_indices = sample_residuals(kernels, beta)
    
    residual_transmittance = 0.0
    for idx in selected_indices:
        kernel = kernels[idx]
        # Compute contribution of selected Gabor kernel
        contribution = integrate_gabor_kernel(ray_origin, ray_direction, kernel)
        residual_transmittance += contribution
        
    # Combine base and residuals
    total_transmittance = base_transmittance + residual_transmittance
    
    return total_transmittance
```

**Parameters:**
- $\beta$: Parameter for power-law probability selection of Gabor residuals, trading high-frequency error for speed [S1].
- Frequency cutoff: Determines which kernels are masked/removed [S1, S2].

**Edge Cases and Pitfalls:**
- Gabor kernels can have both positive and negative density values, so they are not valid density functions on their own [S2].
- Precision issues may arise when integrating Gabor kernels with high frequencies [G].
- Boundary effects when masking kernels near the volume boundaries [G].

## Subtopics

### [Gabor Kernel Fourier Transform](22726-gabor-kernel-fourier-transform.md)
Computes the analytical frequency-domain representation of a Gabor kernel, enabling efficient evaluation within Gabor Fields volumetric representations. It leverages the shift and modulation properties of the Fourier transform to decouple the Gaussian spread from the oscillatory frequency, allowing for precise control over orientation and scale in the frequency domain [G].

## Operating characteristics
- **Time Complexity:** Rendering acceleration is achieved by reducing the number of intersections per ray through stochastic masking and control variates [S1]. The Disney Cloud scene shows unbiased reference renders in 977 s, Control Variate PLA in 623 s, and Zero NEE in 522 s [S1].
- **Memory Complexity:** Gabor Fields achieve two orders of magnitude compression over voxel grids [S1]. LOD is achieved by removing kernels, avoiding extra storage [S1, S2].
- **Performance:** Gabor Fields render up to ~1.4× faster at equal variance compared to Gaussian-based representations [S1]. Zero NEE achieves nearly 2× the speed of the Control Variate PLA baseline [S1].
- **Strengths:** Continuous LOD, orientation-selective filtering, no extra storage, fast rendering, high PSNR [S1, S2].
- **Limitations:** Gabor kernels have positive and negative densities, requiring careful handling in density-based applications [S2].

## Background
Gabor Fields were introduced by Jorge Condor, Nicolai Hermann, Mehmet Ata Yurtsever, and Piotr Didyk in "Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering," published in ACM Transactions on Graphics (SIGGRAPH 2026) [S1, S2]. The method is inspired by steerable pyramid decompositions [S2].

## Sources
[S1] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arcanous98.github.io/projectPages/gaborVolumes.html, fetched 2026-10-26
[S2] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
