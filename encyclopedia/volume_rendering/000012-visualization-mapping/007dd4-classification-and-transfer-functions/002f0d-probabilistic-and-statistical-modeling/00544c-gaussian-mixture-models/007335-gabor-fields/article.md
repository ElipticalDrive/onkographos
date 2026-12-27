# Gabor Fields

Also called: Steerable Pyramid Decomposition, Volumetric Laplacian Pyramid

## Overview
Gabor Fields is a volumetric representation that models density as a mixture of Gaussian and Gabor kernels to enable continuous, orientation-selective level-of-detail and rendering acceleration [S1, S2]. Unlike Gaussian-based representations that require expensive re-fitting or mipmapping for LOD, Gabor Fields achieve filtering by simply pruning kernels, preserving smooth transitions without extra storage [S2]. It achieves ~2 dB higher PSNR at equal primitive count and renders up to ~1.4× faster than Gaussian baselines, with further acceleration via control variates [S1].

## How it works
**Inputs:** A volumetric dataset or procedural asset; a target frequency cutoff for the desired LOD level; a ray direction $\mathbf{d}$ for traversal [S1, S2].
**Outputs:** Transmittance and accumulated radiance along rays; a pruned set of active kernels for the current LOD [S1, S2].

**Data Structures:**
The field is stored as a single continuous decomposition of kernels [S1, S2]. Each kernel $i$ is defined by:
1. **Type:** `Gaussian` (zero-frequency) or `Gabor` (non-zero frequency) [S1, S2].
2. **Center:** $\mathbf{c}_i \in \mathbb{R}^3$ [S1, S2].
3. **Covariance:** $\Sigma_i \in \mathbb{R}^{3 \times 3}$ (symmetric positive-definite) [S1, S2].
4. **Amplitude:** $A_i \in \mathbb{R}$ (can be positive or negative for Gabors) [S1, S2].
5. **Frequency:** $\omega_i \in \mathbb{R}_{\ge 0}$ (magnitude) and orientation $\mathbf{u}_i \in \mathbb{S}^2$ [S1, S2]. For Gaussians, $\omega_i = 0$ [S1].
6. **Spectral Contribution:** Computed analytically at runtime to determine relevance at a given cutoff [S1, S2].

**Mathematical Definition:**
A plain Gaussian is a special case of a Gabor kernel where the modulation frequency $\omega = 0$ [S1].
The spatial density of a single anisotropic Gabor kernel $g_i(\mathbf{x})$ is:
$$ g_i(\mathbf{x}) = A_i \exp\left( -\frac{1}{2}(\mathbf{x} - \mathbf{c}_i)^T \Sigma_i^{-1} (\mathbf{x} - \mathbf{c}_i) \right) \cos(2\pi \omega_i \mathbf{u}_i^T (\mathbf{x} - \mathbf{c}_i)) $$
In the Fourier domain, the kernel consists of two symmetric lobes at $\pm \omega_i \mathbf{u}_i$, concentrating the spectrum in a specific frequency band and orientation [S1, S2]. The Fourier transform $\hat{g}_i(\mathbf{k})$ is:
$$ \hat{g}_i(\mathbf{k}) = A_i \sqrt{\det(\Sigma_i)} \exp\left( -2\pi^2 \mathbf{k}^T \Sigma_i \mathbf{k} \right) \left[ e^{-\frac{1}{2}(\mathbf{k} - \omega_i \mathbf{u}_i)^T \Sigma_i (\mathbf{k} - \omega_i \mathbf{u}_i)} + e^{-\frac{1}{2}(\mathbf{k} + \omega_i \mathbf{u}_i)^T \Sigma_i (\mathbf{k} + \omega_i \mathbf{u}_i)} \right] $$
(Note: The exact form in [S2] Eq. 7 uses $\mu$ and $f_0$ notation, mapping to $\mathbf{c}_i$ and $\omega_i \mathbf{u}_i$ here) [S2].

**Algorithm Steps:**

1. **Decomposition (Offline/Preprocessing):**
    * Decompose the input volume into a mixture of Gabor kernels [S2].
    * Separate into a low-pass base (Gaussians, $\omega=0$) and high-pass residuals (Gabors, $\omega > 0$) [S1, S2].
    * Store all kernels in a single continuous structure [S1].

2. **LOD Filtering (Runtime):**
    * Determine the target frequency cutoff $\omega_{cut}$ for the desired LOD level [S1, S2].
    * For each kernel $i$, compute its spectral contribution analytically [S1, S2].
    * Check if the kernel's frequency $\omega_i$ and spread $\Sigma_i$ place its spectral lobes outside the passband [S2].
    * If the kernel's energy at frequencies $>\omega_{cut}$ is negligible, mask it (remove from active list) [S1, S2].
    * No re-fitting or mipmap generation is required [S2].

3. **Ray Traversal & Masking:**
    * For a ray with direction $\mathbf{d}$, exploit orientation selectivity [S1, S2].
    * The contribution of a Gabor kernel collapses when the ray aligns with the wave direction $\mathbf{u}_i$ (positive and negative lobes cancel) [S1].
    * Split frequency bands into oriented, steerable sub-bands [S1].
    * Mask kernels that cannot contribute significantly to the ray's direction before intersection testing [S1, S2].

4. **Rendering with Control Variates (Optional Acceleration):**
    * Always trace and analytically integrate the Gaussian base (low-pass), which comprises ~2% of total primitives but carries most density [S1].
    * Stochastically select which Gabor residuals to include at each sample [S1].
    * Use a power-law probability for selection, parameterized by $\beta$, which trades high-frequency error for speed [S1].
    * For shadow rays (Next-Event Estimation), trace only against the Gaussian base, skipping Gabors entirely [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random
import numpy as np

def gaussian_ray_integral(c, Sigma_inv, A, origin, direction, t_min, t_max):
    """Closed-form integration of a Gaussian density along a ray segment [t_min, t_max]."""
    oc = origin - c
    a = np.dot(direction, np.dot(Sigma_inv, direction))
    b = 2.0 * np.dot(oc, np.dot(Sigma_inv, direction))
    c_quad = np.dot(oc, np.dot(Sigma_inv, oc))
    # Integral of A * exp(-0.5 * (a*t^2 + b*t + c_quad)) dt
    # Completing the square: -0.5 * a * (t + b/(2a))^2 + (b^2 - a*c_quad)/(2a)
    shift = -b / (2.0 * a)
    const_term = math.exp(-0.5 * (b*b - a*c_quad) / a)
    # Standard Gaussian integral: sqrt(pi/2a) * const_term * [erf(...)]
    sqrt_term = math.sqrt(math.pi / (2.0 * a))
    val1 = math.erf(math.sqrt(a/2.0) * (t_max + shift))
    val2 = math.erf(math.sqrt(a/2.0) * (t_min + shift))
    return A * sqrt_term * const_term * (val1 - val2)

def intersect_gaussian_ray(c, Sigma_inv, origin, direction):
    """Compute ray-ellipsoid intersection interval [t_min, t_max]."""
    oc = origin - c
    a = np.dot(direction, np.dot(Sigma_inv, direction))
    b = 2.0 * np.dot(oc, np.dot(Sigma_inv, direction))
    c_quad = np.dot(oc, np.dot(Sigma_inv, oc)) - 1.0
    disc = b*b - 4*a*c_quad
    if disc < 0: return None
    sqrt_disc = math.sqrt(disc)
    t_min = max(0.0, (-b - sqrt_disc) / (2*a))
    t_max = (-b + sqrt_disc) / (2*a)
    return (t_min, t_max)

def trace_ray_with_control_variate(origin, direction, gaussian_base, gabor_residuals, beta=1.0):
    """Render using Gaussian base as control variate with stochastic Gabor sampling."""
    # 1. Always integrate Gaussian base analytically (control variate)
    base_sigma = 0.0
    for g in gaussian_base:
        Sigma_inv = np.linalg.inv(g['Sigma'])
        bounds = intersect_gaussian_ray(g['c'], Sigma_inv, origin, direction)
        if bounds:
            base_sigma += gaussian_ray_integral(g['c'], Sigma_inv, g['A'], origin, direction, bounds[0], bounds[1])

    base_transmittance = math.exp(-base_sigma)

    # 2. Stochastically select Gabor residuals
    gabor_sigma = 0.0
    for g in gabor_residuals:
        omega = g['omega']
        u = g['u']
        alignment = abs(np.dot(direction, u))

        # Orientation masking: skip if ray aligns with wave direction (cancellation)
        if alignment > 0.95:
            continue

        # Power-law selection probability
        prob = 1.0 / (1.0 + omega**beta)
        if random.random() < prob:
            Sigma_inv = np.linalg.inv(g['Sigma'])
            bounds = intersect_gaussian_ray(g['c'], Sigma_inv, origin, direction)
            if bounds:
                gabor_sigma += gaussian_ray_integral(g['c'], Sigma_inv, g['A'], origin, direction, bounds[0], bounds[1])

    # Combine base and selected residuals
    total_sigma = base_sigma + gabor_sigma
    final_transmittance = math.exp(-total_sigma)
    return final_transmittance
```

**Parameters:**
* $\beta$: Parameter for power-law probability selection of Gabor residuals in control variate rendering. Trades high-frequency error for speed [S1].
* Cutoff Frequency: Determines LOD level. Shrinking cutoff masks more kernels [S1, S2].

**Edge Cases and Pitfalls:**
* **Negative Density:** Gabor kernels can have both positive and negative density values, so they are not valid density functions on their own [S2]. This requires careful handling in transmittance calculations (e.g., using control variates or specific scattering integrators) [S1, S2].
* **Alignment Cancellation:** When a ray aligns with a Gabor kernel's wave direction, the positive and negative lobes cancel, collapsing the contribution [S1]. This must be detected to avoid wasted computation during traversal [S1].

## Subtopics

### [Gabor Kernel Fourier Transform](22726-gabor-kernel-fourier-transform.md)
Computes the analytical frequency-domain representation of a Gabor kernel, enabling efficient evaluation and filtering.

## Operating characteristics
* **Time Complexity:** Rendering time is reduced by LOD pruning and orientation masking [S1, S2]. Control variate acceleration provides ~2× speedup over unbiased reference [S1].
* **Memory Complexity:** Single continuous asset, no mipmaps or pyramids [S2]. Compression is two orders of magnitude over voxel grids [S1].
* **Performance:** Disney Cloud scene: Unbiased reference 977 s; Control Variate PLA 623 s; Zero NEE 522 s [S1]. Zero NEE is nearly 2× faster than Control Variate PLA [S1].
* **Quality:** ~2 dB higher PSNR at equal primitive count compared to Gaussian-based representations [S1].
* **Strengths:** Continuous LOD without re-fitting; orientation-selective masking; fast rendering with control variates; procedural generation support [S1, S2].
* **Limitations:** Negative density values require careful integration; complex analytical integration for Gabor kernels compared to simple Gaussians [S1, S2].
* **When to use:** When continuous LOD and orientation selectivity are needed; when rendering speed is critical and control variates can be applied [S1, S2].
* **When not to use:** When simple Gaussian approximation is sufficient; when negative densities are problematic for the specific rendering equation [S2].

## Background
Gabor Fields were introduced by Jorge Condor, Nicolai Hermann, Mehmet Ata Yurtsever, and Piotr Didyk in "Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering," published in ACM Transactions on Graphics (SIGGRAPH 2026) [S1, S2]. The method draws inspiration from steerable pyramid decompositions [Simoncelli and Freeman 1995; Simoncelli et al. 1992] and aims to address the limitations of Gaussian-based volumes in LOD and filtering [S2].

## Sources
[S1] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arcanous98.github.io/projectPages/gaborVolumes.html, fetched 2026-10-26
[S2] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
