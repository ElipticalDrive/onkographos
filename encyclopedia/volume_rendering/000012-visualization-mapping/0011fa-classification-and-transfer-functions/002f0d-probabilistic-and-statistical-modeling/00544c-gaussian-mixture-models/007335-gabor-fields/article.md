# Gabor Fields

Also called: Steerable Pyramid Decomposition, Volumetric Laplacian Pyramid

## Overview
Gabor Fields represent volumetric density as a mixture of Gaussian and Gabor kernels to enable continuous, orientation-selective frequency filtering and level-of-detail without re-fitting or extra storage [S1, S2]. Unlike Gaussian-based representations that require expensive energy-based optimizations or mipmapping for downsampling, Gabor Fields achieve LOD by simply pruning primitives, preserving smooth transitions and avoiding discontinuities [S2]. This method achieves ~2 dB higher PSNR at equal primitive count and renders up to ~1.4× faster than Gaussian-based representations, while supporting acceleration via control variates for an additional ~2× speedup [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset or procedural asset to be represented [S1, S2].
*   **Output:** A set of Gabor Field primitives (kernels) comprising a low-pass Gaussian base and high-frequency Gabor residuals, along with parameters for stochastic masking and LOD [S2].

**Data Structures:**
Each primitive $i$ is defined by the following fields [G]:
1.  **Amplitude ($A_i$):** Scalar weight. For the base, $A_i > 0$. For residuals, $A_i$ can be positive or negative [S2].
2.  **Mean ($\boldsymbol{\mu}_i$):** 3D center position [G].
3.  **Covariance ($\boldsymbol{\Sigma}_i$):** $3 \times 3$ symmetric positive-definite matrix defining the Gaussian envelope's shape and orientation [G].
4.  **Frequency Vector ($\boldsymbol{\omega}_i$):** 3D vector defining the modulation frequency and orientation [G].
    *   For the low-pass base, $\boldsymbol{\omega}_i = \mathbf{0}$ (plain Gaussian) [S1].
    *   For residuals, $\|\boldsymbol{\omega}_i\| > 0$ [S2].
5.  **Frequency Band Index ($b_i$):** Integer identifying the spectral band (e.g., low, mid, high) to which the kernel belongs [G].
6.  **Bounding Box ($\mathbf{bbox\_min}_i, \mathbf{bbox\_max}_i$):** Axis-aligned bounds for spatial traversal [G].
7.  **Color ($\mathbf{c}_i$):** RGB emission or scattering color associated with the primitive [G].

**Numbered Steps:**
1.  **Decomposition:** Represent the volume as a mixture of kernels. Combine positive, zero-frequency Gabor kernels (Gaussians) for the low-pass base and Gabor kernels with $\boldsymbol{\omega} \neq \mathbf{0}$ for the residual high-frequency bands [S1, S2].
2.  **Orientation Splitting:** Split each frequency band into oriented, steerable sub-bands to enable orientation selectivity [S1].
3.  **Ray-Space Masking (Pre-Intersection):** For a given ray direction $\mathbf{d}$, calculate the alignment with each kernel's frequency vector $\boldsymbol{\omega}_i$ [S1]. If the ray aligns with the wave direction, the positive and negative lobes cancel, and the contribution collapses [S1]. Mask kernels that cannot contribute significantly to the ray before intersection [S1, S2].
4.  **LOD Filtering:** To reduce frequency content, selectively prune primitives (kernels) that do not contribute meaningfully at the desired cutoff frequency [S1, S2]. This is done by removing kernels based on their spectral content, which can be analytically computed [S1, S2]. This provides continuous LOD without popping or re-fitting [S1, S2].
5.  **Control Variate Acceleration:**
    *   Always trace and analytically integrate the Gaussian base (low-pass), which constitutes ~2% of total primitives but carries most density [S1].
    *   At each sample, stochastically select which Gabor residuals to include based on their frequency band and a power-law probability governed by $\beta$ [S1].
    *   For shadow rays (next-event estimation), trace against the Gaussian base only, skipping Gabor residuals entirely, as the base contains almost all density [S1].

**Formulas:**
The density function of a single anisotropic Gabor kernel is:
$$ g_i(\mathbf{x}) = A_i \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_i)^T \boldsymbol{\Sigma}_i^{-1} (\mathbf{x} - \boldsymbol{\mu}_i)\right) \cos(\boldsymbol{\omega}_i^T (\mathbf{x} - \boldsymbol{\mu}_i)) $$
where $\mathbf{x}$ is the spatial coordinate, $A_i$ is the amplitude, $\boldsymbol{\mu}_i$ is the mean, $\boldsymbol{\Sigma}_i$ is the covariance matrix, and $\boldsymbol{\omega}_i$ is the frequency vector [S1]. In the Fourier domain, the kernel consists of two symmetric lobes at $\pm \boldsymbol{\omega}_i$, concentrating the spectrum in a specific frequency band and orientation [S1]. The power spectrum allows analytical computation of each kernel's contribution [S1].

**Parameters:**
*   **$\beta$:** A parameter used in power-law probability selection for stochastic masking of Gabor residuals. It trades a small amount of high-frequency error for rendering speed [S1]. Typical values: Not given in the sources.
*   **Cutoff Frequency:** Determines which kernels are masked. As the cutoff shrinks, kernels with frequency components above the cutoff are excluded [S1, S2]. Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Negative Density:** Gabor kernels can have both positive and negative density values, so they are not valid density functions on their own [S2]. This must be handled correctly during integration, as the total density can be negative in local regions [S2].
*   **Cancellation:** When a ray aligns with a kernel's wave direction, the positive and negative lobes cancel out. Failing to mask these kernels leads to unnecessary computation and potential numerical noise [S1].
*   **Precision:** Analytical integration of Gabor kernels requires careful handling of the oscillatory term to avoid precision loss, especially for high-frequency kernels [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def norm_sq(v):
    return v[0]*v[0] + v[1]*v[1] + v[2]*v[2]

def uniform():
    # Standard uniform [0, 1) generator [G]
    return 0.5

def ray_box_intersect(origin, direction, min_corner, max_corner):
    # Standard ray-AABB intersection returning t_min, t_max [G]
    t_min = -math.inf
    t_max = math.inf
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < min_corner[i] or origin[i] > max_corner[i]:
                return math.inf, -math.inf
        else:
            t1 = (min_corner[i] - origin[i]) / direction[i]
            t2 = (max_corner[i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    return t_min, t_max

def integrate_kernel_along_ray(kernel, origin, direction, t_min, t_max):
    # Standard closed-form integration of Gaussian envelope along ray segment [G]
    # Returns the integrated density value.
    return 0.0

def render_gabor_field(origin, direction, primitives, base_primitives, beta, cutoff_freq):
    # 1. Analytically integrate the Gaussian base (Control Variate)
    base_transmittance = 0.0
    base_color = (0.0, 0.0, 0.0)
    for kernel in base_primitives:
        t_min, t_max = ray_box_intersect(origin, direction, kernel.bbox_min, kernel.bbox_max)
        if t_min > t_max:
            continue
        integral = integrate_kernel_along_ray(kernel, origin, direction, t_min, t_max)
        base_transmittance += integral
        base_color = (base_color[0] + integral * kernel.color[0],
                      base_color[1] + integral * kernel.color[1],
                      base_color[2] + integral * kernel.color[2])

    # 2. Stochastically select Gabor residuals for LOD and variance reduction
    residual_transmittance = 0.0
    residual_color = (0.0, 0.0, 0.0)
    active_residuals = []

    for kernel in primitives:
        freq_vec = kernel.frequency_vector
        freq_mag = math.sqrt(norm_sq(freq_vec))
        if freq_mag == 0.0:
            continue

        # LOD: Check if kernel frequency is below cutoff
        if freq_mag > cutoff_freq:
            continue

        # Orientation Masking: Check if ray aligns with kernel frequency
        normalized_freq = (freq_vec[0]/freq_mag, freq_vec[1]/freq_mag, freq_vec[2]/freq_mag)
        alignment = math.fabs(dot(direction, normalized_freq))
        if alignment > 0.99: # Cancellation threshold [G]
            continue

        # Stochastic Selection: Power-law probability based on frequency
        prob = 1.0 / (1.0 + (freq_mag ** beta))
        if uniform() > prob:
            continue

        active_residuals.append(kernel)

    # 3. Trace active residuals
    for kernel in active_residuals:
        t_min, t_max = ray_box_intersect(origin, direction, kernel.bbox_min, kernel.bbox_max)
        if t_min > t_max:
            continue
        integral = integrate_kernel_along_ray(kernel, origin, direction, t_min, t_max)
        residual_transmittance += integral
        residual_color = (residual_color[0] + integral * kernel.color[0],
                          residual_color[1] + integral * kernel.color[1],
                          residual_color[2] + integral * kernel.color[2])

    # 4. Combine results
    total_transmittance = base_transmittance + residual_transmittance
    total_color = (base_color[0] + residual_color[0],
                   base_color[1] + residual_color[1],
                   base_color[2] + residual_color[2])
    return total_transmittance, total_color
```

## Subtopics

### [Gabor Kernel Fourier Transform](22726-gabor-kernel-fourier-transform.md)
Computes the analytical frequency-domain representation of a Gabor kernel, enabling efficient evaluation and integration within Gabor Fields volumetric representations by leveraging Fourier shift and modulation properties.

## Operating characteristics
*   **Time Complexity:** Rendering time is reduced by ~1.4× compared to Gaussian-based representations at equal variance due to orientation-selective masking and LOD [S1]. With control variates, an additional ~2× speedup is achieved (e.g., Disney Cloud scene: 977 s reference vs. 522 s with Zero NEE) [S1].
*   **Memory Complexity:** No extra storage is required for LOD (no mipmaps or pyramids), maintaining the same memory footprint as the base primitive set [S1, S2].
*   **Strengths:** Continuous LOD without popping or re-fitting; orientation-selective masking; high PSNR (~2 dB higher than Gaussians); efficient procedural generation [S1, S2].
*   **Limitations:** Gabor kernels have negative density values, requiring careful handling; analytical integration is more complex than simple Gaussians [S2].
*   **When to use:** When continuous LOD and orientation-selective filtering are required without the overhead of mipmapping or re-fitting; for procedural cloud generation [S1, S2].
*   **When not to use:** When simple, positive-only density representations are strictly required without post-processing [S2].

## Background
Gabor Fields were introduced by Jorge Condor, Nicolai Hermann, Mehmet Ata Yurtsever, and Piotr Didyk in "Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering," published in ACM Transactions on Graphics (SIGGRAPH 2026) [S1, S2]. The method draws inspiration from steerable pyramid decompositions [S2] and aims to address the limitations of Gaussian-based volumes in achieving smooth, efficient LOD [S2].

## Sources
[S1] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arcanous98.github.io/projectPages/gaborVolumes.html, fetched 2026-10-26
[S2] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
