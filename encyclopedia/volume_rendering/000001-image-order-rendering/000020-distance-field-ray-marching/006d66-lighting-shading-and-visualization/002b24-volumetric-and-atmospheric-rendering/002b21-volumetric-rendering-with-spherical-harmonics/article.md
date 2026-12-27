# Volumetric Rendering with Spherical Harmonics

Also called: Volume Rendering with Spherical Harmonics (Forward)

## Overview
Volumetric Rendering with Spherical Harmonics is a CUDA-based method that traces rays through a sparse grid represented by spherical harmonic (SH) coefficients to compute view-dependent color output and optionally log-transmittance for background compositing [S1, unofficial]. It differs from its siblings, such as [SDF Cloud Rendering](2064-sdf-cloud-rendering.md) (which uses signed distance fields for geometry) and [Primary Ray Integrator](4401-primary-ray-integrator.md) (which typically uses scalar or RGB transfer functions), by encoding view-dependent appearance directly into the volume's density field via SH basis functions [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origins $\mathbf{o}$, ray directions $\mathbf{d}$ (normalized), a sparse voxel grid storing SH coefficients and density values, and rendering parameters (number of samples per ray, background compositing flag) [S1, unofficial].
*   **Outputs:** Final pixel color $C_{out}$, and optionally log-transmittance $L_T$ for background blending [S1, unofficial].

**Data Structures:**
The sparse grid stores data at each active voxel [S2, unofficial]. The layout for a sample point interpolation depends on the SH degree $L$:
*   **Density/Opacity Parameter:** 1 scalar value per sample [S2, unofficial].
*   **SH Coefficients:** $(L+1)^2$ real coefficients per sample per color channel; for degree $L=1$, there are 4 coefficients; for $L=2$, there are 9 coefficients [S3, unofficial].
*   **Interpolated Data:** At each sample point along the ray, trilinear interpolation yields a vector containing the density/opacity parameter $\sigma$ followed by the SH coefficients $\mathbf{c}$ [S2, unofficial].

**Numbered Steps:**

1.  **Ray Initialization:** For each pixel, generate a ray $r(t) = \mathbf{o} + t\mathbf{d}$ [G]. Determine the entry and exit points of the ray with respect to the volume bounding box [G].
2.  **Sample Point Generation:** Generate $N$ sample points along the ray segment within the volume [G]. The positions $t_i$ are parameterized by `tics` in the range $[0.05, 0.95]$ or $[0, 1]$ [S2, unofficial].
    $$ \mathbf{p}_i = \mathbf{o} + t_i \mathbf{d} $$
3.  **Grid Sampling:** For each sample point $\mathbf{p}_i$, perform trilinear interpolation on the sparse voxel grid to extract the density/opacity parameter $\sigma_i$ and the SH coefficient vector $\mathbf{c}_i$ [S2, unofficial].
    $$ \text{interp\_data}_i = \text{TrilinearInterpolate}(\mathbf{p}_i) $$
    $$ \sigma_i = \text{interp\_data}_i[0] $$
    $$ \mathbf{c}_i = \text{interp\_data}_i[1:] $$
4.  **SH Basis Evaluation:** Compute the SH basis vector $\mathbf{b}(\mathbf{d})$ for the ray direction $\mathbf{d}$ [S2, unofficial].
    $$ \mathbf{b}(\mathbf{d}) = [Y_{0,0}(\mathbf{d}), Y_{1,-1}(\mathbf{d}), Y_{1,0}(\mathbf{d}), Y_{1,1}(\mathbf{d}), \dots]^T $$
5.  **Color Computation:** Compute the color $\mathbf{C}_i$ at sample $i$ by taking the dot product of the SH coefficients and the basis vector [S2, unofficial].
    $$ \mathbf{C}_i = \mathbf{c}_i \cdot \mathbf{b}(\mathbf{d}) $$
6.  **Transmittance and Accumulation:** Compute the optical depth and transmittance for each segment [S2, unofficial].
    *   Compute step sizes: $\Delta t_i = t_{i+1} - t_i$ [S2, unofficial].
    *   Compute weighted deltas: $\delta_i = -\Delta t_i \cdot \sigma_i$ [S2, unofficial].
    *   Compute cumulative transmittance $T_i$:
        $$ T_0 = 1.0 $$
        $$ T_{i+1} = T_i \cdot \exp(\delta_i) $$
    *   Compute per-sample opacity: $\alpha_i = 1 - \exp(\delta_i)$ [S2, unofficial].
7.  **Compositing:** Accumulate the final color using front-to-back alpha blending [S2, unofficial].
    $$ C_{out} = \sum_{i=0}^{N-1} T_i \cdot \alpha_i \cdot \mathbf{C}_i $$
8.  **Background Compositing (Optional):** If background rendering is enabled, compute log-transmittance $L_T = \log(T_N)$ and composite the background color $C_{bg}$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def evaluate_sh_basis(direction, degree):
    """Evaluates real spherical harmonic basis functions for a given direction."""
    x, y, z = direction
    basis = np.zeros((degree + 1)**2)
    idx = 0
    basis[idx] = 0.28209479177387814  # 1 / sqrt(4*pi)
    idx += 1
    if degree >= 1:
        r = np.sin(np.arccos(np.clip(z, -1.0, 1.0)))
        basis[idx] = -0.4886025119029199 * y
        idx += 1
        basis[idx] = 0.4886025119029199 * z
        idx += 1
        basis[idx] = -0.4886025119029199 * x
        idx += 1
    if degree >= 2:
        xx, yy, zz = x*x, y*y, z*z
        xy, yz, xz = x*y, y*z, x*z
        basis[idx] = 1.0925484305920792 * xy
        idx += 1
        basis[idx] = -1.0925484305920792 * yz
        idx += 1
        basis[idx] = 0.31539156525252005 * (3 * zz - 1)
        idx += 1
        basis[idx] = -1.0925484305920792 * xz
        idx += 1
        basis[idx] = 0.5462742152960396 * (xx - yy)
        idx += 1
    return basis

def render_volumetric_sh(rays_origin, rays_direction, grid_data, num_samples=512, degree=1, use_background=False):
    """Renders volumetric data using Spherical Harmonics following [S2, unofficial]."""
    N = rays_origin.shape[0]
    # 1. Sample points generation
    ray_params = np.linspace(0.05, 0.95, num_samples)
    sample_points = rays_origin[:, np.newaxis, :] + rays_direction[:, np.newaxis, :] * ray_params[np.newaxis, :, np.newaxis]
    
    # 2. Grid sampling (trilinear interpolation)
    # grid_data.sample returns density/opacity (N, num_samples, 1) and sh_coeffs (N, num_samples, 3, K)
    # where K = (degree+1)**2
    interp = grid_data.sample(sample_points)
    interp_opacities = interp[:, :, :1]  # (N, num_samples, 1)
    interp_sh_coeffs = interp[:, :, 1:]  # (N, num_samples, 3, K)
    
    # 3. SH basis evaluation
    sh_basis = np.zeros((N, (degree + 1)**2))
    for i in range(N):
        sh_basis[i] = evaluate_sh_basis(rays_direction[i], degree)
    sh_basis_expanded = sh_basis[:, np.newaxis, np.newaxis, :]  # (N, 1, 1, K)
    
    # 4. Color computation
    interp_harmonics = interp_sh_coeffs * sh_basis_expanded  # (N, num_samples, 3, K)
    samples_colors = np.sum(interp_harmonics, axis=3)  # (N, num_samples, 3)
    
    # 5. Transmittance and accumulation
    deltas = ray_params[1:] - ray_params[:-1]  # (num_samples-1,)
    deltas_times_sigmas = -deltas * interp_opacities[:, :-1, 0]  # (N, num_samples-1)
    cum_weighted_deltas = np.concatenate([np.zeros((N, 1)), np.cumsum(deltas_times_sigmas, axis=1)], axis=1)  # (N, num_samples)
    
    T = np.exp(cum_weighted_deltas)  # (N, num_samples)
    alpha = 1.0 - np.exp(deltas_times_sigmas)  # (N, num_samples-1)
    
    # 6. Compositing
    colors = np.sum(T[:, :-1, np.newaxis] * alpha[:, :, np.newaxis] * samples_colors[:, :-1], axis=1)  # (N, 3)
    
    # 7. Background compositing
    log_transmit = None
    if use_background:
        final_T = np.exp(cum_weighted_deltas[:, -1])
        log_transmit = np.log(final_T + 1e-8)
        
    return colors, log_transmit
```

**Parameters:**
*   `num_samples`: Number of samples per ray. Default 512 [S2, unofficial].
*   `degree`: SH degree. Supports 1st and 2nd degree [S3, unofficial].
*   `cuda_n_threads`: Number of CUDA threads per block for ray tracing. Defined by macro `TRACE_RAY_CUDA_THREADS` [S1, unofficial].
*   `TRACE_RAY_BG_CUDA_THREADS`: Number of CUDA threads per block for background rendering [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision in SH basis evaluation can cause artifacts at high frequencies [G].
*   **Boundaries:** Ray marching must correctly handle entry/exit from the sparse grid. Empty regions should be skipped or handled with zero opacity [G].
*   **Degenerate Input:** Zero-length rays or unnormalized directions should be handled or rejected [G].

## Subtopics

### [Spherical Harmonics](5603-spherical-harmonics.md)
Spherical Harmonics (SH) is a mathematical framework for representing directional signals (such as radiance or lighting) on the unit sphere $S^2$ using a complete, orthonormal basis of functions. In volumetric rendering, it solves the problem of efficiently storing and integrating complex directional light transport by projecting high-frequency angular data into a compact set of coefficients, where integrals become dot products and convolutions become matrix-vector multiplications. It differs from its siblings, such as [Spherical Harmonics Approximation](8741-spherical-harmonics-approximation.md) (which focuses on the projection/fitting algorithm) and [Real Spherical Harmonic Basis Functions](22739-real-spherical-harmonic-basis-functions.md) (which defines the specific real-valued basis construction), by providing the overarching theoretical foundation and indexing conventions used by all child methods [G].

### [Volumetric Spherical Harmonics Precomputed Radiance Transfer](5807-volumetric-spherical-harmonics-precomputed-radiance-transfer.md)
Volumetric Spherical Harmonics Precomputed Radiance Transfer (Volumetric SH PRT) is a technique for rendering volumetric objects under distant illumination by precomputing the scene's response to light into a compact spherical harmonic (SH) representation. It solves the problem of expensive real-time volume scattering by replacing per-voxel ray marching with efficient surface-based or voxel-based SH evaluations, allowing for dynamic lighting changes on static geometry. It differs from direct volume rendering by trading memory for speed, and from pure surface PRT by accounting for internal volume scattering effects rather than just surface reflection.

### [Spherical Harmonic Volume Shading](5946-spherical-harmonic-volume-shading.md)
Spherical Harmonic Volume Shading is a method for computing diffuse illumination in Fourier Volume Rendering (FVR) by approximating the non-linear shading operator (specifically the $\max(N \cdot L, 0)$ term) using spherical harmonics. It solves the problem of interactive relighting in the frequency domain, where traditional methods require expensive recomputation of 3D Fourier transforms for every change in light direction. Unlike [Volumetric Spherical Harmonics Precomputed Radiance Transfer](5807-volumetric-spherical-harmonics-precomputed-radiance-transfer.md), which precomputes transfer functions for specific geometries, this method operates directly on the volume's gradient-derived normals in the Fourier domain, allowing light direction changes to be handled via simple coefficient updates without re-transforming the volume data.

### [Ray Tracing Backward Pass](5966-ray-tracing-backward-pass.md)
The Ray Tracing Backward Pass is a CUDA kernel that computes gradients for the forward volume rendering pass, specifically for spherical harmonic (SH) coefficients, density fields, and auxiliary losses. It backpropagates gradients from the rendered output to the volumetric parameters and ray specifications. It integrates beta and sparsity loss gradients directly into the accumulation buffer.

### [Zonal Method (Bhate and Tokuta)](12221-zonal-method-bhate-and-tokuta.md)
The Zonal Method (Bhate and Tokuta) is a global illumination technique for participating media that extends the classical zonal method to handle interactions between volumes and ideal diffuse surfaces while eliminating the assumption of medium isotropy. It distinguishes itself from standard zonal methods by representing the phase function and radiance using spherical harmonics to approximate Mie scattering, and by computing the resulting form factors using an extended hemicube technique.

### [Spherical Harmonics Rendering](14238-spherical-harmonics-rendering.md)
Spherical Harmonics Rendering evaluates a 5D Spherical Harmonic Field (SLF) at a 3D location and viewing direction by interpolating SH coefficients from a tree structure and projecting them along the viewing direction to estimate RGB radiance. It distinguishes itself from standard volume rendering by encoding angular view-dependent effects as a compact set of coefficients rather than storing explicit RGB values per sample, reducing memory overhead while preserving directional lighting variation.

### [Spherical Harmonics Raycaster (Shell Density)](20775-spherical-harmonics-raycaster-shell-density.md)
A volumetric raycasting method that renders a shell-shaped density field defined by spherical harmonics (specifically $Y_{l3,m0}$), using additive color accumulation, normalization, and saturation-based early termination. It differs from [Volumetric Rendering with Spherical Harmonics](4962-volumetric-rendering-with-spherical-harmonics.md) by restricting the density function to a specific harmonic degree and using a binary shell thickness model rather than continuous density gradients.

### [Color MLP with Primitive-Aware Bias](21776-color-mlp-with-primitive-aware-bias.md)
A small Multi-Layer Perceptron (MLP) is used to represent view-dependent color in the linear RAW color space, replacing Spherical Harmonics (SH) to enhance expressiveness and optimization stability. It addresses the inability of SH to adequately represent RAW linear color data, which causes strange color representations early in training and negatively affects final structural reconstruction.

### Expected Value of Spherical Harmonic under vMF Distribution
Computes the expected value of a spherical harmonic function $Y_{\mathbf{u}}^m(\mathbf{\omega})$ under a von Mises-Fisher (vMF) distribution with mean direction $\mathbf{\omega}_r$ and concentration parameter $\kappa$ [S4]. It aligns the mean direction with the z-axis, integrates over the azimuthal angle (vanishing for $m' \neq 0$), and computes the remaining integral over $\theta$ using the substitution $u = \cos \theta$, resulting in the attenuation function $A_{\mathbf{u}}(\kappa)$ [S4]. The formula is $A_{\mathbf{u}}(\kappa) = \kappa^{-\mathbf{u}} \frac{\kappa}{2 \sinh \kappa} \sum_{i=0}^{\mathbf{u}} \frac{(2\mathbf{u} - i)!}{i!(\mathbf{u} - i)!} (-2)^{i-\mathbf{u}} b_i(\kappa)$, where $b_i(\kappa) = \kappa^i$ for even $i$ and $b_i(\kappa) = \kappa^i \text{ coth}(\kappa)$ for odd $i$ [S4]. Computing this exact summation is numerically unstable due to catastrophic cancellation; for large $\kappa$, the approximation $A_{\mathbf{u}}(\kappa) \approx \exp(-\frac{\mathbf{u}(\mathbf{u}+1)}{2\kappa})$ is used, which is exact up to an $O(1/\kappa^2)$ term [S4].

### Spherical Harmonics Frequency Domain Rendering
A method simulating light scattering in clouds via spherical harmonics and frequency domain volume rendering [S5].

### Monte Carlo SH Projection for Phase Functions
Represents the flake distribution $D(m)$ as a truncated spherical harmonics expansion with enough coefficients to ensure negligible error (< 0.1%) [S6]. It computes coefficients for the azimuthally invariant kernel functions $|\omega \cdot m|$ and $|\omega \cdot m|^\alpha(\omega \cdot m)$ using the Funk-Hecke theorem to find the expansions for $\sigma_s$ and $\sigma_t$ convolutions [S6]. It performs 2D discretization over the outgoing direction $\omega$: for each fixed $\omega$, it tabulates coefficients for a truncated spherical harmonics expansion of $f_p(\cdot \rightarrow \omega)$ [S6]. During rendering, it obtains the expansion over the incident direction using bilinear interpolation from the nearest four outgoing direction samples [S6]. It uses the Jarosz et al. [2009] sampling technique to guide sample placement based on the interpolated phase function [S6]. The number of spherical harmonics coefficient bands is between 7 and 10 [S6]. Truncation and interpolation errors are handled by using the interpolated phase function only for sample placement and the actual phase function for evaluation [S6].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Limits on the number of splats that can be rendered depend on the SH degree: Degree 0 allows ~16,000,000 splats; Degree 1 allows ~11,000,000; Degree 2 allows ~8,000,000 [S3, unofficial].
*   **Strengths:** Efficient view-dependent shading; compact representation; differentiable [G].
*   **Limitations:** High-frequency details may be lost with low SH degrees; numerical instability in SH evaluation for high degrees or specific distributions; memory usage grows quadratically with SH degree [G].
*   **When to use:** When view-dependent effects are important and memory is constrained; for real-time rendering of volumetric objects with complex lighting [G].
*   **When not to use:** When high-frequency angular details are critical and cannot be approximated by low-degree SH; when the volume is static and view-independent [G].

## Background
Volumetric Rendering with Spherical Harmonics originates from the need to efficiently represent view-dependent appearance in neural radiance fields and volumetric rendering [G]. The method is implemented in open-source volume rendering frameworks using CUDA and JAX [S1, unofficial][S2, unofficial]. It builds on the theoretical foundation of Spherical Harmonics [S4] and its application to radiative transfer [S6]. The technique has been used in research on neural volumes and inverse rendering [S1, unofficial][S5].

## Sources
[S1] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
[S2] szat/Jax-Volumetric-Renderer, https://github.com/szat/Jax-Volumetric-Renderer, fetched 2026-10-27 (unofficial)
[S3] mkkellogg/GaussianSplats3D, https://github.com/mkkellogg/GaussianSplats3D, fetched 2026-10-27 (unofficial)
[S4] Ref-NeRF: Structured View-Dependent Appearance for Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00541, fetched 2026-10-26
[S5] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S6] PDF A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29
