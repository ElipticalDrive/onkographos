# PL-NeRF Volumetric Rendering
Also called: PL-NeRF Implementation, Precise Importance Sampling NeRF

## Overview
PL-NeRF is a NeRF implementation that replaces the constant opacity approximation used in vanilla NeRF with piecewise linear opacity interpolation and precise importance sampling [S1]. It solves the quadrature instability inherent in the constant approximation, allowing for more accurate integration of arbitrarily small opacity values [S1]. It sets itself apart from siblings like [Lightplane Renderer](16859-lightplane-renderer.md) by focusing on the analytical integration of the volume rendering equation within the standard MLP-based radiance field framework rather than using a differentiable ray-marching or plane-based rasterization approach [S1].

## How it works
**Inputs and Outputs:**
- Input: Camera ray origin $\mathbf{o}$ and direction $\mathbf{d}$; a trained neural network $\mathcal{N}$ predicting density $\sigma$ and color $\mathbf{c}$; number of coarse samples $N_c$ and fine samples $N_f$ [S1].
- Output: Rendered color $C(\mathbf{r})$ for the ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [S1].

**Data Structures:**
- Sample points $t_i$ along the ray, distributed via stratified sampling or importance sampling [S1].
- Neural network outputs: $\sigma_i = \mathcal{N}(\mathbf{r}(t_i))$ and $\mathbf{c}_i = \mathcal{N}(\mathbf{r}(t_i))$ [S1].

**Method:**
The core innovation is the piecewise linear (PL) opacity approximation [S1]. Instead of assuming constant density within each interval $[t_i, t_{i+1}]$, PL-NeRF assumes density varies linearly [S1].

1. **Compute Interval Opacity:** For each interval $i$ between sample points $t_i$ and $t_{i+1}$, compute the opacity $\alpha_i$ using the analytical integral of the linearly interpolated density [S1]. Let $\sigma_i$ and $\sigma_{i+1}$ be the densities at the endpoints, and $\Delta t_i = t_{i+1} - t_i$. The opacity is given by [S1]:
   $$ \alpha_i = 1 - \exp\left( -\frac{\sigma_i + \sigma_{i+1}}{2} \Delta t_i \right) $$
2. **Precise Importance Sampling:** To sample points more efficiently, PL-NeRF uses precise importance sampling based on the cumulative opacity function [S1]. The cumulative opacity $T(t)$ is computed analytically [S1]. For a linear density profile, the optical depth from $t_i$ to $t$ is $\tau(t) = \sigma_i (t-t_i) + \frac{\sigma_{i+1}-\sigma_i}{2\Delta t_i}(t-t_i)^2$ [G]. The transmittance is $T(t) = \exp(-\tau(t))$ [G]. To sample $N_f$ fine points within interval $i$, draw uniform random values $u_j \sim \mathcal{U}[0,1]$ and solve $T(t) = T(t_i) + u_j(T(t_{i+1}) - T(t_i))$ for $t$ using the quadratic formula [G]. This replaces the uniform or constant-probability sampling used in vanilla NeRF [S1].
3. **Volume Rendering:** Compute the final color using the standard volume rendering equation with the PL opacities $\alpha_i$ and transmittance $T_i = \prod_{j=0}^{i-1} (1 - \alpha_j)$:
   $$ C(\mathbf{r}) = \sum_{i=0}^{N-1} T_i \alpha_i \mathbf{c}_i $$

**Parameters:**
- $N_c$: Number of coarse samples. Typical values: 64 [S1].
- $N_f$: Number of fine samples. Typical values: 64 or 128 [S1].
- Training iterations: 500k [S1].

**Edge Cases and Pitfalls:**
- **Zero Opacity:** The method cannot handle coordinates with exactly zero opacity due to division by zero in the inverse cumulative opacity function used for sampling [S1]. This special case is not an issue in practice [S1].
- **Numerical Stability:** The constant approximation can lead to numerical instability during optimization, especially with gradients w.r.t. samples [S1]. PL-NeRF handles arbitrarily small opacity (e.g., $10^{-6}$) without instability [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def pl_nerf_render(ray_o, ray_d, network, Nc, Nf, near, far):
    # 1. Coarse sampling: Nc intervals -> Nc+1 points
    dt_coarse = (far - near) / Nc
    t_coarse = [near + i * dt_coarse + 0.5 * dt_coarse for i in range(Nc + 1)]
    points_coarse = [ray_o + ray_d * t for t in t_coarse]
    sigma_coarse, color_coarse = network(points_coarse)

    # 2. Coarse PL opacity and transmittance
    alpha_coarse = []
    for i in range(Nc):
        dt = t_coarse[i+1] - t_coarse[i]
        sigma_avg = 0.5 * (sigma_coarse[i] + sigma_coarse[i+1])
        alpha_coarse.append(1.0 - math.exp(-sigma_avg * dt))
    T_coarse = [1.0]
    for a in alpha_coarse:
        T_coarse.append(T_coarse[-1] * (1.0 - a))

    # 3. Fine sampling via precise importance sampling
    t_fine = []
    for i in range(Nc):
        dt = t_coarse[i+1] - t_coarse[i]
        k = (sigma_coarse[i+1] - sigma_coarse[i]) / dt
        T_start = T_coarse[i]
        T_end = T_coarse[i+1]
        for _ in range(Nf):
            u = random.random()
            T_target = T_start + u * (T_end - T_start)
            if T_target <= 1e-7: T_target = 1e-7
            tau_target = -math.log(T_target)
            a_q = 0.5 * k
            b_q = sigma_coarse[i]
            c_q = -tau_target
            if abs(a_q) > 1e-9:
                delta = (-b_q + math.sqrt(max(0, b_q**2 - 4*a_q*c_q))) / (2*a_q)
            else:
                delta = -c_q / b_q if abs(b_q) > 1e-9 else 0.0
            t_fine.append(t_coarse[i] + max(0.0, delta))
    points_fine = [ray_o + ray_d * t for t in t_fine]
    sigma_fine, color_fine = network(points_fine)

    # 4. Fine PL opacity and transmittance
    Nf_total = len(t_fine) - 1
    alpha_fine = []
    for i in range(Nf_total):
        dt = t_fine[i+1] - t_fine[i]
        sigma_avg = 0.5 * (sigma_fine[i] + sigma_fine[i+1])
        alpha_fine.append(1.0 - math.exp(-sigma_avg * dt))
    T_fine = [1.0]
    for a in alpha_fine:
        T_fine.append(T_fine[-1] * (1.0 - a))

    # 5. Rendering
    color = [0.0, 0.0, 0.0]
    for i in range(Nf_total):
        for c in range(3):
            color[c] += T_fine[i] * alpha_fine[i] * color_fine[i][c]
    return color
```

## Subtopics

### PL-DiVER
A method that plugs the piecewise linear opacity formulation into the DIVeR framework, which uses a voxel-based representation and feature integration [S1]. It utilizes the voxel-based representation and feature integration/dropping of DIVeR64 at 128 voxels [S1]. On the Blender dataset (Avg), PL-DiVER achieves PSNR 30.88, SSIM 0.947, LPIPS 3.28 (x10^-2), compared to DIVeR PSNR 30.78, SSIM 0.956, LPIPS 3.39 (x10^-2) [S1].

## Operating characteristics
- **Time Complexity:** Rendering time scales with the number of samples. For an 800x800 image, PL-NeRF takes 19.20s (64+64 samples), 25.85s (64+128 samples), and 32.35s (128+64 samples) [S1].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** On a single Nvidia V100 GPU, training 500k iterations takes 21.43 hours for PL-NeRF vs 17.78 hours for Vanilla NeRF [S1]. Rendering a single 800x800 image takes 32.35 seconds for PL-NeRF vs 25.59 seconds for Vanilla NeRF [S1].
- **Strengths:** Handles arbitrarily small opacity (e.g., $10^{-6}$) without numerical instability; converges to higher training PSNR than Vanilla NeRF [S1].
- **Limitations:** Cannot handle coordinates with exactly zero opacity; slightly slower training and rendering than Vanilla NeRF [S1].
- **When to use:** When high accuracy in volume integration is required, especially for scenes with thin structures or low opacity, and when using MipNeRF or DIVeR frameworks [S1].

## Background
PL-NeRF is implemented using the NerfStudio codebase for MipNeRF-based experiments and the official DIVeR implementation for DIVeR-based experiments [S1]. It addresses the numerical instability of the constant approximation in standard NeRF volume rendering [S1]. The method is used in MipNeRF-based experiments (PL-MipNeRF) with a two-MLP training scheme and a coarse loss weight of 1.0 [S1].

## Sources
[S1] NeRF Revisited: Fixing Quadrature Instability in Volume Rendering, https://doi.org/10.52202/075280-1139, fetched 2026-10-26
