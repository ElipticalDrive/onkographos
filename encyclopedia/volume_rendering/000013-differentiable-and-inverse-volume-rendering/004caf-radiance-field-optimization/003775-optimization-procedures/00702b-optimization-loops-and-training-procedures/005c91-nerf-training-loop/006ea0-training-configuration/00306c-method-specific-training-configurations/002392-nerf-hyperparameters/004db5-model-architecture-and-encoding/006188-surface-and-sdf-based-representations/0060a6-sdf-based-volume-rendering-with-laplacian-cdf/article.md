# SDF-based Volume Rendering with Laplacian CDF

Also called: Laplacian opacity transformation, VolSDF variant

## Overview
This method renders geometry by predicting a Signed Distance Function (SDF) value $s$ and a variance parameter $\beta$ from a neural network, then transforming $s$ into volume opacity $\sigma$ using the Cumulative Distribution Function (CDF) of a Laplace distribution [S1]. It enables tight surface extraction and inverse CDF sampling, distinguishing itself from standard NeRF by providing a geometric prior that facilitates high-fidelity surface reconstruction [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D point $\mathbf{x} \in \mathbb{R}^3$ and a viewing direction $\mathbf{v}$.
*   **Output:** Radiance color $\mathbf{c}$ and rendered image $\hat{C}(\mathbf{r})$.
*   **Intermediate:** SDF value $s$, variance $\beta$, geometry features $\mathbf{f}_{geo}$, and opacity $\sigma$.

**Data Structures**
*   **Triplane Features ($\mathbf{T}_x$):** Three aligned 2D feature grids with spatial resolution $512 \times 512$ and feature size 32 [S1]. Features are gathered by projecting $\mathbf{x}$ to axis-aligned planes and taking the Hadamard product of the resultant vectors [S1].
*   **MLP Architecture:**
    *   `MLPSDF`: Takes positional encoding of $\mathbf{x}$ and triplane features $\mathbf{T}_x$. Outputs $(s, \beta, \mathbf{f}_{geo})$ [S1].
    *   `MLP_c`: Takes positional encoding of $\mathbf{v}$ and $\mathbf{f}_{geo}$. Outputs radiance $\mathbf{c}$ [S1].
*   **Positional Encoding:** Standard NeRF positional encoding is applied to $\mathbf{x}$ and $\mathbf{v}$ [G].

**Parameters**
*   $\beta$: The variance of the Laplacian distribution governing the "tightness" of the representation. Unlike prior works, $\beta$ varies spatially in the volume and is output by `MLPSDF` [S1].
*   $N$: Number of samples per ray.

**Numbered Steps**
1.  **Feature Gathering:** Compute positional encoding $\text{PosEnc}(\mathbf{x})$ [G]. Gather triplane features $\mathbf{T}_x$ by projecting $\mathbf{x}$ to axis-aligned planes and computing the Hadamard product [S1].
2.  **SDF Prediction:** Pass $(\text{PosEnc}(\mathbf{x}), \mathbf{T}_x)$ to `MLPSDF` to obtain SDF value $s$, variance $\beta$, and geometry features $\mathbf{f}_{geo}$ [S1]:
    $$ (s, \beta, \mathbf{f}_{geo}) = \text{MLPSDF}(\text{PosEnc}(\mathbf{x}), \mathbf{T}_x) $$
3.  **Opacity Transformation:** Transform $s$ and $\beta$ into opacity $\sigma$ using the Laplacian CDF [S1]:
    $$
    \sigma = 
    \begin{cases} 
    \frac{1}{2} \exp\left(\frac{s}{\beta}\right) & \text{if } s \le 0 \\
    1 - \frac{1}{2} \exp\left(-\frac{s}{\beta}\right) & \text{if } s > 0 
    \end{cases}
    $$
4.  **Inverse CDF Sampling:** Generate random numbers $u_i \in [0, 1]$ sorted in increasing order [S1]. During training, stratify sampling by dividing the unit interval into bins and taking one sample from each bin to lower rendering variance at low sample counts [S1]. Compute sample distances $t_i$ using the inverse CDF $\Phi^{-1}$ derived from the Laplacian distribution parameterized by $\beta$ [S1]:
    $$ t_i = \Phi^{-1}(u_i) $$
5.  **Radiance Prediction:** For each sample point, compute radiance $\mathbf{c}$ using `MLP_c` conditioned on viewing direction $\mathbf{v}$ and geometry features $\mathbf{f}_{geo}$ [S1]:
    $$ \mathbf{c} = \text{MLP}_c(\text{PosEnc}(\mathbf{v}), \mathbf{f}_{geo}) $$
6.  **Volume Rendering:** Approximate the volumetric rendering integral by summing the contributions of samples [S1]:
    $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i \alpha_i \mathbf{c}_i $$
    where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, $\delta_i$ is the distance between consecutive samples, and $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def render_ray(ray_origin, ray_direction, triplane_features, mlp_sdf, mlp_c, n_samples):
    """
    Renders a single ray using SDF-based volume rendering with Laplacian CDF.
    
    Args:
        ray_origin: (3,) float, origin of the ray.
        ray_direction: (3,) float, normalized direction of the ray.
        triplane_features: (3, H, W, C) tensor, the 3D triplane feature grid.
        mlp_sdf: Function, takes (pos_enc_x, triplane_features_at_x) -> (s, beta, f_geo).
        mlp_c: Function, takes (pos_enc_v, f_geo) -> radiance.
        n_samples: int, number of samples per ray.
        
    Returns:
        color: (3,) float, rendered color.
    """
    # 1. Stratified sampling: divide unit interval into bins, sample uniformly within each
    u = [(i + random.uniform(0, 1)) / n_samples for i in range(n_samples)]
    u.sort()
    
    color = 0.0
    T = 1.0
    prev_t = 0.0
    
    for ui in u:
        # Sample point along ray at normalized distance ui
        x = ray_origin + ray_direction * ui
        
        # 2. Gather features
        pos_enc_x = positional_encoding(x) # Standard NeRF PE [G]
        # Project x to 3 axis-aligned planes, gather features, Hadamard product
        feat_x = gather_triplane_features(x, triplane_features) # Standard triplane lookup [G]
        
        # 3. Predict SDF, variance, and geometry features
        s, beta, f_geo = mlp_sdf(pos_enc_x, feat_x)
        
        # 4. Inverse CDF sampling: map ui to actual distance ti using Laplacian CDF
        # Phi^{-1}(u; beta) = beta * ln(2u) for u < 0.5, else -beta * ln(2(1-u))
        if ui < 0.5:
            ti = beta * math.log(2 * ui)
        else:
            ti = -beta * math.log(2 * (1 - ui))
        # Ensure ti is non-negative for ray marching
        ti = max(ti, 0.0)
        
        # 5. Compute opacity sigma from s and beta
        if s <= 0:
            sigma = 0.5 * math.exp(s / beta)
        else:
            sigma = 1.0 - 0.5 * math.exp(-s / beta)
            
        # 6. Compute alpha and transmittance
        delta = ti - prev_t
        alpha = 1.0 - math.exp(-sigma * delta)
        
        # 7. Predict radiance
        pos_enc_v = positional_encoding(ray_direction) # Standard NeRF PE [G]
        c = mlp_c(pos_enc_v, f_geo)
        
        # 8. Accumulate
        color += T * alpha * c
        T *= (1.0 - alpha)
        prev_t = ti
        
        if T < 1e-5:
            break
            
    return color
```

**Edge Cases and Pitfalls**
*   **Precision:** The exponential terms in the opacity formula can underflow or overflow if $s/\beta$ is large. Clamping or careful initialization is required [S1].
*   **Initialization:** `MLPSDF` should be initialized as in SAL to ensure an approximately spherical SDF in the early part of training [S1].
*   **Variance:** $\beta$ varies spatially, which requires careful regularization to prevent degenerate values [S1].

## Subtopics

### I2-SDF
Uses a piecewise exponential density function with a learnable sparsity parameter $\beta$, differing from the Laplacian CDF mapping [18170-i2-sdf.md]. Choose when explicit control over density decay inside and outside the surface is needed [G].

### Explicit Mesh and Surface Reconstruction
Extracts meshes directly from the SDF using marching cubes or similar algorithms, whereas this method focuses on differentiable volume rendering [18458-explicit-mesh-and-surface-reconstruction.md]. Choose when explicit mesh output is required rather than rasterized images [G].

### NeuralUDF
Uses an Unsigned Distance Function instead of SDF, handling non-manifold geometry differently [20281-neuraludf.md]. Choose when representing open surfaces or non-closed manifolds [G].

### IDR (Implicit Differentiable Renderer)
Uses a softplus/exponential mapping for SDF to density and focuses on single-view reconstruction [20341-idr-implicit-differentiable-renderer.md]. Choose when working with limited input views and simpler density parameterizations [G].

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples $N$ and the cost of the MLPs [G].
*   **Memory Complexity:** Dominated by the triplane features ($3 \times 512 \times 512 \times 32$ floats) and the MLP weights [S1].
*   **Strengths:** Tight surface extraction, ease of surface extraction from SDF, lower rendering variance with stratified sampling [S1].
*   **Limitations:** Requires careful initialization and regularization of $\beta$. Not given in the sources.
*   **When to use:** When high-fidelity geometry is required and surface extraction is a priority [S1].
*   **When not to use:** Not given in the sources.

## Background
This method was introduced in "What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs" (CVPR 2024) [S1]. It builds upon VolSDF and StyleSDF, improving on previous works such as NeRF and EG3D by incorporating stratified sampling and a spatially varying variance parameter $\beta$ [S1].

## Sources
[S1] What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs, https://doi.org/10.1109/cvpr52733.2024.02148, fetched 2026-10-26
