# Differentiable Rendering and Sampling Methods


## Overview
Differentiable rendering and sampling methods compute color and depth by integrating density and color along camera rays through a volumetric scene representation, making the process differentiable with respect to scene parameters to enable gradient-based optimization [S1, S2, unofficial]. This technique is the core mechanism for training Neural Radiance Fields (NeRF) and Signed Distance Function (SDF) models from 2D images [S2, unofficial]. It sets itself apart from [Differentiable Rasterization](18784-differentiable-rasterization.md) by using volumetric fields (density, SDF) and numerical integration rather than explicit geometry and pixel/primitive association [S2, unofficial]. Unlike [Differentiable Monte Carlo Ray Tracing](8822-differentiable-monte-carlo-ray-tracing.md) which uses stochastic path sampling, this method typically employs deterministic ray marching with stratified or hierarchical sampling grids [S2, unofficial].

## How it works
**Inputs:** Camera parameters (origin, direction), scene representation (implicit function, e.g., MLP or hash grid), and ground truth images for loss computation [S2, unofficial].
**Outputs:** Rendered image (color, depth) [S1, S2, unofficial].

**Data Structures:**
*   **Ray Bundle:** A tensor of shape $(N, 3)$ storing ray origins and $(N, 3)$ storing ray directions, where $N$ is the number of pixels [G].
*   **Sample Points:** A tensor of shape $(N, K, 3)$ storing $K$ 3D coordinates along each ray [G].
*   **Scene Query Output:** A tensor of shape $(N, K, D)$ where $D$ includes density ($\sigma$), color ($\mathbf{c}$), and potentially features [G].

**Numbered Steps:**

1.  **Ray Generation:** For each pixel $p$ in the image, generate a camera ray $\mathbf{r}$ defined by its origin $\mathbf{o}$ (camera center) and direction $\mathbf{d}$ [S2, unofficial].
2.  **Sampling:** Sample $K$ points $\mathbf{x}_i$ along the ray at discrete intervals. Stratified sampling is often used to randomly jitter sample positions within each interval to reduce aliasing artifacts [S2, unofficial].
    *   *Hierarchical Sampling (Efficiency Optimization):* Use a two-stage process [S2, unofficial]. Coarse Stage: Predict density at evenly spaced samples to produce a rough density distribution [S2, unofficial]. Fine Stage: Allocate more samples to regions with high density (likely containing surfaces) based on the coarse distribution [S2, unofficial].
3.  **Scene Query:** At each sampled 3D point $\mathbf{x}_i$, query the implicit scene representation (e.g., an MLP or Instant NGP) [S2, unofficial]. The network outputs density $\sigma_i$ and color $\mathbf{c}_i$ (or a feature vector for color) [S1, S2, unofficial].
4.  **Differentiable Volume Rendering:** Compute the final pixel color $\hat{C}(\mathbf{r})$ by integrating the density and color along the ray using the volume rendering equation [S2, unofficial].
    *   Compute transmittance $T_i$: The probability the ray travels to sample $i$ without hitting anything [S2, unofficial].
        $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
        where $\delta_j$ is the step size (distance between sample $j$ and $j+1$) [S2, unofficial]. Initial transmittance $T_1 = 1$ [S1, unofficial].
    *   Compute opacity $\alpha_i$ (or weight $w_i$):
        $$ \alpha_i = 1 - \exp(-\sigma_i \delta_i) $$
    *   Aggregate color:
        $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^K T_i \alpha_i \mathbf{c}_i $$
        This is equivalent to $\sum_{i=1}^K T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i$ [S1, S2, unofficial].
    *   *Depth Rendering:* Aggregate weighted segment lengths: $D = \sum_{i=1}^K T_i \alpha_i t_i$, where $t_i$ is the depth of sample $i$ [S1, unofficial].
5.  **Optimization:** Compute a loss (e.g., Mean Squared Error) between the rendered image $\hat{C}$ and the ground truth image $C_{gt}$ [S2, unofficial]. Use backpropagation to calculate gradients for the scene query network parameters, encoding parameters, and optional camera poses [S2, unofficial]. Update parameters using an optimizer like Adam to minimize photometric error [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def differentiable_ray_marching(
    ray_origins: torch.Tensor,  # (N, 3)
    ray_directions: torch.Tensor, # (N, 3)
    near_plane: float,
    far_plane: float,
    num_samples: int,
    scene_query_fn: nn.Module,
    hierarchical_sampling: bool = False
) -> torch.Tensor:
    """
    Renders an image using differentiable volume rendering.
    
    Args:
        ray_origins: Camera ray origins for each pixel.
        ray_directions: Camera ray directions for each pixel.
        near_plane: Distance to near clipping plane.
        far_plane: Distance to far clipping plane.
        num_samples: Number of samples per ray.
        scene_query_fn: Neural network returning (sigma, color) given xyz.
        hierarchical_sampling: If True, use two-stage sampling.
        
    Returns:
        rendered_colors: (N, 3) tensor of RGB values.
    """
    N = ray_origins.shape[0]
    device = ray_origins.device
    
    # 1. Ray Generation & 2. Sampling
    # Normalize directions to ensure t_vals corresponds to physical distance
    ray_directions = torch.nn.functional.normalize(ray_directions, dim=1)
    # Generate evenly spaced distances along the ray
    t_vals = torch.linspace(near_plane, far_plane, num_samples, device=device)
    
    pts = ray_origins.unsqueeze(1) + ray_directions.unsqueeze(1) * t_vals.unsqueeze(0).unsqueeze(2)
    # pts shape: (N, num_samples, 3)
    
    # 3. Scene Query
    pts_flat = pts.reshape(-1, 3)
    sigma, color = scene_query_fn(pts_flat)
    sigma = sigma.reshape(N, num_samples, 1)
    color = color.reshape(N, num_samples, 3)
    
    # 4. Differentiable Volume Rendering
    # Compute deltas (physical distances between consecutive samples)
    deltas = t_vals[1:] - t_vals[:-1]  # (num_samples-1,)
    
    # Associate sigma and color with segments (use values at segment start)
    sigma_seg = sigma[:, :-1, :]  # (N, num_samples-1, 1)
    color_seg = color[:, :-1, :]  # (N, num_samples-1, 3)
    
    # Compute opacity alpha_i = 1 - exp(-sigma_i * delta_i)
    alpha_seg = 1.0 - torch.exp(-sigma_seg * deltas.unsqueeze(0).unsqueeze(2))
    
    # Compute transmittance T_i = exp(-sum_{j<i} sigma_j * delta_j)
    sigma_delta_seg = sigma_seg * deltas.unsqueeze(0).unsqueeze(2)
    cum_sigma_delta = torch.cumsum(sigma_delta_seg, dim=1, exclusive=True)
    T_seg = torch.exp(-cum_sigma_delta)  # (N, num_samples-1, 1)
    
    # Compute weights w_i = T_i * alpha_i
    weights = T_seg * alpha_seg
    
    # Aggregate color: C = sum(w_i * c_i)
    rendered_colors = torch.sum(weights * color_seg, dim=1)
    
    return rendered_colors
```

**Parameters:**
*   `num_samples`: Number of samples per ray [G].
*   `near_plane`, `far_plane`: Clipping distances [G].
*   `hierarchical_sampling`: Boolean flag. If true, uses coarse and fine sampling stages [S2, unofficial].
*   **Auxiliary Losses:**
    *   *Eikonal Loss:* Enforces unit norm of spatial gradients for SDF-based methods [S2, unofficial].
    *   *Total Variation Loss:* Smooths density field in hash-based representations [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Input:** If density is zero everywhere, transmittance remains 1, and color is background [G].
*   **Precision:** Accumulating transmittance can suffer from underflow if the medium is very dense. Implementations typically use `exp(-cumsum)` for numerical stability [G].

## Subtopics

### [Ray Marching with Differential Diffusion](3547-ray-marching-with-differential-diffusion.md)
Ray Marching with Differential Diffusion computes single and multiple scattering radiance alongside their derivatives with respect to density simultaneously. It solves the gradient accumulation problem for density optimization by storing intermediate gradient contributions in a dedicated structure, avoiding a separate backward pass or on-the-fly recomputation. Unlike [Monte Carlo Radiance Estimate for Scene Reconstruction](1119-monte-carlo-radiance-estimate-for-scene-reconstruction.md) which relies on stochastic sampling, this method uses deterministic ray marching with pre-computed diffusion terms. It differs from [Image-based Transfer Function Optimization via Automatic Differentiation](4372-image-based-transfer-function-optimization-via-automatic-dif.md) by explicitly modeling participating media physics rather than optimizing image-space transfer functions.

### [Differentiable Monte Carlo Ray Tracing](8822-differentiable-monte-carlo-ray-tracing.md)
Differentiable Monte Carlo Ray Tracing computes global illumination by combining stochastic path sampling with automatic differentiation to propagate gradients from the image plane back to scene parameters (geometry, materials, lights). It sets itself apart from deterministic ray marching methods like [Ray Marching with Differential Diffusion](3547-ray-marching-with-differential-diffusion.md) and screen-space derivative methods like [RGBXY Derivatives with Optimal Transport (DROT)](8830-rgbxy-derivatives-with-optimal-transport-drot.md) by replacing fixed sampling grids with stochastic estimators, which allows for unbiased radiance estimates and accelerates training in voxel-based scene representations by evaluating fewer samples per ray. Unlike previous differentiable MC methods that avoided multi-bounce tracing due to noise and cost, this approach enables single-bounce differentiable MC ray tracing within a joint optimization framework.

### [RGBXY Derivatives with Optimal Transport (DROT)](8830-rgbxy-derivatives-with-optimal-transport-drot.md)
RGBXY Derivatives with Optimal Transport (DROT) is a differentiable rendering method that associates each screen-space pixel with a visible 3D geometric point (point proxy) to compute 5D RGBXY derivatives, measuring how 3D RGB color and 2D projected screen-space position change with respect to scene parameters. It combines these dense derivatives with an optimal transport-based loss function to find pixel matching between rendered and target images, solving the convergence problem in inverse rendering when initial and target object locations are not close. Unlike traditional methods that rely on sparse, local per-pixel color derivatives and L2 loss, DROT captures global and long-range object motions, making it superior for optimizing global translations and rotations.

### [SAR Differentiable Rendering Model](12650-sar-differentiable-rendering-model.md)
The SAR Differentiable Rendering Model is a simplified differentiable rendering technique that generates Synthetic Aperture Radar (SAR) images from a Digital Surface Model (DSM) and a radar backscattering coefficients map. It solves the problem of synthesizing SAR imagery for inverse rendering tasks by rasterizing piecewise-linear approximations of the terrain directly on the surface, rather than sampling the volume. This approach departs from standard volume rendering methods by leveraging the heightmap representation to select scatterers exclusively on the surface, which prevents the inefficiency and noise associated with sampling the volume in both angle and range.

### [Differentiable Rasterization](18784-differentiable-rasterization.md)
Differentiable rasterization, specifically the DiffSoup method, is a technique for reconstructing 3D scenes from multi-view RGB images using a small, unstructured soup of opaque triangles equipped with neural textures and binary opacity. It solves the problem that traditional opaque triangle rasterization is non-differentiable due to discontinuous visibility changes and hard occlusions, which impede gradient propagation during optimization. Unlike siblings such as [Ray Marching with Differential Diffusion](3547-ray-marching-with-differential-diffusion.md) which rely on volumetric sampling, or [Differentiable Monte Carlo Ray Tracing](8822-differentiable-monte-carlo-ray-tracing.md) which uses stochastic path tracing, DiffSoup operates directly on explicit mesh geometry using standard depth-tested rasterization. It distinguishes itself from previous approaches by avoiding mollifiers (smoothed rasterization) entirely; instead, it uses stochastic opacity masking to differentiate opaque rasterization directly, enabling stable training with fewer than 20,000 primitives compared to the millions required by methods like 3D Gaussian Splatting.

### [Differentiable Path Tracing](21778-differentiable-path-tracing.md)
Differentiable Path Tracing makes a full physics-based light transport simulation differentiable for inverse rendering tasks requiring high physical accuracy. It simulates global illumination effects like soft shadows, caustics, and inter-reflections by using Monte Carlo integration to estimate the rendering equation.

### Differentiable Mesh Optimization for SAR Reconstruction
A method to reconstruct a 3D mesh of an object from Synthetic Aperture Radar (SAR) images at known aspect angles by optimizing the mesh geometry using a differentiable renderer and a composite loss function [S3]. The total loss is a weighted sum of five terms: $L_{total} = E[|y - \tilde{y}|^2] + 1.5L_l + 0.02L_n + 0.03L_e + 0.4L_f$, where $y$ is the label SAR image, $\tilde{y}$ is the rendered prediction, $L_l$ is Laplacian loss, $L_n$ is Normal Consistency loss, $L_e$ is Edge Length loss, and $L_f$ is Floor-Plane loss [S3].

### Correcting Non-Differentiable Sampling Procedures
A technique to make importance sampling procedures differentiable with respect to scene parameters when the sampling logic involves non-differentiable operations like comparisons against thresholds [S4]. Standard implementations of sampling involving comparisons are not differentiable with respect to the scene parameters [S4]. To solve this, identify sampling methods relying on non-differentiable operations (e.g., sampling multi-lobed BSDFs, sampling triangles proportional to area, or Woodcock tracking in heterogeneous media) [S4]. For a sample value computed from a comparison between a random number and a threshold depending on parameter $\theta$, modify the code to ensure differentiability by multiplying the importance sampling weight by an explicit weight that depends on the probability of the parameter $\theta$ [S4].

### Dense Depth Supervision for Moving Vehicles
A method to train NeRF with a limited number of views (2-6) by computing dense depth maps for moving cars as extra supervision, using coarse mesh reconstruction and differentiable rendering [S5, unofficial]. Steps include: reconstructing a coarse mesh from multi-view images and sparse LiDAR points following GeoSim; using a differentiable neural renderer to render the corresponding depth map with the camera parameter; and masking the backgrounds during training using an instance segmentation network [S5, unofficial].

### Discarding Indirect Gradients
Excluding indirect light bounces from gradient computation to minimize variance, as gradients for indirectly-observed parameters are extremely noisy due to low sampling probability of long light paths [S6]. Steps: compute the correct path-traced solution for global illumination (forward pass); restrict gradient-based updates to regions that are directly observed in the current iteration; and disentangle indirect effects by not computing gradients for them [S6].

### Light Source Estimation
A process to recover an explicit representation of light sources (emitters) for shadow casting, since NeRF bakes appearance into volume points rather than simulating physical light transport [S7]. Steps: reconstruct the scene's geometry as a neural SDF using MonoSDF, then extract an explicit mesh from it; employ a differentiable path tracer (Mitsuba3) to estimate a UV Emission Texture for the mesh; and prune faces from the explicit mesh whose emission falls below a threshold to improve efficiency, as most faces do not emit light [S7]. The threshold is the emission intensity value below which mesh faces are pruned [S7].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot K)$, where $N$ is the number of pixels and $K$ is the number of samples per ray [S2, unofficial]. Hierarchical sampling can reduce effective $K$ by focusing samples on high-density regions [S2, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** With Instant NGP, rendering can achieve ~30-60 FPS post-training [S2, unofficial].
*   **Strengths:** Enables end-to-end learning of 3D scenes from 2D images; handles complex topology and view-dependent effects naturally [S2, unofficial].
*   **Limitations:** High memory usage for large scenes or high-resolution training; sensitive to initialization; requires careful tuning of sampling strategies and regularization [S2, unofficial].
*   **When to Use:** Neural rendering, view synthesis, scene reconstruction from images [S2, unofficial].
*   **When Not to Use:** When explicit mesh output is required without post-processing (use [Differentiable Rasterization](18784-differentiable-rasterization.md)); when real-time performance is critical during training (consider [Differentiable Monte Carlo Ray Tracing](8822-differentiable-monte-carlo-ray-tracing.md) for fewer samples) [S2, S1, unofficial].

## Background
Differentiable rendering and sampling methods originated with the introduction of Neural Radiance Fields (NeRF) by Mildenhall et al. in 2020 [S2, unofficial]. The core idea was to make the volume rendering integral differentiable with respect to the parameters of a neural network representing the scene [S2, unofficial]. This allowed for the optimization of 3D scene representations from 2D images using gradient descent [S2, unofficial]. The technique has since been extended to Signed Distance Functions (SDFs) [S2, unofficial], participating media [S1, S2, unofficial], and various other scene representations. It is widely used in computer vision and graphics for tasks such as view synthesis, scene reconstruction, and inverse rendering [S2, unofficial].

## Sources
[S1] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
[S2] Differentiable Ray Marching: Definition & How It Works, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/implicit-surface-representations/differentiable-ray-marching, fetched 2026-10-28 (unofficial)
[S3] Differentiable Rendering for Synthetic Aperture Radar Imagery, https://doi.org/10.48550/arxiv.2204.01248, fetched 2026-10-26
[S4] Reparameterizing discontinuous integrands for differentiable rendering, https://doi.org/10.1145/3355089.3356510, fetched 2026-10-26
[S5] S-NeRF: Neural Radiance Fields for Street Views, https://doi.org/10.48550/arxiv.2303.00749, fetched 2026-10-29 (unofficial)
[S6] Material and Lighting Reconstruction for Complex Indoor Scenes with Texture-space Differentiable Rendering, https://doi.org/10.2312/sr.20211292, fetched 2026-10-29
[S7] Dynamic Mesh-Aware Radiance Fields, https://doi.org/10.1109/iccv51070.2023.00042, fetched 2026-10-26
