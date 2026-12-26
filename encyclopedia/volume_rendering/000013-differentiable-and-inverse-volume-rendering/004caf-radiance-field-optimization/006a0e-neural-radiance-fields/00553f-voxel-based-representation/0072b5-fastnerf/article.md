# FastNeRF

Also called: Factorized NeRF, Factorized Neural Radiance Fields

## Overview
FastNeRF is a neural rendering method that accelerates the inference of Neural Radiance Fields (NeRF) by factorizing the view-dependent color function into an inner product of two independent components: a position-dependent radiance map and a direction-dependent weight vector [S6, unofficial]. This factorization allows the scene representation to be precomputed and cached in sparse 3D grids, eliminating the need for expensive MLP evaluations during rendering [S6, unofficial]. Unlike standard NeRF, which requires hundreds of MLP forward passes per pixel, FastNeRF performs only memory-bound lookups and a dot product, achieving rendering speeds of up to 200Hz on consumer hardware [S6, unofficial]. It builds on [NeRF](4972-neural-radiance-fields.md) but replaces the monolithic 5D function approximator with a factorized architecture suitable for caching [S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained FastNeRF model (two MLPs: $\mathcal{F}_{\text{pos}}$ and $\mathcal{F}_{\text{dir}}$), a scene bounding box $V$, and camera parameters (ray origins and directions) [S6, unofficial].
*   **Output:** A rendered 2D image $\hat{C}(\mathbf{r})$ for each ray $\mathbf{r}$ [S6, unofficial].

**Data Structures:**
The method relies on two cached grids populated after training:
1.  **Position Cache:** A sparse 3D grid of size $k^3$ (where $k$ is the number of bins per spatial dimension) [S6, unofficial]. Each cell stores:
    *   Density $\sigma \in \mathbb{R}$ (16-bit float) [S6, unofficial].
    *   Deep Radiance Map components $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^D$ (16-bit floats) [S6, unofficial]. Total $1 + 3D$ values per cell.
2.  **Direction Cache:** A sparse 2D grid of size $l^2$ (where $l$ is the number of bins per angular dimension) [S6, unofficial]. Each cell stores:
    *   Direction Weights $\boldsymbol{\beta} \in \mathbb{R}^D$ (16-bit floats) [S6, unofficial]. Total $D$ values per cell.

**Parameters:**
*   $D$: Number of components in the radiance map and weights. Typical values: 8 for Synthetic 360 scenes, 6 for LLFF scenes [S6, unofficial].
*   $k$: Number of uniform samples for $x, y, z$ in the position cache bounding box $V$. Typical values: 256, 384, 512, 768, 1024 [S6, unofficial].
*   $l$: Number of uniform samples for $\theta \in [0, \pi]$ and $\phi \in [0, 2\pi]$ in the direction cache. Typical value: 256 [S6, unofficial].
*   MLP Architectures: $\mathcal{F}_{\text{pos}}$ is an 8-layer MLP with 384 hidden units (256 for some scenes); $\mathcal{F}_{\text{dir}}$ is a 4-layer MLP with 128 hidden units [S6, unofficial]. Positional encoding is applied to inputs [S6, unofficial].

**Algorithm:**

1.  **Cache Population (Training/Post-processing):**
    *   Define bounding box $V$ for the scene [S6, unofficial].
    *   Uniformly sample $k$ values for $x, y, z$ within $V$ to form position grid points $\mathbf{p}_i$ [S6, unofficial].
    *   Uniformly sample $l$ values for $\theta, \phi$ to form direction grid points $\mathbf{d}_j$ [S6, unofficial].
    *   For each $\mathbf{p}_i$, compute $\mathcal{F}_{\text{pos}}(\mathbf{p}_i)$ to obtain $\sigma_i$ and vectors $\mathbf{u}_i, \mathbf{v}_i, \mathbf{w}_i$ [S6, unofficial]. Store in Position Cache.
    *   For each $\mathbf{d}_j$, compute $\mathcal{F}_{\text{dir}}(\mathbf{d}_j)$ to obtain vector $\boldsymbol{\beta}_j$ [S6, unofficial]. Store in Direction Cache.
    *   *Note:* The caches are stored sparsely to reduce memory footprint from dense $O(k^3 l^2)$ to $O(k^3(1+3D) + l^2 D)$ [S6, unofficial].

2.  **Ray Tracing and Rendering (Inference):**
    *   For each pixel, generate ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [S6, unofficial].
    *   **Empty Space Skipping:** Compute a collision mesh from the density volume (using Marching Cubes on $\sigma$) [S6, unofficial]. Use hardware-accelerated ray tracing to find the first intersection with the mesh. Start integration only after this hit [S6, unofficial].
    *   **Ray Marching:** Sample points $\mathbf{x}_m$ along the ray within the mesh bounds [S6, unofficial].
    *   **Lookup:**
        *   For each $\mathbf{x}_m$, lookup $\sigma_m$ and $(\mathbf{u}_m, \mathbf{v}_m, \mathbf{w}_m)$ from the Position Cache using **nearest-neighbor interpolation** [S6, unofficial].
        *   Compute the viewing direction $\mathbf{d}$ for the ray [S6, unofficial]. Lookup $\boldsymbol{\beta}_m$ from the Direction Cache using **bilinear interpolation** on the $(\theta, \phi)$ coordinates of $\mathbf{d}$ [S6, unofficial].
    *   **Color Computation:** Compute the color $\mathbf{c}_m$ at $\mathbf{x}_m$ as the inner product:
        $$
        \mathbf{c}_m = \boldsymbol{\beta}_m^T \cdot (\mathbf{u}_m, \mathbf{v}_m, \mathbf{w}_m) = \sum_{i=1}^D \beta_{m,i} (u_{m,i}, v_{m,i}, w_{m,i})
        $$
    *   **Integration:** Integrate color and density along the ray using the standard volume rendering equation:
        $$
        \hat{C}(\mathbf{r}) = \sum_{m=1}^M T_m (1 - \exp(-\sigma_m \delta_m)) \mathbf{c}_m
        $$
        where $T_m = \exp(-\sum_{j=1}^{m-1} \sigma_j \delta_j)$ is the accumulated transmittance and $\delta_m$ is the distance between samples [S6, unofficial].
    *   **Termination:** Terminate ray integration once transmittance $T_m$ drops below a threshold (saturation) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fast_nerf_render(ray_origin, ray_direction, pos_cache, dir_cache, k, l, D, bbox_min, bbox_max):
    """
    Renders a single ray using FastNeRF caches.
    
    Args:
        ray_origin: (3,) float array, camera origin.
        ray_direction: (3,) float array, normalized ray direction.
        pos_cache: Sparse 3D grid storing {sigma, u, v, w}. 
                   Access via nearest neighbor interpolation.
        dir_cache: Sparse 2D grid storing beta.
                   Access via bilinear interpolation on spherical coords.
        k: Resolution of position cache (k^3).
        l: Resolution of direction cache (l^2).
        D: Number of radiance components.
        bbox_min: (3,) float array, minimum corner of scene bounding box.
        bbox_max: (3,) float array, maximum corner of scene bounding box.
        
    Returns:
        color: (3,) float array, final pixel color.
    """
    
    # 1. Ray-Bounding Box Intersection
    t_min = []
    t_max = []
    for i in range(3):
        if ray_direction[i] == 0:
            if ray_origin[i] < bbox_min[i] or ray_origin[i] > bbox_max[i]:
                return [0.0, 0.0, 0.0]
            t_min.append(0.0)
            t_max.append(float('inf'))
        else:
            t_min.append((bbox_min[i] - ray_origin[i]) / ray_direction[i])
            t_max.append((bbox_max[i] - ray_origin[i]) / ray_direction[i])
    t_enter = max(t_min)
    t_exit = min(t_max)
    if t_enter > t_exit:
        return [0.0, 0.0, 0.0]

    # 2. Ray Marching through Grid
    longest_side = max(bbox_max[0] - bbox_min[0], bbox_max[1] - bbox_min[1], bbox_max[2] - bbox_min[2])
    step_size = longest_side / k
    t = t_enter
    accumulated_transmittance = 1.0
    final_color = [0.0, 0.0, 0.0]
    
    while t < t_exit and accumulated_transmittance > 1e-4:
        x = [ray_origin[i] + ray_direction[i] * t for i in range(3)]
        delta = step_size  # Ray direction is normalized, so step along ray equals step_size
        
        # 3. Lookup Position Cache (Nearest Neighbor)
        ix = int((x[0] - bbox_min[0]) / step_size)
        iy = int((x[1] - bbox_min[1]) / step_size)
        iz = int((x[2] - bbox_min[2]) / step_size)
        ix = max(0, min(k - 1, ix))
        iy = max(0, min(k - 1, iy))
        iz = max(0, min(k - 1, iz))
        sigma_m, u_m, v_m, w_m = pos_cache[ix][iy][iz]
        
        # 4. Lookup Direction Cache (Bilinear on Spherical Coords)
        theta = math.acos(max(-1.0, min(1.0, ray_direction[2])))
        phi = math.atan2(ray_direction[1], ray_direction[0])
        u = theta / math.pi
        v = (phi + math.pi) / (2 * math.pi)
        beta_m = bilinear_lookup(dir_cache, u, v, l, l)
        
        # 5. Compute Color
        color_m = [0.0, 0.0, 0.0]
        for i in range(D):
            color_m[0] += beta_m[i] * u_m[i]
            color_m[1] += beta_m[i] * v_m[i]
            color_m[2] += beta_m[i] * w_m[i]
            
        # 6. Volume Rendering Integration
        alpha = 1.0 - math.exp(-sigma_m * delta)
        weight = accumulated_transmittance * alpha
        final_color[0] += weight * color_m[0]
        final_color[1] += weight * color_m[1]
        final_color[2] += weight * color_m[2]
        accumulated_transmittance *= (1.0 - alpha)
        
        t += delta
        
    return final_color

def bilinear_lookup(grid, u, v, W, H):
    """Bilinear interpolation for 2D direction cache."""
    u0 = int(u * (W - 1))
    v0 = int(v * (H - 1))
    u1 = min(u0 + 1, W - 1)
    v1 = min(v0 + 1, H - 1)
    u_frac = u * (W - 1) - u0
    v_frac = v * (H - 1) - v0
    result = []
    for d in range(len(grid[0][0])):
        val = (1 - u_frac) * (1 - v_frac) * grid[u0][v0][d] + \
              u_frac * (1 - v_frac) * grid[u1][v0][d] + \
              (1 - u_frac) * v_frac * grid[u0][v1][d] + \
              u_frac * v_frac * grid[u1][v1][d]
        result.append(val)
    return result
```

## Subtopics

### [FastNeRF Cache Size Estimation](11428-fastnerf-cache-size-estimation.md)
Provides analytical formulas to calculate the memory footprint of the position-dependent and direction-dependent caches, addressing the impracticality of standard NeRF caches which can exceed 60TB.

## Operating characteristics
*   **Time Complexity:** Rendering is memory-bound rather than compute-bound. The cost is dominated by cache lookups and the dot product, avoiding MLP evaluations [S6, unofficial].
*   **Memory Complexity:** Standard NeRF caching requires $O(k^3 l^2)$ memory. FastNeRF reduces this to $O(k^3(1 + 3D) + l^2 D)$ [S6, unofficial]. For $k=l=1024$ and $D=8$, dense cache size is ~54 GB, compared to ~5600 TB for standard NeRF [S6, unofficial]. Sparse caching can reduce this to ~3 GB [S5].
*   **Performance:** Renders at 200Hz on high-end consumer GPUs (e.g., NVIDIA RTX 3090), which is ~3000x faster than original NeRF [S6, unofficial]. On NVIDIA Tesla V100, it renders 300x300 images at 30 fps, ~50x faster than NeRF [S6, unofficial].
*   **Strengths:** Enables real-time interactive rates on consumer hardware; maintains high visual quality comparable to NeRF [S6, unofficial].
*   **Limitations:** Requires significant GPU memory for the cache (several GBs); aliasing artifacts can appear due to grid discretization after training; uncached performance is slower than cached due to larger MLPs [S6, unofficial]. For density volumes larger than $512^3$, mesh complexity must be reduced by downsampling [S6, unofficial].

## Background
FastNeRF was introduced by Garbin et al. in March 2021 [S1]. It was motivated by the need for real-time neural rendering on mobile and mixed reality devices [S6, unofficial]. Inspired by efficient approximations of the rendering equation using spherical harmonics, FastNeRF factorizes the NeRF MLP into two independent networks [S6, unofficial]. It is a key development in the evolution of cached NeRF representations, enabling the transition from offline training to interactive inference [S6, unofficial].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S4] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S5] SqueezeNeRF: Further factorized FastNeRF for memory-efficient inference, https://doi.org/10.1109/cvprw56347.2022.00307, fetched 2026-10-26
[S6] FastNeRF by Garbin et al., https://arxiv.org/abs/2103.10380, fetched 2026-10-26 (unofficial)
