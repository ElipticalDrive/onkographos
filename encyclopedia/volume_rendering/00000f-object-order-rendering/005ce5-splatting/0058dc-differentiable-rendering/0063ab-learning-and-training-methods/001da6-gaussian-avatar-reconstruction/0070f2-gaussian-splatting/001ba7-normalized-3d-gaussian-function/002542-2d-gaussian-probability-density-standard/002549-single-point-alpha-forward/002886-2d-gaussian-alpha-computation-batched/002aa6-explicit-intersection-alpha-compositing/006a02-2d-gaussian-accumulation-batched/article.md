# 2D Gaussian Accumulation (Batched)

Also called: 2D Gaussian Splatting Accumulation, Alpha Compositing 2DGS

## Overview
2D Gaussian Accumulation (Batched) performs alpha compositing for 2D Gaussian Splatting, accumulating colors and opacities for Gaussians projected to specific pixels [S1, unofficial]. It efficiently aggregates contributions from multiple Gaussians intersecting the same pixel across multiple cameras [S1, unofficial]. It builds on [Explicit Intersection Alpha Compositing](4814-explicit-intersection-alpha-compositing.md) by utilizing the `nerfacc` library to handle ray accumulation logic, allowing arbitrary intersection patterns while relying on automatic differentiation for the backward pass [S1, unofficial].

## How it works
The method takes a batch of intersection records and accumulates radiance, opacity, and normal vectors along rays defined by camera-pixel pairs [S1, unofficial]. It relies on the `nerfacc` library for the core accumulation logic [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `means2d`: Tensor of shape `[C, N, 2]`. 2D mean positions of Gaussians in screen space [S1, unofficial].
*   `ray_transforms`: Tensor of shape `[C, N, 3, 3]`. Ray transform matrices $M$ for each Gaussian in each camera [S1, unofficial].
*   `opacities`: Tensor of shape `[C, N]`. Opacity values for each Gaussian in each camera [S1, unofficial].
*   `colors`: Tensor of shape `[C, N, channels]`. Color values (or SH coefficients) for each Gaussian in each camera [S1, unofficial].
*   `normals`: Tensor of shape `[C, N, 3]`. Normal vectors for each Gaussian in each camera [S1, unofficial].
*   `gaussian_ids`: Tensor of shape `[M]`. Indices of the Gaussians involved in the current batch [S1, unofficial].
*   `pixel_ids`: Tensor of shape `[M]`. Indices of the pixels intersected by the Gaussians [S1, unofficial].
*   `camera_ids`: Tensor of shape `[M]`. Indices of the cameras for each intersection [S1, unofficial].
*   `image_height`: Integer. Height of the output image [S1, unofficial].
*   `image_width`: Integer. Width of the output image [S1, unofficial].
*   `channels`: Integer. Number of color channels [S1, unofficial].

**Outputs:**
*   `renders`: Tensor of shape `[C, image_height, image_width, channels]`. Accumulated color [S1, unofficial].
*   `alphas`: Tensor of shape `[C, image_height, image_width, 1]`. Accumulated alpha [S1, unofficial].
*   `normals_out`: Tensor of shape `[C, image_height, image_width, 3]`. Accumulated normal [S1, unofficial].

### Data Structures
The input tensors are indexed by `camera_ids`, `gaussian_ids`, and `pixel_ids` to form batched views [S1, unofficial]. The accumulation is performed per-camera, per-pixel [S1, unofficial]. The `nerfacc` library expects `ray_indices` to map each intersection to a unique ray ID [S1, unofficial].

### Steps
1.  **Extract Dimensions**: Determine the number of cameras $C$, the number of Gaussians $N$, and the number of channels from the input tensor shapes [S1, unofficial].
2.  **Continuous Pixel Coordinates**: Convert integer pixel indices to continuous coordinates [S1, unofficial].
    $$ \text{pixel\_ids\_x} = \text{pixel\_ids} \pmod{\text{image\_width}} + 0.5 $$
    $$ \text{pixel\_ids\_y} = \lfloor \text{pixel\_ids} / \text{image\_width} \rfloor + 0.5 $$
    Stack these into `pixel_coords` of shape `[M, 2]` [S1, unofficial].
3.  **Calculate Deltas**: Compute the difference between the continuous pixel coordinates and the 2D means of the corresponding Gaussians [S1, unofficial].
    $$ \text{deltas} = \text{pixel\_coords} - \text{means2d}[\text{camera\_ids}, \text{gaussian\_ids}] $$
    Shape: `[M, 2]` [S1, unofficial].
4.  **Extract Ray Transforms**: Retrieve the ray transform matrices $M$ for the corresponding Gaussians and cameras [S1, unofficial].
    $$ M = \text{ray\_transforms}[\text{camera\_ids}, \text{gaussian\_ids}] $$
    Shape: `[M, 3, 3]` [S1, unofficial].
5.  **Compute Ray Indices**: Calculate linear indices for the rays to be passed to `nerfacc` [S1, unofficial].
    $$ \text{indices} = \text{camera\_ids} \times \text{image\_height} \times \text{image\_width} + \text{pixel\_ids} $$
    Calculate total rays:
    $$ \text{total\_pixels} = C \times \text{image\_height} \times \text{image\_width} $$
    [S1, unofficial].
6.  **Compute Sigmas**: Calculate the effective sigma for alpha computation using both 2D spatial distance and 3D geometric intersection properties [S1, unofficial].
    *   Calculate intermediate 3D vectors $h_u$ and $h_v$ using $M$ and pixel coordinates:
        $$ h_u = -M[..., 0, :3] + M[..., 2, :3] \times \text{pixel\_ids\_x}[..., \text{None}] $$
        $$ h_v = -M[..., 1, :3] + M[..., 2, :3] \times \text{pixel\_ids\_y}[..., \text{None}] $$
    *   Calculate cross product:
        $$ \text{tmp} = \text{cross}(h_u, h_v) $$
    *   Calculate $u_s$ and $v_s$:
        $$ u_s = \text{tmp}[..., 0] / \text{tmp}[..., 2] $$
        $$ v_s = \text{tmp}[..., 1] / \text{tmp}[..., 2] $$
    *   Calculate 3D sigma component:
        $$ \sigma_{3d} = u_s^2 + v_s^2 $$
    *   Calculate 2D sigma component from deltas:
        $$ \sigma_{2d} = 2 \times (\text{deltas}[..., 0]^2 + \text{deltas}[..., 1]^2) $$
    *   Final sigma:
        $$ \sigma = 0.5 \times \min(\sigma_{3d}, \sigma_{2d}) $$
    [S1, unofficial].
7.  **Compute Alphas**: Calculate the alpha value for each intersection [S1, unofficial].
    $$ \alpha = \text{clamp}(\text{opacities}[\text{camera\_ids}, \text{gaussian\_ids}] \times \exp(-\sigma), 0, 0.999) $$
    [S1, unofficial].
8.  **Accumulate Colors**: Use `nerfacc.render_weight_from_alpha` to compute weights and transmittance from alphas and indices [S1, unofficial]. Then use `nerfacc.accumulate_along_rays` with weights and `colors[camera_ids, gaussian_ids]` [S1, unofficial]. Reshape the result to `[C, image_height, image_width, channels]` [S1, unofficial].
9.  **Accumulate Alphas**: Use `nerfacc.accumulate_along_rays` with weights and `None` to accumulate alpha [S1, unofficial]. Reshape to `[C, image_height, image_width, 1]` [S1, unofficial].
10. **Accumulate Normals**: Use `nerfacc.accumulate_along_rays` with weights and `normals[camera_ids, gaussian_ids]` [S1, unofficial]. Reshape to `[C, image_height, image_width, 3]` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import nerfacc

def accumulate_2dgs_batched(
    means2d: torch.Tensor,      # [C, N, 2]
    ray_transforms: torch.Tensor, # [C, N, 3, 3]
    opacities: torch.Tensor,      # [C, N]
    colors: torch.Tensor,         # [C, N, channels]
    normals: torch.Tensor,        # [C, N, 3]
    gaussian_ids: torch.Tensor,   # [M]
    pixel_ids: torch.Tensor,      # [M]
    camera_ids: torch.Tensor,     # [M]
    image_height: int,
    image_width: int,
    channels: int
) -> tuple:
    """
    Accumulate 2D Gaussians for a batch of intersections.
    Returns (renders, alphas, normals_out).
    """
    C = means2d.shape[0]
    M = gaussian_ids.shape[0]
    
    # 1. Continuous pixel coordinates
    pixel_ids_x = pixel_ids % image_width + 0.5
    pixel_ids_y = pixel_ids // image_width + 0.5
    pixel_coords = torch.stack([pixel_ids_x, pixel_ids_y], dim=-1) # [M, 2]
    
    # 2. Deltas
    means2d_gathered = means2d[camera_ids, gaussian_ids] # [M, 2]
    deltas = pixel_coords - means2d_gathered # [M, 2]
    
    # 3. Ray transforms
    M_mat = ray_transforms[camera_ids, gaussian_ids] # [M, 3, 3]
    
    # 4. Ray indices
    indices = camera_ids * image_height * image_width + pixel_ids # [M]
    total_pixels = C * image_height * image_width
    
    # 5. Compute Sigmas
    h_u = -M_mat[..., 0, :3] + M_mat[..., 2, :3] * pixel_ids_x[:, None] # [M, 3]
    h_v = -M_mat[..., 1, :3] + M_mat[..., 2, :3] * pixel_ids_y[:, None] # [M, 3]
    
    tmp = torch.cross(h_u, h_v, dim=-1) # [M, 3]
    
    us = tmp[..., 0] / tmp[..., 2] # [M]
    vs = tmp[..., 1] / tmp[..., 2] # [M]
    
    sigmas_3d = us**2 + vs**2 # [M]
    sigmas_2d = 2.0 * (deltas[..., 0]**2 + deltas[..., 1]**2) # [M]
    
    sigmas = 0.5 * torch.minimum(sigmas_3d, sigmas_2d) # [M]
    
    # 6. Compute Alphas
    opacities_gathered = opacities[camera_ids, gaussian_ids] # [M]
    alphas = opacities_gathered * torch.exp(-sigmas) # [M]
    alphas = torch.clamp(alphas, max=0.999) # [M]
    
    # 7. Gather attributes
    colors_gathered = colors[camera_ids, gaussian_ids] # [M, channels]
    normals_gathered = normals[camera_ids, gaussian_ids] # [M, 3]
    
    # 8. Accumulate using nerfacc
    weights, transmittance = nerfacc.render_weight_from_alpha(
        alphas, 
        ray_indices=indices, 
        n_rays=total_pixels
    )
    
    # Accumulate colors
    renders_flat = nerfacc.accumulate_along_rays(
        weights, 
        colors_gathered, 
        ray_indices=indices, 
        n_rays=total_pixels
    )
    renders = renders_flat.view(C, image_height, image_width, channels)
    
    # Accumulate alphas
    alphas_flat = nerfacc.accumulate_along_rays(
        weights, 
        None, 
        ray_indices=indices, 
        n_rays=total_pixels
    )
    alphas_out = alphas_flat.view(C, image_height, image_width, 1)
    
    # Accumulate normals
    normals_flat = nerfacc.accumulate_along_rays(
        weights, 
        normals_gathered, 
        ray_indices=indices, 
        n_rays=total_pixels
    )
    normals_out = normals_flat.view(C, image_height, image_width, 3)
    
    return renders, alphas_out, normals_out
```

### Parameters
*   `nerfacc`: The `nerfacc` package is required [S1, unofficial].
*   Alpha clamp: Maximum alpha value is 0.999 [S1, unofficial].

### Edge Cases and Pitfalls
*   **Numerical Instability**: Alpha values are clamped to 0.999 to prevent division by zero or numerical instability in transmittance calculations [S1, unofficial].
*   **Division by Zero**: In the calculation of $u_s$ and $v_s$, division by `tmp[..., 2]` occurs [S1, unofficial]. If `tmp[..., 2]` is zero, this results in NaN [S1, unofficial]. This typically happens if the ray is parallel to the plane defined by the Gaussian, but in standard splatting, this is rare [S1, unofficial]. A small epsilon should be added to the denominator if robustness is required [G].
*   **Empty Rays**: If a pixel has no Gaussians, `nerfacc` should handle this by returning zero or background color [S1, unofficial]. The `ray_indices` must correctly map all intersections to their respective rays [G].

## Subtopics

### [Gamma-Space Alpha Blending](7704-gamma-space-alpha-blending.md)
Alpha blending in gamma space for perceptual accuracy. Choose when color accuracy in non-linear space is critical. Not given in the sources.

### [Capacity Response Modeling](14401-capacity-response-modeling.md)
Models the capacity response of the rendering pipeline. Choose when simulating hardware limitations or specific display characteristics. Not given in the sources.

## Operating characteristics
*   **Time Complexity**: Linear in the number of intersections $M$ and the number of pixels $P$ [S1, unofficial]. The `nerfacc` library provides efficient CUDA kernels for the accumulation [S1, unofficial].
*   **Memory Complexity**: Linear in $M$ for intermediate tensors and $C \times H \times W$ for the output buffers [S1, unofficial].
*   **Performance**: Highly optimized via `nerfacc` and GPU parallelization [S1, unofficial]. Suitable for real-time rendering if the number of Gaussians per pixel is low [S1, unofficial].
*   **Strengths**: Efficient batched processing, automatic differentiation support, handles arbitrary intersection patterns [S1, unofficial].
*   **Limitations**: Relies on `nerfacc`, which adds a dependency [S1, unofficial]. Clamping alpha may introduce slight inaccuracies in very high-opacity regions [S1, unofficial].

## Background
This method is part of the 2D Gaussian Splatting pipeline, specifically the accumulation step [S1, unofficial]. It is used in implementations such as the SNU-ARC/GS-Scale repository [S1, unofficial]. The use of `nerfacc` indicates a reliance on modern neural rendering acceleration libraries [S1, unofficial].

## Sources
[S1] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
