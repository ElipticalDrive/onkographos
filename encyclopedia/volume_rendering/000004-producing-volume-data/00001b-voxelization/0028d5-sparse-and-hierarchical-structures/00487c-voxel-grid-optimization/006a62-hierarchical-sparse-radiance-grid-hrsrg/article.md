# HieRarchical Sparse Radiance Grid (HrSRG)


## Overview
HrSRG is a radiance grid representation that assigns higher voxel resolution to informative 3D spaces and lower resolution to other spaces, enabling high-resolution scene description without excessive memory footprint [S1]. It differs from siblings like [Plenoxels](833-3d-voxel-grid-smoothing.md) and [DirectVoxGO](1071-binary-voxel-rle-encoding.md) by avoiding Trilinear Interpolation to prevent rendering speed degradation, and from [Instant-NGP](1273-coordinate-grid-generation.md) by directly optimizing voxel values (color/texture) rather than using hash encoding [S1]. It builds on [Voxel Grid Optimization](4131-voxel-grid-optimization.md) by adaptively allocating resolutions across 3D spaces [S1].

## How it works
**Inputs:** Source images with known camera poses; initial scene bounding volume [S1].
**Outputs:** A hierarchical sparse voxel grid containing density, radiance, and feature vectors [S1].

**Data Structures:**
The grid is hierarchical. Each active voxel stores:
1. Volume density ($\sigma$)
2. Radiance (color)
3. A three-dimensional feature vector ($\mathbf{f}$) [S1].

**Steps:**
1. **Hierarchical Grid Construction:** Build the grid using a hierarchical voxel grid building process [S1]. This process adaptively allocates higher resolution to informative spaces and lower resolution elsewhere, avoiding the memory issues of uniform high-resolution grids (e.g., $1024^3$) [S1].
2. **Direct Optimization:** Treat voxel values as direct optimization parameters, similar to a 2D texture atlas [S1]. This allows recovery of texture characteristics without relying on a large MLP [S1].
3. **Perceptual Loss Training:** Incorporate a perceptual loss during training to add tolerance to misalignments caused by camera pose errors, improving clarity and preserving fine details [S1]. Standard per-pixel losses (like $\ell_p$-norm) fail to address misalignment issues [S1].
4. **Rendering:** Render by sampling rays through the grid. A tiny MLP encodes view-dependent effects [S1].

**Formulas:**
Standard volume rendering compositing is used:
$$C = \sum_{i=1}^{N} T_i c_i (1 - e^{-\sigma_i \delta_i}), \quad T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j}$$
where $c_i$ is radiance, $\sigma_i$ is density, $\delta_i$ is the step size along the ray, and $N$ is the number of samples [G].

**Parameters:**
* Grid Resolution: Adaptive. Uniform $1024^3$ causes OOM [S1].
* Batch Size: >200,000 rays per iteration [S1].
* Loss Function: Perceptual Loss (LPIPS) [S1].

**Edge Cases and Pitfalls:**
* Camera Pose Errors: Misaligned 2D pixels among source images prevent fine detail restoration in standard NeRFs [S1]. HrSRG mitigates this via perceptual loss tolerance [S1].
* Memory: Optimizing a uniform $1024^3$ voxel grid typically causes out-of-memory (OOM) errors on modern GPUs [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_hrsrg(scene_data, grid, num_iterations, step_size):
    """
    Optimizes the HrSRG grid using perceptual loss.
    """
    # Initialize parameters: density, radiance, feature vectors
    params = grid.get_parameters()
    optimizer_state = initialize_optimizer(params)
    
    for iteration in range(num_iterations):
        # Sample >200,000 rays simultaneously (memory-friendly) [S1]
        rays = sample_rays(scene_data, count=200000)
        ground_truth_images = get_ground_truth(rays)
        
        # Forward pass: render rays
        rendered_colors = []
        for ray in rays:
            color = render_ray(ray, grid, step_size)
            rendered_colors.append(color)
        
        # Calculate perceptual loss (LPIPS) to handle pose misalignment [S1]
        loss = compute_perceptual_loss(rendered_colors, ground_truth_images)
        
        # Backpropagate and update voxel values
        gradients = compute_gradients(loss, params)
        params = update_parameters(params, gradients, optimizer_state)
        grid.set_parameters(params)
        
    return grid

def render_ray(ray, grid, step_size):
    """
    Renders a single ray through the hierarchical sparse grid.
    Avoids Trilinear Interpolation to maintain speed [S1].
    """
    origin, direction, near, far = ray
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_alpha = 0.0
    t = near
    
    while t < far:
        point = origin + t * direction
        # Check if point is inside the scene bounding volume
        if not is_inside_bounding_volume(point, grid.bounding_box):
            t += step_size
            continue
            
        # Query grid for density, radiance, and feature vector
        density, radiance, feature_vector = grid.query(point)
        
        # Compute opacity for this step
        opacity = 1.0 - exp(-density * step_size)
        
        # Compute transmittance weight
        weight = opacity * (1.0 - accumulated_alpha)
        
        # Apply tiny MLP for view-dependent effects [S1]
        view_dependent_radiance = tiny_mlp(feature_vector, direction)
        final_radiance = radiance + view_dependent_radiance
        
        # Composite color and alpha
        accumulated_color += weight * final_radiance
        accumulated_alpha += weight
        
        # Early exit if fully opaque
        if accumulated_alpha >= 1.0:
            break
            
        t += step_size
        
    return accumulated_color
```

## Subtopics

### HrSRG Pruning and Real-Time Rendering
Further compression of the HrSRG tree structure using the median cut algorithm to reduce file size for transmission and mobile rendering, avoiding decompression overhead [S1]. Uncompressed HrSRG requires average storage space of 210MB [S1]. Compacted HrSRG is about 40MB [S1]. HrSRG enables rendering 1080p images at 61 FPS on a laptop GPU [S1]. Removing the tiny specular MLP improves speed to ~75 FPS with slight quality loss [S1]. SNeRG applies PNG compression by flattening features into image planes, requiring a decompression step during rendering which is not friendly to mobile devices [S1]. HrSRG uses median cut pruning to allow direct loading without decompression [S1].

## Operating characteristics
* **Training Time:** Approximately 5 to 6 hours on a V100 GPU, which is multiple orders of magnitude faster than conventional NeRFs (1-2 days) [S1].
* **Rendering Speed:** 61 FPS for 1080p images on a Lenovo ThinkPad P1 Gen 2 notebook equipped with a 4GB NVIDIA Quadro T1000 mobile GPU [S1]. Removing the tiny MLP improves speed to ~75 FPS [S1].
* **Memory:** Memory-friendly nature allows simultaneous optimization of more than 200,000 rays per iteration [S1]. Uncompressed size ~210MB; compacted ~40MB [S1].
* **Strengths:** Real-time rendering, detail preservation, fast training, mobile-friendly (no decompression needed for compacted version) [S1].
* **Limitations:** Requires perceptual loss for best quality with pose errors; tiny MLP is a bottleneck for view-dependent effects [S1].
* **Comparison:** Unlike Plenoxels and DirectVoxGO which use Trilinear Interpolation on low-resolution grids to save memory, HrSRG avoids Tri. Interp. to prevent a ~3x rendering speed degradation [S1]. Unlike Instant-NGP which uses hash encoding, HrSRG directly optimizes color values or a 3D texture atlas, inspired by 2D texture atlas optimization success [S1].

## Background
HrSRG was introduced by Jian Zhang et al. in the 2022 ECCV paper 'Digging into Radiance Grid for Real-Time View Synthesis with Detail Preservation' as an improvement over SNeRG [S1]. It addresses the limitations of SNeRG, which enjoys real-time synthesis at the cost of rendering quality [S1].

## Sources
[S1] Digging into Radiance Grid for Real-Time View Synthesis with Detail Preservation, https://doi.org/10.1007/978-3-031-19784-0_42, fetched 2026-10-26
