# Trace-based SDF Rendering

Also called: voxel SDF tracing

## Overview
Trace-based SDF Rendering traces rays through a sparse voxel model using Signed Distance Fields (SDF) to determine hit depth and voxel ID, then retrieves color from the hit voxel's spherical harmonic (SH) coefficients [S1, unofficial]. It differs from volume rendering by evaluating the distance function to find exact surface hits rather than integrating density along the ray [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse voxel model containing geometry (SDF) and color data (SH coefficients), a list of camera views, and rendering parameters (`near_plane`, `vox_geo_mode`, `density_mode`) [S1, unofficial].
*   **Output:** Rendered color images, `hit_depth` tensors, `hit_vox_id` tensors, and optionally Mean Squared Error (MSE) and Peak Signal-to-Noise Ratio (PSNR) metrics [S1, unofficial].

**Data Structures:**
*   **SparseVoxelModel:** Stores voxel geometry and SH coefficients [S1, unofficial].
    *   `sh_degree`: Degree of spherical harmonics (e.g., 0 for base color) [S1, unofficial].
    *   `_sh0`: Tensor of SH0 coefficients indexed by voxel ID [S1, unofficial].
    *   `vox_key`: Keys mapping voxel IDs to spatial locations [S1, unofficial].
    *   `grid_pts_xyz`: Coordinates of voxel centers [S1, unofficial].
*   **Hit Data:**
    *   `hit_depth`: Tensor of float32 values representing the distance to the surface along the ray [S1, unofficial].
    *   `hit_vox_id`: Tensor of integer IDs identifying the voxel at the hit location [S1, unofficial]. Value `-1` indicates background or non-intersection [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** For each view, define a ray $r(t) = \mathbf{o} + t\mathbf{d}$ from the camera origin and initialize $t \leftarrow \text{near\_plane}$ [G].
2.  **Ray Marching:** Trace the ray through the sparse voxel SDF by evaluating $d = f(\mathbf{o} + t\mathbf{d})$ and advancing $t \leftarrow t + d$ until $d < \epsilon$ (surface hit) or $t > t_{\text{max}}$ (escape) [G]. The SDF evaluation uses the Lipschitz property to guarantee the step does not penetrate the surface [G]. The function returns `hit_depth` and `hit_vox_id` tensors [S1, unofficial].
3.  **Color Retrieval:** Retrieve the base color tensor from the voxel model's SH0 coefficients indexed by `hit_vox_id` [S1, unofficial]. Move the last axis to the front to match image layout:
    $$ \text{rendering} = \text{voxel\_model}.\_sh0[\text{hit\_vox\_id}].\text{moveaxis}(-1, 0) $$
    [S1, unofficial]
4.  **Masking:** Mask the rendering by multiplying with a boolean mask where `hit_vox_id` is not `-1`:
    $$ \text{rendering} \leftarrow \text{rendering} \times (\text{hit\_vox\_id} \neq -1) $$
    [S1, unofficial]
5.  **Evaluation (Optional):** Compute MSE and PSNR against ground truth images clipped to $[0, 1]$:
    $$ \text{mse} = \text{mean}((\text{rendering.clip}(0,1) - \text{gt.clip}(0,1))^2) $$
    $$ \text{psnr} = -10 \cdot \log_{10}(\text{mse}) $$
    [S1, unofficial]

**Pseudocode:**
```python
def render_trace_sdf(voxel_model, views, near_plane=0.02, max_steps=64, max_dist=100.0, epsilon=0.001):
    """
    Renders views using trace-based SDF method.
    
    Args:
        voxel_model: SparseVoxelModel instance with sdf(), find_voxel_id(), and _sh0 attributes.
        views: List of camera view objects with origin, direction_at(x, y), height, width.
        near_plane: Minimum ray distance for visibility checks.
        max_steps: Maximum marching iterations per ray.
        epsilon: Convergence threshold for surface hit.
        max_dist: Maximum ray distance before escape.
        
    Returns:
        rendered_images: List of (H, W, 3) color tensors.
        hit_depths: List of (H, W) depth tensors.
        hit_vox_ids: List of (H, W) integer ID tensors.
    """
    rendered_images = []
    hit_depths = []
    hit_vox_ids = []
    
    for view in views:
        H, W = view.height, view.width
        hit_depth = [[0.0] * W for _ in range(H)]
        hit_vox_id = [[-1] * W for _ in range(H)]
        
        for y in range(H):
            for x in range(W):
                o = view.origin
                d = view.direction_at(x, y)
                t = near_plane
                
                for _ in range(max_steps):
                    if t > max_dist:
                        break
                    p = [o[i] + t * d[i] for i in range(3)]
                    dist = voxel_model.sdf(p)
                    if dist < epsilon:
                        hit_vox_id[y][x] = voxel_model.find_voxel_id(p)
                        hit_depth[y][x] = t
                        break
                    t += dist
                    
        sh0 = voxel_model._sh0
        color = [[[sh0[hit_vox_id[y][x]][c] if hit_vox_id[y][x] != -1 else 0.0 for c in range(3)] for x in range(W)] for y in range(H)]
        
        mask = [[1 if hit_vox_id[y][x] != -1 else 0 for x in range(W)] for y in range(H)]
        color = [[[color[y][x][c] * mask[y][x] for c in range(3)] for x in range(W)] for y in range(H)]
        
        rendered_images.append(color)
        hit_depths.append(hit_depth)
        hit_vox_ids.append(hit_vox_id)
        
    return rendered_images, hit_depths, hit_vox_ids
```

**Parameters:**
*   `near_plane`: Default 0.02. Used in `mark_max_samp_rate` and `mark_near` functions for visibility checks [S1, unofficial].
*   `vox_geo_mode`: Configuration parameter for voxel geometry mode, potentially overwritable via command line argument `--overwrite_vox_geo_mode` [S1, unofficial].
*   `density_mode`: Configuration parameter for density mode, printed during rendering setup [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Background Handling:** Hit voxels with ID `-1` represent background or non-intersected rays [S1, unofficial]. These must be masked out to prevent invalid color values [S1, unofficial].
*   **Precision:** Floating-point precision in SDF evaluation can affect hit accuracy [G]. Use an appropriate epsilon for convergence checks and clamp step sizes to prevent zero-division or infinite loops [G].
*   **Sparse Voxel Access:** Ensure efficient lookup of SH coefficients by voxel ID to avoid performance bottlenecks in sparse structures [G].

## Subtopics

### [SDF Rendering Pipeline](19703-sdf-rendering-pipeline.md)
Generates depth, normal, and color images from an SDF by shooting rays and marching them to find surface intersections. It differs from volume rendering by evaluating the distance function analytically or via sparse structures to find exact surface hits rather than integrating density along the ray, and differs from basic raycasting by supporting recursive reflections and shadow testing. Choose when you need full lighting integration beyond base color.

## Operating characteristics
*   **Memory Complexity:** Proportional to the number of voxels in the sparse model, storing SDF values and SH coefficients [S1, unofficial].
*   **Time Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales via adaptive subdivision and bandwidth adjustment based on voxel size (`bandwidth = args.bandwidth_vox * now_voxel_size`) and pruning conditions (`vox_tsdf.amax(1) < -thickness` or `> thickness`) [S1, unofficial].
*   **Strengths:** Exact surface intersection via SDF; efficient sparse storage; supports high-quality shading via SH coefficients [S1, unofficial].
*   **Limitations:** Requires pre-computed SDF and SH coefficients [S1, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The method is described in [S1, unofficial]. It builds on the principles of sphere tracing and sparse voxel structures, adapting them for efficient rendering with spherical harmonic color representation [G].

## Sources
[S1] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
