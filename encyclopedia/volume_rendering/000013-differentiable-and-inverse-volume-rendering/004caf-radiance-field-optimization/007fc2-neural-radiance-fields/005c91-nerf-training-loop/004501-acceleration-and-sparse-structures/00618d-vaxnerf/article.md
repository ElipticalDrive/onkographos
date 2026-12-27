# VaxNeRF
Also called: Visual Hull-Accelerated NeRF, Voxel-Accelerated NeRF

## Overview
VaxNeRF is an acceleration strategy for Neural Radiance Fields (NeRF) that reduces the number of expensive neural network evaluations during training and inference by restricting ray sampling to the visual hull $V$ [S1][S2, unofficial]. Builds on [Acceleration and Sparse Structures](11405-acceleration-and-sparse-structures.md), it differs from original NeRF by replacing the two-stage coarse/fine sampling hierarchy with a single MLP and uniform sampling, culling points outside the visual hull to skip network evaluations in empty space [S1][S2, unofficial]. This approach achieves 2-8x faster training speeds without degrading rendering quality, provided that foreground-background segmentation masks are available for the input views [S1][S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
1. A set of $N$ input views $\{I_i\}_{i=1}^N$, each with a known camera pose (external parameters $M_{pose}$ and internal parameters $K$) [S1].
2. Coarse foreground-background segmentation masks $\{M_i\}_{i=1}^N$ corresponding to each input view [S1][S2, unofficial].
3. Scene bounding box limits (depth limits) for ray casting [S1].

**Outputs:**
1. A voxel grid representation of the visual hull $V$ [S1].
2. A trained NeRF model (single MLP) capable of rendering novel views [S1][S2, unofficial].

### Data Structures
*   **Visual Hull Grid:** A 3D voxel grid of size $D \times D \times D$ [S1]. Default resolution: $D = 400$ [S1][S2, unofficial]. Each voxel stores an integer count during construction or a binary occupancy value during rendering [S1][S2, unofficial]. Memory footprint: $\sim 70$ MB for $D=400$ [S1].
*   **Auxiliary Grids (Construction Phase):** Two grids $G_1$ and $G_2$, both of size $D \times D \times D$, initialized to 0 [S1]. $G_1$ tracks voxels intersected by rays from foreground pixels [S1]. $G_2$ tracks voxels intersected by rays from all pixels (camera frustum) [S1].

### Algorithm Steps
1.  **Visual Hull Construction:** The visual hull $V$ is constructed by back-projecting foreground silhouettes into 3D space [S1].
    a. Initialize $G_1$ and $G_2$ as $D \times D \times D$ grids of zeros [S1].
    b. For each input view $I_i$ with camera model $P_i$ and mask $M_i$:
        i. Cast rays from all foreground pixels in $M_i$ using $P_i$ [S1]. For each ray, discretize it into $D$ points within the depth limits [S1]. Increment the count in $G_1$ for every voxel containing at least one of these points [S1].
        ii. Cast rays from all pixels in $I_i$ using $P_i$ [S1]. Increment the count in $G_2$ for every voxel containing at least one of these points [S1].
    c. Compute $V$: A voxel at position $(x,y,z)$ is part of the visual hull if $G_1[x,y,z] \ge G_2[x,y,z]$ AND $G_1[x,y,z] > 0$ [S1].
    d. **Dilation (Optional but Recommended):** Apply a max-pool (dilation) operation to the voxel grid $V$ [S2, unofficial]. The dilation radius should be equal to the scene size divided by the number of point samples (e.g., if sampling 64 points, dilate by $\approx 1/64$ of the scene size) to prevent missing substructures smaller than the sampling resolution [S2, unofficial].
2.  **Ray Setup:** For each pixel $(x,y)$ in a target view:
    a. Compute the ray direction in the camera frame $d_{cam}$:
       $$ d_{cam} = \left( \frac{x - w/2}{f}, \frac{y - h/2}{f}, -1 \right) $$
       where $w, h$ are image dimensions and $f$ is the focal length [S1].
    b. Transform $d_{cam}$ to the world frame:
       $$ d = M_{pose}^{3\times3} d_{cam} $$
       where $M_{pose}^{3\times3}$ is the upper-left $3\times3$ rotation submatrix of the external parameter matrix [S1].
    c. Set ray origin $o$ to the first 3 values of the last column of $M_{pose}$ [S1].
3.  **Sampling and Rendering:** VaxNeRF replaces the standard NeRF hierarchical sampling with uniform sampling constrained by $V$ [S1][S2, unofficial].
    a. Sample $N$ points uniformly along the ray's depth range [S1].
    b. For each sampled point $r(t_i)$:
        i. Check if $r(t_i) \in V$ (i.e., the voxel corresponding to $r(t_i)$ is occupied in $V$) [S2, unofficial].
        ii. If $r(t_i) \in V$: Evaluate the NeRF MLP $\mathcal{F}_\Theta(r(t_i))$ to obtain color $c_i$ and density $\sigma_i$ [S2, unofficial]. Compute weight $w_i = T_i \alpha_i$ where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ and $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ [S1][S2, unofficial].
        iii. If $r(t_i) \notin V$: Skip MLP evaluation [S2, unofficial].
    c. Compute the final color $\hat{C}(r)$:
       $$ \hat{C}(r) = \sum_{i: r(t_i) \in V} w_i c(r(t_i)) $$
       [S2, unofficial]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import jax.numpy as jnp

def point_to_voxel_idx(p, D, bounds_min, bounds_max):
    """Map 3D point p to voxel indices in [0, D-1]."""
    scale = D / (bounds_max - bounds_min)
    idx = jnp.floor((p - bounds_min) * scale).astype(jnp.int32)
    return jnp.clip(idx, 0, D - 1)

def dilate_grid(V, radius=1):
    """Apply 3D max-pool dilation to binary voxel grid V."""
    if V.ndim != 3 or V.size == 0:
        return V
    padded = jnp.pad(V, radius, mode='constant', constant_values=False)
    result = jnp.zeros_like(V, dtype=bool)
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                result = jnp.maximum(result, padded[dx+radius:dx+radius+V.shape[0], 
                                                    dy+radius:dy+radius+V.shape[1], 
                                                    dz+radius:dz+radius+V.shape[2]])
    return result

def build_visual_hull(masks, poses, K, D=400, depth_min=0.0, depth_max=10.0, 
                      scene_min=jnp.array([0.0, 0.0, 0.0]), scene_max=jnp.array([1.0, 1.0, 1.0])):
    """Constructs the visual hull voxel grid from foreground masks and camera poses."""
    N = masks.shape[0]
    G1 = jnp.zeros((D, D, D), dtype=jnp.int32)
    G2 = jnp.zeros((D, D, D), dtype=jnp.int32)
    
    ys, xs = jnp.meshgrid(jnp.arange(masks.shape[1]), jnp.arange(masks.shape[2]), indexing='ij')
    all_coords = jnp.stack([xs.ravel(), ys.ravel()], axis=1)
    t_vals = jnp.linspace(depth_min, depth_max, D)
    
    for i in range(N):
        mask_i = masks[i]
        pose_i = poses[i]
        fg_coords = all_coords[mask_i.ravel() > 0]
        
        w = K[0, 2] * 2
        h = K[1, 2] * 2
        f = K[0, 0]
        
        # Foreground rays (G1)
        d_cam_fg = jnp.stack([(fg_coords[:, 0] - w/2)/f, (fg_coords[:, 1] - h/2)/f, jnp.ones_like(fg_coords[:, 0]) * -1], axis=1)
        d_world_fg = (pose_i[:3, :3] @ d_cam_fg.T).T
        o_world = pose_i[:3, 3]
        points_fg = o_world[:, None, :] + t_vals[None, :, None] * d_world_fg[:, None, :]
        v_idx_fg = point_to_voxel_idx(points_fg, D, scene_min, scene_max)
        G1 = G1.at[v_idx_fg[:, :, 0], v_idx_fg[:, :, 1], v_idx_fg[:, :, 2]].add(1)
        
        # All pixels rays (G2)
        d_cam_all = jnp.stack([(all_coords[:, 0] - w/2)/f, (all_coords[:, 1] - h/2)/f, jnp.ones_like(all_coords[:, 0]) * -1], axis=1)
        d_world_all = (pose_i[:3, :3] @ d_cam_all.T).T
        points_all = o_world[:, None, :] + t_vals[None, :, None] * d_world_all[:, None, :]
        v_idx_all = point_to_voxel_idx(points_all, D, scene_min, scene_max)
        G2 = G2.at[v_idx_all[:, :, 0], v_idx_all[:, :, 1], v_idx_all[:, :, 2]].add(1)
        
    V = (G1 >= G2) & (G1 > 0)
    return dilate_grid(V, radius=1)

def render_vaxnerf(ray_origins, ray_directions, V_grid, MLP, N_samples=600, depth_min=0.0, depth_max=10.0,
                   scene_min=jnp.array([0.0, 0.0, 0.0]), scene_max=jnp.array([1.0, 1.0, 1.0])):
    """Renders a batch of rays using VaxNeRF. MLP returns (sigma, color)."""
    t_vals = jnp.linspace(depth_min, depth_max, N_samples)
    t_vals_expanded = t_vals[None, :]
    points = ray_origins[:, None, :] + t_vals_expanded[:, :, None] * ray_directions[:, None, :]
    
    voxel_indices = point_to_voxel_idx(points, V_grid.shape[0], scene_min, scene_max)
    inside_mask = V_grid[voxel_indices[:, :, 0], voxel_indices[:, :, 1], voxel_indices[:, :, 2]]
    
    points_flat = points.reshape(-1, 3)
    inside_flat = inside_mask.reshape(-1)
    
    sigma_all = jnp.zeros(points_flat.shape[0])
    color_all = jnp.zeros((points_flat.shape[0], 3))
    
    if jnp.any(inside_flat):
        sigma_inside, color_inside = MLP(points_flat[inside_flat])
        sigma_all = sigma_all.at[inside_flat].set(sigma_inside)
        color_all = color_all.at[inside_flat].set(color_inside)
        
    sigma_all = sigma_all.reshape(ray_origins.shape[0], N_samples)
    color_all = color_all.reshape(ray_origins.shape[0], N_samples, 3)
    
    delta = (depth_max - depth_min) / N_samples
    sigma_delta = sigma_all * delta
    cum_sigma = jnp.cumsum(sigma_delta, axis=1)
    T = jnp.concatenate([jnp.ones((ray_origins.shape[0], 1)), jnp.exp(-cum_sigma[:, :-1])], axis=1)
    alpha = 1.0 - jnp.exp(-sigma_delta)
    w = T * alpha
    
    final_colors = jnp.sum(w[:, :, None] * color_all, axis=1)
    return final_colors
```

### Parameters
*   **Grid Resolution ($D$):** Default $D=400$ [S1][S2, unofficial].
*   **Samples per Ray ($N$):** Suggested $N=600$ or $N=800$ [S1][S2, unofficial].
*   **Batch Size:** Default 1024 rays [S1].
*   **Visual Hull Optimization Time:** $\sim 10$ seconds for 100 images [S2, unofficial].

### Edge Cases and Pitfalls
*   **Object Boundary Leakage:** If the segmentation mask is too tight, parts of the object may be excluded from the visual hull, causing artifacts [S1]. A moderate dilation (max-pool) is applied to the mask or the voxel grid to mitigate this [S1][S2, unofficial].
*   **Non-Convexities and Transparency:** The visual hull is a conservative approximation (it never overcuts, but may undercut) [S2, unofficial]. For non-convex objects or transparent regions, the visual hull may include empty space or exclude thin structures [S2, unofficial]. VaxNeRF still achieves speedups in these cases, with rendering quality on par with or slightly better than full NeRF [S1][S2, unofficial].
*   **Substructure Resolution:** If the visual hull resolution ($D$) is too low relative to the number of samples ($N$), small details may be missed [S2, unofficial]. Dilating the voxels helps to prevent missing substructures smaller than the sampling resolution [S2, unofficial].
*   **Input Requirements:** Requires binary foreground-background masks [S2, unofficial]. Not directly applicable to real-world captures without additional segmentation or green screen setup [S2, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Training is 2-8x faster than original NeRF [S1][S2, unofficial]. The visual hull grid ($400^3$ voxels) requires $\sim 70$ MB, compared to $\sim 7$ MB for the NeRF MLP [S1]. Total model size is $\sim 12$ MB (6M for NeRF, 6M for binary voxels) [S2, unofficial].
*   **Measured Performance:** On NVIDIA A100 GPU, VaxNeRF achieves 92,125 to 240,489 rays/sec depending on sample count (vax c400 to vax c64f16) [S2, unofficial]. Full training time on NSVF-Synthetic dataset averages 5.6 hours compared to 33 hours for NeRF [S2, unofficial].
*   **Scaling:** The speedup depends on the ratio of the visual hull volume to the total scene volume (e.g., factor of 4 for large objects, almost 8 for fine objects like steamtrain) [S1].
*   **Strengths and Limitations:** Simple implementation (approx. 30 lines of code change on JaxNeRF), no quality degradation, fast convergence [S1][S2, unofficial]. Requires segmentation masks; visual hull may not perfectly represent non-convex or transparent objects [S2, unofficial].
*   **When to use:** Suitable for scenes with available foreground-background masks where training speed is prioritized [S1][S2, unofficial]. When not: Real-world captures without segmentation or green screen setup [S2, unofficial].

## Background
VaxNeRF was proposed by Kondo et al. in 2021 [S1]. It integrates the classic multi-view 3D reconstruction technique of the visual hull with the NeRF framework [S2, unofficial]. The method was implemented as a lightweight modification of the JaxNeRF codebase and evaluated on the NeRF-Synthetic and NSVF-Synthetic datasets [S1][S2, unofficial]. It is cited as a simple yet effective acceleration strategy that avoids the complexity of hierarchical sampling [S1][S2, unofficial].

## Sources
[S1] Accelerating NeRF with the Visual Hull, https://doi.org/10.5201/ipol.2024.553, fetched 2026-10-26
[S2] VaxNeRF: Revisiting the Classic for Voxel-Accelerated Neural Radiance Field, https://doi.org/10.48550/arxiv.2111.13112, fetched 2026-10-26 (unofficial)
