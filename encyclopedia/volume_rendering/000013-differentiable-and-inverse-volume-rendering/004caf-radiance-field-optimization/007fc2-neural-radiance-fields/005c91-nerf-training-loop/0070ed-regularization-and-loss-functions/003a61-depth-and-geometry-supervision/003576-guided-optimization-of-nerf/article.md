# Guided Optimization of NeRF

Also called: Confidence-Based Depth Filtering

## Overview
Guided Optimization of NeRF mitigates shape-radiance ambiguity in poorly textured indoor scenes by constraining the sampling range of Neural Radiance Fields (NeRF) using adapted monocular depth priors [S1]. Unlike standard NeRF, which samples uniformly between near and far bounds derived from sparse reconstruction, this method calculates adaptive sample ranges based on cross-view geometric consistency errors, ensuring sampled points are concentrated around reliable depth estimates [S1]. It sets itself apart from siblings like [Direct Depth Supervision](11396-direct-depth-supervision.md) by not requiring ground-truth depth labels during training; instead, it uses the rendered RGB consistency to derive confidence scores for post-processing refinement [S1].

## How it works
**Inputs:** $N$ input views with RGB images, camera intrinsics $K$, relative poses $T^{i \to j}$, and adapted monocular depth priors $\{D^i\}_{i=1}^N$ for each view [S1].
**Outputs:** Optimized NeRF parameters $\theta$ (density $\sigma$ and color $\mathbf{c}$), rendered RGB images, and refined depth maps [S1].
**Parameters:**
- $M$: Number of sample points per ray (standard NeRF default) [S1].
- $K=4$: Number of minimum cross-view depth projection errors used to calculate the error map value [S1].
- $\alpha_l = 0.05$: Lower bound for the relative sample range [S1].
- $\alpha_h = 0.15$: Higher bound for the relative sample range [S1].

**Data Structures:**
- Error Map $e_i$: A 2D image for view $i$, where each pixel value represents the average of the top $K$ minimum reprojection errors from other views [S1].
- Confidence Map $S^i$: A 2D image for view $i$, where each pixel value $S^i_j \in [0, 1]$ represents the confidence of the depth prediction at pixel $j$ [S1].

**Steps:**

1.  **Acquire Adapted Depth Priors:** Obtain initial depth estimates $\{D^i\}_{i=1}^N$ for all $N$ input views using a finetuned monocular depth network [S1].
2.  **Compute Error Maps:**
    For each view $i$, project its depth map $D^i$ to all other views $j \neq i$ [S1].
    Calculate the reprojection error between the projected depth $D^{i \to j}$ and the actual depth $D^j$ at the projected coordinates [S1].
    For each pixel in view $i$, collect the reprojection errors from all other views. Select the $K$ minimum errors and compute their average to form the error map value $e_i$ for that pixel [S1].
3.  **Calculate Adaptive Sample Ranges:**
    For each ray $\mathbf{r}$ corresponding to a pixel in view $i$, let $D$ be the depth prior value at that pixel and $e$ be the error map value $e_i$ at that pixel [S1].
    Compute the near bound $t_n$ and far bound $t_f$ using:
    $$ t_n = D(1 - \text{clamp}(e, \alpha_l, \alpha_h)) $$
    $$ t_f = D(1 + \text{clamp}(e, \alpha_l, \alpha_h)) $$
    where $\text{clamp}(x, a, b)$ restricts $x$ to the interval $[a, b]$ [S1].
4.  **Stratified Sampling:**
    Partition the interval $[t_n, t_f]$ into $M$ bins. For each bin $i \in [1, M]$, sample a point $t_i$ uniformly from the bin interval:
    $$ t_i \sim \mathcal{U} \left[ t_n + \frac{i-1}{M}(t_f - t_n), \,\, t_n + \frac{i}{M}(t_f - t_n) \right] $$
    Query the NeRF at positions $\mathbf{r}(t_i)$ to obtain color $\mathbf{c}_i$ and density $\sigma_i$ [S1].
5.  **Volume Rendering:**
    Compute the accumulated transmittance $T_i = \exp \left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$, where $\delta_j = t_{j+1} - t_j$ [S1].
    Render the color $\mathbf{C}(\mathbf{r})$ and depth $\mathbf{D}(\mathbf{r})$ for the ray:
    $$ \mathbf{C}(\mathbf{r}) = \sum_{i=1}^{M} T_i (1 - e^{-\sigma_i \delta_i}) \mathbf{c}_i $$
    $$ \mathbf{D}(\mathbf{r}) = \sum_{i=1}^{M} T_i (1 - e^{-\sigma_i \delta_i}) t_i $$
    [S1].
6.  **Compute Confidence Scores:**
    For each pixel $j$ in view $i$, calculate the confidence score $S^i_j$ based on the $L_1$ difference between the ground truth RGB $\mathbf{C}_{gt}^i(j)$ and the rendered RGB $\mathbf{C}_{render}^i(j)$, normalized by 255:
    $$ S^i_j = 1 - \frac{1}{3} \|\mathbf{C}_{gt}^i(j) - \mathbf{C}_{render}^i(j)\|_1 $$
    The $L_1$ norm is taken over the 3 color channels [S1].
7.  **Depth Refinement:**
    Apply plane bilateral filtering to the rendered depth map, weighted by the confidence scores $S^i_j$, to produce the final depth output [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def guided_optimization_neRF(views, K=4, alpha_l=0.05, alpha_h=0.15, M=48):
    """
    views: List of view dicts containing:
           - rgb: Ground truth RGB image (H, W, 3), values 0-255.
           - depth_prior: Adapted monocular depth map (H, W).
           - K_cam: Camera intrinsics (3, 3).
           - pose: Camera pose matrix (4, 4) from camera to world.
    K: Number of minimum cross-view errors.
    alpha_l, alpha_h: Bounds for sample range expansion.
    M: Number of samples per ray.
    """
    N = len(views)
    H, W = views[0]['depth_prior'].shape
    error_maps = []
    rendered_depths = []
    confidence_maps = []

    # Step 1 & 2: Compute Error Maps
    for i in range(N):
        view_i = views[i]
        err_map = np.zeros((H, W))
        all_errors = []
        for j in range(N):
            if i == j:
                continue
            view_j = views[j]
            # Project view_i depth to view_j
            p_ij, D_ij = project_depth(view_i['depth_prior'], view_i['K_cam'], view_i['pose'],
                                       view_j['K_cam'], view_j['pose'])
            # Sample depth from view_j's prior at projected coordinates
            D_j_prime = sample_at_coords(view_j['depth_prior'], p_ij)
            # Calculate relative error
            valid_mask = (D_ij > 0) & (D_j_prime > 0)
            relative_errors = np.where(valid_mask, np.abs(D_ij - D_j_prime) / D_ij, np.inf)
            all_errors.append(relative_errors)

        if len(all_errors) > 0:
            all_errors = np.stack(all_errors, axis=0)
            sorted_errors = np.sort(all_errors, axis=0)
            top_k_errors = sorted_errors[:K, :, :]
            err_map = np.mean(top_k_errors, axis=0)
        error_maps.append(err_map)

    # Step 3-5: Forward Pass for Guided Sampling & Rendering
    # Note: Actual training involves gradient descent on NeRF parameters theta.
    # The sources do not specify the optimizer or number of training epochs [G].
    for i in range(N):
        view_i = views[i]
        err_map = error_maps[i]
        depth_prior = view_i['depth_prior']
        rendered_rgb = np.zeros((H, W, 3))
        rendered_depth = np.zeros((H, W))

        for y in range(H):
            for x in range(W):
                D = depth_prior[y, x]
                e = err_map[y, x]

                # Step 3: Adaptive Ranges
                e_clamped = np.clip(e, alpha_l, alpha_h)
                t_n = D * (1 - e_clamped)
                t_f = D * (1 + e_clamped)

                # Step 4: Stratified Sampling
                bins = np.linspace(t_n, t_f, M + 1)
                samples = np.zeros(M)
                for m in range(M):
                    samples[m] = np.random.uniform(bins[m], bins[m+1])

                # Query NeRF network for sigma and color at positions [G].
                # positions = ray_origin + samples * ray_direction
                # sigma, color = query_nerf(positions)
                sigma = np.ones(M) # Placeholder for network output
                color = np.ones((M, 3)) # Placeholder for network output

                # Step 5: Volume Rendering
                # delta_i = t_{i+1} - t_i. We compute M deltas for M samples.
                delta = np.diff(np.concatenate(([t_n], samples, [t_f])))[:M]
                alpha = 1.0 - np.exp(-sigma * delta)
                transmittance = np.concatenate(([1.0], np.cumprod(1.0 - alpha[:-1])))
                weights = transmittance * alpha
                rendered_rgb[y, x] = np.sum(weights[:, None] * color, axis=0)
                rendered_depth[y, x] = np.sum(weights * samples)

        rendered_depths.append(rendered_depth)

        # Step 6: Compute Confidence Scores
        gt_rgb_norm = view_i['rgb'].astype(float) / 255.0
        render_rgb_norm = rendered_rgb.astype(float) / 255.0
        l1_diff = np.abs(gt_rgb_norm - render_rgb_norm)
        confidence_map = 1.0 - np.mean(l1_diff, axis=2)
        confidence_maps.append(confidence_map)

    # Step 7: Depth Refinement
    # Apply plane bilateral filtering weighted by confidence scores [S1].
    # Exact filter implementation is not provided in the sources [G].
    final_depths = []
    for i in range(N):
        final_depths.append(rendered_depths[i]) # Placeholder for filter application

    return final_depths

def project_depth(depth_map, K_src, pose_src, K_dst, pose_dst):
    """Projects depth map from source view to destination view."""
    H, W = depth_map.shape
    y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    coords_2d_src = np.stack([x, y], axis=-1).astype(float)
    K_inv_src = np.linalg.inv(K_src)
    ones = np.ones((H, W, 1))
    hom_2d_src = np.concatenate([coords_2d_src, ones], axis=-1)
    hom_3d_src = (K_inv_src @ hom_2d_src.reshape(-1, 3, 1)).reshape(H, W, 3)
    pts_3d_src = hom_3d_src * depth_map.reshape(H, W, 1)
    
    # Transform to world frame
    pts_3d_world = np.zeros((H, W, 3))
    for h in range(H):
        for w in range(W):
            pts_3d_world[h, w] = (pose_src @ np.append(pts_3d_src[h, w], 1.0))[:3]
            
    # Transform to destination camera frame
    pose_dst_inv = np.linalg.inv(pose_dst)
    pts_3d_dst = np.zeros((H, W, 3))
    for h in range(H):
        for w in range(W):
            pts_3d_dst[h, w] = (pose_dst_inv @ np.append(pts_3d_world[h, w], 1.0))[:3]
            
    # Project to 2D in destination camera
    pts_3d_dst_flat = pts_3d_dst.reshape(-1, 3)
    hom_2d_dst = (K_dst @ pts_3d_dst_flat.T).T
    u_dst = hom_2d_dst[:, 0] / hom_2d_dst[:, 2]
    v_dst = hom_2d_dst[:, 1] / hom_2d_dst[:, 2]
    z_dst = hom_2d_dst[:, 2]
    coords_2d_dst = np.stack([u_dst, v_dst], axis=-1).reshape(H, W, 2)
    return coords_2d_dst, z_dst

def sample_at_coords(depth_map, coords):
    """Samples depth map at given 2D coordinates using bilinear interpolation."""
    H, W = depth_map.shape
    u = coords[:, :, 0]
    v = coords[:, :, 1]
    u_clipped = np.clip(u, 0, W - 1)
    v_clipped = np.clip(v, 0, H - 1)
    u0 = np.floor(u_clipped).astype(int)
    v0 = np.floor(v_clipped).astype(int)
    u1 = np.clip(u0 + 1, 0, W - 1)
    v1 = np.clip(v0 + 1, 0, H - 1)
    fu = u_clipped - u0
    fv = v_clipped - v0
    val = (depth_map[v0, u0] * (1 - fu) * (1 - fv) +
           depth_map[v0, u1] * (1 - fu) * fv +
           depth_map[v1, u0] * fu * (1 - fv) +
           depth_map[v1, u1] * fu * fv)
    return val
```

## Subtopics

### [ENeRF with Guided Sampling Training](7580-enerf-with-guided-sampling-training.md)
Integrates pixel-region and depth-boundary-guided ray sampling into the ENeRF framework to reduce GPU memory and improve sampling efficiency. It sets itself apart by actively guiding sampling locations using adapted monocular depth priors within a more efficient architecture.

### [Grid-Guided NeRF Branch Training](17510-grid-guided-nerf-branch-training.md)
A two-stage optimization for large-scale urban scenes that couples a discrete feature grid with a continuous MLP branch. It sets itself apart by explicitly using the grid's density/appearance features to guide NeRF sampling in a joint optimization loop, rather than just for sampling density.

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources. The method adds overhead for cross-view depth projection and error map calculation, which scales with the number of views and image resolution [S1].
**Measured Performance:** On the ScanNet dataset, the method outperforms state-of-the-art depth estimation methods in all metrics, including those trained with ground-truth depth supervision (e.g., DeepV2D, DELTAS, Atlas) [S1]. It significantly outperforms original NeRF in view synthesis quality and depth accuracy [S1].
**Strengths:** Effectively mitigates shape-radiance ambiguity in poorly textured indoor areas (e.g., walls) where standard NeRF fails [S1]. Does not require ground-truth depth labels during training [S1].
**Limitations:** Relies on the quality of adapted monocular depth priors; if the priors are poor, the guided sampling may be misleading [S1]. Applying existing correspondence-based neural optimization (like CVD) to these priors can degrade quality due to unreliable flow correspondences in poorly textured regions [S1].
**When to Use:** Indoor multi-view stereo and depth estimation tasks with limited texture [S1].
**When Not to Use:** Outdoor scenes with rich textures where standard NeRF geometry is already reliable, or when ground-truth depth is available and direct supervision is preferred [S1].

## Background
The method was introduced in "Depth-Guided Optimization of Neural Radiance Fields for Indoor Multi-View Stereo" [S1]. It addresses the shape-radiance ambiguity problem identified in [61], which states that while correct geometry is favored by neural radiance fields with limited capacity, poorly textured indoor scenes allow for degenerate solutions where incorrect geometry produces high-quality RGB images [S1]. The authors observed that standard NeRF sampling fails in these areas because sampled points predict similar RGB values with confidence concentrated in a limited range, leading to depth deviation from ground truth [S1]. The method builds on the original NeRF formulation [33] and integrates adapted monocular depth priors to guide the sampling process [S1].

## Sources
[S1] Depth-Guided Optimization of Neural Radiance Fields for Indoor Multi-View Stereo, https://doi.org/10.1109/tpami.2023.3263464, fetched 2026-10-27
