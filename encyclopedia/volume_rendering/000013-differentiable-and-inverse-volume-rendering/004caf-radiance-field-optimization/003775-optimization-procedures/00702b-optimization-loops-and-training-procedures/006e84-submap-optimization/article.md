# Submap Optimization

Also called: Gaussian refinement loop

## Overview
Submap Optimization is a training procedure for Gaussian Splatting-based SLAM systems that manages memory and accuracy by dividing the scene into local submaps and refining them iteratively [S1, unofficial]. It solves the problem of unbounded memory growth and optimization instability in large-scale scenes by limiting the optimization scope to a local region around the camera [S1, unofficial]. It differs from global optimization methods by focusing on local radiance field refinement and camera pose updates only when the camera approaches the boundary of the current local field [S2].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of keyframes with ground truth color and depth images, a Gaussian model (containing positions $\mathbf{xyz}$, opacities, scaling, rotation, and spherical harmonics features), and optimization hyperparameters (total iterations, pruning threshold, loss weights) [S1, unofficial].
- **Outputs:** An optimized Gaussian model and a dictionary of loss values per iteration [S1, unofficial].

**Data Structures:**
The Gaussian model maintains optimizable tensors for:
- `xyz`: 3D positions.
- `f_dc`, `f_rest`: Spherical harmonics coefficients [S1, unofficial].
- `opacity`: Scalar opacity values.
- `scaling`: Scaling factors.
- `rotation`: Quaternion rotations.
- `xyz_gradient_accum`: Accumulated gradient norms for densification.
- `denom`: Denominator for gradient normalization.
- `max_radii2D`: Maximum projected radius for culling [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_submap(keyframes, gaussian_model, optimizer, total_iterations, 
                    current_view_opt_iterations, pruning_thre, lambda_dssim):
    iteration = 0
    losses = {}
    while iteration <= total_iterations:
        optimizer.zero_grad()
        current_frame_iterations = current_view_opt_iterations * total_iterations
        view_probs = compute_opt_views_distribution(len(keyframes), total_iterations, current_frame_iterations)
        keyframe_id = sample_keyframe(keyframes, view_probs)
        frame_data = keyframes[keyframe_id]
        I_render, D_render = render_gaussian_model(gaussian_model, frame_data.render_settings)
        I_gt, D_gt = frame_data.gt_color, frame_data.gt_depth
        mask = (D_gt > 0) & (~torch.isnan(D_render))
        D_gt = D_gt.squeeze()
        D_render = D_render.squeeze()
        L_color = (1 - lambda_dssim) * L1_loss(I_render, I_gt) + lambda_dssim * (1 - SSIM(I_render, I_gt))
        L_depth = L1_loss(D_render[mask], D_gt[mask])
        L_reg = L_isotropic(gaussian_model.scaling)
        L_total = L_color + L_depth + L_reg
        losses[keyframe_id] = {"color": float(L_color), "depth": float(L_depth), "total": float(L_total)}
        with torch.no_grad():
            if iteration >= total_iterations // 2 or iteration == total_iterations:
                prune_gaussians(gaussian_model, opacity_threshold=pruning_thre)
        if iteration < total_iterations:
            optimizer.step()
            optimizer.zero_grad()
        iteration += 1
    losses["total_time"] = calculate_total_time()
    losses["avg_time_per_iter"] = losses["total_time"] / total_iterations
    return losses
```

**Parameters:**
- `iterations`: Total number of optimization steps [S1, unofficial].
- `current_view_opt_iterations`: Multiplier for view distribution calculation [S1, unofficial].
- `pruning_thre`: Opacity threshold for pruning Gaussians [S1, unofficial].
- `lambda_dssim`: Weight for the SSIM component in the color loss [S1, unofficial].

**Edge Cases and Pitfalls:**
- **NaN Depth:** The mask explicitly handles NaN values in rendered depth to prevent gradient explosions [S1, unofficial].
- **Zero Depth:** Ground truth depth must be greater than 0 to be considered valid [S1, unofficial].
- **Pruning Timing:** Pruning is performed only at specific iterations (halfway and end) to avoid destabilizing the optimization process prematurely [S1, unofficial].

## Subtopics

### Local Radiance Field Refinement
A variant where the scene is represented by local radiance fields of resolution $64^3$ [S2]. When the camera reaches the boundary of the current local field, the system refines the current local radiance fields and camera pose for 600 iterations per frame [S2]. After refinement, the resolution of the local radiance fields is upsampled to $640^3$ [S2]. This approach is suitable for large-scale scenes where global optimization is infeasible [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** Not given in the sources [S1, unofficial].
- **Strengths:** Limits optimization scope to local regions, preventing memory overflow in large scenes [S1, unofficial][S2].
- **Limitations:** Requires careful tuning of pruning thresholds and iteration counts [S1, unofficial].
- **When to Use:** Not given in the sources [S1, unofficial].
- **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Submap Optimization is primarily associated with Gaussian-SLAM, a system for real-time dense 3D reconstruction and pose estimation using Gaussian Splatting [S1, unofficial]. It was developed to address the scalability issues of NeRF-based SLAM methods in large environments [S2]. The method builds on the differentiable rendering capabilities of Gaussian Splatting [S1, unofficial].

## Sources
[S1] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
[S2] Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes, https://doi.org/10.1109/tase.2025.3617654, fetched 2026-10-29
