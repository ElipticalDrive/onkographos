# Submap Optimization

Also called: Gaussian refinement loop

## Overview
Submap Optimization is an iterative training procedure for differentiable radiance-field optimization that processes data over a set of keyframes rather than optimizing the entire scene globally at once [S1, unofficial]. It differs from global optimization loops like [NeRF Training Loop](970-nerf-training-loop.md) by managing primitives within a localized spatial context and from [Continuous Coarse-To-Fine Optimization](13025-continuous-coarse-to-fine-optimization.md) by focusing on spatial locality [S1, unofficial].

## How it works
The method implements an iterative optimization loop over a set of keyframes, managing a Gaussian Splatting model within a local spatial context [S1, unofficial]. It combines color, depth, and regularization losses to update scene parameters [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   `keyframes`: List of keyframe data containing ground-truth color images, depth maps, and camera poses [S1, unofficial].
    *   `iterations`: Total number of optimization steps [S1, unofficial].
    *   `current_view_opt_iterations`: Scaling factor for view distribution [S1, unofficial].
    *   `pruning_thre`: Threshold for pruning low-opacity primitives [S1, unofficial].
    *   `lambda_dssim`: Weight for the SSIM component of the color loss [S1, unofficial].
    *   `gaussian_model`: Current state of the optimizable primitives [S1, unofficial].
*   **Outputs:**
    *   `losses`: Dictionary containing per-frame loss values and timing metrics [S1, unofficial].
    *   Updated `gaussian_model` parameters [S1, unofficial].

### Data Structures
The Gaussian model maintains optimizable tensors [S1, unofficial]. Key fields include:
*   `xyz`: Primitive positions, shape $(N, 3)$ [S1, unofficial].
*   `features_dc`, `features_rest`: Spherical harmonic coefficients for color, shape $(N, 1, 3)$ and $(N, K, 3)$ [S1, unofficial].
*   `opacity`: Primitive opacities, shape $(N, 1)$ [S1, unofficial].
*   `scaling`: Primitive scale factors, shape $(N, 3)$ [S1, unofficial].
*   `rotation`: Primitive rotations (quaternions), shape $(N, 4)$ [S1, unofficial].
*   `optimizer_state`: Internal state for the Adam optimizer [S1, unofficial].

### Formulas
The total loss is a weighted sum of color, depth, and regularization terms [S1, unofficial]:

$$
L_{total} = L_{color} + L_{depth} + L_{reg}
$$

1.  **Color Loss:** Combines L1 and Structural Similarity (SSIM) [S1, unofficial]:
    $$
    L_{color} = (1 - \lambda_{dssim}) L_1(I_{render}, I_{gt}) + \lambda_{dssim} (1 - SSIM(I_{render}, I_{gt}))
    $$
    Where $I_{render}$ is the rendered image, $I_{gt}$ is the ground-truth image, and $\lambda_{dssim}$ is a hyperparameter [S1, unofficial].

2.  **Depth Loss:** L1 loss on valid pixels [S1, unofficial]:
    $$
    L_{depth} = L_1(D_{render}, D_{gt})
    $$
    Computed only where the mask $M$ is true [S1, unofficial].

3.  **Regularization Loss:** Isotropic scaling regularization [S1, unofficial]:
    $$
    L_{reg} = L_{isotropic}(S)
    $$
    Where $S$ represents the scaling parameters [S1, unofficial].

4.  **Valid Pixel Mask:**
    $$
    M = (D_{gt} > 0) \land (\neg \text{NaN}(D_{render}))
    $$

### Pseudocode
The following Python-like pseudocode implements the optimization loop described in [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import time
import torch

def optimize_submap(keyframes, gaussian_model, iterations, lambda_dssim, pruning_thre):
    start_time = time.time()
    iteration = 0
    losses = {}
    # Precompute view distribution based on keyframes and iterations [S1, unofficial]
    view_distribution = [1.0 / len(keyframes)] * len(keyframes)

    while iteration <= iterations:
        gaussian_model.optimizer.zero_grad()
        keyframe_id = random.choices(range(len(keyframes)), weights=view_distribution, k=1)[0]
        keyframe = keyframes[keyframe_id]

        rendered_color, rendered_depth = gaussian_model.render(keyframe)
        gt_color = keyframe.color
        gt_depth = keyframe.depth

        valid_mask = (gt_depth > 0) & (~torch.isnan(rendered_depth))

        l1_color = torch.mean(torch.abs(rendered_color - gt_color))
        ssim_val = compute_ssim(rendered_color, gt_color) # Standard structural similarity metric [G]
        l_color = (1 - lambda_dssim) * l1_color + lambda_dssim * (1 - ssim_val)

        l_depth = torch.mean(torch.abs(rendered_depth[valid_mask] - gt_depth[valid_mask]))
        l_reg = torch.mean(torch.abs(gaussian_model.scaling))
        l_total = l_color + l_depth + l_reg
        l_total.backward()

        losses[keyframe_id] = {"color": l_color.item(), "depth": l_depth.item(), "total": l_total.item()}

        with torch.no_grad():
            if iteration == iterations // 2 or iteration == iterations:
                valid_gaussians = gaussian_model.opacity.squeeze() >= pruning_thre
                gaussian_model._xyz = gaussian_model._xyz[valid_gaussians]
                gaussian_model._features_dc = gaussian_model._features_dc[valid_gaussians]
                gaussian_model._features_rest = gaussian_model._features_rest[valid_gaussians]
                gaussian_model._opacity = gaussian_model._opacity[valid_gaussians]
                gaussian_model._scaling = gaussian_model._scaling[valid_gaussians]
                gaussian_model._rotation = gaussian_model._rotation[valid_gaussians]

        if iteration < iterations:
            gaussian_model.optimizer.step()
            gaussian_model.optimizer.zero_grad()

        iteration += 1

    total_time = time.time() - start_time
    losses["total_time"] = total_time
    losses["avg_time_per_iter"] = total_time / iterations
    return losses, gaussian_model

def compute_ssim(img1, img2):
    # Standard SSIM computation [G]
    return 1.0
```

### Parameters
*   `lambda_dssim`: Weight for SSIM in color loss. Not given in the sources.
*   `pruning_thre`: Opacity threshold for pruning. Not given in the sources.
*   `iterations`: Total number of optimization steps. Not given in the sources.
*   `current_view_opt_iterations`: Scaling factor for view distribution. Not given in the sources.

### Edge Cases and Pitfalls
*   **NaN Depth:** Rendered depth can be NaN for pixels occluded or outside the field of view. The mask explicitly excludes these from the depth loss [S1, unofficial].
*   **Zero GT Depth:** Pixels with ground-truth depth $\le 0$ are invalid and excluded from loss computation [S1, unofficial].
*   **Pruning Timing:** Pruning occurs only at the midpoint and end of the optimization loop to prevent premature removal of primitives during early training [S1, unofficial].

## Subtopics

### Local Radiance Field Refinement
A variant where the representation is a local radiance field (e.g., a voxel grid) rather than Gaussians [S2]. It initializes with a resolution of $64^3$ [S2]. When the camera reaches the boundary of the current local field, it refines the local radiance fields and camera pose for 600 iterations per frame, then upsamples the resolution to $640^3$ [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of iterations and the number of primitives per submap [S1, unofficial]. The view distribution computation is constant per iteration after precomputation [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of primitives in the current submap [S1, unofficial]. Significantly lower than global optimization as it does not store gradients or states for the entire scene simultaneously [S1, unofficial].
*   **Performance:** In large-scale scenes (e.g., >100m travel), this method achieves competitive PSNR (29.04) and SSIM (0.90) compared to global methods like SCNeRF (20.82 PSNR) [S2].
*   **Strengths:** Scalability to large environments; reduced memory footprint; ability to refine local details incrementally [S1, unofficial].

## Background
The method is implemented in Gaussian-SLAM for simultaneous localization and mapping using 3D Gaussian Splatting [S1, unofficial]. It builds on the principles of differentiable rendering and incremental mapping [S1, unofficial].

## Sources
[S1] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
[S2] Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes, https://doi.org/10.1109/tase.2025.3617654, fetched 2026-10-29
