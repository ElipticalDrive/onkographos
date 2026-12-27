# Submap Optimization

Also called: Gaussian refinement loop

## Overview
Submap optimization is an iterative training procedure for differentiable Gaussian splatting used in SLAM systems, designed to refine the scene representation and camera poses by processing keyframes in a sliding or incremental window [S1, unofficial]. It distinguishes itself from global NeRF training loops by maintaining a localized set of optimizable Gaussians, applying pruning heuristics at specific intervals, and combining color, depth, and isotropic scaling regularization losses [S1, unofficial].

## How it works
**Inputs:**
- `iterations`: Total number of optimization steps [S1, unofficial].
- `current_view_opt_iterations`: Parameter used to compute frame-specific iteration counts [S1, unofficial].
- `keyframes`: List of available keyframe data (color, depth, camera pose) [S1, unofficial].
- `gaussian_model`: The current set of 3D Gaussians with parameters (`xyz`, `f_dc`, `f_rest`, `opacity`, `scaling`, `rotation`) [S1, unofficial].
- `optimizer`: The optimization state (e.g., Adam) for the Gaussian parameters [S1, unofficial].
- `pruning_thre`: Opacity threshold for pruning Gaussians [S1, unofficial].
- `lambda_dssim`: Weight for the SSIM component of the color loss [S1, unofficial].

**Outputs:**
- `losses`: Dictionary containing loss values per frame ID, total optimization time, and average time per iteration [S1, unofficial].
- Updated `gaussian_model` with refined parameters [S1, unofficial].

**Data Structures:**
- `losses`: Dictionary mapping `frame_id` (int) to `loss_value` (float) [S1, unofficial].
- `gaussian_model`: Contains tensors for `xyz` (N, 3), `f_dc` (N, 3, 1), `f_rest` (N, K, 3, 1), `opacity` (N, 1), `scaling` (N, 3), `rotation` (N, 4) [S1, unofficial].
- `optimizer`: Standard optimizer state storing momentum/variance for each parameter group [G].

**Steps:**

1.  **Initialization**:
    - Set `iteration = 0` and initialize `losses` dictionary as empty [S1, unofficial].

2.  **Iteration Loop**:
    - While `iteration <= iterations`:
        a.  **Zero Gradients**: Clear gradients in the Gaussian model optimizer [S1, unofficial].
        b.  **View Selection**:
            - Calculate `current_frame_iterations = current_view_opt_iterations * iterations` [S1, unofficial].
            - Compute view distribution probabilities using `compute_opt_views_distribution` based on the number of keyframes, total iterations, and current frame iterations [S1, unofficial].
            - Randomly select a `keyframe_id` from `keyframes` based on the distribution [S1, unofficial].
        c.  **Data Retrieval**:
            - Retrieve `frame_id` and `keyframe_data` (ground truth color $I_{gt}$, ground truth depth $D_{gt}$, camera pose) [S1, unofficial].
        d.  **Rendering**:
            - Render the `gaussian_model` using the keyframe's camera pose and settings [S1, unofficial].
            - Obtain rendered color $I_{render}$ and rendered depth $D_{render}$ [S1, unofficial].
        e.  **Masking**:
            - Create a boolean mask `valid_mask` where:
              $$ D_{gt} > 0 \quad \text{AND} \quad D_{render} \neq \text{NaN} $$
            - Squeeze depth dimensions to ensure shape compatibility [S1, unofficial].
        f.  **Loss Calculation**:
            - **Color Loss**:
              $$ L_{color} = (1 - \lambda_{dssim}) L_1(I_{render}, I_{gt}) + \lambda_{dssim} (1 - SSIM(I_{render}, I_{gt})) $$
              where $L_1$ is the L1 norm and $SSIM$ is the Structural Similarity Index [S1, unofficial].
            - **Depth Loss**:
              $$ L_{depth} = L_1(D_{render}, D_{gt}) $$
              Computed only on pixels where `valid_mask` is true [S1, unofficial].
            - **Regularization Loss**:
              $$ L_{reg} = L_{isotropic}(S) $$
              where $S$ is the scaling parameter tensor [S1, unofficial].
            - **Total Loss**:
              $$ L_{total} = L_{color} + L_{depth} + L_{reg} $$
              Backpropagate the total loss [S1, unofficial].
        g.  **Logging**:
            - Store $L_{color}$, $L_{depth}$, and $L_{total}$ as Python floats in `losses` keyed by `frame_id` [S1, unofficial].
        h.  **Pruning (Conditional)**:
            - Enter a no-gradient context (`torch.no_grad()`) [S1, unofficial].
            - If `iteration == iterations // 2` OR `iteration == iterations`:
                - Prune Gaussians where `opacity < pruning_thre` [S1, unofficial].
        i.  **Optimization Step**:
            - If `iteration < iterations`:
                - Perform an optimizer step [S1, unofficial].
                - Zero gradients again [S1, unofficial].
        j.  **Increment**:
            - `iteration += 1` [S1, unofficial].

3.  **Finalization**:
    - Calculate total optimization time and average time per iteration [S1, unofficial].
    - Add these to the `losses` dictionary and return it [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
import time

def optimize_submap(gaussian_model, optimizer, keyframes, iterations, 
                    current_view_opt_iterations, pruning_thre, lambda_dssim):
    iteration = 0
    losses = {}
    start_time = time.time()
    
    while iteration <= iterations:
        # Zero gradients
        optimizer.zero_grad()
        
        # Select view
        current_frame_iterations = current_view_opt_iterations * iterations
        # Compute view distribution probabilities based on keyframes, iterations, and current_frame_iterations [G]
        view_probs = np.ones(len(keyframes)) / len(keyframes)
        keyframe_id = np.random.choice(len(keyframes), p=view_probs)
        frame_id, keyframe_data = keyframe_id, keyframes[keyframe_id]
        
        # Render
        I_render, D_render = gaussian_model.render(keyframe_data.pose)
        I_gt, D_gt = keyframe_data.color, keyframe_data.depth
        
        # Masking
        valid_mask = (D_gt > 0) & (~torch.isnan(D_render))
        D_render = D_render.squeeze()
        D_gt = D_gt.squeeze()
        
        # Losses
        L_color = (1 - lambda_dssim) * torch.nn.functional.l1_loss(I_render, I_gt) + \
                  lambda_dssim * (1 - # Compute SSIM metric [G])
        L_depth = torch.nn.functional.l1_loss(D_render[valid_mask], D_gt[valid_mask])
        L_reg = # Compute isotropic scaling regularization [G]
        L_total = L_color + L_depth + L_reg
        
        # Log
        losses[frame_id] = {
            'color': L_color.item(),
            'depth': L_depth.item(),
            'total': L_total.item()
        }
        
        # Backpropagate
        L_total.backward()
        
        # Pruning at specific iterations
        if iteration == iterations // 2 or iteration == iterations:
            with torch.no_grad():
                prune_mask = gaussian_model.opacity.squeeze() < pruning_thre
                # Prune Gaussians with opacity below threshold [G]
        
        # Step
        if iteration < iterations:
            optimizer.step()
            optimizer.zero_grad()
            
        iteration += 1
        
    # Timing
    total_time = time.time() - start_time
    avg_time = total_time / iterations
    losses['total_time'] = total_time
    losses['avg_time_per_iteration'] = avg_time
    
    return losses
```

**Parameters:**
- `lambda_dssim`: Weight for the SSIM component of the color loss. Not given in the sources.
- `pruning_thre`: Opacity threshold for pruning Gaussians. Not given in the sources.
- `current_view_opt_iterations`: Parameter used to compute `current_frame_iterations`. Not given in the sources.

**Edge Cases and Pitfalls:**
- **NaN Depth**: Rendered depth can be NaN for occluded or unobserved regions; the mask must explicitly exclude these to prevent gradient issues [S1, unofficial].
- **Pruning Timing**: Pruning occurs only at half and final iterations to avoid destabilizing the optimization process prematurely [S1, unofficial].
- **Optimizer State Consistency**: When Gaussians are pruned, the optimizer's internal state must be correctly aligned with the remaining parameter tensors; failure to do so leads to incorrect updates [G].

## Subtopics

### Local Radiance Field Refinement
A variant where the scene is represented by local radiance fields (e.g., $64^3$ resolution) rather than global Gaussians [S2]. When the camera reaches the boundary of the current local field, refine the current local radiance fields and camera pose for 600 iterations per frame [S2]. Upsample the resolution of the refined local radiance fields to $640^3$ [S2].

## Operating characteristics
- **Performance**: In large-scale scenes (e.g., 100m+ travel), this method achieves competitive PSNR (29.04) and SSIM (0.90) compared to global NeRF variants, with lower memory footprint [S2].
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.
- **When to Use**: Not given in the sources.
- **When Not to Use**: Not given in the sources.

## Background
The method is implemented in Gaussian-SLAM, an extension of 3D Gaussian Splatting to simultaneous localization and mapping [S1, unofficial]. The Local Radiance Field Refinement variant originates from work on incremental joint learning of depth, pose, and implicit scene representation [S2].

## Sources
[S1] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
[S2] Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes, https://doi.org/10.1109/tase.2025.3617654, fetched 2026-10-29
