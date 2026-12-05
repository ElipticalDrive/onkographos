# Submap-based Gaussian SLAM Mapping

Also called: Gaussian-SLAM mapping process, Incremental submap optimization

## Overview
This method manages the incremental construction of a 3D Gaussian Splatting model within a Simultaneous Localization and Mapping (SLAM) framework by partitioning the scene into localized "submaps" [S1, unofficial]. It solves the problem of catastrophic forgetting and computational intractability in long-sequence SLAM by restricting optimization to a local window of keyframes rather than the entire history [S1, unofficial]. It differs from global optimization approaches by isolating updates to recent motion, ensuring that the model adapts to new geometry without destabilizing previously mapped areas [S1, unofficial].

## How it works
The method operates as a loop driven by incoming RGB-D frames and estimated camera poses. It distinguishes between standard mapping steps and "new submap" events, which trigger model resets and re-initialization.

**Inputs and Outputs**
*   **Inputs:** Ground truth color tensor, ground truth depth tensor, estimated camera-to-world pose ($T_{c2w}$), current 3D Gaussian model parameters (position, covariance, opacity, SH coefficients), and configuration parameters (iteration counts, submap frequency).
*   **Outputs:** Updated Gaussian model, optimization statistics (PSNR, loss), and visualization images.

**Data Structures**
*   **Keyframe Dictionary:** A map storing processed frames. Each entry contains:
    *   `color`: Tensor of shape $(H, W, 3)$, normalized to $[0, 1]$, on CUDA.
    *   `depth`: Tensor of shape $(H, W)$, on CUDA.
    *   `render_settings`: Derived from dataset dimensions, intrinsics, and the world-to-camera matrix ($T_{w2c} = T_{c2w}^{-1}$).
*   **Seeding Mask:** A binary mask indicating regions where new Gaussians should be initialized based on depth uncertainty or lack of coverage.

**Algorithm Steps**
1.  **Pose Preparation:** Retrieve the estimated camera-to-world pose $T_{c2w}$ for the current frame. Compute the world-to-camera matrix $T_{w2c} = T_{c2w}^{-1}$ [S1, unofficial].
2.  **Keyframe Construction:** Create a keyframe dictionary entry containing the normalized color tensor, depth tensor, and render settings derived from $T_{w2c}$ and camera intrinsics [S1, unofficial].
3.  **Submap Decision:** Determine if a new submap should be started. This occurs if:
    *   A motion heuristic threshold is exceeded (rotation $> 50^\circ$ or translation $> 0.5$ units relative to the last submap start frame), OR
    *   The current frame ID matches a predefined interval (e.g., every $N$ frames) [S1, unofficial].
4.  **New Submap Initialization (if triggered):**
    *   Save the checkpoint of the current submap.
    *   Reset the Gaussian model to an empty state or a sparse initialization [S1, unofficial].
    *   Set the optimization iteration count to `new_submap_iterations` [S1, unofficial].
5.  **Standard Submap Optimization (if not triggered):**
    *   Set the optimization iteration count to `iterations` [S1, unofficial].
6.  **Seeding and Growth:**
    *   Compute a seeding mask based on the current Gaussian model and the keyframe's depth/color data [S1, unofficial].
    *   Call `seed_new_gaussians` using the ground truth color, depth, intrinsics, camera pose, seeding mask, and a `submap` flag [S1, unofficial].
    *   Integrate the newly seeded points into the Gaussian model.
7.  **Statistical Filtering (Conditional):**
    *   If the dataset is TUM_RGBD or ScanNet AND it is not a new submap, apply statistical outlier filtering to remove noisy Gaussians [S1, unofficial].
8.  **Optimization:**
    *   Call `optimize_submap` using the current frame, all existing keyframes in the submap window, the Gaussian model, and the determined `max_iterations` [S1, unofficial].
9.  **Keyframe Management:**
    *   Append the current frame and its keyframe dictionary to the list of active keyframes [S1, unofficial].
10. **Visualization and Logging:**
    *   Render the current Gaussian model using the keyframe's render settings to generate visualization color and depth images [S1, unofficial].
    *   Calculate the Peak Signal-to-Noise Ratio (PSNR) between the rendered color image and the ground truth color image [S1, unofficial].
    *   Log mapping iteration statistics: frame ID, count of new points, total model size, optimization time, and loss dictionary [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_frame(frame_id, gt_color, gt_depth, estimated_c2w, gaussian_model, config):
    # 1. Pose Preparation
    T_c2w = estimated_c2w
    T_w2c = inverse(T_c2w)
    
    # 2. Keyframe Construction
    color_tensor = normalize_to_01(gt_color).to_cuda()
    depth_tensor = gt_depth.to_cuda()
    render_settings = compute_render_settings(gt_color.shape, intrinsics, T_w2c)
    keyframe = {
        "color": color_tensor,
        "depth": depth_tensor,
        "settings": render_settings
    }
    
    # 3. Submap Decision
    is_new_submap = check_new_submap(frame_id, T_c2w, gaussian_model)
    
    # 4 & 5. Iteration Count Setup
    if is_new_submap:
        max_iterations = config["mapping"]["new_submap_iterations"]
        start_new_submap_process(frame_id, gaussian_model)
    else:
        max_iterations = config["mapping"]["iterations"]
        
    # 6. Seeding and Growth
    seeding_mask = compute_seeding_mask(gaussian_model, keyframe)
    new_points_count = seed_new_gaussians(
        gt_color, gt_depth, intrinsics, T_c2w, seeding_mask, is_new_submap
    )
    gaussian_model.grow(new_points_count)
    
    # 7. Statistical Filtering
    dataset_name = config["data"]["name"]
    if dataset_name in ["TUM_RGBD", "ScanNet"] and not is_new_submap:
        gaussian_model.apply_statistical_outlier_filter()
        
    # 8. Optimization
    optimize_submap(
        current_frame=keyframe,
        all_keyframes=get_active_keyframes(),
        gaussian_model=gaussian_model,
        max_iterations=max_iterations
    )
    
    # 9. Keyframe Management
    append_keyframe(frame_id, keyframe)
    
    # 10. Visualization and Logging
    vis_color, vis_depth = render(gaussian_model, keyframe["settings"])
    psnr = calculate_psnr(vis_color, gt_color)
    log_stats(frame_id, new_points_count, gaussian_model.size(), psnr)
```

**Parameters**
*   `max_iterations`: Integer. If `is_new_submap` is true, use `self.new_submap_iterations`; otherwise, use `self.iterations` [S1, unofficial].
*   `rot_thre`: 50 degrees (motion heuristic threshold) [S1, unofficial].
*   `trans_thre`: 0.5 units (motion heuristic threshold) [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Motion Heuristic Failure:** If the camera moves slowly, the heuristic may not trigger a new submap, potentially leading to accumulation of drift or outdated geometry in the local window [S1, unofficial].
*   **Filtering Timing:** Statistical outlier filtering is disabled for new submaps. Applying it too early in a new submap may remove valid, newly seeded points before they are optimized [S1, unofficial].
*   **Pose Inversion:** Incorrect inversion of $T_{c2w}$ to $T_{w2c}$ will cause rendering artifacts and incorrect seeding [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of keyframes in the current submap window, not the total scene history. Optimization cost is bounded by `max_iterations` and the number of Gaussians in the submap.
*   **Memory Complexity:** Proportional to the number of Gaussians in the active submap. Checkpoints allow discarding older submaps, keeping memory usage bounded.
*   **Strengths:** Enables SLAM on long sequences by preventing memory overflow and catastrophic forgetting. Local optimization is faster than global optimization.
*   **Limitations:** Requires accurate initial pose estimation. Drift in pose estimation can degrade the quality of the submap. The choice of submap frequency or motion thresholds affects the trade-off between reconstruction quality and computational load.

## Background
This method is implemented in the Gaussian-SLAM framework [S1, unofficial]. It adapts the 3D Gaussian Splatting rendering technique to an incremental SLAM pipeline, addressing the challenge of maintaining a consistent 3D representation from a stream of video frames. The submap approach allows the system to handle large-scale environments by processing them in manageable chunks.

## Sources
[S1] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
