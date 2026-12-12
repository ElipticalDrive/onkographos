# Submap-based Gaussian SLAM Mapping

Also called: Gaussian-SLAM mapping process, Incremental submap optimization

## Overview
This method manages the incremental construction of a 3D Gaussian Splatting model within a Simultaneous Localization and Mapping (SLAM) framework by partitioning the scene into localized submaps [S1, unofficial]. It distinguishes between standard mapping steps and new submap events, which trigger model resets and re-initialization [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Ground truth color tensor, ground truth depth tensor, estimated camera-to-world pose ($T_{c2w}$), current 3D Gaussian model parameters, and configuration parameters [S1, unofficial].
*   **Outputs:** Updated Gaussian model, optimization statistics (PSNR, loss), and visualization images [S1, unofficial].

**Data Structures**
*   **Keyframe Dictionary:** A map storing processed frames. Each entry contains:
    *   `color`: Tensor normalized to $[0, 1]$ and moved to CUDA.
    *   `depth`: Tensor moved to CUDA.
    *   `render_settings`: Derived from dataset dimensions, camera intrinsics, and the world-to-camera matrix ($T_{w2c} = T_{c2w}^{-1}$) [S1, unofficial].
*   **Seeding Mask:** A binary mask indicating regions where new Gaussians should be initialized based on the current Gaussian model and the keyframe [S1, unofficial].

**Algorithm Steps**
1.  **Pose Preparation:** Retrieve the estimated camera-to-world pose $T_{c2w}$ for the current frame. Compute the world-to-camera matrix $T_{w2c} = T_{c2w}^{-1}$ [S1, unofficial].
2.  **Keyframe Construction:** Create a keyframe dictionary entry containing the normalized color tensor, depth tensor, and render settings derived from $T_{w2c}$ and camera intrinsics [S1, unofficial].
3.  **Submap Decision:** Determine if a new submap should be started. This occurs if a motion heuristic threshold is exceeded (rotation $> 50^\circ$ or translation $> 0.5$ units relative to the last submap start frame), or if the current frame ID matches a predefined interval (e.g., every $N$ frames) [S1, unofficial].
4.  **New Submap Initialization (if triggered):** Save the checkpoint of the current submap, reset the Gaussian model, and set the optimization iteration count to `new_submap_iterations` [S1, unofficial].
5.  **Standard Submap Optimization (if not triggered):** Set the optimization iteration count to `iterations` [S1, unofficial].
6.  **Seeding and Growth:** Compute a seeding mask based on the current Gaussian model and the keyframe. Call `seed_new_gaussians` using the ground truth color, depth, intrinsics, camera pose, seeding mask, and a submap flag. Integrate the newly seeded points into the Gaussian model, returning the number of added points [S1, unofficial].
7.  **Statistical Filtering (Conditional):** If the dataset is TUM_RGBD or ScanNet AND it is not a new submap, apply statistical outlier filtering to remove noisy Gaussians [S1, unofficial].
8.  **Optimization:** Call `optimize_submap` using the current frame, all existing keyframes in the submap window, the Gaussian model, and the determined `max_iterations` [S1, unofficial].
9.  **Keyframe Management:** Append the current frame and its keyframe dictionary to the list of active keyframes [S1, unofficial].
10. **Visualization and Logging:** Render the current Gaussian model using the keyframe's render settings to generate visualization color and depth images. Calculate the Peak Signal-to-Noise Ratio (PSNR) between the rendered color image and the ground truth color image. Log mapping iteration statistics including frame ID, new points count, model size, optimization time per iteration, and loss dictionary [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_frame(frame_id, gt_color, gt_depth, estimated_c2w, gaussian_model, config, intrinsics, keyframes, new_submap_frame_ids, last_submap_c2w):
    # 1. Pose Preparation
    T_c2w = estimated_c2w
    T_w2c = T_c2w.inverse()  # Standard matrix inversion [G]
    
    # 2. Keyframe Construction
    color_tensor = (gt_color.float() / 255.0).to('cuda')  # Normalize to [0,1] and move to CUDA [G]
    depth_tensor = gt_depth.to('cuda')  # Move to CUDA [G]
    render_settings = {"dims": gt_color.shape, "intrinsics": intrinsics, "w2c": T_w2c}
    keyframe = {"color": color_tensor, "depth": depth_tensor, "settings": render_settings}
    
    # 3. Submap Decision
    rot_diff = angle_between_rotations(T_c2w.rotation(), last_submap_c2w.rotation())  # Not given in the sources. [G]
    trans_diff = distance(T_c2w.translation(), last_submap_c2w.translation())  # Not given in the sources. [G]
    is_new_submap = (rot_diff > 50.0 or trans_diff > 0.5) or (frame_id in new_submap_frame_ids)
    
    # 4 & 5. Iteration Count Setup
    if is_new_submap:
        max_iterations = config["mapping"]["new_submap_iterations"]
        save_checkpoint(gaussian_model)  # Not given in the sources. [G]
        gaussian_model.reset()
    else:
        max_iterations = config["mapping"]["iterations"]
        
    # 6. Seeding and Growth
    seeding_mask = gaussian_model.compute_seeding_mask(keyframe)  # Not given in the sources. [G]
    new_points_count = gaussian_model.seed_new_gaussians(
        gt_color, gt_depth, intrinsics, T_c2w, seeding_mask, is_new_submap
    )  # Not given in the sources. [G]
    gaussian_model.integrate(new_points_count)  # Not given in the sources. [G]
    
    # 7. Statistical Filtering
    dataset_name = config["data"]["name"]
    if dataset_name in ["TUM_RGBD", "ScanNet"] and not is_new_submap:
        gaussian_model.apply_statistical_outlier_filter()  # Not given in the sources. [G]
        
    # 8. Optimization
    optimize_submap(
        current_frame=keyframe,
        all_keyframes=keyframes,
        gaussian_model=gaussian_model,
        max_iterations=max_iterations
    )  # Not given in the sources. [G]
    
    # 9. Keyframe Management
    keyframes.append({"id": frame_id, "data": keyframe})
    
    # 10. Visualization and Logging
    vis_color, vis_depth = gaussian_model.rasterize(render_settings)  # Not given in the sources. [G]
    mse_loss = torch.mean((vis_color - gt_color) ** 2)
    psnr = 10.0 * torch.log10(1.0 / mse_loss)  # Standard PSNR formula [G]
    log_mapping_stats(frame_id, new_points_count, gaussian_model.size(), psnr)  # Not given in the sources. [G]
```

**Parameters**
*   `max_iterations`: Integer. If `is_new_submap` is true, use `self.new_submap_iterations`; otherwise, use `self.iterations` [S1, unofficial].
*   `rot_thre`: 50 degrees (motion heuristic threshold) [S1, unofficial].
*   `trans_thre`: 0.5 units (motion heuristic threshold) [S1, unofficial].
*   `new_submap_every`: Interval for fixed-interval submap triggers. Not given in the sources.

**Edge Cases and Pitfalls**
*   **Filtering Timing:** Statistical outlier filtering is disabled for new submaps. Applying it too early in a new submap may remove valid, newly seeded points before they are optimized [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Optimization cost is bounded by `max_iterations` and the number of Gaussians in the submap [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of Gaussians in the active submap. Checkpoints allow discarding older submaps, keeping memory usage bounded [S1, unofficial].
*   **Strengths:** Enables incremental mapping by restricting optimization to a local window of keyframes [S1, unofficial].
*   **Limitations:** Requires accurate pose estimation for correct seeding and rendering. The choice of submap frequency or motion thresholds affects the trade-off between reconstruction quality and computational load [S1, unofficial].

## Background
This method is implemented in the Gaussian-SLAM framework [S1, unofficial]. It adapts the 3D Gaussian Splatting rendering technique to an incremental SLAM pipeline [S1, unofficial].

## Sources
[S1] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
