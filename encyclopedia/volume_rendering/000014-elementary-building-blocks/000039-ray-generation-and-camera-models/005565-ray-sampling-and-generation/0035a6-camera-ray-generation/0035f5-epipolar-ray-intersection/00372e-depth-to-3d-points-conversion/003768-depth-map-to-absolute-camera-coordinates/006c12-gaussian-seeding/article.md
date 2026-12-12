# Gaussian Seeding

Also called: Gaussian Seeding and Sampling, New Gaussian Seeding

## Overview
Gaussian Seeding initializes the 3D Gaussian primitives for a SLAM or reconstruction system by sampling points from a ground truth depth map and camera pose [S1, unofficial]. It solves the problem of establishing an initial point cloud representation that balances uniform spatial coverage with high-frequency detail preservation [S1, unofficial]. It differs from simple uniform sampling by incorporating gradient-based pixel selection and handles submap initialization logic to manage memory constraints during incremental mapping [S1, unofficial].

## How it works
**Inputs:**
- `gt_color`: Ground truth color image [S1, unofficial].
- `gt_depth`: Ground truth depth map [S1, unofficial].
- `intrinsics`: Camera intrinsic matrix [S1, unofficial].
- `c2w`: Estimated camera-to-world transformation matrix [S1, unofficial].
- `seeding_mask`: Boolean mask indicating valid pixels for seeding [S1, unofficial].
- `is_new_submap`: Boolean flag indicating if a new submap is being initialized [S1, unofficial].
- `new_submap_points_num`: Target number of points for a new submap [S1, unofficial].
- `new_submap_gradient_points_num`: Number of gradient-based points for a new submap [S1, unofficial].
- `new_frame_sample_size`: Target number of points for a new frame (if not new submap) [S1, unofficial].

**Outputs:**
- `points`: A tensor of 3D coordinates in world space, cast to `float32` [S1, unofficial].

**Data Structures:**
- `pts`: 3D point cloud tensor of shape $(H \times W, 3)$, where $N$ is the number of valid pixels [S1, unofficial].
- `valid_ids`: 1D tensor of flat indices corresponding to pixels where `seeding_mask` is true and depth is valid [S1, unofficial].
- `sample_ids`: 1D tensor of selected indices to generate the final Gaussian set [S1, unofficial].

**Steps:**

1.  **Point Cloud Creation**: Convert the ground truth depth map to 3D points in world coordinates using camera intrinsics and the estimated camera-to-world matrix [S1, unofficial]. The depth is scaled by a factor of $1.005$ to account for sensor bias or offset [S1, unofficial]. Let $pts$ be the resulting tensor of shape $(H \times W, 3)$ [S1, unofficial].
2.  **Masking**: Flatten the ground truth depth and create a boolean mask `non_zero_depth_mask` where $depth > 0$ [S1, unofficial]. This filters out invalid depth values (e.g., infinity or zero) [S1, unofficial].
3.  **Valid ID Identification**: Identify `valid_ids` as the flat indices of non-zero elements in `seeding_mask` [S1, unofficial]. These are the candidate pixels for seeding [S1, unofficial].
4.  **Sampling Strategy Selection**:
    -   **Case A: New Submap (`is_new_submap` is True)**: If `new_submap_points_num` < 0, select all indices from `pts.shape[0]` [S1, unofficial]. Otherwise, sample `new_submap_points_num` unique indices from the total pixel count without replacement [S1, unofficial]. Let this set be `uniform_ids`. Sample `new_submap_gradient_points_num` pixel indices based on the image gradient magnitude of `gt_color` [S1, unofficial]. Let this set be `gradient_ids`. Concatenate `uniform_ids` and `gradient_ids` [S1, unofficial]. Combine with `valid_ids` and take the unique values to form the final `sample_ids` [S1, unofficial].
    -   **Case B: New Frame / Existing Submap (`is_new_submap` is False)**: If `new_frame_sample_size` < 0 or the number of `valid_ids` is less than `new_frame_sample_size`, use all `valid_ids` [S1, unofficial]. Otherwise, randomly sample `new_frame_sample_size` unique indices from `valid_ids` without replacement [S1, unofficial]. Set `sample_ids` to these selected indices [S1, unofficial].
5.  **Filtering**: Filter `sample_ids` to ensure they correspond only to pixels where `non_zero_depth_mask` is true [S1, unofficial]. This ensures no NaN or invalid coordinates are included [S1, unofficial].
6.  **Output**: Return the 3D points $pts[sample\_ids]$, cast to `float32` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_seeding(gt_color, gt_depth, intrinsics, c2w, seeding_mask, 
                     is_new_submap, new_submap_points_num, 
                     new_submap_gradient_points_num, new_frame_sample_size):
    # Step 1: Create point cloud from ground truth
    # Depth is scaled by 1.005
    pts = create_point_cloud(gt_color, 1.005 * gt_depth, intrinsics, c2w)
    
    # Step 2: Flatten depth and create mask for valid depths
    flat_gt_depth = gt_depth.flatten()
    non_zero_depth_mask = flat_gt_depth > 0
    
    # Step 3: Get valid IDs from seeding mask
    valid_ids = flat_nonzero(seeding_mask.flatten())
    
    sample_ids = None
    
    if is_new_submap:
        # Step 4A: New Submap Logic
        # Uniform sampling
        if new_submap_points_num < 0:
            uniform_ids = arange(pts.shape[0])
        else:
            uniform_ids = random_sample_without_replacement(pts.shape[0], new_submap_points_num)
            
        # Gradient sampling
        gradient_ids = sample_pixels_based_on_gradient(gt_color, new_submap_gradient_points_num)
        
        # Combine and unique
        combined_ids = concatenate([uniform_ids, gradient_ids, valid_ids])
        sample_ids = unique(combined_ids)
    else:
        # Step 4B: New Frame / Existing Submap Logic
        num_valid = len(valid_ids)
        if new_frame_sample_size < 0 or num_valid < new_frame_sample_size:
            sample_ids = valid_ids
        else:
            # Sample from valid_ids without replacement
            perm = random_sample_without_replacement(num_valid, new_frame_sample_size)
            sample_ids = valid_ids[perm]
            
    # Step 5: Filter by non-zero depth mask
    valid_depth_mask = non_zero_depth_mask[sample_ids]
    final_ids = sample_ids[valid_depth_mask]
    
    # Step 6: Return points
    return pts[final_ids].astype('float32')

def create_point_cloud(color, depth, intrinsics, c2w):
    # Standard back-projection: pixel coords -> camera frame -> world frame
    h, w = depth.shape
    u, v = meshgrid(arange(w), arange(h))
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    x_cam = (u - cx) * depth / fx
    y_cam = (v - cy) * depth / fy
    z_cam = depth
    pts_cam = stack([x_cam, y_cam, z_cam], axis=-1)
    # Apply camera-to-world transform (assuming 4x4 matrix)
    pts_world = (c2w[:3, :3] @ pts_cam.reshape(-1, 3).T).T + c2w[:3, 3]
    return pts_world.reshape(h, w, 3)

def sample_pixels_based_on_gradient(color, num_points):
    # Compute gradient magnitude (Sobel or simple difference)
    grad_x = abs(color[:, 1:] - color[:, :-1])
    grad_y = abs(color[1:, :] - color[:-1, :])
    grad_mag = mean(grad_x, axis=-1) + mean(grad_y, axis=-1)
    # Pad to match original size
    grad_mag = pad(grad_mag, ((0, 1), (0, 1)), mode='edge')
    # Normalize to probabilities
    prob = grad_mag / (sum(grad_mag) + 1e-8)
    # Sample indices
    indices = random_choice(prob.flatten(), size=num_points, replace=False)
    return indices
```

**Parameters:**
- `1.005`: Depth scaling factor [S1, unofficial].
- `new_submap_points_num`: Controls uniform sampling density for new submaps. Negative values imply "all points" [S1, unofficial].
- `new_submap_gradient_points_num`: Number of high-detail points sampled via gradient [S1, unofficial].
- `new_frame_sample_size`: Controls sampling density for incremental frames [S1, unofficial].

**Edge Cases:**
- If `valid_ids` is empty, the output is an empty tensor [S1, unofficial].
- If `sample_ids` contains indices where depth is zero or invalid, they are removed in Step 5 [S1, unofficial].
- Precision: Output is explicitly cast to `float32` [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Dominated by the point cloud creation ($O(H \times W)$) and sorting/unique operations on indices ($O(N \log N)$ where $N$ is the number of selected pixels) [G]. Gradient sampling adds overhead proportional to image size [G].
- **Memory Complexity**: $O(H \times W)$ for storing the full point cloud before sampling [G].
- **Strengths**: Combines global coverage (uniform) with local detail (gradient), ensuring robust initialization for SLAM systems [G].
- **Limitations**: Relies on accurate ground truth depth and camera pose. If `c2w` is poor, the seeded Gaussians will be misaligned [G].

## Background
Gaussian Seeding is a method used in Gaussian Splatting-based SLAM systems, specifically referenced in the context of the Gaussian-SLAM project [S1, unofficial]. It serves as the initialization step for creating the 3D Gaussian representation from monocular or stereo depth inputs [S1, unofficial].

## Sources
[S1] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
