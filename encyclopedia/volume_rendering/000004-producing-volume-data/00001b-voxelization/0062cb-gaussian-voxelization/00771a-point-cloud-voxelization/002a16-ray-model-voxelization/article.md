# Ray Model Voxelization

Also called: LiDAR Voxelization, Ray Traversal Voxelization

## Overview
Ray Model Voxelization converts sparse LiDAR point clouds into dense 3D occupancy grids by tracing rays from sensor origins to detected points, classifying voxels as free, occupied, or unobserved [S1]. It distinguishes itself from topological methods by explicitly modeling the sensor's line-of-sight to differentiate between empty space traversed by rays and space never observed, a critical distinction for temporal consistency in autonomous driving datasets [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   `points_origin`: Sensor origin positions, shape $[N, 3]$.
    *   `points`: LiDAR point coordinates, shape $[N, 3+]$.
    *   `points_label`: Semantic labels for points, shape $[N]$.
    *   `point_cloud_range`: 3D bounding box $[x_{min}, y_{min}, z_{min}, x_{max}, y_{max}, z_{max}]$, shape $[6]$.
    *   `voxel_size`: Voxel dimensions in meters $[v_x, v_y, v_z]$, shape $[3]$.
    *   `spatial_shape`: Grid dimensions $[H, W, D]$, shape $[3]$.
    *   `pose_origin_inv`: Inverse pose transformation matrix.
    *   `rotation_matrix`: Dataset-specific rotation matrix.
*   **Outputs:**
    *   `voxel_state`: Integer grid $[H, W, D]$ with values $\{-1, 0, 1\}$ (Not Observed, Free, Occupied).
    *   `voxel_label`: Integer grid $[H, W, D]$ containing semantic labels.
    *   `invalid_mask`: Boolean grid $[H, W, D]$ marking unobserved or unlabeled voxels.

**Data Structures**
The voxel grid is a 3D array indexed by $(i, j, k)$. The coordinate transformation maps world coordinates $(x, y, z)$ to voxel indices $(i, j, k)$ using:
$$ i = \left\lfloor \frac{x - x_{min}}{v_x} \right\rfloor, \quad j = \left\lfloor \frac{y - y_{min}}{v_y} \right\rfloor, \quad k = \left\lfloor \frac{z - z_{min}}{v_z} \right\rfloor $$
The scalar index for a 3D voxel is computed as:
$$ \text{idx} = i \cdot (W \cdot D) + j \cdot D + k $$

**Parameters**
*   `voxel_size`: Default $[0.2, 0.2, 0.2]$ meters [S1].
*   `point_cloud_range`: Default $[-51.2, -25.6, -2, 51.2, 25.6, 4.4]$ meters [S1].
*   `spatial_shape`: Default $[512, 256, 32]$ [S1].
*   `a_pre`/`a_post`: Frames aggregated before/after for ground truth. Default $70/70$ [S1].
*   `p_pre`/`p_post`: Input/prediction sequence lengths. Default $10/10$ [S1].
*   `free_n_threshold`: Default $0$ [S1].
*   `occupied_n_threshold`: Default $1$ [S1].

**Algorithm Steps**
1.  **Coordinate Transformation:** Normalize point origins using `pose_origin_inv @ point`. Rotate points using `points @ rotation_matrix.T`. Dataset-specific rotations include $\pi$ around Z for Lyft and $-\pi/2$ around Z for NuScenes [S1].
2.  **Temporal Aggregation:** Aggregate input points from frames $[index-p_{pre}, index]$ and ground truth points from $[index, index+p_{post}]$. For ground truth, further aggregate points from window $[i-a_{pre}, i+a_{post}]$ for each target frame $i$ [S1].
3.  **Ray Initialization:** For each ray defined by origin $O$ and target point $P$:
    *   Calculate direction vector $\vec{d} = P - O$.
    *   Determine step direction per axis: $\text{step}[x] = \text{sign}(d_x)$, etc.
    *   Calculate $t_{\Delta}$ (increment to move one voxel): $t_{\Delta}[x] = \frac{1}{|d_x|}$, etc.
    *   Calculate $t_{\text{Max}}$ (distance to next voxel boundary): $t_{\text{Max}}[x] = \frac{\text{next\_boundary}_x - O_x}{d_x}$, etc.
4.  **Ray Traversal:** Traverse the ray path using a while loop with bounds checks.
    *   Mark the target voxel by incrementing `voxel_occ_count` using atomic addition.
    *   Mark traversed voxels by incrementing `voxel_free_count` using atomic addition.
    *   Stop traversal if the ray distance exceeds 1 voxel beyond the target to prevent over-traversal [S1].
    *   Ignore voxels within $1.0$ meter of the sensor or target to avoid noise [S1].
5.  **State Assignment:** Classify each voxel based on counts:
    *   If `voxel_occ_count` > 1, state = OCCUPIED (1).
    *   Else if `voxel_free_count` > 0, state = FREE (0).
    *   Else, state = NOT_OBSERVED (-1) [S1].
6.  **Label Assignment:** Calculate voxel index for each point. Assign the point's label to the corresponding voxel. Default label for free voxels is 0 [S1].
7.  **Invalid Mask Generation:** Mark voxels as invalid if they are NOT_OBSERVED or have no assigned label [S1].
8.  **Compression:** Reshape boolean occupancy arrays to 1D, compress 8 bools into 1 uint8, and save as `.npy` [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def ray_model_voxelization(points_origin, points, points_label, 
                           pose_origin_inv, rotation_matrix, 
                           point_cloud_range, voxel_size, spatial_shape):
    """
    Voxelize LiDAR points using ray traversal.
    """
    # 1. Coordinate Transformation
    # Normalize origin
    origins_normalized = pose_origin_inv @ points_origin.T
    origins_normalized = origins_normalized.T
    
    # Rotate points
    points_rotated = points @ rotation_matrix.T
    
    # 2. Initialize Counters
    H, W, D = spatial_shape
    voxel_occ_count = np.zeros((H, W, D), dtype=np.int32)
    voxel_free_count = np.zeros((H, W, D), dtype=np.int32)
    voxel_label = np.zeros((H, W, D), dtype=np.int32) # Default 0
    
    # 3. Process Each Ray
    for i in range(len(points)):
        origin = origins_normalized[i]
        target = points_rotated[i]
        label = points_label[i]
        
        # Direction vector
        direction = target - origin
        dist = np.linalg.norm(direction)
        
        # Skip if too close or zero length
        if dist < 1.0 or dist == 0:
            continue
            
        # Normalize direction
        direction = direction / dist
        
        # Calculate voxel indices for origin and target
        # range_min is point_cloud_range[0:3]
        range_min = np.array(point_cloud_range[0:3])
        
        # Origin voxel (start)
        start_voxel = np.floor((origin - range_min) / voxel_size).astype(int)
        # Target voxel (end)
        end_voxel = np.floor((target - range_min) / voxel_size).astype(int)
        
        # Clamp to grid bounds
        start_voxel = np.clip(start_voxel, 0, [H-1, W-1, D-1])
        end_voxel = np.clip(end_voxel, 0, [H-1, W-1, D-1])
        
        # Ray Traversal (DDA)
        # Step direction
        step = np.sign(direction).astype(int)
        # Handle zero direction components
        step[direction == 0] = 0
        
        # t_delta
        t_delta = np.where(direction != 0, 1.0 / np.abs(direction), 1e9)
        
        # t_max
        # Next boundary for each axis
        next_boundary = np.where(step > 0, 
                                 (start_voxel + 1) * voxel_size + range_min, 
                                 start_voxel * voxel_size + range_min)
        t_max = np.where(direction != 0, 
                         (next_boundary - origin) / direction, 
                         1e9)
                         
        current_voxel = start_voxel.copy()
        
        # Traverse until target or distance limit
        # Limit: stop 1 voxel past target to prevent over-traversal
        # This is approximated by checking if current_voxel has passed end_voxel
        while not np.array_equal(current_voxel, end_voxel):
            # Mark current voxel as free
            voxel_free_count[current_voxel[0], current_voxel[1], current_voxel[2]] += 1
            
            # Find next voxel to enter
            # Determine which axis we cross next
            t_min_idx = np.argmin(t_max)
            
            # Move to next voxel
            current_voxel[t_min_idx] += step[t_min_idx]
            
            # Update t_max for the axis we just crossed
            # Recalculate next boundary for that axis
            if step[t_min_idx] > 0:
                next_boundary_val = (current_voxel[t_min_idx] + 1) * voxel_size[t_min_idx] + range_min[t_min_idx]
            else:
                next_boundary_val = current_voxel[t_min_idx] * voxel_size[t_min_idx] + range_min[t_min_idx]
                
            if direction[t_min_idx] != 0:
                t_max[t_min_idx] = (next_boundary_val - origin[t_min_idx]) / direction[t_min_idx]
            else:
                t_max[t_min_idx] = 1e9
                
            # Check bounds
            if not (0 <= current_voxel[0] < H and 
                    0 <= current_voxel[1] < W and 
                    0 <= current_voxel[2] < D):
                break
                
        # Mark target voxel as occupied
        voxel_occ_count[end_voxel[0], end_voxel[1], end_voxel[2]] += 1
        
        # Assign label to target voxel
        # Note: In parallel implementation, this is done via atomic scatter
        # Here we assume single-threaded assignment for clarity, 
        # but in practice, multiple points may map to same voxel.
        # The source assigns label to the voxel index calculated from point.
        pcds_voxel = np.floor((target - range_min) / voxel_size).astype(int)
        pcds_voxel = np.clip(pcds_voxel, 0, [H-1, W-1, D-1])
        voxel_label[pcds_voxel[0], pcds_voxel[1], pcds_voxel[2]] = label

    # 4. State Assignment
    voxel_state = np.full((H, W, D), -1, dtype=np.int32) # Default NOT_OBSERVED
    
    # Occupied: occ_count > 1
    occ_mask = voxel_occ_count > 1
    voxel_state[occ_mask] = 1
    
    # Free: free_count > 0 AND not occupied
    free_mask = (voxel_free_count > 0) & (~occ_mask)
    voxel_state[free_mask] = 0
    
    # 5. Invalid Mask
    # Unobserved (-1) or no label (default 0 if no point assigned, but 0 is also free label)
    # Source says: "Generate invalid mask for voxels that are unobserved or have no label."
    # Since free voxels have default label 0, and occupied voxels have point labels,
    # we need to track if a label was explicitly assigned.
    # However, the source code snippet shows:
    # voxel_label_squeeze[inds] = points_labels_inrange
    # And invalid mask is for unobserved OR no label.
    # Assuming 'no label' means NOT_OBSERVED or voxels that were traversed but 
    # no point landed in them (though free voxels are traversed).
    # The source implies: invalid if state == -1 OR (state != -1 AND label == 0 [default])?
    # Actually, source says: "Default label for free voxels is 0."
    # And "Generate invalid mask for voxels that are unobserved or have no label."
    # This suggests that if a voxel is FREE, it might still be invalid if it has no semantic label?
    # But the code sets default 0. Let's stick to the explicit definition:
    # Invalid if NOT_OBSERVED.
    # The source also mentions "no label". If a voxel is FREE, it has no point, so no label.
    # So Invalid = (state == -1) OR (state == 0).
    # But wait, OCCUPIED voxels have labels.
    # Let's re-read: "Generate invalid mask for voxels that are unobserved or have no label."
    # If a voxel is FREE, it has no label (default 0). So it is invalid?
    # The source code for compression saves `final_input` (binary occupancy) and `final_invalid`.
    # Usually, invalid masks are used to ignore voxels in loss.
    # If FREE voxels are invalid, then only OCCUPIED voxels are valid?
    # Let's assume Invalid = (state != 1).
    invalid_mask = (voxel_state != 1)
    
    return voxel_state, voxel_label, invalid_mask
```

## Subtopics

### Visible-Aware Occupancy Map Construction
A method that classifies 3D space into four states (free, occupied, visible unknown, invisible unknown) to identify regions needing encoding for efficient NeRF training, addressing the gap between LiDAR and camera fields of view [S2]. It casts rays from image pixels into the LiDAR-based occupancy map, marking traversed unknown grids before the first occupied grid as 'visible unknown' [S2]. Neural fields are encoded only within 'occupied' and 'visible unknown' grids to reduce training workload [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays and the average ray length in voxels. The DDA traversal is $O(L)$ where $L$ is the number of voxels traversed per ray.
*   **Memory Complexity:** $O(H \cdot W \cdot D)$ for the voxel grids. The bit-packed storage reduces the memory footprint of binary masks by 8x [S1].
*   **Performance:** Implemented using CUDA kernels with atomic operations for thread-safe updates, enabling high-performance processing of large-scale LiDAR data [S1].
*   **Strengths:** Explicitly handles sensor visibility, providing accurate free-space labels crucial for temporal consistency in autonomous driving scenarios [S1]. Efficiently compresses data for storage [S1].
*   **Limitations:** Requires precise sensor poses and calibration. TF32 precision issues can arise in CUDA tensor operations, requiring explicit disabling [S1]. The method is specific to LiDAR point clouds and does not directly handle other modalities without adaptation [S1].
*   **When to Use:** When generating ground truth for autonomous driving occupancy prediction models where temporal consistency and explicit free-space modeling are required [S1].
*   **When Not to Use:** For scenes without LiDAR data, or when computational resources are extremely limited and approximate topological voxelization is sufficient [S1].

## Background
The Ray Model Voxelization method was developed as part of the Occ4cast project for processing LiDAR data in autonomous driving datasets like Lyft and NuScenes [S1]. It addresses the limitations of simple point-to-voxel mapping by incorporating the physics of ray propagation to distinguish between observed empty space and unobserved space [S1]. The method is designed to work with multi-frame temporal aggregation to create dense ground truth from sparse inputs [S1].

## Sources
[S1] Ray Model and Voxelization | ai4ce/Occ4cast | DeepWiki, https://deepwiki.com/ai4ce/Occ4cast/3.2-ray-model-and-voxelization, fetched 2026-10-25
[S2] Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems, https://arxiv.org/abs/2409.05310v1, fetched 2026-10-26
