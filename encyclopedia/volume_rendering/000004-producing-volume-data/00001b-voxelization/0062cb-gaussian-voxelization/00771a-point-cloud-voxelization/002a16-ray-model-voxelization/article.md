# Ray Model Voxelization

Also called: LiDAR Voxelization, Ray Traversal Voxelization

## Overview
Ray Model Voxelization converts sparse LiDAR point clouds into dense 3D occupancy grids by tracing rays from sensor origins to detected points, classifying voxels as free, occupied, or unobserved [S1]. It distinguishes itself from topological methods by explicitly modeling the sensor's line-of-sight to differentiate between empty space traversed by rays and space never observed, a critical distinction for temporal consistency in autonomous driving datasets [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   `points_origin`: Sensor origin positions, shape $[N, 3]$ [S1].
    *   `points`: LiDAR point coordinates, shape $[N, 3+]$ [S1].
    *   `points_label`: Semantic labels for points, shape $[N]$ [S1].
    *   `point_cloud_range`: 3D bounding box $[x_{min}, y_{min}, z_{min}, x_{max}, y_{max}, z_{max}]$, shape $[6]$ [S1].
    *   `voxel_size`: Voxel dimensions in meters $[v_x, v_y, v_z]$, shape $[3]$ [S1].
    *   `spatial_shape`: Grid dimensions $[H, W, D]$, shape $[3]$ [S1].
    *   `pose_origin_inv`: Inverse pose transformation matrix [S1].
    *   `rotation_matrix`: Dataset-specific rotation matrix [S1].
*   **Outputs:**
    *   `voxel_state`: Integer grid $[H, W, D]$ with values $\{-1, 0, 1\}$ (Not Observed, Free, Occupied) [S1].
    *   `voxel_label`: Integer grid $[H, W, D]$ containing semantic labels [S1].
    *   `invalid_mask`: Boolean grid $[H, W, D]$ marking unobserved or unlabeled voxels [S1].

**Data Structures**
The voxel grid is a 3D array indexed by $(i, j, k)$ [S1]. The coordinate transformation maps world coordinates $(x, y, z)$ to voxel indices $(i, j, k)$ using:
$$ i = \left\lfloor \frac{x - x_{min}}{v_x} \right\rfloor, \quad j = \left\lfloor \frac{y - y_{min}}{v_y} \right\rfloor, \quad k = \left\lfloor \frac{z - z_{min}}{v_z} \right\rfloor $$
The scalar index for a 3D voxel is computed as:
$$ \text{idx} = i \cdot (W \cdot D) + j \cdot D + k $$
[S1]

**Parameters**
*   `voxel_size`: Default $[0.2, 0.2, 0.2]$ meters [S1].
*   `point_cloud_range`: Default $[-51.2, -25.6, -2, 51.2, 25.6, 4.4]$ meters [S1].
*   `spatial_shape`: Default $[512, 256, 32]$ [S1].
*   `a_pre`/`a_post`: Frames aggregated before/after for ground truth generation. Default $70/70$ [S1].
*   `p_pre`/`p_post`: Input/prediction sequence lengths. Default $10/10$ [S1].
*   `free_n_threshold`: Default $0$ [S1].
*   `occupied_n_threshold`: Default $1$ [S1].

**Algorithm Steps**
1.  **Coordinate Transformation:** Normalize point origins using `pose_origin_inv @ point` [S1]. Rotate points using `points @ rotation_matrix.T` [S1]. Dataset-specific rotations include $\pi$ around Z for Lyft and $-\pi/2$ around Z for NuScenes [S1].
2.  **Temporal Aggregation:** Aggregate input points from frames $[index-p_{pre}, index]$ and ground truth points from $[index, index+p_{post}]$ [S1]. For ground truth, further aggregate points from window $[i-a_{pre}, i+a_{post}]$ for each target frame $i$ [S1].
3.  **Ray Initialization:** For each ray defined by origin $O$ and target point $P$:
    *   Calculate direction vector $\vec{d} = P - O$ [S1].
    *   Determine step direction per axis: $\text{step}[x] = \text{sign}(d_x)$, etc. [S1].
    *   Calculate $t_{\Delta}$ (increment to move one voxel): $t_{\Delta}[x] = \frac{1}{|d_x|}$, etc. [S1].
    *   Calculate $t_{\text{Max}}$ (distance to next voxel boundary): $t_{\text{Max}}[x] = \frac{\text{next\_boundary}_x - O_x}{d_x}$, etc. [S1].
4.  **Ray Traversal:** Traverse the ray path using a while loop with bounds checks [S1].
    *   Mark the target voxel by incrementing `voxel_occ_count` using atomic addition [S1].
    *   Mark traversed voxels by incrementing `voxel_free_count` using atomic addition [S1].
    *   Stop traversal if the ray distance exceeds 1 voxel beyond the target to prevent over-traversal [S1].
    *   Ignore voxels within $1.0$ meter of the sensor or target to avoid noise [S1].
5.  **State Assignment:** Classify each voxel based on counts:
    *   If `voxel_occ_count` > 1, state = OCCUPIED (1) [S1].
    *   Else if `voxel_free_count` > 0, state = FREE (0) [S1].
    *   Else, state = NOT_OBSERVED (-1) [S1].
6.  **Label Assignment:** Calculate voxel index for each point using $\lfloor (\text{points} - \text{range\_min}) / \text{voxel\_size} \rfloor$ [S1]. Assign the point's label to the corresponding voxel [S1]. Default label for free voxels is 0 [S1].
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
    origins_normalized = (pose_origin_inv @ points_origin.T).T
    points_rotated = points @ rotation_matrix.T

    H, W, D = spatial_shape
    voxel_occ_count = np.zeros((H, W, D), dtype=np.int32)
    voxel_free_count = np.zeros((H, W, D), dtype=np.int32)
    voxel_label = np.zeros((H, W, D), dtype=np.int32)

    range_min = np.array(point_cloud_range[:3])
    voxel_size_arr = np.array(voxel_size)
    grid_max = np.array([H - 1, W - 1, D - 1])

    for i in range(len(points)):
        # Extract 3D coordinates (handles 3+ dimensional input)
        origin = origins_normalized[i][:3]
        target = points_rotated[i][:3]
        label = points_label[i]
        
        dist = np.linalg.norm(target - origin)
        
        # Pitfall: Ignore voxels too close to sensor/target (1.0m)
        if dist < 1.0 or dist == 0:
            continue
            
        direction = (target - origin) / dist
        
        # Calculate voxel indices
        start_voxel = np.floor((origin - range_min) / voxel_size_arr).astype(int)
        end_voxel = np.floor((target - range_min) / voxel_size_arr).astype(int)
        
        # Clamp to grid bounds
        start_voxel = np.clip(start_voxel, 0, grid_max)
        end_voxel = np.clip(end_voxel, 0, grid_max)
        
        # Ray Initialization
        step = np.sign(direction).astype(int)
        step[direction == 0] = 0
        
        t_delta = np.where(direction != 0, 1.0 / np.abs(direction), 1e9)
        
        next_boundary = np.where(step > 0, 
                                 (start_voxel + 1) * voxel_size_arr + range_min, 
                                 start_voxel * voxel_size_arr + range_min)
        t_max = np.where(direction != 0, 
                         (next_boundary - origin) / direction, 
                         1e9)
                         
        current_voxel = start_voxel.copy()
        steps = 0
        max_steps = H * W * D
        
        # Ray Traversal
        while not np.array_equal(current_voxel, end_voxel) and steps < max_steps:
            if not (0 <= current_voxel[0] < H and 
                    0 <= current_voxel[1] < W and 
                    0 <= current_voxel[2] < D):
                break
                
            # Mark traversed voxel as free
            voxel_free_count[current_voxel[0], current_voxel[1], current_voxel[2]] += 1
            
            # Find next voxel to enter (standard 3D DDA)
            axis = np.argmin(t_max)
            current_voxel[axis] += step[axis]
            t_max[axis] += t_delta[axis]
            steps += 1
            
        # Mark target voxel as occupied
        voxel_occ_count[end_voxel[0], end_voxel[1], end_voxel[2]] += 1
        
        # Label Assignment
        pcds_voxel = np.clip(np.floor((target - range_min) / voxel_size_arr).astype(int), 0, grid_max)
        voxel_label[pcds_voxel[0], pcds_voxel[1], pcds_voxel[2]] = label

    # State Assignment
    voxel_state = np.full((H, W, D), -1, dtype=np.int32) # Default NOT_OBSERVED
    voxel_state[voxel_occ_count > 1] = 1
    voxel_state[(voxel_free_count > 0) & (voxel_occ_count <= 1)] = 0
    
    # Invalid Mask: unobserved or no label
    invalid_mask = (voxel_state == -1) | (voxel_label == 0)
    
    # Compression: reshape to 1D, pack 8 bools to uint8, save .npy
    # compressed = np.packbits(invalid_mask.reshape(-1).astype(np.uint8))
    
    return voxel_state, voxel_label, invalid_mask
```

## Subtopics

### Visible-Aware Occupancy Map Construction
A method that classifies 3D space into four states (free, occupied, visible unknown, invisible unknown) to identify regions needing encoding for efficient NeRF training, addressing the gap between LiDAR and camera fields of view [S2]. It casts rays from image pixels into the LiDAR-based occupancy map, marking traversed unknown grids before the first occupied grid as 'visible unknown' [S2]. Neural fields are encoded only within 'occupied' and 'visible unknown' grids to reduce training workload [S2].

## Operating characteristics
*   **Implementation:** The core ray traversal is implemented as a CUDA kernel using NVRTC for high performance [S1].
*   **Thread Safety:** Atomic operations are used for thread-safe voxel count updates during parallel ray processing [S1].
*   **Precision:** TF32 precision must be explicitly disabled to prevent numerical precision issues during CUDA tensor operations [S1].
*   **Storage:** Bit packing compresses binary occupancy data by reshaping boolean arrays to 1D and packing 8 bools into 1 uint8, saving memory for visualization outputs [S1].
*   **Strengths:** Explicitly handles sensor visibility, providing accurate free-space labels crucial for temporal consistency in autonomous driving scenarios [S1].
*   **Limitations:** Requires precise sensor poses and calibration [S1]. The method is specific to LiDAR point clouds and does not directly handle other modalities without adaptation [S1].
*   **When to Use:** When generating ground truth for autonomous driving occupancy prediction models where temporal consistency and explicit free-space modeling are required [S1].

## Background
The method is implemented in the `ray_model.py` pipeline for processing LiDAR data in autonomous driving datasets like Lyft and NuScenes [S1]. It addresses the limitations of simple point-to-voxel mapping by incorporating the physics of ray propagation to distinguish between observed empty space and unobserved space [S1]. The method is designed to work with multi-frame temporal aggregation to create dense ground truth from sparse inputs [S1].

## Sources
[S1] Ray Model and Voxelization | ai4ce/Occ4cast | DeepWiki, https://deepwiki.com/ai4ce/Occ4cast/3.2-ray-model-and-voxelization, fetched 2026-10-25
[S2] Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems, https://arxiv.org/abs/2409.05310v1, fetched 2026-10-26
