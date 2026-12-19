# Multiscale Hard Voxelization
## Overview
Multiscale Hard Voxelization is a CUDA operator that simultaneously voxelizes a LiDAR point cloud into multiple spatial resolutions (scales) in a single pass, outputting voxel features, coordinates, and point counts per voxel for each scale [S1, unofficial]. It extends standard hard voxelization by iterating over a list of voxel sizes and storing results in separate memory blocks indexed by scale, thereby avoiding the overhead of invoking single-scale operators multiple times [S1, unofficial]. On an NVIDIA RTX 3090, the multiscale operator shows a 10% speed improvement over the ordinary single-scale voxelization CUDA operator [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A point cloud tensor `points` of shape $[N, D_{feat}]$, where $N$ is the number of points and $D_{feat}$ includes 3 coordinates plus features (e.g., reflectivity) [S1, unofficial].
*   **Parameters:**
    *   `voxel_sizes`: A nested list defining voxel dimensions $[v_x, v_y, v_z]$ for each scale $s \in [0, S-1]$ [S1, unofficial].
    *   `max_points_for_all_scales`: A list defining the maximum number of points allowed per voxel for each scale [S1, unofficial].
    *   `point_cloud_range`: A list of 6 floats $[x_{min}, y_{min}, z_{min}, x_{max}, y_{max}, z_{max}]$ defining the bounding box of the voxel grid in meters [S1, unofficial].
    *   `max_voxels`: The maximum total number of voxels allowed across all scales [S1, unofficial].
*   **Outputs:**
    *   `voxels`: Tensor of shape $[S, M, P_{max}, D_{feat}]$, containing the points assigned to each voxel [S1, unofficial].
    *   `coors`: Tensor of shape $[S, M, 3]$, containing the voxel coordinates $(z, y, x)$ for each occupied voxel [S1, unofficial].
    *   `num_points_per_voxel`: Tensor of shape $[S, M]$, counting points in each voxel [S1, unofficial].
    *   Where $S$ is the number of scales, $M$ is `max_voxels`, and $P_{max}$ is the maximum points per voxel across all scales [S1, unofficial].

**Data Structures:**
The method uses several auxiliary arrays to manage the mapping between points and voxels deterministically [S1, unofficial]:
1.  `point_to_pointidx`: Array of size $N$. Stores the index of the previous point with the same voxel coordinates [S1, unofficial].
2.  `point_to_voxelidx`: Array of size $N$. Stores the index of the point within the voxel (0-based). If a point is discarded (exceeds max points), this is -1 [S1, unofficial].
3.  `coor_to_voxelidx`: Array of size $N$. Stores the global voxel index assigned to the voxel containing the point [S1, unofficial].
4.  `voxel_num`: Array of size $S$. Tracks the number of allocated voxels for each scale [S1, unofficial].
5.  `num_points_per_voxel`: Array of shape $[S, M]$. Tracks the current point count per voxel [S1, unofficial].

**Algorithm Steps:**
The implementation is deterministic and processes points to link them to voxels using nested loops to find previous points with identical coordinates [S1, unofficial].

1.  **Initialization:**
    *   Initialize `voxels`, `coors`, and `num_points_per_voxel` to zeros [S1, unofficial].
    *   Initialize `point_to_pointidx`, `point_to_voxelidx`, and `coor_to_voxelidx` to -1 [S1, unofficial].
    *   Initialize `voxel_num` for each scale to 0 [S1, unofficial].
    *   Calculate grid dimensions for each scale $s$:
        $$ D_{x,s} = \text{round}\left(\frac{x_{max} - x_{min}}{v_{x,s}}\right) $$
        $$ D_{y,s} = \text{round}\left(\frac{y_{max} - y_{min}}{v_{y,s}}\right) $$
        $$ D_{z,s} = \text{round}\left(\frac{z_{max} - z_{min}}{v_{z,s}}\right) $$
        [S1, unofficial].

2.  **Point Processing Loop:**
    For each point index $i$ from $0$ to $N-1$:
    a.  **Coordinate Quantization:**
        Compute raw voxel coordinates $(c_x, c_y, c_z)$ for scale $s$:
        $$ c_x = \left\lfloor \frac{points[i, 0] - x_{min}}{v_{x,s}} \right\rfloor $$
        $$ c_y = \left\lfloor \frac{points[i, 1] - y_{min}}{v_{y,s}} \right\rfloor $$
        $$ c_z = \left\lfloor \frac{points[i, 2] - z_{min}}{v_{z,s}} \right\rfloor $$
        [S1, unofficial].

    b.  **Boundary Check:**
        If $c_x < 0$ or $c_x \ge D_{x,s}$, set `coors[0] = -1` and skip to next point [S1, unofficial].
        If $c_y < 0$ or $c_y \ge D_{y,s}$, set `coors[0] = -1, coors[1] = -1` and skip [S1, unofficial].
        If $c_z < 0$ or $c_z \ge D_{z,s}$, set `coors[0] = -1, coors[1] = -1, coors[2] = -1` and skip [S1, unofficial].

    c.  **Linking Points to Voxel (Deterministic Search):**
        To ensure deterministic ordering, find the position of point $i$ among all previous points $j < i$ that map to the same voxel coordinates $(c_x, c_y, c_z)$ [S1, unofficial].
        Initialize `num = 0`.
        Iterate $j$ from $0$ to $i-1$:
        If `coor_to_voxelidx[j]` is valid and corresponds to the same voxel (checked via stored coordinates or a hash map of coordinates to voxel indices, though the source describes iterating to find previous points with identical coordinates):
        Increment `num`.
        If `num == 1`, set `point_to_pointidx[i] = j` [S1, unofficial].
        If `num >= max_points_for_scale[s]`, set `point_to_voxelidx[i] = -1` and skip voxel allocation (discard point) [S1, unofficial].

    d.  **Voxel Allocation:**
        If `point_to_voxelidx[i] == 0` (this is the first point in this voxel):
        Check if `voxel_num[s] < max_voxels`. If not, skip.
        Allocate new voxel index: `voxelidx = voxel_num[s]` [S1, unofficial].
        Increment `voxel_num[s]` [S1, unofficial].
        Set `coor_to_voxelidx[i] = voxelidx` [S1, unofficial].
        Set `num_points_per_voxel[s, voxelidx] = 1` [S1, unofficial].
        Store point $i$ in `voxels[s, voxelidx, 0]` [S1, unofficial].
        
        If `point_to_voxelidx[i] > 0`:
        Retrieve the index of the first point in this voxel: `first_point_idx = point_to_pointidx[i]` [S1, unofficial].
        Set `coor_to_voxelidx[i] = coor_to_voxelidx[first_point_idx]` [S1, unofficial].
        Increment `num_points_per_voxel[s, coor_to_voxelidx[i]]` [S1, unofficial].
        Store point $i$ in `voxels[s, coor_to_voxelidx[i], point_to_voxelidx[i]]` [S1, unofficial].

3.  **Output Assembly:**
    After processing all points, slice the output tensors to remove unused voxels and points:
    For each scale $s$:
    `voxels_out[s] = voxels[s, :voxel_num[s], :max_points_for_scale[s]]` [S1, unofficial].
    `coors_out[s] = coors[s, :voxel_num[s], :]` (Converts from $[z, y, x]$ to $[x, y, z]$ via flip; source contains a slicing typo `:max_pointses[i]` on the coordinate dimension which is corrected here) [S1, unofficial].
    `num_points_per_voxel_out[s] = num_points_per_voxel[s, :voxel_num[s]]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multiscale_hard_voxelize(points, voxel_sizes, point_cloud_range, max_points_for_all_scales, max_voxels):
    # points: list of [x, y, z, ...]
    # voxel_sizes: list of [vx, vy, vz]
    # point_cloud_range: [xmin, ymin, zmin, xmax, ymax, zmax]
    # max_points_for_all_scales: list of int
    # max_voxels: int
    S = len(voxel_sizes)
    N = len(points)
    D_feat = len(points[0])
    
    max_p_all = max(max_points_for_all_scales)
    # Initialize output buffers
    voxels = [[[None for _ in range(max_p_all)] for _ in range(max_voxels)] for _ in range(S)]
    coors = [[[None for _ in range(3)] for _ in range(max_voxels)] for _ in range(S)]
    num_points_per_voxel = [[0 for _ in range(max_voxels)] for _ in range(S)]
    
    # Auxiliary arrays for deterministic linking
    point_to_pointidx = [-1] * N
    point_to_voxelidx = [-1] * N
    coor_to_voxelidx = [-1] * N
    
    # Store coordinates for comparison
    point_coors = [[0, 0, 0] for _ in range(N)]
    
    voxel_num = [0] * S
    
    xmin, ymin, zmin, xmax, ymax, zmax = point_cloud_range
    
    for s in range(S):
        vx, vy, vz = voxel_sizes[s]
        max_p = max_points_for_all_scales[s]
        
        # Grid dimensions
        gx = round((xmax - xmin) / vx)
        gy = round((ymax - ymin) / vy)
        gz = round((zmax - zmin) / vz)
        
        for i in range(N):
            x, y, z = points[i][0], points[i][1], points[i][2]
            
            # Quantization
            cx = int((x - xmin) / vx)
            cy = int((y - ymin) / vy)
            cz = int((z - zmin) / vz)
            
            # Boundary check
            if cx < 0 or cx >= gx:
                coors[s][0][0] = -1
                continue
            if cy < 0 or cy >= gy:
                coors[s][0][0] = -1
                coors[s][0][1] = -1
                continue
            if cz < 0 or cz >= gz:
                coors[s][0][0] = -1
                coors[s][0][1] = -1
                coors[s][0][2] = -1
                continue
                
            # Deterministic linking: find previous points with same coords
            num = 0
            prev_idx = -1
            for j in range(i):
                if point_to_voxelidx[j] != -1 and point_coors[j] == [cx, cy, cz]:
                    num += 1
                    if num == 1:
                        prev_idx = j
                    if num >= max_p:
                        point_to_voxelidx[i] = -1
                        break
            
            if point_to_voxelidx[i] == -1:
                continue
                
            point_to_voxelidx[i] = num
            if num == 0:
                point_to_pointidx[i] = i
            
            # Store quantized coords for this scale
            point_coors[i] = [cx, cy, cz]
            
            # Voxel Allocation
            if point_to_voxelidx[i] == 0:
                if voxel_num[s] < max_voxels:
                    voxel_idx = voxel_num[s]
                    voxel_num[s] += 1
                    coor_to_voxelidx[i] = voxel_idx
                    num_points_per_voxel[s][voxel_idx] = 1
                    voxels[s][voxel_idx][0] = points[i]
                else:
                    point_to_voxelidx[i] = -1
            elif point_to_voxelidx[i] > 0:
                first_idx = point_to_pointidx[i]
                voxel_idx = coor_to_voxelidx[first_idx]
                coor_to_voxelidx[i] = voxel_idx
                num_points_per_voxel[s][voxel_idx] += 1
                voxels[s][voxel_idx][point_to_voxelidx[i]] = points[i]
                
    # Post-processing: slice outputs
    voxels_out = []
    coors_out = []
    num_points_out = []
    
    for s in range(S):
        n_vox = voxel_num[s]
        max_p = max_points_for_all_scales[s]
        voxels_out.append(voxels[s][:n_vox][:max_p])
        # Flip coordinates as per source (corrected slicing bug from original repo)
        coors_out.append([list(reversed(row)) for row in coors[s][:n_vox]]) 
        num_points_out.append(num_points_per_voxel[s][:n_vox])
        
    return voxels_out, coors_out, num_points_out
```

## Subtopics

### PointNet++ LiDAR Encoding
A variant that encodes LiDAR features using PointNet++ with hidden feature dimensions mirroring sparse UNet methods [S2]. It samples points at different levels (4096, 1024, 256, 56) using farthest point sampling (FPS) and groups neighbors using CUDA-based implementations from PyTorch3D [S2]. It underperforms compared to sparse UNet-based methods in some contexts [S2].

### Distance-Threshold Sparse Voxelization
A variant that downsamples the sparse point cloud and inserts points into voxels only if their minimum $\mathcal{L}_1$ distance to other points in the voxel is below a threshold $\mathcal{T}_{min}$ [S3]. It encodes voxel coordinates as Morton codes for $O(1)$ lookup of a voxel and its 26 neighbors [S3]. This is used when reducing computational complexity in octree-based mesh reconstruction is critical [S3].

## Operating characteristics
*   **Time Complexity:** The deterministic linking step described in the source is $O(N^2)$ per scale, which is inefficient for large point clouds [S1, unofficial]. However, the multiscale operator itself provides a 10% speedup over running single-scale operators separately due to reduced API overhead and unified memory management [S1, unofficial].
*   **Memory Complexity:** Memory usage is proportional to $S \times M \times P_{max} \times D_{feat}$, where $S$ is the number of scales, $M$ is `max_voxels`, $P_{max}$ is the max points per voxel, and $D_{feat}$ is the feature dimension [S1, unofficial]. The source uses `max_voxels = 20000` as a typical value [S1, unofficial].
*   **Strengths:** Simplifies API by handling multiple scales in one call; deterministic output order; 10% faster than sequential single-scale calls [S1, unofficial].
*   **Limitations:** The deterministic point-linking logic is $O(N^2)$, making it slow for very large point clouds; non-deterministic optimization is listed as a TODO, implying the current version prioritizes correctness over speed [S1, unofficial].
*   **When to use:** When a network requires multi-scale LiDAR features and deterministic voxelization is preferred over speed [S1, unofficial].
*   **When not to use:** When processing extremely large point clouds where the $O(N^2)$ linking becomes a bottleneck; consider non-deterministic variants if available [S1, unofficial].

## Background
Multiscale Hard Voxelization was introduced as a CUDA operator to address the inconvenience of invoking single-scale voxelization operators multiple times for feature extraction in 3D perception tasks [S1, unofficial]. It builds upon the normal voxelization method, specifically referencing the implementation in `mmcv` and `mmdet` (OpenMMLab) [S1, unofficial]. The operator is part of the `Multiscale_Voxelization_CUDA` repository, aiming to provide a convenient, high-speed solution for LiDAR point cloud processing in deep learning frameworks [S1, unofficial].

## Sources
[S1] Susie0909/Multiscale_Voxelization_CUDA, https://github.com/Susie0909/Multiscale_Voxelization_CUDA, fetched 2026-10-27 (unofficial)
[S2] LidaRF: Delving into Lidar for Neural Radiance Field on Street Scenes, https://doi.org/10.1109/cvpr52733.2024.01850, fetched 2026-10-26
[S3] HVOFusion: Incremental Mesh Reconstruction Using Hybrid Voxel Octree, https://doi.org/10.24963/ijcai.2024/757, fetched 2026-10-26
