# Hard Voxelization (Deterministic)

Also called: 0D inputs, 3D targets, Point Voxelization, Voxelization (mmdet3d.ops.Voxelization), voxelizePointCloud

## Overview
Hard Voxelization (Deterministic) converts a 3D point cloud into a fixed-size sparse voxel grid by mapping each point to a discrete cell based on a user-defined bounding box and voxel size, ensuring bit-identical output across runs [S1][S7, unofficial]. Unlike non-deterministic variants that use atomic operations for aggregation, this method guarantees reproducibility by using stable sorting (e.g., `at::unique_dim`) to identify unique voxel coordinates and preserve the precedence of earlier points when capacity limits are exceeded [S7, unofficial]. It is used in 3D object detection pipelines (e.g., mmdet3d, MapTR) where consistent feature aggregation is critical [S4, S7, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A point cloud tensor `points` of shape $(N, C)$, where $N$ is the number of points and $C$ includes coordinates $(x, y, z)$ and optional features (e.g., intensity, ring index) [S2, S4, unofficial].
*   **Parameters:**
    *   `voxel_size`: $[v_x, v_y, v_z]$, physical size of each voxel [S4, unofficial].
    *   `point_cloud_range`: $[x_{min}, y_{min}, z_{min}, x_{max}, y_{max}, z_{max}]$, bounding box of the grid [S4, unofficial].
    *   `max_num_points`: Maximum points allowed per voxel (e.g., 10) [S4, unofficial].
    *   `max_voxels`: Maximum number of non-empty voxels in the output (e.g., 120,000) [S4, unofficial].
*   **Outputs:**
    *   `voxels`: Tensor of shape $(M, \text{max\_num\_points}, C)$, containing aggregated features for $M$ valid voxels [S7, unofficial].
    *   `coors`: Tensor of shape $(M, 3)$ or $(M, 4)$, containing voxel indices $(i, j, k)$ and optionally batch index [S7, unofficial].
    *   `num_points_per_voxel`: Tensor of shape $(M)$, count of points in each voxel [S7, unofficial].

**Data Structures:**
*   **Hash Table:** A device buffer `hash_table` of size `max_points * 4` initialized to `UINT32_MAX` (`0xff`) to track occupied voxel slots during collision resolution [S2, unofficial].
*   **Temporary Feature Buffer:** `voxels_temp` of size `max_voxels * max_num_points * num_feature` initialized to `0xff` [S2, unofficial].
*   **Voxel Counters:** `d_voxel_num` (size `max_voxels`) and `d_real_num_voxels` (scalar) to track active voxels [S2, unofficial].
*   **Visited Array:** `Voxels3l`, a 3D boolean array of size $[C_X, C_Y, C_Z]$ initialized to `false`, used to track generated voxel centers in CPU implementations [S1][S12].

**Algorithm Steps:**

1.  **Initialization:**
    *   Allocate device memory for `hash_table`, `voxels_temp`, `d_voxel_num`, `d_voxel_indices`, `d_voxel_features`, `d_real_num_voxels`, and host buffer `h_real_num_voxels` [S2, unofficial].
    *   Initialize `hash_table` to `0xff` (`UINT32_MAX`) and counters (`d_voxel_num`, `d_real_num_voxels`) to 0 [S2, unofficial].
    *   Compute grid dimensions:
        $$
        D_x = \text{round}\left(\frac{x_{max} - x_{min}}{v_x}\right), \quad
        D_y = \text{round}\left(\frac{y_{max} - y_{min}}{v_y}\right), \quad
        D_z = \text{round}\left(\frac{z_{max} - z_{min}}{v_z}\right)
        $$
        [S2, unofficial]. Ensure $D \ge 1$ to prevent zero-size allocations [S5, unofficial].

2.  **Coordinate Quantization & Hashing (Build Hash Table Kernel):**
    *   For each point $p$ with coordinates $(x, y, z)$:
        *   Compute voxel indices:
            $$
            i = \left\lfloor \frac{x - x_{min}}{v_x} \right\rfloor, \quad
            j = \left\lfloor \frac{y - y_{min}}{v_y} \right\rfloor, \quad
            k = \left\lfloor \frac{z - z_{min}}{v_z} \right\rfloor
            $$
            [S1][S7, unofficial].
        *   Check bounds: If $i < 0$ or $i \ge D_x$ (or similar for $j, k$), discard point [S2, unofficial].
        *   Compute linear offset: $offset = (k \cdot D_y + j) \cdot D_x + i$ [S2, unofficial].
        *   Use atomic Compare-And-Swap (CAS) on `hash_table[offset]` to assign a unique voxel ID. If the slot is `UINT32_MAX`, claim it. If the assigned voxel ID $\ge$ `max_voxels`, discard point [S2, unofficial].

3.  **Point Assignment (Voxelization Kernel):**
    *   For each point, retrieve its assigned voxel ID from the hash table [S2, unofficial].
    *   Compute the number of points already in that voxel: `current_num = atomic_fetch_add(num_points_per_voxel[voxel_id], 1)` [S2, unofficial].
    *   If `current_num < max_num_points`:
        *   Calculate destination offset in `voxels_temp`:
            $$
            dst = voxel\_id \cdot (max\_num\_points \cdot num\_feature) + current\_num \cdot num\_feature
            $$
            [S2, unofficial].
        *   Copy point features to `voxels_temp[dst : dst + num_feature]` [S2, unofficial].
        *   Store voxel coordinates in `d_voxel_indices` [S2, unofficial].

4.  **Feature Aggregation (Reduce Mean Kernel):**
    *   Launch kernel over `max_voxels` (not just real count to avoid host sync) [S2, unofficial].
    *   For each voxel ID:
        *   Read `valid_points_num = num_points_per_voxel[voxel_id]`.
        *   If `valid_points_num <= 0`, return (skip empty voxels) [S2, unofficial].
        *   Compute sum of features for all `valid_points_num` points stored in `voxels_temp` for this voxel [S2, unofficial].
        *   Divide sum by `valid_points_num` to get mean [S2, unofficial].
        *   Store result in `d_voxel_features` as `sycl::half` (or float) [S2, unofficial].

5.  **Deterministic Ordering (CPU/GPU Unique):**
    *   Use `at::unique_dim` on the computed voxel coordinates to find unique voxel indices and generate an inverse mapping from original point indices to unique voxel indices [S7, unofficial].
    *   This step ensures that the order of voxels in the output `coors` tensor is stable and reproducible, preserving original point order within voxels [S7, unofficial].

6.  **Output Assembly:**
    *   Filter out invalid coordinates (e.g., $(-1, -1, -1)$ for out-of-range points) from the unique list [S7, unofficial].
    *   Adjust the inverse mapping indices if invalid coordinates were removed [S7, unofficial].
    *   Return `voxels`, `coors`, and `num_points_per_voxel` [S4, unofficial].

**Pseudocode (Python-like):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hard_voxelize_deterministic(points, voxel_size, point_cloud_range, max_num_points, max_voxels):
    """
    points: (N, C) array-like, C >= 3 (x, y, z, ...)
    voxel_size: [vx, vy, vz]
    point_cloud_range: [xmin, ymin, zmin, xmax, ymax, zmax]
    """
    vx, vy, vz = voxel_size
    xmin, ymin, zmin, xmax, ymax, zmax = point_cloud_range
    
    # 1. Compute Grid Dimensions
    dim_x = max(1, round((xmax - xmin) / vx))
    dim_y = max(1, round((ymax - ymin) / vy))
    dim_z = max(1, round((zmax - zmin) / vz))
    
    # 2. Quantize Coordinates
    coors_x = [math.floor((p[0] - xmin) / vx) for p in points]
    coors_y = [math.floor((p[1] - ymin) / vy) for p in points]
    coors_z = [math.floor((p[2] - zmin) / vz) for p in points]
    
    # 3. Filter Out-of-Bounds Points
    valid_mask = [
        0 <= cx < dim_x and 0 <= cy < dim_y and 0 <= cz < dim_z
        for cx, cy, cz in zip(coors_x, coors_y, coors_z)
    ]
    valid_points = [p for p, m in zip(points, valid_mask) if m]
    valid_coors = [(cx, cy, cz) for cx, cy, cz, m in zip(coors_x, coors_y, coors_z, valid_mask) if m]
    
    # 4. Identify Unique Voxels (Deterministic Stable Sort)
    # Sort by coordinates to ensure deterministic order, then extract unique
    indexed_coors = sorted(enumerate(valid_coors), key=lambda x: (x[1][0], x[1][1], x[1][2]))
    unique_voxels = []
    inverse_map = []
    last_voxel = None
    for orig_idx, voxel in indexed_coors:
        if voxel != last_voxel:
            unique_voxels.append(voxel)
            last_voxel = voxel
        inverse_map.append(len(unique_voxels) - 1)
        
    # 5. Enforce Capacity Limits (First-come, first-served)
    if len(unique_voxels) > max_voxels:
        unique_voxels = unique_voxels[:max_voxels]
        # Filter inverse_map to only keep points mapping to kept voxels
        valid_voxel_set = set(range(len(unique_voxels)))
        filtered_indices = [i for i, inv in enumerate(inverse_map) if inv in valid_voxel_set]
        filtered_inverse = [inv for inv in [inverse_map[i] for i in filtered_indices] if inv in valid_voxel_set]
        valid_points = [valid_points[i] for i in filtered_indices]
        inverse_map = filtered_inverse
    else:
        filtered_indices = list(range(len(valid_points)))
        filtered_inverse = inverse_map
        
    num_valid_voxels = len(unique_voxels)
    num_features = points[0].__len__() if valid_points else 0
    
    # 6. Aggregate Features
    voxels = [[None] * max_num_points for _ in range(num_valid_voxels)]
    num_points_per_voxel = [0] * num_valid_voxels
    
    for v_idx in range(num_valid_voxels):
        # Gather points for this voxel
        voxel_points = [valid_points[i] for i, inv in enumerate(filtered_inverse) if inv == v_idx]
        num_pts = min(len(voxel_points), max_num_points)
        if num_pts == 0:
            continue
            
        # Compute mean features
        feat_sum = [0.0] * num_features
        for pt in voxel_points[:num_pts]:
            for f in range(num_features):
                feat_sum[f] += pt[f]
        mean_feat = [s / num_pts for s in feat_sum]
        
        # Store features (padded with zeros if fewer than max_num_points)
        for f in range(num_features):
            voxels[v_idx][f] = mean_feat[f]
        num_points_per_voxel[v_idx] = num_pts
        
    return voxels, unique_voxels, num_points_per_voxel
```

**Edge Cases and Pitfalls:**
*   **Out-of-Bounds Points:** Points outside `point_cloud_range` must be filtered or mapped to invalid indices (e.g., -1) before unique operations to avoid errors [S7, unofficial].
*   **Capacity Limits:** If `num_voxels > max_voxels`, points in excess voxels are dropped. Determinism requires that the "first" voxels (by stable sort order) are kept [S3, S7, unofficial].
*   **Division by Zero:** Empty voxels (count = 0) must be skipped during mean aggregation [S2, unofficial].
*   **Coordinate Order:** In some implementations (e.g., mmdet3d), the output coordinate order $(x, y, z)$ vs $(z, y, x)$ depends on import order, which can cause silent data loss if mismatched with downstream network expectations [S4, unofficial].

## Subtopics

### [Fast Deterministic GPU Voxelization (Sort-Scatter)](3806-fast-deterministic-gpu-voxelization-sort-scatter.md)
A PyTorch-based method that replaces the $O(N^2)$ sequential CUDA kernel with a parallel pipeline of filtering, coordinate computation, stable sorting, and scattering, achieving ~100× speedup while maintaining bit-identical output. It uses stable sorting to preserve original point order within voxels, ensuring reproducibility unlike atomic-based methods. Choose when GPU throughput is critical but reproducibility is mandatory.

### [Grid Pooling (Max Pooling over Points)](4327-grid-pooling-max-pooling-over-points.md)
Aggregates point features into a voxel grid using max-pooling instead of mean. It explicitly tracks the index of the point that achieved the maximum value to enable differentiable backpropagation, distinguishing it from the deterministic hard voxelization which typically uses mean aggregation. Choose when gradient flow through the maximum feature is required.

### [Grid-based Scene Cropping with KNN Precomputation](4462-grid-based-scene-cropping-with-knn-precomputation.md)
Generates cropped point cloud datasets by dividing a scene into a grid, applying padding, and precomputing KNN relationships for points and voxels. It differs by focusing on local feature grouping for deep learning models rather than global voxelization. Choose when preparing fixed-size, spatially coherent data structures for local feature networks.

### [Nearest Neighbour Interpolation for Voxelization](6290-nearest-neighbour-interpolation-for-voxelization.md)
Assigns attribute values to voxel centers by finding the single closest point in the cloud, rather than aggregating all points within the volume. It is used when a specific point's value is preferred over an average. Choose when preserving exact point attributes is more important than statistical aggregation.

### [Point Cloud Voxelization via Discretization and Accumulation](6936-point-cloud-voxelization-via-discretization-and-accumulation.md)
Converts point clouds into a binary occupancy grid by marking voxels as occupied if they contain at least one point. It relies on direct coordinate binning and accumulation, serving as a foundational step for spatial analysis. Choose when only occupancy information is needed for volume calculation or spatial indexing.

### [Uniform Point Cloud Voxelization and Simplification](12099-uniform-point-cloud-voxelization-and-simplification.md)
Simplifies point clouds by voxelizing and randomly sampling points within voxels to a target density, then projecting onto multi-planes. It introduces probabilistic downsampling, unlike the deterministic retention of hard voxelization. Choose when reducing point cloud density for neural rendering or multi-plane representations.

### [Hard Voxelization with Capacity Limits](12214-hard-voxelization-with-capacity-limits.md)
Enforces strict limits on points per voxel and total voxels using rejection counters and chunk-based memory management. It is used for bounded memory usage or streaming data processing. Choose when hardware memory is constrained or data arrives in streams.

### [Vectorized Voxelization](12528-vectorized-voxelization.md)
Uses a fully vectorized NumPy pipeline with cumulative-sum aggregation and row-major key flattening, avoiding explicit loops or GPU kernels. It returns voxel centers, averaged colors, and grid origin. Choose for CPU-only environments or when leveraging SIMD vectorization is preferred over parallel GPU execution.

### [Point Cloud Voxelization with Adjacency Cleanup](13267-point-cloud-voxelization-with-adjacency-cleanup.md)
Adds a topological cleanup phase to remove isolated, non-connected voxels to reduce noise after the initial hard voxelization. Choose when the input point cloud contains significant noise or scattered outliers that would otherwise create spurious voxels.

### [Voxel Hashing with Mean Aggregation](19673-voxel-hashing-with-mean-aggregation.md)
Uses open-addressing hash tables with linear probing for collision resolution and deduplication, followed by a two-pass feature reduction (scatter then mean). It handles collisions differently than the fixed-array approach of standard hard voxelization. Choose when dynamic grid sizes or sparse hash-based memory allocation is preferred over fixed bounding boxes.

## Operating characteristics
*   **Time Complexity:** $O(N)$ for coordinate quantization and hashing, where $N$ is the number of points [S12, S1, S11]. The non-deterministic variant can be faster by avoiding sorting, but the deterministic version adds overhead for stable ordering [S3, S7, unofficial].
*   **Memory Complexity:** $O(M \cdot \text{max\_num\_points} \cdot C)$ for the output voxels, where $M$ is the number of valid voxels [S7, unofficial]. Hash table size is $O(N)$ or $O(\text{max\_voxels})$ depending on implementation [S2, unofficial].
*   **Performance:** On GPU, the deterministic version is slower than non-deterministic atomic-based versions due to the sorting/unique step [S3, S7, unofficial]. However, it is significantly faster than naive CPU implementations [S5, unofficial].
*   **Strengths:** Reproducible results, handles variable point counts per voxel, efficient for sparse data [S7, unofficial].
*   **Limitations:** Fixed voxel size, capacity limits can lead to data loss, sensitive to coordinate order bugs in some libraries [S4, S7, unofficial].

## Background
Hard Voxelization is a fundamental technique in 3D computer vision, particularly for LiDAR-based object detection. It was popularized by frameworks like mmdetection3d and PointPillars [S4, S7, unofficial]. The deterministic variant was developed to address the non-reproducibility of atomic-based voxelization, which caused training instability and debugging difficulties in large-scale datasets like nuScenes [S3, S4, unofficial]. It is implemented in the mmdet3d ecosystem and referenced in projects like MapTR [S4, unofficial].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] wall1688/bevfusion-voxelization-sycl, https://github.com/wall1688/bevfusion-voxelization-sycl, fetched 2026-10-26 (unofficial)
[S3] [Potential Performance Improvement] Hard voxelization could have a much faster implementation (at the cost of determinism)., https://github.com/open-mmlab/mmdetection3d/issues/894, fetched 2026-10-26 (unofficial)
[S4] `Voxelization` returns coordinate columns in a different order depending on import order — with `sparse_shape=[300,600,41]` most LiDAR voxels get dropped silently, https://github.com/hustvl/MapTR/issues/214, fetched 2026-10-26 (unofficial)
[S5] Aleyna-B/Point-Cloud-Voxelization, https://github.com/Aleyna-B/Point-Cloud-Voxelization, fetched 2026-10-27 (unofficial)
[S6] ajavanma/pointcloud-core, https://github.com/ajavanma/pointcloud-core, fetched 2026-10-27 (unofficial)
[S7] Susie0909/Multiscale_Voxelization_CUDA, https://github.com/Susie0909/Multiscale_Voxelization_CUDA, fetched 2026-10-27 (unofficial)
[S8] README, https://cran.rstudio.org/web/packages/lacunr/readme/README.html, fetched 2026-10-27
[S9] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S10] Point Cloud Voxelization with Python (numpy & scipy), https://medium.com/@h.shaig93/voxelization-with-python-numpy-scipy-b7f013890da6, fetched 2026-10-28 (unofficial)
[S11] Voxelization algorithms for geospatial applications, https://www.sciencedirect.com/science/article/pii/S2215016116000029, fetched 2026-10-29
[S12] Voxelization Algorithms for Geospatial Applications, https://www.researchgate.net/publication/290507635_Voxelization_Algorithms_for_Geospatial_Applications, fetched 2026-11-07
[S13] Differentiable Point-Based Radiance Fields for Efficient View Synthesis, https://doi.org/10.1145/3550469.3555413, fetched 2026-10-26
[S14] プログレッシブ表示とLODを実装してみる（点群表示機能を自作してみる その５）, https://qiita.com/yumimatoba14/items/f9e7684949c33a8dcf34, fetched 2026-10-27 (unofficial)
[S15] VOXELIZATION TECHNIQUES: DATA SEGMENTATION AND DATA MODELLING FOR 3D BUILDING MODELS, https://doi.org/10.5194/isprs-archives-xlviii-4-w3-2022-149-2022, fetched 2026-10-28
