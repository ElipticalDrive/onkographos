# Hard Voxelization (Deterministic)

Also called: 0D inputs, 3D targets, Point Voxelization, Voxelization (mmdet3d.ops.Voxelization), voxelizePointCloud

## Overview
Hard Voxelization (Deterministic) converts a 3D point cloud into a fixed-size sparse voxel grid by mapping each point to a discrete cell based on a user-defined bounding box and voxel size, ensuring bit-identical output across runs [S1][S7, unofficial]. Unlike non-deterministic variants that use atomic operations for aggregation, this method guarantees reproducibility by using stable sorting or `at::unique_dim` to identify unique voxel coordinates and preserve the precedence of earlier points when capacity limits are exceeded [S7, unofficial]. It is used in 3D object detection pipelines (e.g., mmdet3d, MapTR) where consistent feature aggregation is critical [S4, S7, unofficial].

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

1.  **Initialization & Bounding Box Alignment:**
    *   Allocate device memory for `hash_table`, `voxels_temp`, `d_voxel_num`, `d_voxel_indices`, `d_voxel_features`, `d_real_num_voxels`, and host buffer `h_real_num_voxels` [S2, unofficial].
    *   Initialize `hash_table` to `0xff` (`UINT32_MAX`) and counters (`d_voxel_num`, `d_real_num_voxels`) to 0 [S2, unofficial].
    *   Adjust the bounding box to align with voxel grid boundaries while ensuring it fully covers the point cloud (ZBBox adjustment) [S1][S12].
    *   Compute grid dimensions:
        $$
        D_x = \text{round}\left(\frac{x_{max} - x_{min}}{v_x}\right), \quad
        D_y = \text{round}\left(\frac{y_{max} - y_{min}}{v_y}\right), \quad
        D_z = \text{round}\left(\frac{z_{max} - z_{min}}{v_z}\right)
        $$
        [S2, unofficial]. Ensure $D \ge 1$ to prevent zero-size allocations [S5, unofficial].

2.  **Coordinate Quantization:**
    *   For each point $p$ with coordinates $(x, y, z)$, compute voxel indices:
        $$
        i = \left\lfloor \frac{x - x_{min}}{v_x} \right\rfloor, \quad
        j = \left\lfloor \frac{y - y_{min}}{v_y} \right\rfloor, \quad
        k = \left\lfloor \frac{z - z_{min}}{v_z} \right\rfloor
        $$
        [S1][S7, unofficial].
    *   Filter out-of-bounds points by mapping them to invalid coordinates (e.g., $(-1, -1, -1)$) or discarding them before unique operations [S7, unofficial].

3.  **Deterministic Unique Identification & Mapping:**
    *   Use stable sorting or `at::unique_dim` on the computed voxel coordinates to find unique voxel indices [S7, unofficial].
    *   Generate an inverse mapping array that maps each original point index to its corresponding unique voxel index [S7, unofficial].
    *   This step ensures that the order of voxels in the output `coors` tensor is stable and reproducible, mapping each original point to its unique voxel index deterministically [S7, unofficial].

4.  **Feature Aggregation:**
    *   For each unique voxel, aggregate features of all assigned points [G].
    *   Apply scaled-mean reduction for numerical stability: find the maximum absolute feature value `maxima`, normalize features by dividing by `maxima`, accumulate, divide by the point count, and rescale by multiplying by `maxima` [G].
    *   Skip empty voxels (where `valid_points_num <= 0`) to avoid division by zero [S2, unofficial].

5.  **Capacity Limits Enforcement:**
    *   Enforce `max_num_points` per voxel and `max_voxels` total [S3, S7, unofficial].
    *   Determinism requires that the "first" voxels and points (according to the stable sort order) are retained when limits are exceeded [S3, S7, unofficial].

**Pseudocode (Python-like):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def hard_voxelize_deterministic(points, voxel_size, point_cloud_range, max_num_points, max_voxels):
    """
    points: (N, C) array-like, C >= 3 (x, y, z, features...)
    voxel_size: [vx, vy, vz]
    point_cloud_range: [xmin, ymin, zmin, xmax, ymax, zmax]
    """
    vx, vy, vz = voxel_size
    xmin, ymin, zmin, xmax, ymax, zmax = point_cloud_range
    
    # 1. Compute Grid Dimensions (align to grid, ensure >= 1)
    dim_x = max(1, int(round((xmax - xmin) / vx)))
    dim_y = max(1, int(round((ymax - ymin) / vy)))
    dim_z = max(1, int(round((zmax - zmin) / vz)))
    
    # 2. Quantize Coordinates
    # Shift by min, divide by size, floor to int
    coors = np.floor((points[:, :3] - np.array([xmin, ymin, zmin])) / np.array([vx, vy, vz])).astype(np.int64)
    
    # 3. Filter Out-of-Bounds
    valid_mask = (
        (coors[:, 0] >= 0) & (coors[:, 0] < dim_x) &
        (coors[:, 1] >= 0) & (coors[:, 1] < dim_y) &
        (coors[:, 2] >= 0) & (coors[:, 2] < dim_z)
    )
    valid_coors = coors[valid_mask]
    valid_points = points[valid_mask]
    
    # 4. Deterministic Unique Identification & Inverse Mapping
    # Sort by coordinates to guarantee deterministic order, then find unique
    sort_idx = np.lexsort((valid_coors[:, 2], valid_coors[:, 1], valid_coors[:, 0]))
    sorted_coors = valid_coors[sort_idx]
    sorted_points = valid_points[sort_idx]
    
    # Find unique voxels and their inverse indices (mapping sorted point index -> unique voxel index)
    unique_voxels, inverse_indices = np.unique(sorted_coors, axis=0, return_inverse=True)
    
    # 5. Enforce Capacity Limits
    num_unique = len(unique_voxels)
    if num_unique > max_voxels:
        # Keep first max_voxels unique voxels (deterministic precedence)
        keep_voxel_indices = np.arange(max_voxels)
        valid_voxel_set = set(keep_voxel_indices)
        # Filter points that map to kept voxels
        point_to_voxel = inverse_indices
        keep_point_mask = np.isin(point_to_voxel, keep_voxel_indices)
        final_coors = unique_voxels[keep_voxel_indices]
        final_points = sorted_points[keep_point_mask]
        final_inverse = point_to_voxel[keep_point_mask]
        # Remap inverse indices to 0..max_voxels-1
        remap = {old: new for new, old in enumerate(keep_voxel_indices)}
        final_inverse = np.array([remap[i] for i in final_inverse])
    else:
        final_coors = unique_voxels
        final_points = sorted_points
        final_inverse = inverse_indices
        
    num_valid_voxels = len(final_coors)
    num_features = points.shape[1]
    
    # 6. Feature Aggregation (Scaled-Mean Reduction)
    voxels = np.zeros((num_valid_voxels, max_num_points, num_features), dtype=np.float32)
    num_points_per_voxel = np.zeros(num_valid_voxels, dtype=np.int32)
    
    for v_idx in range(num_valid_voxels):
        # Gather points for this voxel
        mask = final_inverse == v_idx
        voxel_pts = final_points[mask]
        n_pts = min(len(voxel_pts), max_num_points)
        if n_pts == 0:
            continue
            
        pts_to_use = voxel_pts[:n_pts]
        
        # Scaled-mean reduction for stability
        maxima = np.max(np.abs(pts_to_use), axis=0)
        maxima = np.where(maxima == 0, 1.0, maxima) # avoid div by zero
        normalized = pts_to_use / maxima
        feat_sum = np.sum(normalized, axis=0)
        mean_feat = feat_sum / n_pts * maxima
        
        voxels[v_idx, :n_pts, :] = mean_feat
        num_points_per_voxel[v_idx] = n_pts
        
    return voxels, final_coors, num_points_per_voxel
```

**Edge Cases and Pitfalls:**
*   **Out-of-Bounds Points:** Points outside `point_cloud_range` must be filtered or mapped to invalid indices (e.g., -1) before unique operations to avoid errors [S7, unofficial].
*   **Capacity Limits:** If `num_voxels > max_voxels`, points in excess voxels are dropped [S7, unofficial]. Determinism requires that the "first" voxels (by stable sort order) are kept [S3, S7, unofficial].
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
Hard Voxelization is a fundamental technique in 3D computer vision, particularly for LiDAR-based object detection [S4, S7, unofficial]. The deterministic variant was developed to address the non-reproducibility of atomic-based voxelization, which caused training instability and debugging difficulties in large-scale datasets like nuScenes [S3, S4, unofficial]. It is implemented in the mmdet3d ecosystem and referenced in projects like MapTR [S4, unofficial].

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
