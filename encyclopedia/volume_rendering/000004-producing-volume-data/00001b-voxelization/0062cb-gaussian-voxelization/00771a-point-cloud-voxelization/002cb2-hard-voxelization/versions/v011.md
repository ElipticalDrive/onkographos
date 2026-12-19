# Hard Voxelization
## Overview
Hard Voxelization converts an unstructured 3D point cloud into a fixed-size, regular voxel grid by partitioning space into cubic cells, aggregating point attributes within each cell, and outputting a single representative point (typically the centroid) per occupied voxel [G]. It solves the problem of downsampling dense, irregular point clouds into a structured format suitable for efficient neural network processing or volume rendering [G]. Unlike its sibling [Fast Deterministic GPU Voxelization (Sort-Scatter)](3806-fast-deterministic-gpu-voxelization-sort-scatter.md), which uses parallel sorting for speed, this method relies on explicit coordinate quantization and unique-coordinate identification to guarantee bit-identical, reproducible output order regardless of hardware execution order [G].

## Shared principles
The core mechanism involves mapping continuous 3D coordinates to discrete integer grid indices using floor division relative to a bounding box origin, followed by aggregation of point features within each occupied cell [S1, unofficial].

**Coordinate Quantization:**
For a point $p$ with coordinates $(x, y, z)$, a bounding box defined by $[x_{min}, y_{min}, z_{min}, x_{max}, y_{max}, z_{max}]$, and voxel sizes $[v_x, v_y, v_z]$, the voxel indices $(i, j, k)$ are computed as:
$$
i = \left\lfloor \frac{x - x_{min}}{v_x} \right\rfloor, \quad
j = \left\lfloor \frac{y - y_{min}}{v_y} \right\rfloor, \quad
k = \left\lfloor \frac{z - z_{min}}{v_z} \right\rfloor
$$
[S1, unofficial].

**Grid Dimensions:**
The dimensions of the voxel grid $(D_x, D_y, D_z)$ are calculated based on the bounding box and voxel size [S1, unofficial]. Implementations vary between ceiling and rounding:
$$
D_x = \max(1, \lceil \frac{x_{max} - x_{min}}{v_x} \rceil) \quad \text{or} \quad D_x = \text{round}\left(\frac{x_{max} - x_{min}}{v_x}\right)
$$
[S1, unofficial].

**Aggregation:**
Points mapping to the same voxel index are aggregated [G]. Standard aggregation computes the centroid (mean) of coordinates and features [G]. To ensure numerical stability during summation, a scaled-mean reduction is used: find the maximum absolute feature value `maxima` for the voxel, normalize features by dividing by `maxima`, accumulate, divide by the point count, and rescale by multiplying by `maxima` [G].

**Determinism:**
To guarantee reproducible output order, unique voxel coordinates are identified using stable sorting (e.g., `np.unique` or `at::unique_dim`) rather than atomic operations, which do not guarantee order [G]. See [Hard Voxelization (Deterministic)](3321-hard-voxelization-deterministic.md) for details [G].

## Subtopics

### [Multiscale Hard Voxelization](3319-multiscale-hard-voxelization.md)
Simultaneously voxelizes a LiDAR point cloud into multiple spatial resolutions in a single pass, outputting voxel features, coordinates, and point counts for each scale. It differs from standard single-scale hard voxelization by iterating over a list of voxel sizes and storing results in separate memory blocks indexed by scale index. Choose it when multi-resolution processing is required without multiple passes. Provides a 10% speed improvement over ordinary single-scale voxelization operators on an NVIDIA RTX 3090.

### [Hard Voxelization (Deterministic)](3321-hard-voxelization-deterministic.md)
Converts an unstructured 3D point cloud into a fixed-size, regular voxel grid by partitioning space into cubic cells, aggregating point attributes within each cell, and outputting a single representative point (typically the centroid) per occupied voxel. It solves the problem of downsampling dense, irregular point clouds into a structured format suitable for efficient neural network processing or volume rendering. Unlike its sibling [Fast Deterministic GPU Voxelization (Sort-Scatter)](3806-fast-deterministic-gpu-voxelization-sort-scatter.md), which uses parallel sorting for speed, this method relies on explicit coordinate quantization and unique-coordinate identification to guarantee bit-identical, reproducible output order regardless of hardware execution order. Choose it when deterministic, reproducible output is critical. It differs from [Grid Pooling (Max Pooling over Points)](4327-grid-pooling-max-pooling-over-points.md) by computing centroids (averages) rather than maximum values.

### [Dynamic Voxelization (Coordinate Only)](3347-dynamic-voxelization-coordinate-only.md)
Computes the discrete voxel coordinates for each point in a point cloud without assigning them to a fixed-size voxel grid structure or handling duplicate merging. It is used when `max_points` is set to -1, effectively bypassing the aggregation and duplicate-handling stages of standard hard voxelization. Choose it when only coordinate mapping is needed without grid constraints.

### [Point Cloud Voxelization Visualization](5628-point-cloud-voxelization-visualization.md)
Renders the occupancy of a voxelized point cloud by mapping discrete voxel indices to world coordinates and drawing them as geometric primitives (points, solid cubes, or wireframes). It serves as a debugging and inspection tool for voxelization pipelines, allowing users to verify grid alignment, bounding box constraints, and point aggregation results. Unlike [Hard Voxelization](5345-hard-voxelization.md), which focuses on the computational mapping and aggregation of points into a dense grid structure, this method focuses on the *visual representation* of the resulting voxel grid, often supporting multiple rendering modes (point cloud, solid, wireframe) and bounding box types (AABB or custom). Choose it for pipeline debugging. It differs from [Point Cloud Projection with Depth Sorting](18548-point-cloud-projection-with-depth-sorting.md) by rendering the 3D voxel structure directly rather than projecting it onto a 2D image plane with depth resolution.

### [Point Cloud Simplification via Voxel-based Probabilistic Sub-sampling](12115-point-cloud-simplification-via-voxel-based-probabilistic-sub.md)
Reduces point cloud density by grouping points into a 3D grid and probabilistically selecting a fixed number of points per voxel. It builds on [Hard Voxelization](5345-hard-voxelization.md) by replacing deterministic aggregation with a stochastic selection process that enforces a strict capacity limit per voxel while preserving the statistical distribution of the input. Unlike sibling methods that use fixed rules or multiscale approaches, this technique ensures sparse voxels are sampled proportionally rather than discarded, making it suitable for scenes with varying densities where memory constraints require a predictable output size.

### [Adaptive Voxelization](15033-adaptive-voxelization.md)
A discretization technique for 3D Gaussian Splatting (3DGS) data that dynamically adjusts voxel resolution based on Gaussian volume and spatial redundancy to reduce the number of Gaussians and encoding bitrate. Unlike uniform voxelization, which applies a fixed maximum octree depth to all regions, this method assigns high resolution to large-volume Gaussians and low resolution to dense regions of small Gaussians, avoiding the large positional errors and excessive bitrate associated with uniform approaches. Choose it for 3DGS compression and rendering optimization.

### Optimized Hard Voxelization (Sparse Hashing)
- **Definition:** Reformulates hard voxelization as a sparse hashing problem to map points to voxel indices and reduce features efficiently [S1, unofficial].
- **Steps:** 1. Obtain sparse indices using `torch.unique` [S1, unofficial]. 2. Perform hash-reduce using `atomicMax` [S1, unofficial].
- **Pitfalls:** Non-deterministic; hash-reduce kernel execution order is undefined, causing different runs to discard different portions of points [S1, unofficial].
- **Complexity:** $O(n \log n)$ for index retrieval, $O(n)$ for hash-reduce [S1, unofficial].

## Background
Hard voxelization is a foundational technique in 3D computer vision, particularly for LiDAR-based perception tasks such as autonomous driving and object detection [G]. It allows for the conversion of sparse, unstructured point data into a dense, grid-based representation that can be processed by 2D convolutional neural networks (CNNs) or 3D CNNs [G]. The deterministic variant ensures reproducibility in training and inference, which is critical for debugging and benchmarking [G].

## Sources
[S1] [Potential Performance Improvement] Hard voxelization could have a much faster implementation (at the cost of determinism)., https://github.com/open-mmlab/mmdetection3d/issues/894, fetched 2026-10-26 (unofficial)
