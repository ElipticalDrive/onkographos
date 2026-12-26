# Point Cloud Voxelization

Also called: Pointcloud to Dense Voxel Grid Conversion, Topological Voxelization for Point Clouds, Voxelization from Point Cloud

## Overview

Point Cloud Voxelization converts an unstructured set of 3D points (0D primitives) embedded in $\mathbb{R}^3$ into a discrete 3D voxel grid [S1, S8]. It solves the problem of discretizing continuous geometric data for downstream processing by mapping each point to a specific voxel index based on its spatial coordinates [S4, S6, unofficial]. Unlike [Gaussian Voxelization](8884-gaussian-voxelization.md), which aggregates Gaussian distributions into unique voxels with associated features for neural rendering, Point Cloud Voxelization typically assigns occupancy or aggregates raw point features (e.g., color, intensity) directly into grid cells [S3][S7, unofficial]. It differs from [Hard Voxelization](5345-hard-voxelization.md) by supporting topological intersection targets for connectivity control (e.g., 6 or 26-connected voxels) [S1, S8], whereas Hard Voxelization strictly enforces fixed-size regular grids with centroid averaging [G].

## How it works

**Inputs and Outputs:**
*   **Input:** A point cloud $P = \{p_i\}_{i=1}^N$, where each point $p_i$ has 3D coordinates $(x_i, y_i, z_i)$ and optionally associated features $f_i$ (e.g., color, intensity) [S4, S7, unofficial].
*   **Parameters:**
    *   `voxel_size`: A scalar or vector $(v_x, v_y, v_z)$ defining the physical dimensions of each voxel [S4, S6, unofficial].
    *   `grid_range` or `bounding_box`: Defines the spatial extent of the output grid, specified as $[min_x, min_y, min_z, max_x, max_y, max_z]$ or derived from point bounds [S4, S6, unofficial].
    *   `segment_func`: An aggregation function (e.g., mean, sum) for combining features of multiple points within a single voxel [S7, unofficial].
*   **Output:** A voxel grid representation. This can be a dense tensor (e.g., TensorFlow/PyTorch tensor) [S7, unofficial], a sparse structure (e.g., dictionary or sparse array) [S4, S6, unofficial], or a derived 2D projection [S5, unofficial].

**Data Structures:**
1.  **Dense Grid (Tensor):** A 4D tensor of shape $(G_x, G_y, G_z, F)$, where $G$ are grid dimensions and $F$ is the feature dimension [S7, unofficial].
2.  **Sparse Grid (NumPy/JIT):**
    *   `coor_to_voxelidx`: A 3D integer array of shape $(G_z, G_y, G_x)$ initialized to $-1$, mapping voxel coordinates to a sparse linear index [S4, unofficial].
    *   `voxels`: A 3D array of shape $(N_{max}, M_{max}, D)$ storing point data, where $N_{max}$ is max voxels, $M_{max}$ is max points per voxel, and $D$ is data dimension [S4, unofficial].
    *   `coordinates`: A 2D array of shape $(N_{max}, 3)$ storing the grid coordinates of active voxels [S4, unofficial].
    *   `num_points_per_voxel`: A 1D array of shape $(N_{max})$ storing the count of points in each voxel [S4, unofficial].
3.  **Julia VoxelGrid:** Contains a `boolean_grid` (BitArray) for occupancy and a `Dict{VoxelId, Vector{Int}}` mapping voxel IDs to lists of point indices [S6, unofficial].

**Algorithm Steps:**

1.  **Define Grid Bounds and Size:**
    *   If `grid_range` is provided, compute grid dimensions:
        $$ G_x = \lfloor \frac{max_x - min_x}{v_x} \rfloor, \quad G_y = \lfloor \frac{max_y - min_y}{v_y} \rfloor, \quad G_z = \lfloor \frac{max_z - min_z}{v_z} \rfloor $$
        [S4, S7, unofficial].
    *   If bounds are derived from points, compute `MinBound` and `MaxBound` using floor/ceiling division to align with voxel grid:
        $$ MinBound = (\lfloor \frac{x_{min}}{v} \rfloor \cdot v, \dots), \quad MaxBound = (\lceil \frac{x_{max}}{v} \rceil \cdot v, \dots) $$
        [S6, unofficial].

2.  **Compute Voxel Indices:**
    For each point $p_i = (x_i, y_i, z_i)$:
    $$ idx_x = \lfloor \frac{x_i - min_x}{v_x} \rfloor, \quad idx_y = \lfloor \frac{y_i - min_y}{v_y} \rfloor, \quad idx_z = \lfloor \frac{z_i - min_z}{v_z} \rfloor $$
    [S4, S6, S7, unofficial].
    *   *Clamping/Discarding:* Points outside the grid bounds are either discarded via a mask [S4, unofficial] or clamped to the nearest edge voxel index (0 or $G-1$) [S7, unofficial].

3.  **Map to Sparse/Dense Structure:**
    *   **Dense (TensorFlow):** Flatten the 3D index $(idx_x, idx_y, idx_z)$ to a 1D segment ID:
        $$ segment\_id = idx_x \cdot (G_y \cdot G_z) + idx_y \cdot G_z + idx_z $$
        [S7, unofficial].
    *   **Sparse (NumPy/JIT):** Use `coor_to_voxelidx[idx_z, idx_y, idx_x]` to retrieve or assign a unique voxel ID. If $-1$, assign a new ID from a counter [S4, unofficial].

4.  **Aggregate Features:**
    *   **Dense:** Apply `segment_func` (e.g., `tf.math.unsorted_segment_mean`) to aggregate point features $f_i$ into the voxel grid using `segment_ids` [S7, unofficial].
    *   **Sparse:** Store point data directly into the `voxels` array at `voxels[voxel_id, num_points_per_voxel[voxel_id]]` if capacity allows [S4, unofficial].
    *   **Occupancy:** Set `boolean_grid[idx_z, idx_y, idx_x] = true` [S6, unofficial].

5.  **Topological Connectivity (Optional):**
    For specific connectivity requirements (e.g., 6-connected vs 26-connected), the method may iterate over intersection targets dual to the 0D point (e.g., 2D faces in 3D space) to determine if a voxel should be included, ensuring "minimally thin" representation [S1, S8].

**Pseudocode (Sparse NumPy/JIT Implementation):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def point_cloud_voxelization_sparse(points, voxel_size, grid_range, max_points_in_voxel=60, max_num_voxels=20000):
    """
    Converts 3D point cloud to a sparse voxel grid.
    points: (num_points, num_features), first 3 are x, y, z.
    voxel_size: (3,) array [width, length, height].
    grid_range: (6,) array [min_x, min_y, min_z, max_x, max_y, max_z].
    """
    points_copy = points.copy()
    
    # 1. Compute grid size
    grid_size = np.floor((grid_range[3:] - grid_range[:3]) / voxel_size).astype(np.int32)
    
    # 2. Initialize data structures
    # coor_to_voxelidx maps (z, y, x) -> sparse voxel index
    coor_to_voxelidx = np.full((grid_size[2], grid_size[1], grid_size[0]), -1, dtype=np.int32)
    voxels = np.zeros((max_num_voxels, max_points_in_voxel, points_copy.shape[-1]), dtype=points_copy.dtype)
    coordinates = np.zeros((max_num_voxels, 3), dtype=np.int32)
    num_points_per_voxel = np.zeros(max_num_voxels, dtype=np.int32)
    
    # 3. Compute initial voxel coordinates for all points
    # Note: grid_range[:3] is min_x, min_y, min_z
    coor = np.floor((points_copy[:, :3] - grid_range[:3]) / voxel_size).astype(np.int32)
    
    # 4. Create mask for points within grid bounds
    mask = (
        (coor[:, 0] >= 0) & (coor[:, 0] < grid_size[0]) &
        (coor[:, 1] >= 0) & (coor[:, 1] < grid_size[1]) &
        (coor[:, 2] >= 0) & (coor[:, 2] < grid_size[2])
    )
    coor = coor[mask, ::-1] # Reverse axis order to (z, y, x) for memory layout
    points_copy = points_copy[mask]
    
    voxel_num = 0
    for i, c in enumerate(coor):
        # c is (z, y, x)
        voxel_id = coor_to_voxelidx[c[0], c[1], c[2]]
        
        if voxel_id == -1:
            # New voxel
            if voxel_num >= max_num_voxels:
                break
            voxel_id = voxel_num
            voxel_num += 1
            coor_to_voxelidx[c[0], c[1], c[2]] = voxel_id
            coordinates[voxel_id] = c
            
        n_pts = num_points_per_voxel[voxel_id]
        if n_pts < max_points_in_voxel:
            voxels[voxel_id, n_pts] = points_copy[i]
            num_points_per_voxel[voxel_id] += 1
            
    return voxels[:voxel_num], coordinates[:voxel_num], num_points_per_voxel[:voxel_num]
```

## Subtopics

### [Octree Construction for Point Clouds](1070-octree-construction-for-point-clouds.md)
Octree Construction for Point Clouds builds a hierarchical spatial data structure from an unstructured set of 3D points to enable efficient rendering, culling, and level-of-detail management. It solves the problem of organizing dense or sparse point clouds into a tree where internal nodes partition space into eight octants and leaf nodes store point subsets, allowing renderers to traverse only visible or relevant parts of the scene. Unlike flat voxel grids which waste memory on empty space, or fixed-depth trees which may over-subdivide sparse regions, this method recursively subdivides only occupied volumes, balancing memory efficiency with spatial precision. It differs from [Hard Voxelization](5345-hard-voxelization.md) by maintaining a hierarchical tree structure rather than a flat grid.

### [Point Resampling with Neighbor Masking](2710-point-resampling-with-neighbor-masking.md)
Point Resampling with Neighbor Masking resamples a point cloud based on active and neighbor status, supporting partial, percentage, and full resampling strategies. It operates within the context of tetrahedral grid generation for volume rendering, specifically as part of the TetWeave pipeline. The method selectively retains or discards points by evaluating their spatial relationship to active regions in the underlying Signed Distance Field (SDF) and tetrahedral connectivity.

### [Voxels to Points Projection](3172-voxels-to-points-projection.md)
Voxels to Points Projection maps features from a dense 3D voxel grid back to specific points in an original point cloud using a pre-computed point-to-voxel mapping. It solves the problem of aggregating dense voxel grid data onto sparse, unstructured point clouds, enabling downstream tasks like volume rendering or segmentation where point-wise features are required. It differs from its parent, [Point Cloud Voxelization](1000-point-cloud-voxelization.md), by relying on a direct integer index mapping rather than geometric projection, making it suitable for cases where voxelization has already established a deterministic correspondence between points and voxels.

### [Pointcloud to Sparse Voxel Grid Conversion](3416-pointcloud-to-sparse-voxel-grid-conversion.md)
Pointcloud to Sparse Voxel Grid Conversion maps a set of unstructured 3D points into a discrete, sparse voxel grid representation by assigning each point to a grid cell and extracting the indices or centers of occupied voxels. It solves the problem of converting continuous point cloud data into a structured format suitable for 3D model discretization, spatial analysis, robotic path planning, and occupancy grid generation. Unlike [Hard Voxelization](5345-hard-voxelization.md) which may simply mark occupancy, this method often aggregates features or computes precise voxel centers. It differs from [DCX Points-to-Voxels](3783-dcx-points-to-voxels.md) by potentially using different acceleration structures or aggregation functions, and from [VoxelGrid::CreateFromPointCloudWithinBounds](8505-voxelgrid-createfrompointcloudwithinbounds.md) by not necessarily restricting output to a user-defined bounding box in all implementations.

### [Point Sampling from Mesh](3786-point-sampling-from-mesh.md)
Point Sampling from Mesh generates a surface point cloud by directly sampling points from the mesh triangles. It solves the problem of converting explicit triangular mesh representations into discrete point sets for downstream tasks such as Signed Distance Field (SDF) computation, neural rendering initialization, or physics simulation. It differs from sibling methods that rely on spatial proximity constraints (e.g., [KD-Tree Guided Point Cloud Sampling](4715-kd-tree-guided-point-cloud-sampling.md)) by using direct geometric probability over triangle surfaces.

### [Ray Model Voxelization](4688-ray-model-voxelization.md)
Ray Model Voxelization converts sparse LiDAR point clouds into dense 3D occupancy grids by tracing rays from sensor origins to detected points, classifying voxels as free, occupied, or unobserved. It distinguishes itself from topological methods by explicitly modeling the sensor's line-of-sight to differentiate between empty space traversed by rays and space never observed, a critical distinction for temporal consistency in autonomous driving datasets.

### [Two-stage training with adaptive point cloud generation](4714-two-stage-training-with-adaptive-point-cloud-generation.md)
This method expands the scene representation for point cloud voxelization by generating a supplemental point cloud based on the bounding volume of existing points. It splits training into two stages, generating additional points after the first stage to enable denser sampling in the second.

### [Hard Voxelization](5345-hard-voxelization.md)
Hard Voxelization converts an unstructured 3D point cloud into a fixed-size, regular voxel grid by partitioning space into cubic cells, aggregating point attributes within each cell, and outputting a single representative point (typically the centroid) per occupied voxel [G]. It solves the problem of downsampling dense, irregular point clouds into a structured format suitable for efficient neural network processing or volume rendering [G]. Unlike its sibling [Fast Deterministic GPU Voxelization (Sort-Scatter)](3806-fast-deterministic-gpu-voxelization-sort-scatter.md), which uses parallel sorting for speed, this method relies on explicit coordinate quantization and unique-coordinate identification to guarantee bit-identical, reproducible output order regardless of hardware execution order [G].

### [Voxel-based Void Ratio Computation](6679-voxel-based-void-ratio-computation.md)
This method computes a void ratio field from a legacy ASCII VTK particle point cloud by binning particle centers into cubic voxels, calculating the solid volume via sphere-box intersection integration, and assigning the resulting void ratio to all particles in the voxel. It focuses on precise geometric volume accounting rather than visual approximation.

### [Point Cloud Cropping and Downsampling](7057-point-cloud-cropping-and-downsampling.md)
This method reduces point cloud density by first restricting points to a specified spatial volume and then applying a downsampling algorithm, either voxel-based or uniform. It sets itself apart by providing a direct choice between spatial binning and cardinality reduction within a single pipeline.

### [Grid Partitioning by Cell Size](15111-grid-partitioning-by-cell-size.md)
Grid Partitioning by Cell Size divides 3D space into a regular, axis-aligned grid of cubic cells defined by a uniform spacing parameter, mapping input points to voxel indices via floor-based arithmetic [G]. It differs from adaptive methods (like [Octree Construction for Point Clouds](1070-octree-construction-for-point-clouds.md)) by using a fixed resolution regardless of local density, and from [Hard Voxelization](5345-hard-voxelization.md) by strictly enforcing cubic cell geometry and uniform spacing across all axes [G].

### [Voxel Metrics Computation](15239-voxel-metrics-computation.md)
Voxel Metrics Computation is a versatile voxelization function in the `lidR` R package that returns a `lasmetrics3d` object. It is designed for elaborate voxel metrics computation rather than simple grid binning. It differs from sibling methods like [Hard Voxelization](5345-hard-voxelization.md) by using a user-defined formula to compute arbitrary metrics per voxel instead of fixed aggregation rules.

### E57 Import and Pre-processing
Parses E57 files using a native plugin to retrieve position and color data [S9, unofficial]. Computes componentwise min and max coordinates to store as the axis-aligned bounding box (AABB) for the entire cloud [S9, unofficial]. Sorts points via Z-order and shuffles them by swapping every other batch with a batch from the end of the scan data in constant time [S9, unofficial]. Identifies LOD points (closest to center of 1x1x1m, 0.5x0.5x0.5m, 0.25x0.25x0.25m cubes) and writes LOD metadata into the alpha component of the color data [S9, unofficial]. Writes all data into a custom binary file format with header data [S9, unofficial].

### Discrete Octree Update
Helper for `insertPointCloud()` that computes all octree nodes affected by a point cloud integration at once by discretizing the scan first [S10]. Occupied nodes have preference over free ones [S10]. Results in fewer raycasts (speedup) but a slightly different result than `computeUpdate()` [S10]. Parameter `maxrange` (double) controls the maximum range for raycasting, where -1 means unlimited [S10].

## Operating characteristics

*   **Time Complexity:** $O(N)$ for computing voxel indices and aggregating points, where $N$ is the number of points [S4, S7, unofficial]. Sparse implementations avoid iterating over empty space, making them efficient for sparse clouds [S4, unofficial].
*   **Memory Complexity:**
    *   Dense: $O(G_x \cdot G_y \cdot G_z \cdot F)$, which can be prohibitive for large volumes or high resolution [S7, unofficial].
    *   Sparse: $O(V \cdot M)$, where $V$ is the number of occupied voxels and $M$ is the max points per voxel [S4, unofficial].
*   **Performance:** JIT-compiled versions (e.g., Numba) offer significant speedups over pure Python loops by avoiding interpreter overhead [S4, unofficial].
*   **Strengths:** Simple to implement; provides direct spatial discretization; supports feature aggregation [S3][S7, unofficial].
*   **Limitations:** Fixed resolution may lead to loss of detail; sparse structures require careful memory management; points outside bounds are discarded [S4, unofficial] or clamped to the nearest edge [S7, unofficial], potentially losing data.
*   **When to use:** When a regular grid representation is required for downstream processing [S7, unofficial].
*   **When not to use:** When memory efficiency is critical for sparse scenes (consider Octrees) or when preserving exact geometric boundaries without discretization error is required [S1, S8].

## Background

Point Cloud Voxelization is an extension of topological voxelization methods, specifically devised for voxelizing 0D point cloud data [S1, S8]. The topological approach, mathematically described by Laine [1], uses intersection targets dual to the input dimension to ensure desired connectivity levels (e.g., 6 or 26-connected) in the output [S1, S8]. For 0D points in 3D space, the dual intersection target is a 2D face [S1]. This method ensures the resulting voxel grid is "minimally thin" while preserving topological properties [S1]. The algorithm iterates over point primitives rather than all possible voxels, improving efficiency for large datasets [S8]. It is used in geospatial applications and LiDAR processing [S1][S5, unofficial].

## Sources

[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S3] Voxelization — Open3D 0.12.0 documentation, https://www.open3d.org/docs/0.12.0/tutorial/geometry/voxelization.html, fetched 2026-10-26
[S4] danielhavir/voxelize3d, https://github.com/danielhavir/voxelize3d, fetched 2026-10-27 (unofficial)
[S5] eternalscholar/Transforming-3D-LiDAR-point-cloud-data-to-2D-images-through-voxelization, https://github.com/eternalscholar/Transforming-3D-LiDAR-point-cloud-data-to-2D-images-through-voxelization, fetched 2026-10-27 (unofficial)
[S6] sgffoen/PointCloudVoxelization, https://github.com/sgffoen/PointCloudVoxelization, fetched 2026-10-27 (unofficial)
[S7] https://github.com/google-research/google-research/blob/master/tf3d/utils/voxel_utils.py, fetched 2026-10-27 (unofficial)
[S8] Voxelization algorithms for geospatial applications, https://www.sciencedirect.com/science/article/pii/S2215016116000029, fetched 2026-10-29
[S9] How we render extremely large point clouds — Magnopus, https://www.magnopus.com/blog/how-we-render-extremely-large-point-clouds, fetched 2026-10-26 (unofficial)
[S10] octomap: octomap::OcTree Class Reference, https://octomap.github.io/octomap/doc/classoctomap_1_1OcTree.html, fetched 2026-10-24
