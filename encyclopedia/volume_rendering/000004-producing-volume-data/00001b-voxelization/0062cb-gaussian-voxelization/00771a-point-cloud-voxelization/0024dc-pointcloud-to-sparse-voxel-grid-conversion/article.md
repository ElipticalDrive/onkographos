# Pointcloud to Sparse Voxel Grid Conversion

Also called: Voxelize Point Cloud

## Overview
Pointcloud to Sparse Voxel Grid Conversion maps a set of unstructured 3D points into a discrete, sparse voxel grid representation by assigning each point to a grid cell and extracting the indices or centers of occupied voxels [S1, S3, S4, unofficial]. It solves the problem of converting continuous point cloud data into a structured format suitable for 3D model discretization, spatial analysis, robotic path planning, and occupancy grid generation [S1, unofficial]. Unlike [Hard Voxelization](5345-hard-voxelization.md) which may simply mark occupancy, this method often aggregates features or computes precise voxel centers [S1, S3, unofficial]. It differs from [DCX Points-to-Voxels](3783-dcx-points-to-voxels.md) by potentially using different acceleration structures or aggregation functions, and from [VoxelGrid::CreateFromPointCloudWithinBounds](8505-voxelgrid-createfrompointcloudwithinbounds.md) by not necessarily restricting output to a user-defined bounding box in all implementations [S1, S4, unofficial].

## How it works
**Inputs:**
- Point cloud data: A set of $N$ points, typically stored as a tensor or array of shape $[N, 3]$ containing $(x, y, z)$ coordinates [S3, unofficial]. Optional attributes include colors $[N, 3]$ or normals $[N, 3]$ [S4, unofficial].
- Voxel size (spacing): A scalar or vector defining the dimensions of each voxel cube, e.g., $0.05$ or $\{1, 1, 1\}$ [S1, S2, S3, unofficial].
- Optional parameters: Bounding box (min/max coordinates), downsampling size, outlier removal settings, and aggregation functions for features [S1, S3, unofficial].

**Outputs:**
- Sparse voxel grid: A representation of occupied voxels. Common output formats include:
    - A list of voxel center coordinates $(x, y, z)$ and the associated `voxel_size` [S1, unofficial].
    - A tensor of voxel indices `voxel_xyz_indices` of shape $[N', 3]$ where $N'$ is the number of non-empty voxels [S3, unofficial].
    - A mask or integer array indicating occupied grid cells [S2, S4, unofficial].
    - Aggregated features `voxel_features` of shape $[N', F]$ if input features are provided [S3, unofficial].

**Data Structures:**
- **Voxel Indices:** Integer coordinates $(i, j, k)$ representing the grid cell. Computed as $\lfloor (p - p_{min}) / s \rfloor$ [S3, unofficial].
- **Flat Index:** A single integer representing the voxel in a 1D array, often computed via row-major ordering: $idx = i \cdot (D_y D_z) + j \cdot D_z + k$ [S3, unofficial].
- **Feature Aggregation:** A mapping from original point indices to voxel segment IDs, used to pool features (e.g., mean, max) into the voxel grid [S3, unofficial].

**Steps:**

1. **Load and Preprocess Point Cloud:**
   - Read point cloud from file (e.g., `.ply`, `.pcd`, `.xyz`, `.csv`) [S1, S4, unofficial].
   - Extract coordinates. If CSV/TXT, parse the first three numeric columns [S1, unofficial].
   - (Optional) Downsample the point cloud using voxel grid downsampling if `downsample_size` is specified [S1, unofficial].
   - (Optional) Remove statistical outliers using a neighbor-based filter (e.g., `nb_neighbors=20`, `std_ratio=2.0`) [S1, unofficial].

2. **Compute Bounding Box and Grid Dimensions:**
   - Calculate the minimum coordinates $p_{min} = \min(points)$ [S3, unofficial].
   - Calculate the extent from the point cloud bounds [S2, unofficial].
   - Apply a 0.1% relative padding to the bounding box extent to prevent points from landing exactly on the grid boundary [S2, unofficial].
   - Compute grid dimensions: $D = \lceil extent / spacing \rceil$ [S2, unofficial]. Clamp each dimension to a minimum of 1 to handle planar or collinear clouds [S2, unofficial].

3. **Map Points to Voxel Indices:**
   - For each point $p_i$, compute the raw floating-point coordinate relative to the origin:
     $$ p_{raw} = (p_i - origin) / spacing $$
     Where $origin$ is typically $p_{min}$ or a user-defined min bound [S2, S3, unofficial].
   - Validate the raw coordinate in the float domain: if $p_{raw} < 0$ or $p_{raw} \ge D$, the point is outside the grid and is skipped [S2, unofficial].
   - Cast to integer indices:
     $$ idx = \lfloor p_{raw} \rfloor $$
     This yields `voxel_xyz_indices` of shape $[N, 3]$ [S3, unofficial].

4. **Compute Flat Indices and Aggregate (Sparse Conversion):**
   - Compute a unique flat index for each voxel to handle sparsity:
     $$ flat\_idx = idx_x \cdot (D_y D_z) + idx_y \cdot D_z + idx_z $$
     This yields `voxel_single_number_indices` of shape $[N]$ [S3, unofficial].
   - Identify unique occupied voxels. The set of unique `flat_idx` values represents the sparse grid [S3, unofficial].
   - (Optional) Aggregate features:
     - Use `segment_ids` (the `flat_idx` values) to group points [S3, unofficial].
     - Apply an aggregation function (e.g., `tf.math.unsorted_segment_mean`) to input features $F$ to produce `voxel_features` of shape $[N', F]$ [S3, unofficial].
     - Compute unique voxel indices for the output grid [S3, unofficial].

5. **Extract Voxel Centers:**
   - For each occupied voxel with index $v = (i, j, k)$, compute the center coordinate:
     $$ center = origin + (v + 0.5) \times spacing $$
     Where $origin$ is the minimum coordinate of the grid [S1, S3, unofficial].

6. **Output:**
   - Export the voxel centers and metadata (voxel size, count) to CSV, NPY, or TXT formats [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def pointcloud_to_sparse_voxel_grid(points, voxel_size, origin=None, padding=0.001):
    """
    Convert a point cloud to a sparse voxel grid.
    
    Args:
        points: np.ndarray of shape (N, 3)
        voxel_size: float or np.ndarray of shape (3,)
        origin: np.ndarray of shape (3,), min coordinates. If None, computed from points.
        padding: float, relative padding factor for bounding box.
        
    Returns:
        voxel_centers: np.ndarray of shape (N', 3)
        voxel_size: float or np.ndarray
    """
    # 1. Preprocessing
    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        raise ValueError("Point cloud is empty")
    
    # 2. Compute Bounding Box
    if origin is None:
        origin = np.min(points, axis=0)
    
    extent = np.max(points, axis=0) - origin
    padded_extent = extent * (1.0 + padding)
    
    # 3. Compute Grid Dimensions
    if np.isscalar(voxel_size):
        voxel_size = np.array([voxel_size, voxel_size, voxel_size], dtype=np.float32)
        
    if np.any(voxel_size <= 0):
        raise ValueError("Voxel size must be positive")
        
    dims = np.ceil(padded_extent / voxel_size).astype(np.int32)
    dims = np.maximum(dims, 1)
    
    # 4. Map Points to Voxel Indices
    raw_coords = (points - origin) / voxel_size
    
    # Validate in float domain to handle NaN/Inf and out-of-range
    valid_mask = (raw_coords >= 0.0) & (raw_coords < dims.astype(np.float32))
    valid_points = points[valid_mask]
    valid_raw = raw_coords[valid_mask]
    
    voxel_indices = np.floor(valid_raw).astype(np.int32)
    
    # 5. Compute Flat Indices for Sparsity
    strides = np.array([dims[1] * dims[2], dims[2], 1], dtype=np.int32)
    flat_indices = np.dot(voxel_indices, strides)
    
    # 6. Identify Unique Voxels
    unique_flat_indices, _ = np.unique(flat_indices, return_counts=True)
    num_voxels = len(unique_flat_indices)
    
    # 7. Extract Voxel Centers
    voxel_xyz_indices = np.zeros((num_voxels, 3), dtype=np.int32)
    voxel_xyz_indices[:, 2] = unique_flat_indices % dims[2]
    voxel_xyz_indices[:, 1] = (unique_flat_indices // dims[2]) % dims[1]
    voxel_xyz_indices[:, 0] = unique_flat_indices // (dims[1] * dims[2])
    
    voxel_centers = origin + (voxel_xyz_indices + 0.5) * voxel_size
    
    return voxel_centers, voxel_size
```

**Edge Cases and Pitfalls:**
- **Precision Collapse:** For distant small clouds, float32 precision may cause padding to be negligible, leading to zero extent and division by zero or invalid dimensions. Use float64 for bounding box arithmetic or add an absolute epsilon floor [S2, unofficial].
- **Out-of-Range Points:** Points outside the defined grid are silently dropped. This can result in an empty grid if the bounds are incorrect. Emit warnings for skipped points [S2, unofficial].
- **Integer Overflow:** The product of grid dimensions can overflow standard integer types. Validate `dims` product before allocation [S2, unofficial].
- **Empty/Planar Clouds:** Planar or collinear clouds may result in zero dimensions. Clamp dimensions to at least 1 [S2, unofficial].
- **NaN/Inf:** Unvalidated floating-point coordinates can produce undefined behavior when cast to integers. Validate in the float domain before casting [S2, unofficial].

## Subtopics

### [DCX Points-to-Voxels](3783-dcx-points-to-voxels.md)
DCX Points-to-Voxels converts a set of 3D points into a sparse voxel grid by mapping each point to a discrete voxel index within a defined bounding box, storing occupancy in a 3D integer array, and computing the centroid of points within each occupied voxel. It aggregates point positions and optional colors into grid cells defined by a resolution and bounding box. Choose this method when you need explicit centroid computation and feature aggregation within a fixed bounding box. [DCX Points-to-Voxels](3783-dcx-points-to-voxels.md)

### [VoxelGrid::CreateFromPointCloudWithinBounds](8505-voxelgrid-createfrompointcloudwithinbounds.md)
`VoxelGrid::CreateFromPointCloudWithinBounds` converts an unstructured 3D point cloud into a structured 3D grid (voxel grid) representation, restricting the output to a user-defined bounding box. It solves the problem of mapping continuous point coordinates to discrete grid indices while ignoring points that fall outside the specified bounds. Unlike [DCX Points-to-Voxels](3783-dcx-points-to-voxels.md) which may use different acceleration structures, this method relies on a direct hash-map accumulation of points within a fixed voxel size anchored at `min_bound`. It is significantly faster than mesh-based voxelization methods but may produce gaps or incorrect density if the input point cloud scale changes relative to the fixed `min_bound` and `voxel_size`. Choose this method when you need strict bounding box constraints and high performance for large point clouds. [VoxelGrid::CreateFromPointCloudWithinBounds](8505-voxelgrid-createfrompointcloudwithinbounds.md)

### [Multi-Plane Point Cloud Voxelization and Weight Aggregation](12101-multi-plane-point-cloud-voxelization-and-weight-aggregation.md)
A pre-processing pipeline that projects a 3D point cloud onto multiple parallel planes (voxels) based on depth, groups points by their projected 2D grid location and depth bin, and computes aggregation weights for rendering. It solves the problem of efficiently organizing sparse point cloud data for multi-plane projection rendering by reducing outliers and grouping points spatially. Unlike standard point cloud rasterization which may suffer from z-fighting or require complex sorting, this method aggregates points into discrete depth bins and blends them front-to-back using a visibility mask. Choose this method for multi-plane rendering pipelines where depth ordering and weight aggregation are critical. [Multi-Plane Point Cloud Voxelization and Weight Aggregation](12101-multi-plane-point-cloud-voxelization-and-weight-aggregation.md)

### [Point Cloud I/O](15926-point-cloud-i-o.md)
Point Cloud I/O reads and writes point cloud data in the PLY format, extracting positions, colors, and normals. It focuses on file format parsing and writing rather than spatial mapping. Choose this method when you need to load or save point cloud data in standard formats before or after voxelization. [Point Cloud I/O](15926-point-cloud-i-o.md)

### [Point Cloud to Occupancy Grid Conversion with Camera FOV Filtering](22169-point-cloud-to-occupancy-grid-conversion-with-camera-fov-fil.md)
This method converts a LiDAR point cloud into a 3D occupancy grid by filtering points based on the camera's Field of View (FOV) and projecting them into voxel coordinates. It differs from general voxelization by strictly limiting the input points to those visible within the camera's intrinsic and extrinsic parameters, ensuring the resulting grid aligns with the visual sensor's perspective. Choose this method for sensor-specific occupancy grid generation where only visible points are relevant. [Point Cloud to Occupancy Grid Conversion with Camera FOV Filtering](22169-point-cloud-to-occupancy-grid-conversion-with-camera-fov-fil.md)

## Operating characteristics
- **Time Complexity:** $O(N)$ for point cloud scan and index computation, where $N$ is the number of points [S2, S3, unofficial]. Grid dimension computation is $O(1)$ or $O(D)$ depending on implementation [S2, unofficial].
- **Memory Complexity:** $O(N)$ for storing input points and intermediate indices. Output sparse grid size is $O(N')$ where $N'$ is the number of occupied voxels, typically $N' \le N$ [S2, S3, unofficial].
- **Measured Performance:** Open3D-based implementations process moderate clouds efficiently [S1, unofficial]. Out-of-core implementations handle large clouds by using write-behind buffers to sort indices and reduce I/O thrashing [S2, unofficial].
- **Strengths:** Simple to implement, efficient for sparse data, supports feature aggregation [S1, S3, unofficial].
- **Limitations:** Sensitive to voxel size selection, may produce gaps if point density is low, precision issues with distant clouds [S1, S2, unofficial].
- **When to Use:** When you need a quick discretization of point cloud data for volume rendering, spatial indexing, or occupancy grid generation [S1, unofficial].
- **When Not to Use:** When high-fidelity surface reconstruction is required, or when the point cloud is extremely dense and memory is constrained [G].

## Background
Point cloud voxelization is a fundamental technique in 3D computer vision and graphics [G]. It was popularized by libraries like Open3D [S1, unofficial] and TensorFlow-based tools like DCX [S3, unofficial]. The method is widely used in robotics for path planning, in autonomous driving for occupancy grid mapping, and in 3D printing for model discretization [S1, unofficial]. Early implementations focused on simple occupancy marking, while modern variants support feature aggregation and sparse data structures for efficiency [S3, S4, unofficial].

## Sources
[S1] Guda108/3D-Voxelization-GUI, https://github.com/Guda108/3D-Voxelization-GUI, fetched 2026-10-27 (unofficial)
[S2] FILT: Voxelize Point Cloud, https://github.com/BlueQuartzSoftware/simplnx/pull/1724, fetched 2026-10-27 (unofficial)
[S3] https://github.com/google-research/google-research/blob/master/tf3d/utils/voxel_utils.py, fetched 2026-10-27 (unofficial)
[S4] How to Voxelize Meshes and Point Clouds in Python - Medium, https://medium.com/data-science/how-to-voxelize-meshes-and-point-clouds-in-python-ca94d403f81d, fetched 2026-10-28 (unofficial)
[S5] Point Cloud Voxelization - topoGenesis, https://topogenesis.readthedocs.io/notebooks/point_cloud_voxelization/, fetched 2026-10-28 (unofficial)
[S6] FileToVox, https://github.com/Zarbuz/FileToVox, fetched 2026-10-29 (unofficial)
[S7] AcademySoftwareFoundation/openvdb, https://github.com/AcademySoftwareFoundation/openvdb, fetched 2026-10-27 (unofficial)
[S8] VOXELIZATION TECHNIQUES: DATA SEGMENTATION AND DATA MODELLING FOR 3D BUILDING MODELS, https://doi.org/10.5194/isprs-archives-xlviii-4-w3-2022-149-2022, fetched 2026-10-28
