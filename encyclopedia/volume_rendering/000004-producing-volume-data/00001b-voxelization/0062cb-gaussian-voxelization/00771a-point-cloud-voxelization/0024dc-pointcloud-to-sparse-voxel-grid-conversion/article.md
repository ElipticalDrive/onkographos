# Pointcloud to Sparse Voxel Grid Conversion

Also called: Voxelize Point Cloud

## Overview
This method converts an unstructured 3D point cloud into a sparse voxel grid representation by mapping continuous point coordinates to discrete voxel indices within a defined bounding box, storing occupancy, and optionally aggregating features [S1, S3, S4, unofficial]. It solves the problem of discretizing continuous geometric data for downstream rendering, reconstruction, or spatial analysis tasks [S1, unofficial]. Unlike direct occupancy mapping which may ignore feature aggregation, this method prioritizes structured sparse representation suitable for neural rendering pipelines [S1, S3, unofficial]. It differs from mesh-based voxelization by operating directly on 0D primitives without surface reconstruction [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A point cloud dataset containing $N$ points. Each point $i$ has a position $\mathbf{p}_i \in \mathbb{R}^3$ and optionally features $\mathbf{f}_i \in \mathbb{R}^F$ (e.g., color, normals) [S3, S4, unofficial].
*   **Parameters:**
    *   `voxel_size` or `spacing`: The side length of a voxel cube. Default is 0.05 [S1, unofficial] or {1,1,1} if not user-settable [S2, unofficial]. Must be $> 0$ [S2, unofficial].
    *   `downsample_size`: Size for initial voxel downsampling. Default 0.03 [S1, unofficial].
    *   `remove_outliers`: Boolean flag for statistical outlier removal. Default `nb_neighbors`=20, `std_ratio`=2.0 [S1, unofficial].
    *   `padding`: Relative bounding box expansion factor to prevent boundary collisions. Default 0.1% (0.001) [S2, unofficial].
*   **Output:** A sparse voxel grid. In TensorFlow implementations, this includes `voxel_features` (tensor $[N', F]$), `voxel_indices` (tensor $[N', 3]$), and `segment_ids` (tensor $[N]$) [S3, unofficial]. In C++/Python implementations, this is a list of voxel center coordinates or a binary mask array [S1, S2, S4, unofficial].

**Data Structures:**
*   **Voxel Indices:** 3D integer coordinates $(x, y, z)$ identifying the grid cell [S3, unofficial].
*   **Flat Index:** A single integer representing the voxel in a 1D array, computed as $x \cdot D_y D_z + y \cdot D_z + z$, where $D$ are grid dimensions [S3, unofficial].
*   **Mask Store:** A 1D array of `uint8` values indexed by the flat voxel index, storing occupancy (1 if occupied, 0 otherwise) [S2, unofficial].

**Steps:**

1.  **Load and Validate Input:**
    Read the point cloud from file (e.g., `.ply`, `.pcd`, `.xyz`, `.csv`) [S1, S4, unofficial]. For CSV/TXT, extract the first three numeric columns as $x, y, z$ [S1, unofficial]. Validate that the vertex list has 3 components per point [S2, unofficial]. If the cloud is empty, raise an error [S1, unofficial].

2.  **Preprocessing (Optional):**
    *   **Downsampling:** If `downsample_size` > 0, apply voxel grid downsampling to reduce point density [S1, unofficial].
    *   **Outlier Removal:** If `remove_outliers` is true, remove statistical outliers using a neighborhood mean distance filter with `nb_neighbors` and `std_ratio` [S1, unofficial].

3.  **Compute Bounding Box:**
    Calculate the axis-aligned bounding box (AABB) of the point cloud.
    *   Find $\mathbf{min} = \min_i \mathbf{p}_i$ and $\mathbf{max} = \max_i \mathbf{p}_i$ [S2, S6, unofficial].
    *   Apply padding: $\mathbf{max}_{pad} = \mathbf{max} + \text{padding} \cdot (\mathbf{max} - \mathbf{min})$ [S2, unofficial].
    *   *Precision Note:* Perform bounding box arithmetic in `float64` or add an absolute epsilon floor to prevent precision collapse for distant small clouds where `float32` padding becomes negligible [S2, unofficial].

4.  **Compute Grid Dimensions:**
    Calculate the number of voxels along each axis $k \in \{x, y, z\}$:
    $$ D_k = \lceil \frac{\text{max}_{pad, k} - \text{min}_k}{\text{spacing}_k} \rceil $$
    Clamp each $D_k$ to a minimum of 1 to handle planar or collinear point clouds [S2, unofficial]. Validate that $\text{spacing}_k > 0$ to prevent division by zero [S2, unofficial].

5.  **Map Points to Voxel Indices:**
    For each point $\mathbf{p}_i$:
    *   Compute raw floating-point coordinate relative to the bounding box origin:
        $$ \mathbf{p}^{raw}_i = \frac{\mathbf{p}_i - \mathbf{min}}{\text{spacing}} $$
    *   Validate the raw coordinate in the float domain to reject NaN/Inf and out-of-range values:
        $$ \text{if } \mathbf{p}^{raw}_i < 0 \text{ or } \mathbf{p}^{raw}_i \ge D \text{ (element-wise), skip point.} $$
    *   Cast to integer indices:
        $$ \mathbf{idx}_i = \lfloor \mathbf{p}^{raw}_i \rfloor $$
    *   Compute the flat index for the mask store:
        $$ \text{flat}_i = idx_{i,x} \cdot D_y D_z + idx_{i,y} \cdot D_z + idx_{i,z} $$

6.  **Aggregate Features (Optional):**
    If features $\mathbf{f}_i$ are present, group points by `flat` index and apply an aggregation function (e.g., mean, max) [S3, unofficial].
    *   Compute `segment_ids` mapping each point to its voxel segment [S3, unofficial].
    *   Pool features: $\mathbf{V}_{feat} = \text{pool}(\mathbf{f}, \text{segment\_ids})$ [S3, unofficial].
    *   Compute unique voxel indices from the pooled segments [S3, unofficial].

7.  **Construct Output:**
    *   **Occupancy:** Set `mask[flat_i] = 1` for all valid points [S2, unofficial].
    *   **Centers:** For each occupied voxel with index $\mathbf{idx}$, compute the center:
        $$ \mathbf{c} = \mathbf{min} + (\mathbf{idx} + 0.5) \cdot \text{spacing} $$
    *   Export as CSV (x, y, z, voxel_size), NPY (dictionary with centers, voxel_size, count), or a sparse data structure [S1, S3, S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def pointcloud_to_sparse_voxel_grid(points, voxel_size=0.05, padding=0.001):
    """
    Convert a point cloud to a sparse voxel grid.
    
    Args:
        points: np.ndarray of shape (N, 3) containing point coordinates.
        voxel_size: float, size of each voxel.
        padding: float, relative padding factor for bounding box.
        
    Returns:
        centers: np.ndarray of shape (M, 3) of voxel centers.
        voxel_size: float.
    """
    if points.size == 0:
        raise ValueError("Input point cloud is empty.")
    
    # 1. Compute Bounding Box
    min_pt = np.min(points, axis=0)
    max_pt = np.max(points, axis=0)
    
    # 2. Apply Padding (using float64 for precision)
    extent = (max_pt - min_pt).astype(np.float64)
    padded_extent = extent * (1.0 + padding)
    
    # 3. Compute Grid Dimensions
    dims = np.ceil(padded_extent / voxel_size).astype(np.int64)
    dims = np.maximum(dims, 1) # Clamp to min 1
    
    # 4. Map Points to Indices
    # Shift points to origin, then divide by voxel size
    # Use float64 for coordinate calculation to avoid precision loss
    points_float64 = points.astype(np.float64)
    shifted = points_float64 - min_pt.astype(np.float64)
    raw_coords = shifted / voxel_size
    
    # 5. Validate and Cast
    # Check bounds in float domain to catch NaN/Inf
    valid = (raw_coords >= 0.0) & (raw_coords < dims.astype(np.float64))
    valid_indices = np.where(np.all(valid, axis=1))[0]
    
    if len(valid_indices) == 0:
        return np.empty((0, 3)), voxel_size
        
    valid_points = points_float64[valid_indices]
    valid_raw = raw_coords[valid_indices]
    
    # Cast to integer indices
    voxel_indices = np.floor(valid_raw).astype(np.int64)
    
    # 6. Compute Centers
    # Center is at index + 0.5
    centers = (voxel_indices + 0.5) * voxel_size + min_pt.astype(np.float64)
    
    return centers, voxel_size
```

## Subtopics

### [DCX Points-to-Voxels](3783-dcx-points-to-voxels.md)
DCX Points-to-Voxels converts a point cloud to a sparse voxel grid by mapping points to discrete indices and computing centroids, but prioritizes points with higher depth confidence during aggregation to mitigate noise. It serves as the final aggregation step in the DCX pipeline. Choose this when robustness to outliers is required over simple averaging [3783-dcx-points-to-voxels.md].

### [VoxelGrid::CreateFromPointCloudWithinBounds](8505-voxelgrid-createfrompointcloudwithinbounds.md)
This method creates a voxel grid from a point cloud restricted to a user-defined bounding box, using direct hash-map accumulation. It is significantly faster than mesh-based methods but may produce gaps if point cloud scale changes relative to the fixed bounds. Choose this for strict spatial containment within a known volume [8505-voxelgrid-createfrompointcloudwithinbounds.md].

### [Multi-Plane Point Cloud Voxelization and Weight Aggregation](12101-multi-plane-point-cloud-voxelization-and-weight-aggregation.md)
This pipeline projects a 3D point cloud onto multiple parallel planes based on depth, grouping points by 2D grid location and depth bin, then blending them front-to-back using a visibility mask. It solves z-fighting issues in standard rasterization. Choose this for multi-plane projection rendering [12101-multi-plane-point-cloud-voxelization-and-weight-aggregation.md].

### [Point Cloud I/O](15926-point-cloud-i-o.md)
This method handles reading and writing point cloud data in PLY format, extracting positions, colors, and normals. It focuses on file parsing rather than spatial mapping. Choose this as a prerequisite step for loading data before voxelization [15926-point-cloud-i-o.md].

### [Point Cloud to Occupancy Grid Conversion with Camera FOV Filtering](22169-point-cloud-to-occupancy-grid-conversion-with-camera-fov-fil.md)
This method converts a LiDAR point cloud into a 3D occupancy grid by filtering points based on the camera's Field of View (FOV) before voxelization. It ensures the grid aligns with the visual sensor's perspective. Choose this for sensor-specific occupancy grid generation [22169-point-cloud-to-occupancy-grid-conversion-with-camera-fov-fil.md].

### Point Data Grid Rendering
This variant calculates cumulative point offsets for leaves in a point data grid and converts position/color attributes into GPU buffers for rendering [S7, 3783-dcx-points-to-voxels.md, unofficial]. It is used for efficient GPU-based visualization of point data grids [S7, 3783-dcx-points-to-voxels.md, unofficial].

### Super-Voxel Encapsulation
This segmentation process encapsulates dense LiDAR points into super-voxels defined by the max/min radius of neighboring points along an axis, reducing redundancy for clustering [S8, 3783-dcx-points-to-voxels.md]. Choose this for preprocessing dense LiDAR data before clustering [S8, 3783-dcx-points-to-voxels.md].

## Operating characteristics
*   **Time Complexity:** $O(N)$ for point cloud scan and index mapping, where $N$ is the number of points [S2, S3, unofficial]. Grid dimension calculation is $O(1)$ or $O(D)$ depending on implementation [S2, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory excluding output, $O(M)$ for the output mask/grid, where $M$ is the number of occupied voxels [S2, unofficial].
*   **Performance:** In-core performance is dominated by memory access patterns. Out-of-core implementations require chunk-monotonic writes to avoid I/O thrashing [S2, unofficial].
*   **Strengths:** Simple, fast, and produces a structured representation suitable for neural rendering and spatial analysis [S1, S4, unofficial].
*   **Limitations:** Sensitive to voxel size selection; too small leads to sparse grids, too large loses detail [S1, unofficial]. Precision issues can occur for distant small clouds if float32 is used for bounding box arithmetic [S2, unofficial]. Silent data loss occurs for points outside the bounding box if not monitored [S2, unofficial].
*   **When to Use:** When a discrete, grid-based representation is needed for rendering, collision detection, or spatial indexing [S1, unofficial].
*   **When Not to Use:** When preserving continuous geometry is critical, or when the point cloud is extremely sparse and irregular, making grid storage inefficient [S1, unofficial].

## Background
The method originates from the need to discretize 3D geometric data for computational applications such as robotics path planning, occupancy grid generation, and 3D model preprocessing [S1, unofficial]. It is implemented in various libraries including Open3D [S1, S4, unofficial], TensorFlow [S3, unofficial], and custom C++ frameworks [S2, unofficial]. The technique is fundamental to many modern neural rendering pipelines, such as Instant NGP and DCX, which rely on sparse voxel grids for efficient training and inference [S1, S3, 3783-dcx-points-to-voxels.md, unofficial].

## Sources
[S1] Guda108/3D-Voxelization-GUI, https://github.com/Guda108/3D-Voxelization-GUI, fetched 2026-10-27 (unofficial)
[S2] FILT: Voxelize Point Cloud, https://github.com/BlueQuartzSoftware/simplnx/pull/1724, fetched 2026-10-27 (unofficial)
[S3] https://github.com/google-research/google-research/blob/master/tf3d/utils/voxel_utils.py#L305, https://github.com/google-research/google-research/blob/master/tf3d/utils/voxel_utils.py, fetched 2026-10-27 (unofficial)
[S4] How to Voxelize Meshes and Point Clouds in Python - Medium, https://medium.com/data-science/how-to-voxelize-meshes-and-point-clouds-in-python-ca94d403f81d, fetched 2026-10-28 (unofficial)
[S5] Point Cloud Voxelization - topoGenesis, https://topogenesis.readthedocs.io/notebooks/point_cloud_voxelization/, fetched 2026-10-28 (unofficial)
[S6] FileToVox, https://github.com/Zarbuz/FileToVox, fetched 2026-10-29 (unofficial)
[S7] AcademySoftwareFoundation/openvdb, https://github.com/AcademySoftwareFoundation/openvdb, fetched 2026-10-27 (unofficial)
[S8] VOXELIZATION TECHNIQUES: DATA SEGMENTATION AND DATA MODELLING FOR 3D BUILDING MODELS, https://doi.org/10.5194/isprs-archives-xlviii-4-w3-2022-149-2022, fetched 2026-10-28
