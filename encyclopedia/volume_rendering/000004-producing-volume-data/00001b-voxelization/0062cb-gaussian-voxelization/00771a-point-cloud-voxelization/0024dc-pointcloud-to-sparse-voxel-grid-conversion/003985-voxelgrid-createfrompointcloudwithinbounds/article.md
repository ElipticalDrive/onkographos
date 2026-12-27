# VoxelGrid::CreateFromPointCloudWithinBounds

Also called: Voxelization from Point Cloud, grid-based point cloud representation

## Overview
`VoxelGrid::CreateFromPointCloudWithinBounds` converts an unstructured 3D point cloud into a structured 3D grid (voxel grid) representation, restricting the output to a user-defined bounding box [S4, unofficial]. It solves the problem of mapping continuous point coordinates to discrete grid indices while ignoring points that fall outside the specified bounds [S4, unofficial]. Unlike [DCX Points-to-Voxels](3783-dcx-points-to-voxels.md) which may use different acceleration structures, this method relies on a direct hash-map accumulation of points within a fixed voxel size anchored at `min_bound` [S1, unofficial]. It is significantly faster than mesh-based voxelization methods but may produce gaps or incorrect density if the input point cloud scale changes relative to the fixed `min_bound` and `voxel_size` [S1, unofficial].

## How it works
**Inputs:**
- `input`: A `PointCloud` object containing `points_` (3D coordinates) and optionally `colors_` (RGB values) [S4, unofficial].
- `voxel_size`: A `double` representing the side length of each voxel. Must be $> 0.0$ [S1, unofficial][S3][S4, unofficial].
- `min_bound`: An `Eigen::Vector3d` representing the minimum corner of the bounding box. This serves as the origin for the coordinate transformation [S1, unofficial][S4, unofficial].
- `max_bound`: An `Eigen::Vector3d` representing the maximum corner of the bounding box. Used only for validation and boundary checking, not for coordinate mapping [S1, unofficial][S4, unofficial].

**Outputs:**
- A `std::shared_ptr<VoxelGrid>` containing a list of `Voxel` objects [S1, unofficial]. Each `Voxel` stores its 3D integer index (`grid_index`) and an average color (or zero vector if no colors) [S1, unofficial].

**Data Structures:**
- `voxelindex_to_accpoint`: A hash map (`std::unordered_map`) mapping `Eigen::Vector3i` (voxel index) to `AvgColorVoxel` (accumulator) [S1, unofficial]. The hash function is `utility::hash_eigen<Eigen::Vector3i>` [S1, unofficial].
- `AvgColorVoxel`: An accumulator class that stores the voxel index and aggregates color values from multiple points falling into the same voxel [G]. It provides `Add()` to insert points and `GetAverageColor()` to retrieve the mean color [G].

**Parameters:**
- `voxel_size`: Typical values depend on the scene scale; must be positive [S1, unofficial][S3][S4, unofficial].

**Algorithm Steps:**
1. **Validation:**
   - Check if `voxel_size <= 0.0`. If so, log an error [S1, unofficial].
   - Check if `voxel_size * std::numeric_limits<int>::max() < (max_bound - min_bound).maxCoeff()` [S1, unofficial]. If true, log an error indicating `voxel_size` is too small to cover the bounds without integer overflow [S1, unofficial].
   - Initialize `output` as a new empty `VoxelGrid` [S1, unofficial].
   - Set `output->voxel_size_ = voxel_size` and `output->origin_ = min_bound` [S1, unofficial].
   - Initialize `voxelindex_to_accpoint` as an empty hash map [S1, unofficial].
   - Initialize `ref_coord` as `Eigen::Vector3d` and `voxel_index` as `Eigen::Vector3i` [S1, unofficial][S4, unofficial].
   - Check if `input` has colors: `has_colors = input.HasColors()` [S1, unofficial].

2. **Point Iteration and Mapping:**
   - Iterate through each point in `input.points_` with index `i` from `0` to `input.points_.size() - 1` [S1, unofficial].
   - **Boundary Check:** Skip the current point if it is outside the inclusive bounds `[min_bound, max_bound]` [S4, unofficial]. The condition requires all three coordinates to satisfy $min\_bound \le point \le max\_bound$ [S4, unofficial]. This check also implicitly skips NaN points because comparisons with NaN return false [S4, unofficial].
   - **Coordinate Transformation:** Calculate the reference coordinate relative to `min_bound`:
     $$ ref\_coord = \frac{input.points_[i] - min\_bound}{voxel\_size} $$
     This maps the point's world coordinates to a continuous grid coordinate system [S1, unofficial].
   - **Index Calculation:** Compute the voxel index by taking the floor of each component of `ref_coord` and casting to `int`:
     $$ voxel\_index = \lfloor ref\_coord \rfloor $$
     Specifically:
     $$ voxel\_index.x = \lfloor ref\_coord.x \rfloor $$
     $$ voxel\_index.y = \lfloor ref\_coord.y \rfloor $$
     $$ voxel\_index.z = \lfloor ref\_coord.z \rfloor $$
     [S1, unofficial][S4, unofficial].
   - **Accumulation:**
     - If `has_colors` is true, call `voxelindex_to_accpoint[voxel_index].Add(voxel_index, input.colors_[i])` [S1, unofficial].
     - Otherwise, call `voxelindex_to_accpoint[voxel_index].Add(voxel_index)` [S1, unofficial].

3. **Grid Construction:**
   - Iterate through each entry in `voxelindex_to_accpoint` [S1, unofficial]. Let `accpoint` be the current entry [S1, unofficial].
   - Get the `grid_index` from `accpoint.second.GetVoxelIndex()` [S1, unofficial].
   - Get the average color:
     - If `has_colors` is true, `color = accpoint.second.GetAverageColor()` [S1, unofficial].
     - Otherwise, `color = Eigen::Vector3d(0, 0, 0)` [S1, unofficial].
   - Add a new `Voxel` to `output->voxels_` using `geometry::Voxel(grid_index, color)` [S1, unofficial].

4. **Logging:**
   - Log the number of input points and output voxels [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def CreateFromPointCloudWithinBounds(input_pointcloud, voxel_size, min_bound, max_bound):
    # 1. Validation
    if voxel_size <= 0.0:
        raise ValueError("voxel_size <= 0.")
    
    # Check if voxel_size is too small to cover bounds without integer overflow
    int_max = 2147483647 
    max_extent = max(max_bound[0] - min_bound[0], max_bound[1] - min_bound[1], max_bound[2] - min_bound[2])
    if voxel_size * int_max < max_extent:
        raise ValueError("voxel_size is too small.")

    output = VoxelGrid()
    output.voxel_size = voxel_size
    output.origin = min_bound
    
    # Hash map: key = Vector3i (voxel index), value = AvgColorVoxel accumulator
    voxelindex_to_accpoint = {}
    
    has_colors = input_pointcloud.has_colors()
    
    # 2. Point Iteration
    for i in range(len(input_pointcloud.points)):
        point = input_pointcloud.points[i]
        
        # Boundary Check (inclusive)
        # Skip if any coordinate is outside [min_bound, max_bound]
        # Note: NaN comparisons return false, so NaN points are skipped
        if not (point[0] >= min_bound[0] and point[0] <= max_bound[0] and
                point[1] >= min_bound[1] and point[1] <= max_bound[1] and
                point[2] >= min_bound[2] and point[2] <= max_bound[2]):
            continue
            
        # Coordinate Transformation
        ref_coord_x = (point[0] - min_bound[0]) / voxel_size
        ref_coord_y = (point[1] - min_bound[1]) / voxel_size
        ref_coord_z = (point[2] - min_bound[2]) / voxel_size
        
        # Index Calculation (floor and cast to int)
        voxel_index_x = int(math.floor(ref_coord_x))
        voxel_index_y = int(math.floor(ref_coord_y))
        voxel_index_z = int(math.floor(ref_coord_z))
        
        voxel_index = (voxel_index_x, voxel_index_y, voxel_index_z)
        
        # Accumulation
        if voxel_index not in voxelindex_to_accpoint:
            voxelindex_to_accpoint[voxel_index] = AvgColorVoxel(voxel_index)
            
        if has_colors:
            color = input_pointcloud.colors[i]
            voxelindex_to_accpoint[voxel_index].Add(voxel_index, color)
        else:
            voxelindex_to_accpoint[voxel_index].Add(voxel_index)

    # 3. Grid Construction
    for voxel_index, accumulator in voxelindex_to_accpoint.items():
        grid_index = accumulator.GetVoxelIndex()
        if has_colors:
            color = accumulator.GetAverageColor()
        else:
            color = (0.0, 0.0, 0.0)
        
        output.AddVoxel(Voxel(grid_index, color))
        
    return output

class VoxelGrid:
    def __init__(self):
        self.voxels_ = []
        self.voxel_size = 0.0
        self.origin = (0.0, 0.0, 0.0)
    def AddVoxel(self, voxel):
        self.voxels_.append(voxel)

class Voxel:
    def __init__(self, grid_index, color):
        self.grid_index = grid_index
        self.color = color

class AvgColorVoxel:
    def __init__(self, voxel_index):
        self.voxel_index = voxel_index
        self.color_sum = (0.0, 0.0, 0.0)
        self.count = 0
        
    def Add(self, voxel_index, color=None):
        self.voxel_index = voxel_index
        self.count += 1
        if color is not None:
            self.color_sum = (
                self.color_sum[0] + color[0],
                self.color_sum[1] + color[1],
                self.color_sum[2] + color[2]
            )
            
    def GetVoxelIndex(self):
        return self.voxel_index
        
    def GetAverageColor(self):
        if self.count == 0:
            return (0.0, 0.0, 0.0)
        return (
            self.color_sum[0] / self.count,
            self.color_sum[1] / self.count,
            self.color_sum[2] / self.count
        )
```

**Edge Cases and Pitfalls:**
- **Max Bound Ignorance:** The `max_bound` parameter is not used in the coordinate transformation formula `ref_coord = (input.points_[i] - min_bound) / voxel_size`. It is used for the initial validation check and the boundary skip condition [S1, unofficial]. Changing `max_bound` does not change the voxel grid's spatial extent or resolution, only the set of points included [S1, unofficial]. This causes issues when scaling the input point cloud while keeping voxel resolution constant, as the grid origin is fixed at `min_bound` [S1, unofficial].
- **NaN Handling:** Points with NaN coordinates are automatically skipped because comparisons with NaN return false [S4, unofficial].
- **Integer Overflow:** If `voxel_size` is too small relative to the bounding box size, the voxel index calculation might overflow a 32-bit integer. The method checks for this and throws an error [S1, unofficial].
- **Scaling Issues:** If the input point cloud is scaled (e.g., doubled in size) while keeping `voxel_size` and `min_bound` constant, the voxel grid resolution effectively changes (points spread over more voxels), which may not be the intended behavior if a fixed grid resolution is desired [S1, unofficial].

## Subtopics

### [Vertex Cluster Assignment](10352-vertex-cluster-assignment.md)
Maps points to discrete voxel cluster IDs, refining the initial bound-based mapping into explicit cluster IDs for each vertex, often used in GPU compute shader pipelines.

### [Forward-Backward Voxel Transformation](18551-forward-backward-voxel-transformation.md)
A two-pass algorithm to transform a voxelized point cloud between orientations without visual holes, ensuring full coverage by validating every destination voxel against source data.

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of points in the input point cloud. Each point is processed once to compute its voxel index and update the hash map [G].
- **Memory Complexity:** $O(V)$, where $V$ is the number of unique voxels occupied by the points. The hash map stores one entry per occupied voxel [G].
- **Performance:** Faster than `create_from_triangle_mesh_within_bounds`, which requires triangle-voxel intersection tests [S1, unofficial]. For example, voxelizing a mesh with resolution 50 takes >2 minutes with the mesh method, whereas the point cloud method is much quicker [S1, unofficial].
- **Strengths:** Simple, fast, and handles arbitrary point clouds. Supports color averaging.
- **Limitations:** The grid origin is fixed at `min_bound`, making it sensitive to the scale of the input point cloud relative to the bounds [S1, unofficial]. Does not account for the spatial extent defined by `max_bound` in the grid generation itself, only for filtering [S1, unofficial].
- **When to Use:** When a fast voxelization of a point cloud is needed within a specific bounding box, and the point cloud scale is consistent with the `min_bound` and `voxel_size` [S1, unofficial].
- **When Not to Use:** When the point cloud scale varies significantly, or when a fixed grid resolution relative to the bounding box size is required regardless of scale [S1, unofficial].

## Background
The method is part of the Open3D library's geometry processing module [S1, unofficial][S3]. It was introduced to provide a fast alternative to mesh-based voxelization for point cloud data [S1, unofficial]. The specific boundary check logic (skipping points outside `[min_bound, max_bound]`) was added in a commit to handle out-of-bounds points explicitly, including NaN values [S4, unofficial]. The method is commonly used as a preprocessing step for 3D Convolutional Neural Networks (CNNs) that require structured grid inputs [S2, unofficial].

## Sources
[S1] Voxelgrid `create_from_point_cloud_within_bounds` behaviour, https://github.com/isl-org/Open3D/issues/2766, fetched 2026-10-26 (unofficial)
[S2] Samwisee/Point_Cloud_Labeler, https://github.com/Samwisee/Point_Cloud_Labeler, fetched 2026-10-27 (unofficial)
[S3] Voxelization - Open3D 0.19.0 documentation, https://www.open3d.org/docs/release/tutorial/geometry/voxelization.html, fetched 2026-10-28
[S4] Skip out-of-bounds points in VoxelGrid.create_from_point_cloud_within…, https://github.com/OnlyRightNow/Open3D/commit/7ac9a1d79c8c5fc0985939a8abc08479899743a0, fetched 2026-10-29 (unofficial)
