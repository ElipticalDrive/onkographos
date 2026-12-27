# Point Cloud Voxelization Visualization

Also called: PCL VoxelGrid, PCL Voxelization Viewer, Point Cloud Volume Visualization, Voxel Grid Filtering and Visualization, Voxel Grid Rendering, Voxelization via PCL

## Overview
Point Cloud Voxelization Visualization renders the occupancy of a voxelized point cloud by mapping discrete voxel indices to world coordinates and drawing them as geometric primitives [S1, S2, S3, unofficial]. It serves as a debugging and inspection tool for voxelization pipelines, allowing users to verify grid alignment, bounding box constraints, and point aggregation results [S2, unofficial]. Unlike [Hard Voxelization](5345-hard-voxelization.md), which focuses on the computational mapping and aggregation of points into a dense grid structure, this method focuses on the visual representation of the resulting voxel grid [S2, unofficial]. It supports multiple rendering modes and bounding box types to accommodate different inspection requirements [S2, unofficial].

## How it works
The method visualizes non-zero voxels by iterating over the volume grid or the filtered point cloud, computing voxel centers, and rendering them using a visualization library [S1, S2, S3, unofficial].

### Inputs and Outputs
**Inputs:**
1. **Point Cloud:** A set of 3D points $(x, y, z)$, typically loaded from a PCD file [S3, unofficial].
2. **Voxel Size ($v$):** The side length of each voxel grid cell [S2, S3, unofficial].
3. **Bounding Box Mode:** Either "AABB" (computed from min/max points) or "CUSTOM" (fixed dimensions) [S2, unofficial].
4. **Rendering Mode:** "A" (point cloud only), "B" (solid cubes), or "C" (wireframe cubes + point cloud) [S2, unofficial].

**Outputs:**
1. **Visual Scene:** A rendered view containing the bounding box wireframe and the voxelized representation [S2, unofficial].
2. **Filtered Cloud:** A downsampled point cloud where points are averaged or represented by their voxel centers [S3, unofficial].

### Data Structures
* **Voxel Grid:** Implicitly defined by the bounding box and voxel size [S2, unofficial].
* **Center Cloud:** An array of points where each element contains `point_X`, `point_Y`, and `point_Z` representing the computed center of a voxel [S2, unofficial].
* **Viewer:** A visualization object that manages the scene graph, including shapes and point clouds [S2, S3, unofficial].

### Steps
1. **Load Data:** Load the input point cloud from a file [S3, unofficial].
2. **Voxelization:** Create a VoxelGrid filter object [S3, unofficial]. Set the input cloud and the leaf size [S3, unofficial]. Execute the filter to produce a filtered cloud [S3, unofficial]. Some implementations compute voxel centers by averaging points within each voxel interval and storing results in `center_cloud` [S2, unofficial].
3. **Compute Bounding Box:** If `BOX_MODE` is "AABB", compute min and max coordinates from the point cloud [S2, unofficial]. If `BOX_MODE` is "CUSTOM", use fixed dimensions [S2, unofficial].
4. **Initialize Viewer:** Create a viewer instance [S2, S3, unofficial]. Set the background color [S2, S3, unofficial]. Add the bounding box wireframe to the viewer using the computed or custom min/max coordinates [S2, unofficial]. Set the bounding box rendering property to wireframe [S2, unofficial].
5. **Render Voxels:** Based on `RENDERING_MODE`:
   * **Mode A (Point Cloud):** Color the filtered point cloud by the Z-axis field and add it to the viewer [S2, S3, unofficial].
   * **Mode B (Solid Cubes):** Iterate through the filtered points or `center_cloud` [S2, unofficial]. For each point, compute the voxel center [S2, S3, unofficial]. Add a solid cube at the computed center with dimensions $v \times v \times v$ [S2, unofficial].
   * **Mode C (Wireframe + Points):** Combine Mode A and Mode B [S2, unofficial]. Add the point cloud colored by Z-axis, then iterate through points to add wireframe cubes at their computed voxel centers [S2, S3, unofficial].
6. **Display Loop:** Spin the viewer once per iteration with a short sleep to allow rendering updates [S2, unofficial].

### Formulas
**Voxel Center Calculation:**
For a point $p$ with coordinates $(x, y, z)$ and voxel size $v$, the center of the voxel containing $p$ is:
$$
c = \left( \left\lfloor \frac{x}{v} \right\rfloor \cdot v + \frac{v}{2}, \left\lfloor \frac{y}{v} \right\rfloor \cdot v + \frac{v}{2}, \left\lfloor \frac{z}{v} \right\rfloor \cdot v + \frac{v}{2} \right)
$$
[S2, S3, unofficial]

**World Coordinate Mapping (for Grid Iteration):**
If iterating over a normalized grid of resolution $N$ (where $N = \text{RES} - 2$), the world coordinates are:
$$
x = 2 \cdot \left( \frac{i}{N} - 0.5 \right), \quad
y = 2 \cdot \left( \frac{j}{N} - 0.5 \right), \quad
z = 2 \cdot \left( \frac{k}{N} - 0.5 \right)
$$
where $(i, j, k)$ are the voxel indices [S1, unofficial].

### Parameters
* **voxelSize:** The side length of each voxel [S2, S3, unofficial]. Typical values for hairstyle point data are between 0.011 and 0.016 [S2, unofficial]. In some examples, an integer value like 3 is used [S3, unofficial].
* **BOX_MODE:** "AABB" or "CUSTOM" [S2, unofficial].
* **RENDERING_MODE:** "A", "B", or "C" [S2, unofficial].

### Edge Cases and Pitfalls
* **Invalid Modes:** Providing invalid `BOX_MODE` or `RENDERING_MODE` values causes immediate program termination with an error message [S2, unofficial].
* **Duplicate Cubes:** When rendering wireframe or solid cubes for every point in the filtered cloud, multiple points mapping to the same voxel center result in overlapping cubes rather than a single representative cube per unique voxel [S3, unofficial].
* **Precision:** Floating-point division and flooring operations must be consistent to ensure voxel centers align with the bounding box [S2, S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Viewer:
    """Minimal self-contained viewer stub matching PCL visualization calls."""
    def __init__(self):
        self.shapes = {}
        self.point_clouds = {}
    def set_background_color(self, r, g, b):
        pass
    def add_cube(self, x_min, x_max, y_min, y_max, z_min, z_max, r, g, b, name):
        self.shapes[name] = {'type': 'cube', 'bounds': (x_min, x_max, y_min, y_max, z_min, z_max)}
    def set_shape_rendering_property(self, name, prop):
        if name in self.shapes:
            self.shapes[name]['render'] = prop
    def add_point_cloud(self, points, color_field):
        self.point_clouds['cloud'] = {'points': points, 'field': color_field}
    def spin_once(self, ms):
        pass
    def was_closed(self):
        return False

def visualize_point_cloud_voxelization(cloud, voxel_size, box_mode, rendering_mode):
    # 1. Filter/Downsample (Optional but common)
    filtered_cloud = cloud  # Assume cloud is already filtered or use raw
    
    # 2. Compute Bounding Box
    if box_mode == "AABB":
        min_x = min(p.x for p in cloud)
        max_x = max(p.x for p in cloud)
        min_y = min(p.y for p in cloud)
        max_y = max(p.y for p in cloud)
        min_z = min(p.z for p in cloud)
        max_z = max(p.z for p in cloud)
    elif box_mode == "CUSTOM":
        # Fixed dimensions, e.g., 128x192x128 resolution
        # Assume bound_min and bound_max are predefined or computed from data range
        min_x, max_x = -1.0, 1.0  # Example custom bounds
        min_y, max_y = -1.0, 1.0
        min_z, max_z = -1.0, 1.0
    else:
        raise ValueError("Invalid BOX_MODE")

    # 3. Initialize Viewer
    viewer = Viewer()
    viewer.set_background_color(255, 255, 255)  # White background
    
    # 4. Add Bounding Box
    viewer.add_cube(min_x, max_x, min_y, max_y, min_z, max_z, 1.0, 1.0, 1.0, "AABB")
    viewer.set_shape_rendering_property("AABB", "WIREFRAME")

    # 5. Render Voxels
    if rendering_mode == "A":
        # Mode A: Point cloud colored by Z
        viewer.add_point_cloud(filtered_cloud, color_field="z")
        
    elif rendering_mode == "B":
        # Mode B: Solid cubes at voxel centers
        for i, point in enumerate(filtered_cloud):
            cx = math.floor(point.x / voxel_size) * voxel_size + voxel_size / 2
            cy = math.floor(point.y / voxel_size) * voxel_size + voxel_size / 2
            cz = math.floor(point.z / voxel_size) * voxel_size + voxel_size / 2
            viewer.add_cube(cx, cx + voxel_size, cy, cy + voxel_size, cz, cz + voxel_size, 1.0, 1.0, 1.0, f"cube_{i}")
            
    elif rendering_mode == "C":
        # Mode C: Wireframe cubes + Point cloud
        viewer.add_point_cloud(filtered_cloud, color_field="z")
        for i, point in enumerate(filtered_cloud):
            cx = math.floor(point.x / voxel_size) * voxel_size + voxel_size / 2
            cy = math.floor(point.y / voxel_size) * voxel_size + voxel_size / 2
            cz = math.floor(point.z / voxel_size) * voxel_size + voxel_size / 2
            cube_id = f"cube_{i}"
            viewer.add_cube(cx, cx + voxel_size, cy, cy + voxel_size, cz, cz + voxel_size, 1.0, 1.0, 1.0, cube_id)
            viewer.set_shape_rendering_property(cube_id, "WIREFRAME")
    else:
        raise ValueError("Invalid RENDERING_MODE")

    # 6. Display Loop
    while not viewer.was_closed():
        viewer.spin_once(100)  # 100ms sleep
```

## Subtopics

### [Point Cloud Projection with Depth Sorting](18548-point-cloud-projection-with-depth-sorting.md)
Renders a voxelized point cloud into a 2D image by quantizing 3D coordinates, applying user-controlled panning, and resolving visual overlaps via depth comparison. It builds on [Point Cloud Voxelization Visualization](5628-point-cloud-voxelization-visualization.md) by providing a deterministic projection pipeline for simultaneous reference and distorted content comparison.

## Operating characteristics
* **Time Complexity:** Linear with respect to the number of points in the filtered cloud, $O(N)$, where $N$ is the number of points rendered [S2, S3, unofficial]. The voxelization step is also typically $O(N)$ or $O(N \log N)$ depending on the implementation [S3, unofficial].
* **Performance:** Rendering speed depends on the number of cubes added [S2, unofficial]. Mode C is more computationally expensive than Mode A due to the additional cube rendering calls [S2, unofficial].
* **Strengths:** Simple to implement using standard libraries like PCL [S2, S3, unofficial]. It provides immediate visual feedback on voxelization quality [S2, unofficial]. It supports multiple visualization styles for different debugging needs [S2, S3, unofficial].
* **Limitations:** It does not handle occlusion or depth sorting for the voxel cubes themselves [S3, unofficial]. It may produce cluttered visuals if voxel size is too small relative to point density [S3, unofficial].
* **When to Use:** Debugging voxelization parameters, visualizing bounding box constraints, and inspecting point cloud density after downsampling [S2, unofficial].

## Background
This method is commonly used in PCL-based pipelines for visualizing voxel grid occupancy and bounding box constraints [S2, unofficial]. It is often associated with tutorials and examples demonstrating the `pcl::VoxelGrid` filter and `pcl::visualization::PCLVisualizer` [S2, S3, unofficial].

## Sources
[S1] nevermoe/SmokeSimulation, https://github.com/nevermoe/SmokeSimulation, fetched 2026-10-26 (unofficial)
[S2] ericmaic/Point-Cloud-Voxelization, https://github.com/ericmaic/Point-Cloud-Voxelization, fetched 2026-10-27 (unofficial)
[S3] jsLi1/Voxelization, https://github.com/jsLi1/Voxelization, fetched 2026-10-27 (unofficial)
