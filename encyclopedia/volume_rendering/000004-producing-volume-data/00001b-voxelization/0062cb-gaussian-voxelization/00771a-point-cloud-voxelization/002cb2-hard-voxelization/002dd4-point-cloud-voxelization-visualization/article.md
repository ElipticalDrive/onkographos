# Point Cloud Voxelization Visualization

Also called: PCL VoxelGrid, PCL Voxelization Viewer, Point Cloud Volume Visualization, Voxel Grid Filtering and Visualization, Voxel Grid Rendering, Voxelization via PCL

## Overview
Point Cloud Voxelization Visualization renders the occupancy of a voxelized point cloud by mapping discrete voxel indices to world coordinates and drawing them as geometric primitives (points, solid cubes, or wireframes) [S1, S2, S3, unofficial]. It serves as a debugging and inspection tool for voxelization pipelines, allowing users to verify grid alignment, bounding box constraints, and point aggregation results [S2, unofficial]. Unlike [Hard Voxelization](5345-hard-voxelization.md), which focuses on the computational mapping and aggregation of points into a dense grid structure, this method focuses on the *visual representation* of the resulting voxel grid, often supporting multiple rendering modes (point cloud, solid, wireframe) and bounding box types (AABB or custom) [S2, unofficial]. It differs from [Point Cloud Projection with Depth Sorting](18548-point-cloud-projection-with-depth-sorting.md) by rendering the 3D voxel structure directly rather than projecting it onto a 2D image plane with depth resolution [S1, unofficial].

## How it works
The method visualizes non-zero voxels by iterating over the volume grid or the filtered point cloud, computing voxel centers, and rendering them using a visualization library (typically PCL) [S1, S2, S3, unofficial].

### Inputs and Outputs
**Inputs:**
1.  **Point Cloud:** A set of 3D points $(x, y, z)$, typically loaded from a PCD file [S3, unofficial].
2.  **Voxel Size ($v$):** The side length of each voxel grid cell [S2, S3, unofficial].
3.  **Bounding Box Mode:** Either "AABB" (computed from min/max points) or "CUSTOM" (fixed dimensions) [S2, unofficial].
4.  **Rendering Mode:** "A" (point cloud only), "B" (solid cubes), or "C" (wireframe cubes + point cloud) [S2, unofficial].

**Outputs:**
1.  **Visual Scene:** A rendered view containing the bounding box wireframe and the voxelized representation [S2, unofficial].
2.  **Filtered Cloud:** (Optional) A downsampled point cloud where points are averaged or represented by their voxel centers [S3, unofficial].

### Data Structures
*   **Voxel Grid:** Implicitly defined by the bounding box and voxel size. In custom modes, it may be represented by a 3D array of indices (e.g., `space_Index[128][128][192]`) [S2, unofficial].
*   **Center Cloud:** An array of points where each element contains `point_X`, `point_Y`, and `point_Z` representing the computed center of a voxel [S2, unofficial].
*   **Viewer:** A visualization object (e.g., `PCLVisualizer`) that manages the scene graph, including shapes and point clouds [S2, S3, unofficial].

### Steps
1.  **Load Data:** Load the input point cloud from a file (e.g., PCD) [S3, unofficial].
2.  **Voxelization (Filtering):**
    *   Create a VoxelGrid filter object [S3, unofficial].
    *   Set the input cloud and the leaf size (voxel size) [S3, unofficial].
    *   Execute the filter to produce a filtered cloud `cloud_filtered` [S3, unofficial].
    *   *Note:* Some implementations compute voxel centers by averaging points within each voxel interval, storing results in `center_cloud` [S2, unofficial].
3.  **Compute Bounding Box:**
    *   If `BOX_MODE` is "AABB", compute min and max coordinates from the point cloud [S2, unofficial].
    *   If `BOX_MODE` is "CUSTOM", use fixed dimensions (e.g., 128x192x128 resolution) [S2, unofficial].
4.  **Initialize Viewer:**
    *   Create a `PCLVisualizer` instance [S2, S3, unofficial].
    *   Set the background color (e.g., white or black) [S2, S3, unofficial].
    *   Add the bounding box wireframe to the viewer using the computed or custom min/max coordinates [S2, unofficial].
    *   Set the bounding box rendering property to wireframe [S2, unofficial].
5.  **Render Voxels:** Based on `RENDERING_MODE`:
    *   **Mode A (Point Cloud):** Color the filtered point cloud by the Z-axis field and add it to the viewer [S2, S3, unofficial].
    *   **Mode B (Solid Cubes):** Iterate through the filtered points (or `center_cloud`). For each point, compute the voxel center:
        $$
        c_x = \lfloor \frac{x}{v} \rfloor \cdot v + \frac{v}{2}, \quad
        c_y = \lfloor \frac{y}{v} \rfloor \cdot v + \frac{v}{2}, \quad
        c_z = \lfloor \frac{z}{v} \rfloor \cdot v + \frac{v}{2}
        $$
        Add a solid cube at $(c_x, c_y, c_z)$ with dimensions $v \times v \times v$ [S2, S3, unofficial].
    *   **Mode C (Wireframe + Points):** Combine Mode A and Mode B. Add the point cloud colored by Z-axis, then iterate through points to add wireframe cubes at their computed voxel centers [S2, S3, unofficial].
6.  **Display Loop:** Spin the viewer once per iteration with a short sleep (e.g., 100ms) to allow rendering updates [S2, unofficial].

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
*   **voxelSize:** The side length of each voxel. Typical values for hairstyle point data are between 0.011 and 0.016 [S2, unofficial]. In some examples, an integer value like 3 is used [S3, unofficial].
*   **BOX_MODE:** "AABB" or "CUSTOM" [S2, unofficial].
*   **RENDERING_MODE:** "A", "B", or "C" [S2, unofficial].

### Edge Cases and Pitfalls
*   **Invalid Modes:** Providing invalid `BOX_MODE` or `RENDERING_MODE` values causes immediate program termination with an error message [S2, unofficial].
*   **Duplicate Cubes:** When rendering wireframe or solid cubes for every point in the filtered cloud, multiple points mapping to the same voxel center result in overlapping cubes rather than a single representative cube per unique voxel [S3, unofficial]. This is a visual artifact, not necessarily a logical error, but it can clutter the view [S3, unofficial].
*   **Precision:** Floating-point division and flooring operations must be consistent to ensure voxel centers align with the bounding box [S2, S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def visualize_point_cloud_voxelization(cloud, voxel_size, box_mode, rendering_mode):
    """
    Visualizes a voxelized point cloud using PCL-like logic.
    
    Args:
        cloud: List of points with attributes x, y, z.
        voxel_size: Float, side length of voxel.
        box_mode: String, "AABB" or "CUSTOM".
        rendering_mode: String, "A", "B", or "C".
    """
    # 1. Filter/Downsample (Optional but common)
    # In PCL, this is done via VoxelGrid filter. Here we simulate it by 
    # computing unique voxel centers if needed, or just using the raw cloud.
    # For Mode A, we use the raw filtered cloud.
    filtered_cloud = cloud  # Assume cloud is already filtered or use raw
    
    # 2. Compute Bounding Box
    if box_mode == "AABB":
        min_point = min(cloud, key=lambda p: p.x)
        max_point = max(cloud, key=lambda p: p.x)
        # Note: min/max should consider all axes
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
    viewer = create_viewer()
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
        for point in filtered_cloud:
            cx = floor(point.x / voxel_size) * voxel_size + voxel_size / 2
            cy = floor(point.y / voxel_size) * voxel_size + voxel_size / 2
            cz = floor(point.z / voxel_size) * voxel_size + voxel_size / 2
            viewer.add_cube(cx, cx + voxel_size, cy, cy + voxel_size, cz, cz + voxel_size, 1.0, 1.0, 1.0, f"cube_{point.id}")
            
    elif rendering_mode == "C":
        # Mode C: Wireframe cubes + Point cloud
        viewer.add_point_cloud(filtered_cloud, color_field="z")
        for point in filtered_cloud:
            cx = floor(point.x / voxel_size) * voxel_size + voxel_size / 2
            cy = floor(point.y / voxel_size) * voxel_size + voxel_size / 2
            cz = floor(point.z / voxel_size) * voxel_size + voxel_size / 2
            cube_id = f"cube_{point.id}"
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
*   **Time Complexity:** Linear with respect to the number of points in the filtered cloud, $O(N)$, where $N$ is the number of points rendered [S2, S3, unofficial]. The voxelization step (filtering) is also typically $O(N)$ or $O(N \log N)$ depending on the implementation [S3, unofficial].
*   **Memory Complexity:** $O(N)$ to store the point cloud and the viewer's scene graph [S2, unofficial].
*   **Performance:** Rendering speed depends on the number of cubes added. Mode C (wireframe + points) is more computationally expensive than Mode A due to the additional cube rendering calls [S2, unofficial].
*   **Strengths:** Simple to implement using standard libraries like PCL; provides immediate visual feedback on voxelization quality; supports multiple visualization styles for different debugging needs [S2, S3, unofficial].
*   **Limitations:** Does not handle occlusion or depth sorting for the voxel cubes themselves (overlapping cubes are drawn sequentially) [S3, unofficial]; may produce cluttered visuals if voxel size is too small relative to point density [S3, unofficial].
*   **When to Use:** Debugging voxelization parameters, visualizing bounding box constraints, and inspecting point cloud density after downsampling [S2, unofficial].
*   **When Not to Use:** When a true 3D volume rendering (ray marching) is required, or when depth-resolved 2D projections are needed [S1, unofficial].

## Background
This method is commonly used in PCL (Point Cloud Library) based pipelines for visualizing voxel grid occupancy and bounding box constraints [S2, unofficial]. It is often associated with tutorials and examples demonstrating the `pcl::VoxelGrid` filter and `pcl::visualization::PCLVisualizer` [S2, S3, unofficial]. The technique is popular in computer vision and robotics for preprocessing point cloud data before further processing or visualization [S2, S3, unofficial].

## Sources
[S1] nevermoe/SmokeSimulation, https://github.com/nevermoe/SmokeSimulation, fetched 2026-10-26 (unofficial)
[S2] ericmaic/Point-Cloud-Voxelization, https://github.com/ericmaic/Point-Cloud-Voxelization, fetched 2026-10-27 (unofficial)
[S3] jsLi1/Voxelization, https://github.com/jsLi1/Voxelization, fetched 2026-10-27 (unofficial)
