# Rasterizing Bounding Geometry for Empty Space Skipping

Also called: Bounding Geometry Rasterization, Raster-based Bounding Box Culling, Rasterizing Bounding Geometry

## Overview
Rasterizing Bounding Geometry for Empty Space Skipping is a volume rendering optimization technique that uses hardware-accelerated rasterization to compute the start and end positions for ray marching, thereby skipping empty space [S1, unofficial][S2, unofficial]. It solves the problem of expensive hierarchical tree traversal on the GPU by replacing data structure lookups with fragment shader depth testing [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume texture containing iso values or occupancy data, a threshold iso value, and a coarse grid definition specifying the number of voxels per grid cell [S1, unofficial].
*   **Output:** A rendered image where rays are marched only through active regions, with ray start and end positions derived from rasterized depth values [S1, unofficial].

**Data Structures:**
1.  **`gridTex`**: A 3D texture where each voxel stores the maximum iso value of the corresponding coarse grid cell [S1, unofficial].
2.  **Bounding Geometry**: A set of quads or bounding box faces representing the boundaries between active and inactive regions in `gridTex` [S1, unofficial].
3.  **Offscreen Buffer**: A depth buffer used to store the minimum and maximum depth values for each screen fragment during the first pass [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization**:
    *   Construct `gridTex` by sampling the volume texture [S1, unofficial]. Each voxel in `gridTex` contains the maximum iso value within its corresponding coarse grid cell [S1, unofficial].
    *   Define the coarse grid dimensions [S1, unofficial]. For a volume of size $V_x \times V_y \times V_z$ and a cell size of $C^3$ voxels, the grid dimensions are $\lceil V_x/C \rceil \times \lceil V_y/C \rceil \times \lceil V_z/C \rceil$ [S1, unofficial].

2.  **Generate Bounding Geometry**:
    *   For each pair of neighboring voxels in `gridTex`, determine if a boundary exists [S1, unofficial].
    *   A grid voxel is considered **active** if its maximum iso value exceeds the threshold iso value [S1, unofficial].
    *   Generate a quad (or bounding box face) if one voxel in the neighbor pair is active and the other is inactive [S1, unofficial].
    *   This process identifies the surface of the active volume data [S1, unofficial].

3.  **First Pass (Depth Computation)**:
    *   Render the generated bounding geometry to an offscreen buffer [S1, unofficial].
    *   For each fragment, store the **minimum depth** (front face) and **maximum depth** (back face) of the bounding geometry [S1, unofficial].
    *   This pass projects the 3D active regions onto the 2D screen, capturing the depth extent of the volume along each ray [S2, unofficial].

4.  **Second Pass (Ray Marching)**:
    *   Render the front faces of the bounding geometry again to the main buffer [S1, unofficial].
    *   In the fragment shader, discard the fragment if it is **not** at the minimum depth value recorded in the first pass [S1, unofficial]. This ensures that only the front-most active region is processed [S1, unofficial].
    *   Compute the **start position** of the ray using the minimum depth value and the **end position** using the maximum depth value from the first pass [S1, unofficial].
    *   March the ray between these start and end positions using standard volume rendering techniques [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_grid_texture(volume, cell_size):
    """Create a coarse grid texture storing max iso values per cell."""
    gx = math.ceil(volume.width / cell_size)
    gy = math.ceil(volume.height / cell_size)
    gz = math.ceil(volume.depth / cell_size)
    grid = [[[-float('inf')] * gx for _ in range(gy)] for _ in range(gz)]
    for z in range(gz):
        for y in range(gy):
            for x in range(gx):
                max_val = -float('inf')
                for dz in range(cell_size):
                    for dy in range(cell_size):
                        for dx in range(cell_size):
                            vx, vy, vz = x*cell_size+dx, y*cell_size+dy, z*cell_size+dz
                            val = volume.sample(vx, vy, vz)
                            if val > max_val: max_val = val
                grid[z][y][x] = max_val
    return grid, (gx, gy, gz)

def generate_bounding_geometry(grid, threshold, cell_size, grid_dims):
    """Generate quads for boundaries between active and inactive regions."""
    quads = []
    for z in range(grid_dims[2]):
        for y in range(grid_dims[1]):
            for x in range(grid_dims[0]):
                active = grid[z][y][x] > threshold
                for dx, dy, dz in [(1,0,0), (0,1,0), (0,0,1)]:
                    nx, ny, nz = x+dx, y+dy, z+dz
                    if nx < grid_dims[0] and ny < grid_dims[1] and nz < grid_dims[2]:
                        neighbor_active = grid[nz][ny][nx] > threshold
                        if active != neighbor_active:
                            pos = [x*cell_size + dx*cell_size, y*cell_size + dy*cell_size, z*cell_size + dz*cell_size]
                            quads.append({'pos': pos, 'normal': [dx, dy, dz]})
    return quads

def first_pass(quads, camera):
    # [G] Standard hardware rasterization projects quads to screen; depth buffer stores per-pixel min/max depth
    depth_buffer = {}
    for quad in quads:
        fragments = project_and_rasterize(quad, camera)
        for frag in fragments:
            key = (frag.sx, frag.sy)
            if key not in depth_buffer:
                depth_buffer[key] = (frag.z, frag.z)
            else:
                mn, mx = depth_buffer[key]
                depth_buffer[key] = (min(mn, frag.z), max(mx, frag.z))
    return depth_buffer

def second_pass(quads, depth_buffer, camera):
    # [G] Standard hardware rasterization renders front faces; fragment shader discards occluded fragments
    results = []
    for quad in quads:
        fragments = project_and_rasterize(quad, camera)
        for frag in fragments:
            key = (frag.sx, frag.sy)
            if key in depth_buffer:
                min_z, max_z = depth_buffer[key]
                if frag.z == min_z:
                    ray_start = depth_to_world(min_z, camera)
                    ray_end = depth_to_world(max_z, camera)
                    color = march_ray(ray_start, ray_end)
                    results.append((frag.sx, frag.sy, color))
    return results
```

**Parameters:**
*   **Threshold Iso Value**: The iso value above which a grid cell is considered active [S1, unofficial].
*   **Cell Size**: The number of voxels per coarse grid cell [S1, unofficial]. A common example is $8^3$ voxels per cell [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Iso Value Changes**: The bounding geometry must be regenerated whenever the threshold iso value changes, as active regions may shift [S1, unofficial].

## Subtopics

### [SparseLeap Rasterization](5154-sparseleap-rasterization.md)
SparseLeap is a method for efficient empty space skipping in very large, sparse volume data, such as terabyte-sized microscopy volumes. It solves the problem of fragmented space subdivisions making empty regions hard to skip and the infeasibility of pre-computing well-adapted space subdivisions due to frequent changes in active objects. It sets itself apart from its siblings by exploiting hardware-accelerated rasterization to create per-pixel ray segment lists, thereby avoiding hierarchy traversal on the GPU during the ray-casting stage. Unlike standard octree empty space skipping, SparseLeap scales better to large, sparse data. It is agnostic of the underlying data structure used for managing volume data (e.g., page-table hierarchies or octrees).

### [Texture Box Approximation](13615-texture-box-approximation.md)
Texture Box Approximation is a volume rendering method that approximates the object with a set of texture boxes to efficiently clip empty space from the rasterization. It differs from level-of-detail approaches by discarding empty regions spatially rather than reducing texture resolution.

## Operating characteristics
*   **Time Complexity**: The complexity depends on the number of active grid cells and the cost of hardware rasterization [S2, unofficial].
*   **Memory Complexity**: Requires storage for `gridTex`, the bounding geometry, and the offscreen depth buffer [S1, unofficial].
*   **Measured Performance**: Can lead to fewer look-ups into the empty-space skipping data structure during rendering when compared to octree structures [S2, unofficial].
*   **Strengths**: Avoids expensive tree traversal on the GPU and leverages hardware-accelerated rasterization [S2, unofficial].
*   **Limitations**: Requires regeneration of bounding geometry when iso values change [S1, unofficial]. May incur overhead for geometry generation if the volume is dense [S1, unofficial].
*   **When to Use**: Suitable for scenarios where tree traversal is a bottleneck and the volume data can be approximated by coarse grid cells [S2, unofficial].
*   **When Not to Use**: Not suitable for highly dynamic volumes where active regions change frequently, as the geometry regeneration cost may outweigh the benefits [S1, unofficial].

## Background
The technique was proposed by Liu et al. [LCDP13] and Hadwiger et al. [HAAB+ 18] as a way to avoid hierarchy traversal on the GPU by using rasterization hardware [S2, unofficial]. It is part of the broader field of object-order empty space skipping [S2, unofficial].

## Sources
[S1] implement volume rendering with object order empty space skipping, https://stackoverflow.com/questions/12216008/implement-volume-rendering-with-object-order-empty-space-skipping, fetched 2026-10-26 (unofficial)
[S2] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
