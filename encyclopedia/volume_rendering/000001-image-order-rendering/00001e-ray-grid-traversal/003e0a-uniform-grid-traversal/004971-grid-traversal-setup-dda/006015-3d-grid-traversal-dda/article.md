# 3D Grid Traversal (DDA)
## Overview
This method traverses a uniform voxel grid along a ray to identify intersected cells, serving as the core lookup mechanism for grid-based acceleration structures in volume rendering and ray tracing [S1, unofficial]. It builds on [Grid Traversal Setup (DDA)](12499-grid-traversal-setup-dda.md) by consuming precomputed step parameters to iterate through the grid [G].
## How it works
**Inputs and Outputs:**
- Input: Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, grid bounding box bounds, grid dimensions $(N_x, N_y, N_z)$, cell sizes $(g_x, g_y, g_z)$, and setup parameters from [Grid Traversal Setup (DDA)](12499-grid-traversal-setup-dda.md) including step directions $(s_{1x}, s_{1y}, s_{1z})$, step distances $(dtx, dty, dtz)$, and initial boundary distances $(tnext_x, tnext_y, tnext_z)$ [S1, unofficial].
- Output: Sequence of cell indices $(i, j, k)$ visited by the ray [S1, unofficial].

**Data Structures:**
- Current cell indices: integers $(i, j, k)$ [S1, unofficial].
- Next boundary distances: floats $(tnext_x, tnext_y, tnext_z)$ [S1, unofficial].
- Step distances: floats $(dtx, dty, dtz)$ [S1, unofficial].
- Step signs: integers $(s_{1x}, s_{1y}, s_{1z}) \in \{-1, 0, 1\}$ [G].

**Algorithm Steps:**
1. **Bounding Box Intersection:** Intersect the ray with the bounding box of the whole scene first to determine valid entry and exit parameters [S1, unofficial].
2. **Initial Cell Determination:** Determine the first cell intersected by the ray [S1, unofficial]. The ray's origin can be inside the bounding box, and this case must be handled to determine the first cell correctly [S1, unofficial].
3. **Traversal Loop:** Jump with line parameter $t$ from one grid plane to the next using synchronized DDA with a driving axis and two passive axes [S1, unofficial]. Compare $tnext_x$, $tnext_y$, and $tnext_z$ to find the minimum [G]. If $tnext_x$ is the minimum, increment $i$ by $s_{1x}$, update $t_{current} = tnext_x$, and $tnext_x += dtx$ [S1, unofficial]. Otherwise, increment $j$ by $s_{1y}$, update $t_{current} = tnext_y$, and $tnext_y += dty$ [S1, unofficial]. The $z$-axis follows the same pattern [G]. Process the current cell $(i, j, k)$ [S1, unofficial].

**Formulas:**
- Step distances: $dtx = g_x / d_x$, $dty = g_y / d_y$ [S1, unofficial]. The $z$-axis step distance $dtz = g_z / d_z$ follows the same pattern [G].
- Boundary updates: $tnext_{axis} \leftarrow tnext_{axis} + d_{axis}$ [S1, unofficial].

**Parameters:**
- Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
- **Ray Origin Inside BBox:** The ray's origin can be inside the bounding box, requiring special handling to determine the first cell correctly [S1, unofficial].
- **Empty Cells:** The grid may contain many empty cells, requiring a hash table representation to avoid storing empty voxels [S1, unofficial].
- **Memory Layout:** For dense grids, blocking (memory bricking) partitions the grid into blocks fitting into L1/L2 cache lines to improve performance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_3d_grid(ray_origin, ray_direction, grid_min, grid_max, cell_size, t_entry, t_exit):
    gx, gy, gz = cell_size
    dx, dy, dz = ray_direction

    # Initialize step directions and distances to next grid planes
    if dx == 0:
        s1x, dtx, tnext_x = 0, float('inf'), float('inf')
    else:
        s1x = 1 if dx > 0 else -1
        dtx = gx / dx
        tnext_x = (grid_min.x + (gx if s1x == 1 else 0) - ray_origin.x) / dx

    if dy == 0:
        s1y, dty, tnext_y = 0, float('inf'), float('inf')
    else:
        s1y = 1 if dy > 0 else -1
        dty = gy / dy
        tnext_y = (grid_min.y + (gy if s1y == 1 else 0) - ray_origin.y) / dy

    if dz == 0:
        s1z, dtz, tnext_z = 0, float('inf'), float('inf')
    else:
        s1z = 1 if dz > 0 else -1
        dtz = gz / dz
        tnext_z = (grid_min.z + (gz if s1z == 1 else 0) - ray_origin.z) / dz

    # Determine initial cell indices
    ix = int((ray_origin.x - grid_min.x) / gx)
    iy = int((ray_origin.y - grid_min.y) / gy)
    iz = int((ray_origin.z - grid_min.z) / gz)

    # Clamp to grid bounds
    nx = int((grid_max.x - grid_min.x) / gx)
    ny = int((grid_max.y - grid_min.y) / gy)
    nz = int((grid_max.z - grid_min.z) / gz)
    ix = max(0, min(ix, nx - 1))
    iy = max(0, min(iy, ny - 1))
    iz = max(0, min(iz, nz - 1))

    visited = []
    current_t = t_entry

    while 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
        if current_t > t_exit:
            break
        visited.append((ix, iy, iz))

        # Synchronized DDA: find minimum tnext
        if tnext_x < tnext_y and tnext_x < tnext_z:
            ix += s1x
            current_t = tnext_x
            tnext_x += dtx
        elif tnext_y < tnext_x and tnext_y < tnext_z:
            iy += s1y
            current_t = tnext_y
            tnext_y += dty
        else:
            iz += s1z
            current_t = tnext_z
            tnext_z += dtz
    return visited
```
## Subtopics

### [3D-DDA Ray Traversal with Pre-computed Indices](24316-3d-dda-ray-traversal-with-pre-computed-indices.md)
Implements ray tracing on a Uniform Grid using 3D-DDA to traverse cells and access pre-computed cell-primitive lists. It separates the rendering pipeline into distinct passes for primary traversal, shadow testing, and shading to achieve performance gains over monolithic shader implementations. Unlike hierarchical structures like kd-trees, this approach avoids per-ray traversal stacks, making it highly suitable for GPU implementation.

## Operating characteristics
- **Performance:** Highly efficient for uniform grids due to simple arithmetic operations [S1, unofficial]. Performance can be improved by using memory blocking (bricking) for dense grids to optimize cache usage [S1, unofficial].
- **Strengths:** Simple implementation, low memory overhead for uniform grids, no recursion or stack usage, suitable for GPU parallelization [G].
- **Limitations:** Performance degrades if the grid is very sparse (unless hash tables are used) or if the ray traverses many empty cells [S1, unofficial]. Not suitable for highly non-uniform grids without modification [G].
## Background
The 3D-DDA algorithm is a direct extension of the 2D DDA algorithm used for grid traversal [G]. It was presented in lecture materials for "Advanced Computer Graphics" by G. Zachmann at the University of Bremen in the Summer Semester of 2013 [S1, unofficial]. The method utilizes synchronized DDAs for the three axes, identifying a "driving axis" and two "passive axes" at each step to efficiently jump between grid planes [S1, unofficial].
## Sources
[S1] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
