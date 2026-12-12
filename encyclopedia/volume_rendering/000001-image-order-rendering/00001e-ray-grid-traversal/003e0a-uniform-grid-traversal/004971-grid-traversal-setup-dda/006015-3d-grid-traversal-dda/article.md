# 3D Grid Traversal (DDA)
## Overview
This method traverses a uniform voxel grid along a ray to identify intersected cells, serving as the core lookup mechanism for grid-based acceleration structures in volume rendering and ray tracing [S1, unofficial]. It builds on [Grid Traversal Setup (DDA)](12499-grid-traversal-setup-dda.md) by consuming the precomputed step parameters to iterate through the grid [G].
## How it works
**Inputs and Outputs:**
- Input: Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, grid bounds, grid dimensions $(N_x, N_y, N_z)$, cell sizes $(g_x, g_y, g_z)$, and setup parameters from [Grid Traversal Setup (DDA)](12499-grid-traversal-setup-dda.md) including step directions $(s_{1x}, s_{1y}, s_{1z})$, step distances $(dtx, dty, dtz)$, and initial boundary distances $(tnext_x, tnext_y, tnext_z)$ [S1, unofficial].
- Output: Sequence of cell indices $(i, j, k)$ visited by the ray [S1, unofficial].

**Data Structures:**
- Current cell indices: integers $(i, j, k)$ [S1, unofficial].
- Next boundary distances: floats $(tnext_x, tnext_y, tnext_z)$ [S1, unofficial].
- Step distances: floats $(dtx, dty, dtz)$ [S1, unofficial].
- Step signs: integers $(s_{1x}, s_{1y}, s_{1z}) \in \{-1, 1\}$ [S1, unofficial].

**Algorithm Steps:**
1. **Bounding Box Intersection:** Intersect the ray with the bounding box of the whole scene first to determine valid entry and exit parameters [S1, unofficial].
2. **Initial Cell Determination:** Determine the first cell intersected by the ray [S1, unofficial]. The ray's origin can be inside the bounding box, and this case must be handled to determine the first cell correctly [S1, unofficial].
3. **Traversal Loop:** Jump with line parameter $t$ from one grid plane to the next using synchronized DDA with a driving axis and two passive axes [S1, unofficial]. Compare $tnext_x$ and $tnext_y$ (and $tnext_z$) to find the minimum [S1, unofficial]. If $tnext_x$ is the minimum, increment $i$ by $s_{1x}$, update $tmin = tnext_x$, and $tnext_x += dtx$ [S1, unofficial]. Otherwise, increment $j$ by $s_{1y}$, update $tmin = tnext_y$, and $tnext_y += dty$ [S1, unofficial]. The $z$-axis follows the same pattern but is not explicitly detailed in the sources [S1, unofficial]. Process the current cell $(i, j, k)$ [S1, unofficial].

**Formulas:**
- Step distances: $dtx = g_x / d_x$, $dty = g_y / d_y$ [S1, unofficial]. The $z$-axis step distance $dtz = g_z / d_z$ follows the same pattern but is not explicitly given in the sources [S1, unofficial].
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
def traverse_3d_grid(ray_origin, ray_direction, grid_bounds, grid_dims, setup_params):
    s1x, s1y, s1z = setup_params.step_signs
    dtx, dty, dtz = setup_params.step_distances
    tnext_x, tnext_y, tnext_z = setup_params.initial_boundary_distances

    def intersect_ray_bbox(o, d, bounds):
        tmin = ((bounds.min_x - o.x) / d.x) if d.x != 0 else float('-inf')
        tmax = ((bounds.max_x - o.x) / d.x) if d.x != 0 else float('inf')
        if tmin > tmax: tmin, tmax = tmax, tmin
        tymin = ((bounds.min_y - o.y) / d.y) if d.y != 0 else float('-inf')
        tymax = ((bounds.max_y - o.y) / d.y) if d.y != 0 else float('inf')
        if tymin > tymax: tymin, tymax = tymax, tymin
        if tmin > tymin: tmin = tymin
        if tmax < tymax: tmax = tymax
        tzmin = ((bounds.min_z - o.z) / d.z) if d.z != 0 else float('-inf')
        tzmax = ((bounds.max_z - o.z) / d.z) if d.z != 0 else float('inf')
        if tzmin > tzmax: tzmin, tzmax = tzmax, tzmin
        if tmin > tzmin: tmin = tzmin
        if tmax < tzmax: tmax = tzmax
        return tmin, tmax

    t_entry, t_exit = intersect_ray_bbox(ray_origin, ray_direction, grid_bounds)
    if t_entry > t_exit:
        return []

    def determine_first_cell(o, bounds, dims):
        i = int((o.x - bounds.min_x) / (bounds.max_x - bounds.min_x) * dims.x)
        j = int((o.y - bounds.min_y) / (bounds.max_y - bounds.min_y) * dims.y)
        k = int((o.z - bounds.min_z) / (bounds.max_z - bounds.min_z) * dims.z)
        i = max(0, min(i, dims.x - 1))
        j = max(0, min(j, dims.y - 1))
        k = max(0, min(k, dims.z - 1))
        return i, j, k

    i, j, k = determine_first_cell(ray_origin, grid_bounds, grid_dims)
    visited_cells = []
    tmin = min(tnext_x, tnext_y, tnext_z)

    while 0 <= i < grid_dims.x and 0 <= j < grid_dims.y and 0 <= k < grid_dims.z:
        if tmin > t_exit:
            break
        visited_cells.append((i, j, k))
        if tnext_x < tnext_y and tnext_x < tnext_z:
            i += s1x
            tmin = tnext_x
            tnext_x += dtx
        elif tnext_y < tnext_x and tnext_y < tnext_z:
            j += s1y
            tmin = tnext_y
            tnext_y += dty
        else:
            k += s1z
            tmin = tnext_z
            tnext_z += dtz
    return visited_cells
```
## Subtopics

### [3D-DDA Ray Traversal with Pre-computed Indices](24316-3d-dda-ray-traversal-with-pre-computed-indices.md)
Implements ray tracing on a Uniform Grid using 3D-DDA to traverse cells and access pre-computed cell-primitive lists. It separates the rendering pipeline into distinct passes for primary traversal, shadow testing, and shading to achieve performance gains over monolithic shader implementations. Unlike hierarchical structures like kd-trees, this approach avoids per-ray traversal stacks, making it highly suitable for GPU implementation.

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of cells intersected by the ray [S1, unofficial]. The traversal is linear in the number of visited cells [S1, unofficial].
- **Memory Complexity:** Depends on the grid representation [S1, unofficial]. A dense grid requires $O(N_x N_y N_z)$ memory [S1, unofficial]. A sparse grid using a hash table requires memory proportional to the number of non-empty cells [S1, unofficial].
- **Performance:** Highly efficient for uniform grids due to simple arithmetic operations [S1, unofficial]. Performance can be improved by using memory blocking (bricking) for dense grids to optimize cache usage [S1, unofficial].
- **Strengths:** Simple implementation, low memory overhead for uniform grids, no recursion or stack usage, suitable for GPU parallelization [G].
- **Limitations:** Performance degrades if the grid is very sparse (unless hash tables are used) or if the ray traverses many empty cells [S1, unofficial]. Not suitable for highly non-uniform grids without modification [G].
## Background
The 3D-DDA algorithm is a direct extension of the 2D DDA algorithm used for grid traversal [G]. It was presented in lecture materials for "Advanced Computer Graphics" by G. Zachmann at the University of Bremen in the Summer Semester of 2013 [S1, unofficial]. The method utilizes synchronized DDAs for the three axes, identifying a "driving axis" and two "passive axes" at each step to efficiently jump between grid planes [S1, unofficial].
## Sources
[S1] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
