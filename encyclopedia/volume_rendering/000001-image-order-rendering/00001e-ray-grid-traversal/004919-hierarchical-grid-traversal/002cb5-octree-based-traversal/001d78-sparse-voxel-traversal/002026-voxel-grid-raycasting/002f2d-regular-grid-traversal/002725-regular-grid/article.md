# Regular Grid

Also called: Grid Data Structure, Grilles régulières, Regular Grid Spatial Subdivision, Uniform Grids, Uniform Spatial Subdivision

## Overview
A Regular Grid is a spatial acceleration structure that divides the scene bounding box into a fixed-size 3D grid of equal-sized voxels (cells) [S1, unofficial][S3][S6, unofficial]. It solves the problem of testing every object for every ray by storing primitives in the cells they overlap, allowing rays to skip empty cells and only test primitives within intersected cells [S4, S6, unofficial]. Unlike hierarchical structures like BVH or Octrees, which partition primitives into disjoint sets, the Regular Grid partitions space into disjoint sub-blocks where primitives can belong to multiple sub-blocks [S6, unofficial]. It is particularly suitable for dynamic scenes due to its linear build time and for GPU rendering due to high data locality and cache coherency [S3][S8, unofficial].

## How it works
The method consists of two phases: Grid Construction and Ray Traversal (3D-DDA) [G].

### Inputs and Outputs
*   **Inputs:** Scene primitives with AABBs, scene bounding box $[p_1, p_2]$, grid resolution $(N_x, N_y, N_z)$, ray origin $o$, ray direction $d$.
*   **Outputs:** A 1D array mapping cell indices to lists of primitives; for a ray, the sequence of intersected cells and the nearest primitive hit.

### Data Structures
*   `m_Grid`: A 1D array of size $N_x \times N_y \times N_z$. Index calculation: $idx = x + y \cdot N_y + z \cdot N_y \cdot N_z$. Each entry points to an `ObjectList` (a linked list of primitive pointers) [S1, G, unofficial].
*   `ObjectList`: Stores pointers to primitives. Each primitive maintains a `ray_id_cache` for deduplication [S1, G, unofficial].

### Algorithm Steps
1.  **Grid Construction:**
    *   Allocate `m_Grid` and initialize all entries to `NULL` [S1, G, unofficial].
    *   Compute voxel dimensions $dx, dy, dz$ and their reciprocals $dx_{reci}, dy_{reci}, dz_{reci}$ [G].
    *   For each primitive, compute its AABB $[b_{min}, b_{max}]$ [G].
    *   Calculate the overlapping cell range $[x_1, x_2) \times [y_1, y_2) \times [z_1, z_2)$ using floor division and clamp to $[0, N-1]$ [G].
    *   Iterate over the candidate cells, construct each cell's AABB, and if the primitive intersects it, append the primitive to the cell's `ObjectList` [G]. This mapping is conservative (may over-include but never under-include) [G].
2.  **Ray Traversal (3D-DDA):**
    *   Intersect the ray with the grid bounding box to find $t_{enter}$ and $t_{exit}$. If $t_{exit} < 0$ or $t_{enter} > t_{exit}$, the ray misses [G]. Clamp $t_{enter}$ to $0$ if the ray starts inside [G].
    *   Compute the starting cell $(X, Y, Z)$ from $start\_point = o + d \cdot t_{enter}$ [G].
    *   Compute step directions $stepX, stepY, stepZ$ based on ray direction signs [G].
    *   Compute $tDelta$ (distance to cross one cell) and $tMax$ (distance to the first cell boundary) for each axis. Handle zero direction components by setting values to $\infty$ [G].
    *   Loop while $t_{enter} < t_{exit}$ and within bounds: process the current cell's `ObjectList`, apply deduplication and correctness checks, then advance to the nearest boundary by adding $tDelta$ to the minimum $tMax$ and updating the corresponding coordinate [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_grid(primitives, p1, p2, Nx, Ny, Nz):
    grid = [None] * (Nx * Ny * Nz)
    dx = (p2.x - p1.x) / Nx; dx_r = 1.0 / dx
    dy = (p2.y - p1.y) / Ny; dy_r = 1.0 / dy
    dz = (p2.z - p1.z) / Nz; dz_r = 1.0 / dz
    for prim in primitives:
        b_min, b_max = prim.aabb()
        x1 = max(0, int((b_min.x - p1.x) * dx_r))
        x2 = min(Nx - 1, int((b_max.x - p1.x) * dx_r) + 1)
        y1 = max(0, int((b_min.y - p1.y) * dy_r))
        y2 = min(Ny - 1, int((b_max.y - p1.y) * dy_r) + 1)
        z1 = max(0, int((b_min.z - p1.z) * dz_r))
        z2 = min(Nz - 1, int((b_max.z - p1.z) * dz_r) + 1)
        for x in range(x1, x2):
            for y in range(y1, y2):
                for z in range(z1, z2):
                    idx = x + y * Ny + z * Ny * Nz
                    cell_pos = (p1.x + x * dx, p1.y + y * dy, p1.z + z * dz)
                    cell_size = (dx, dy, dz)
                    if prim.intersects_aabb(cell_pos, cell_size):
                        grid[idx].append(prim)
    return grid

def traverse_grid(ray_o, ray_d, grid, p1, p2, Nx, Ny, Nz, dx, dy, dz, ray_id):
    t_min, t_max = intersect_aabb(ray_o, ray_d, p1, p2)
    if t_max < 0 or t_min > t_max: return None
    t_enter = max(0.0, t_min)
    start_pt = ray_o + ray_d * t_enter
    X = int((start_pt.x - p1.x) / dx)
    Y = int((start_pt.y - p1.y) / dy)
    Z = int((start_pt.z - p1.z) / dz)
    stepX = 1 if ray_d.x >= 0 else -1
    stepY = 1 if ray_d.y >= 0 else -1
    stepZ = 1 if ray_d.z >= 0 else -1
    tDeltaX = dx / abs(ray_d.x) if ray_d.x != 0 else float('inf')
    tDeltaY = dy / abs(ray_d.y) if ray_d.y != 0 else float('inf')
    tDeltaZ = dz / abs(ray_d.z) if ray_d.z != 0 else float('inf')
    if ray_d.x > 0: tMaxX = ((X + 1) * dx + p1.x - start_pt.x) / ray_d.x
    elif ray_d.x < 0: tMaxX = (X * dx + p1.x - start_pt.x) / ray_d.x
    else: tMaxX = float('inf')
    if ray_d.y > 0: tMaxY = ((Y + 1) * dy + p1.y - start_pt.y) / ray_d.y
    elif ray_d.y < 0: tMaxY = (Y * dy + p1.y - start_pt.y) / ray_d.y
    else: tMaxY = float('inf')
    if ray_d.z > 0: tMaxZ = ((Z + 1) * dz + p1.z - start_pt.z) / ray_d.z
    elif ray_d.z < 0: tMaxZ = (Z * dz + p1.z - start_pt.z) / ray_d.z
    else: tMaxZ = float('inf')
    while t_enter < t_max and 0 <= X < Nx and 0 <= Y < Ny and 0 <= Z < Nz:
        idx = X + Y * Ny + Z * Ny * Nz
        if grid[idx] is not None:
            for prim in grid[idx]:
                if prim.ray_id_cache != ray_id:
                    hit = prim.intersect(ray_o, ray_d)
                    if hit and hit.t < t_max:
                        if hit.point_in_current_cell(X, Y, Z, dx, dy, dz, start_pt):
                            return hit
                        prim.ray_id_cache = ray_id
        if tMaxX < tMaxY and tMaxX < tMaxZ:
            tMaxX += tDeltaX; X += stepX
        elif tMaxY < tMaxZ:
            tMaxY += tDeltaY; Y += stepY
        else:
            tMaxZ += tDeltaZ; Z += stepZ
    return None
```

### Parameters
*   $N_x, N_y, N_z$: Grid resolution per axis. A common simple implementation uses $5 \times 5 \times 5$ [S4, unofficial].
*   Voxel Density $D = \frac{N_x N_y N_z}{N_{prim}}$. Typical values tested are $D=1.0$ and $D=20.0$ [S2, unofficial]. $D=20.0$ (Uniform Grid Customary) is preferred as it often outperforms $D=1.0$ and hierarchical grids for many scenes [S2, unofficial].
*   Cubic voxels are preferred; $N_x, N_y, N_z$ are scaled proportionally to the scene bounding box dimensions to maintain them [S2, unofficial].

### Edge Cases and Pitfalls
*   **Intersection Outside Cell:** A primitive stored in cell $F$ may be intersected while traversing $F$, but the hit point lies in cell $G$. The algorithm must continue advancing to subsequent cells until the hit point is within the current cell or a closer hit is found [S1, unofficial].
*   **Deduplication:** Primitives spanning multiple cells cause redundant tests. A "Mailbox" system assigns each ray a unique ID, stored in the primitive's cache. Tests are skipped if the cache matches [S1, unofficial].
*   **Precision & Boundaries:** Clamp cell indices to $[0, N-1]$ during construction to handle primitives outside the grid [S1, unofficial]. Handle zero direction components by setting $tDelta$ and $tMax$ to $\infty$ [G].
*   **Sparse Scenes:** High memory usage occurs when primitives cluster in small areas, leaving many empty voxels [S6, unofficial].

## Subtopics

### [Regular-Grid Mesh Intersection](15512-regular-grid-mesh-intersection.md)
Regular-Grid Mesh Intersection computes intersections between a ray and a regular-grid mesh $M$ of size $P \times P \times P$ with $O(P)$ complexity. It differs from general ray-mesh intersection algorithms by exploiting the structured topology of the regular grid to restrict the search space to a linear number of voxels and faces, enabling efficient quadrature for neural field rendering. Choose it when rendering neural fields or structured meshes where linear traversal complexity is required.

### [Empty-Space Skipping Grid](22874-empty-space-skipping-grid.md)
The Empty-Space Skipping Grid is a 3D regular grid acceleration structure used with a Volumetric Depth Image (VDI) to optimize raycasting by skipping empty regions along a ray's path. It differs from hierarchical grids such as octrees or SparseLeap by being constructed dynamically during VDI generation using atomic operations, trading off some skipping efficiency for simpler, parallelizable build times. Choose it when dynamic VDI generation and parallel construction are prioritized over maximum empty-space skipping.

### [SEADS (Spatially Enumerated Auxiliary Data Structure)](23946-seads-spatially-enumerated-auxiliary-data-structure.md)
SEADS is a spatial acceleration structure for ray tracing that encodes the scene domain into a fixed, axis-aligned hexahedron grid of voxels, providing 3D traversal coherency analogous to the 2D coherency of a raster grid. It differs from its sibling [Regular Grid](3950-regular-grid.md) by explicitly serving as the auxiliary data structure for the 3DDDA traversal algorithm, and from [Empty-Space Skipping Grid](22874-empty-space-skipping-grid.md) by maintaining a uniform grid density rather than skipping empty regions, which results in higher traversal coherency at the cost of object shape independence. Choose it when 3D traversal coherency is critical and uniform density is acceptable.

## Operating characteristics
**Time and Memory Complexity:** Building time is linear with respect to the number of primitives or grid size, allowing creation from scratch and update at every frame with interactive performance for moderate sized scenes [S3]. Memory usage is high for sparse scenes because the grid is uniform and cannot adapt to primitive density; many triangles may cluster in a small area but occupy many empty voxels [S6, unofficial]. The total number of cells is $N_x \times N_y \times N_z$ [S1, unofficial].

**Measured Performance:** On Intel Pentium II 350 MHz, for the 'tree' scene (resolution 513x513, recursion depth 4), Uniform Grid with voxel density $D=1.0$ (voxels = objects) took $T_B=0.22s$ build and $T_{TR}=1517.0s$ traversal. Uniform Grid Customary with $D=20.0$ took $T_B=0.33s$ build and $T_{TR}=781.3s$ traversal [S2, unofficial]. The rule of thumb of having the number of voxels equal to the number of objects ($D=1.0$) is not very good; higher density ($D=20.0$) often outperforms hierarchical grids for some scenes, though with higher memory usage [S2, unofficial].

**Strengths and Limitations:** It is considered the optimal structure on GPU for scenes with uniform data distribution due to high probability of cached texture accesses (100x faster) [S8, unofficial]. It is suitable for dynamic scenes due to fast build times [S3]. However, it is not suitable for highly sparse scenes or scenes with large empty spaces, as it wastes memory and traversal time on empty cells [S6, unofficial]. It assumes a uniform distribution of rays, which is often violated but leads to better performance in practice [S2, unofficial].

**When to use/not:** Use for dynamic scenes, GPU rendering with uniform data, or as a simple starting point for implementation [S4, S8, unofficial]. Do not use for highly sparse scenes or when memory is constrained [S6, unofficial].

## Background
Grid data structures were introduced by Glaeser [Gla84] [S3]. They are popular not only for rendering analytical objects but also for particle-based simulations, computational fluids dynamics, and volume rendering [S3]. The 3D-DDA traversal algorithm is heavily based on the paper by Amanatides & Woo [S1, unofficial]. The structure is widely used in software ray tracers and is a recommended starting point for homework assignments in computer graphics courses [S4, unofficial]. It is also referenced in the context of Nvidia OptiX, where a built-in BVH is used instead, but the grid concept remains foundational [S4, unofficial].

## Sources
[S1] flipcode - Raytracing Topics & Techniques, https://flipcode.com/archives/Raytracing_Topics_Techniques-Part_4_Spatial_Subdivisions.shtml, fetched 2026-10-24 (unofficial)
[S2] RTNv12n1.txt, https://realtimerendering.com/resources/RTNews/text/RTNv12n1.txt, fetched 2026-10-24 (unofficial)
[S3] A Survey on Exploiting Grids for Ray Tracing, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/089-096, fetched 2026-10-24
[S4] Online Computer Graphics II: Rendering: Raytracing Acceleration: Acceleration Structures and Grids, https://www.youtube.com/watch?v=c01yvv4WVGs, fetched 2026-10-25 (unofficial)
[S5] Raytracing dynamic scenes on the GPU using grids, https://ieeexplore.ieee.org/abstract/document/5728799/, fetched 2026-10-25
[S6] 光线追踪小记:空间加速结构Regular Grid与3DDDA, https://zhuanlan.zhihu.com/p/415869768, fetched 2026-10-25 (unofficial)
[S7] PPT - Ray Tracing 2: Acceleration PowerPoint Presentation, free ..., https://www.slideserve.com/chaim/ray-tracing-2-acceleration, fetched 2026-10-26 (unofficial)
[S8] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
