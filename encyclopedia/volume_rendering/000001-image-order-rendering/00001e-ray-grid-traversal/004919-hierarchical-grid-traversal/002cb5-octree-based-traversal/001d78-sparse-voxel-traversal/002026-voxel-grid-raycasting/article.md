# Voxel Grid Raycasting

Also called: DDA Ray Tracing, Ray Marching through Voxel Grid, Uniform Grid Raycasting, Voxel Ray Tracing with Voxel Marching, Voxel-Volume-Raycasting, Voxelization Raycasting, raycastVoxels

## Overview
Voxel Grid Raycasting is a rendering technique that stores scene geometry in a 3D voxel grid and traces rays through the grid by stepping from voxel to voxel to determine intersections and surface normals [S1, unofficial][S2, unofficial][S5, unofficial]. It solves the problem of efficiently determining ray-voxel intersections without performing explicit geometric intersection tests against primitive meshes [S2, unofficial]. Unlike hierarchical methods such as [Sparse Voxel Traversal](1525-sparse-voxel-traversal.md) or [Octree Traversal](1587-octree-traversal.md) which skip empty space using tree structures, Voxel Grid Raycasting assumes a uniform grid and traverses every voxel boundary along the ray path [S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized), voxel grid dimensions, voxel size (bin size), and the voxel data structure [S4, unofficial][S5, unofficial].
*   **Outputs:** Hit position, voxel coordinates, surface normal, and optionally color/depth; it returns a failure state if the ray exits the grid or exceeds maximum distance without finding an occupied voxel [S5, unofficial].

**Data Structures:**
The voxel grid is stored as a 1D array or buffer [S1, unofficial][S2, unofficial].
*   **Format:** `array<u32>` or `int[]` [S1, unofficial][S2, unofficial].
*   **Indexing:** For coordinates $(x, y, z)$ in a grid with width $W$ and height $H$, the index is calculated as $index = x + y \cdot W + z \cdot (W \cdot H)$ [S1, unofficial]. An alternative layout uses $(x \cdot 16 + z) \cdot 16 + y$ for fixed 16×16×16 grids [S2, unofficial].
*   **Content:** A value of `0` indicates an empty voxel; non-zero values indicate occupied voxels, potentially encoding color via `unpack4x8unorm` [S1, unofficial].

**Algorithm Steps:**
1.  **Normalize Ray:** Normalize the ray direction vector $\mathbf{d} = \frac{\mathbf{end} - \mathbf{start}}{||\mathbf{end} - \mathbf{start}||}$ [S2, unofficial].
2.  **Calculate Initial Voxel:** Determine the starting voxel coordinates by flooring the start position divided by the bin size: $\mathbf{current\_voxel} = \lfloor \frac{\mathbf{o}}{\text{bin\_size}} \rfloor$ [S2, unofficial].
3.  **Determine Step Directions:** For each axis $i \in \{x, y, z\}$, determine the step direction $\mathbf{s}_i$: $\mathbf{s}_i = 1$ if $d_i \ge 0$, else $-1$ [S2, unofficial].
4.  **Calculate Boundary Distances ($t_{max}$):** Calculate the distance along the ray to the next voxel boundary for each axis: $t_{max, i} = \frac{(\mathbf{current\_voxel}_i + \mathbf{s}_i) \cdot \text{bin\_size} - o_i}{d_i}$; if $d_i = 0$, set to `FLT_MIN` [S2, unofficial].
5.  **Calculate Step Deltas ($t_{delta}$):** Calculate the distance along the ray to traverse one full voxel width: $t_{delta, i} = \frac{\text{bin\_size}}{d_i} \cdot \mathbf{s}_i$; if $d_i = 0$, set to `FLT_MIN` [S2, unofficial].
6.  **Handle Negative Ray Start Edge Case:** If the ray starts in a voxel different from the target voxel and moves in a negative direction, decrement the corresponding voxel coordinate to ensure correct traversal alignment [S2, unofficial].
7.  **Traverse Loop:** Compare $t_{max}$ values, increment the voxel coordinate on the axis with the minimum $t_{max}$, add the corresponding $t_{delta}$ to that $t_{max}$, check if the current voxel is occupied, and return the hit or continue [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_grid_raycast(origin, direction, voxel_grid, bin_size, max_dist, grid_bounds, W, H):
    import math
    FLT_MIN = 1.175494351e-38

    # 1. Normalize direction
    d = [direction[i] / math.sqrt(sum(c*c for c in direction)) for i in range(3)]

    # 2. Initial voxel
    current_voxel = [int(math.floor(origin[i] / bin_size)) for i in range(3)]

    # 3. Step directions
    step = [1 if d[i] >= 0 else -1 for i in range(3)]

    # 4. t_max
    t_max = [FLT_MIN, FLT_MIN, FLT_MIN]
    for i in range(3):
        if d[i] != 0:
            next_boundary = (current_voxel[i] + step[i]) * bin_size
            t_max[i] = (next_boundary - origin[i]) / d[i]

    # 5. t_delta
    t_delta = [FLT_MIN, FLT_MIN, FLT_MIN]
    for i in range(3):
        if d[i] != 0:
            t_delta[i] = bin_size / d[i] * step[i]

    # 6. Negative ray start edge case
    last_voxel = [int(math.floor((origin[i] + d[i] * max_dist) / bin_size)) for i in range(3)]
    for i in range(3):
        if current_voxel[i] != last_voxel[i] and d[i] < 0:
            current_voxel[i] -= 1

    dist = 0.0
    last_axis = 3

    # 7. Traverse loop
    for _ in range(10000):
        # Check bounds
        if not (grid_bounds[0][i] <= current_voxel[i] <= grid_bounds[1][i] for i in range(3)):
            return None
        if dist > max_dist:
            return None

        # Check occupancy
        idx = current_voxel[0] + current_voxel[1] * W + current_voxel[2] * (W * H)
        if voxel_grid[idx] != 0:
            hit_pos = [origin[i] + d[i] * dist for i in range(3)]
            normal = [0.0, 0.0, 0.0]
            if last_axis != 3:
                normal[last_axis] = -step[last_axis]
            return {"position": hit_pos, "voxel": current_voxel, "normal": normal}

        # Find axis with minimum t_max
        min_idx = 0
        if t_max[1] < t_max[0]: min_idx = 1
        if t_max[2] < t_max[min_idx]: min_idx = 2

        # Advance
        current_voxel[min_idx] += step[min_idx]
        dist = t_max[min_idx]
        t_max[min_idx] += t_delta[min_idx]
        last_axis = min_idx

    return None
```

**Parameters:**
*   `voxel_size` / `bin_size`: Physical size of a voxel (e.g., 0.1 in [S1, unofficial], 1.0 in [S2, unofficial]).
*   `epsilon`: Small offset (e.g., `voxel_size * 0.01`) used to prevent self-intersection when spawning new rays [S1, unofficial].
*   `max_dist`: Maximum ray length (e.g., 16.0) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Direction Component:** If a ray component is 0, $t_{max}$ and $t_{delta}$ are set to `FLT_MIN` to avoid division by zero and remove that axis from the traversal logic [S2, unofficial].
*   **Self-Intersection:** When spawning secondary rays (e.g., for reflections), an offset `epsilon * normal` must be added to the start position [S1, unofficial].
*   **Out of Bounds:** The traversal must check grid boundaries after every step; leaving chunk boundaries breaks the loop and returns ambient color [S1, unofficial].
*   **Negative Ray Start:** Explicit adjustment of `current_voxel` is needed if the ray starts in a voxel different from the target voxel and moves negatively [S2, unofficial].

## Subtopics

### [Voxel-Cell Duality Mapping](2240-voxel-cell-duality-mapping.md)
Establishes a dual relationship between voxels and cells by logically shifting scalar positions backward by half a voxel width, allowing the ray tracer to intersect 8-voxel cell primitives defined by stored leaf values without expanding storage.

### [Spherical Volume Ray Walking](3865-spherical-volume-ray-walking.md)
Extends the cartesian fast voxel traversal method to non-cartesian spherical coordinate grids, iterating through radial, polar, and azimuthal voxel boundaries using line-sphere and 2D segment intersections for curved boundaries.

### [Plane Marching](3959-plane-marching.md)
Advances a ray by stepping to the nearest intersection with the integer grid planes separating voxel layers, solving the problem of traversing a dense voxel volume to find the first solid voxel without storing auxiliary distance fields or shape metadata.

### [RLE4 Ray Tracing](5228-rle4-ray-tracing.md)
Traverses an RLE4-compressed volume structure (Map4) to locate the first occupied voxel along a ray or to colorize a voxel based on its position, using slab-based RLE encoding to skip empty space efficiently.

### [Sparse Shadow Volume Raycast](5632-sparse-shadow-volume-raycast.md)
A hierarchical raycasting algorithm that traverses a sparse shadow volume texture to find the first intersection with a shadow-casting volume, dynamically adjusting traversal step size and level of detail based on occupancy bits.

### [Regular Grid Traversal](5939-regular-grid-traversal.md)
Partitions a scene bounding box into a fixed-size 3D grid of cells, returning the sequence of cells intersected by a ray to minimize primitive intersection tests, distinguished by constant-time access and simple traversal logic optimal for uniform or dynamic scenes[3950-regular-grid.md].

### [Voxel Raytracer](6403-voxel-raytracer.md)
Renders 3D voxel models by marching rays through a 3D grid, supporting multiple bounces for diffuse reflection and a ground plane, differing from standard voxel grid raycasting by implementing a full path-tracing loop with diffuse scattering and anti-aliasing.

### [DirectVoxGO Volume Rendering](6412-directvoxgo-volume-rendering.md)
Accelerates neural radiance field training and inference by sampling points directly on a structured voxel grid rather than uniformly along rays, using a mask cache to skip free space and direct lookup of density and color features.

### [Voxel Grid Accelerated Ray-Point Intersection](16937-voxel-grid-accelerated-ray-point-intersection.md)
Accelerates the identification of the $k$ nearest points within a cylinder of radius $\delta$ around a query ray in a point cloud, optimized for parallel GPU execution and dynamic scenes with $O(n)$ construction time.

### [Ganged Raycasting](20641-ganged-raycasting.md)
Batches rays that share the same y-coordinate and initial voxel intersection into a gang to reduce per-ray overhead, splitting the group only when the ray set diverges into non-continuous voxel sets.

### [Z-axis RLE Voxel Raycasting](22360-z-axis-rle-voxel-raycasting.md)
Compresses voxel attributes (such as normals and colors) per X,Y column using run-length encoding along the Z-axis to reduce memory bandwidth, separating the structural voxel grid from its metadata.

### Voxel Resolve Search
A search algorithm used by voxel resolve and GI update to find the pixel's voxel again in the brick named by the visibility buffer, finding the cell holding the ray's point at the stored depth, then the two cells along each axis whose centers lie nearest that point, stopping at the first cell whose hit gives the stored depth again, bit for bit [S7, unofficial].

### Narrow Band Voxelization
A narrow band strategy that does not use any solver; when the algorithm reaches a narrow band voxel, it immediately returns a hit, resulting in a voxelization of the scene [S8].

### Dense Octree Accelerated Raymarching
An acceleration structure using a dense octree stored in a 3D texture to skip empty space during ray traversal; the raymarcher traverses the octree texture and switches to the fine-grained voxel texture upon hitting a leaf node, with data for different levels interleaved in the Z dimension and accessed via `textureLoad` [S9, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels intersected by the ray [S2, unofficial].
*   **Memory Complexity:** $O(W \cdot H \cdot D)$ for the voxel grid storage, where $W, H, D$ are grid dimensions [S2, unofficial].
*   **Performance:** Fast for dense, uniform volumes; performance degrades significantly for sparse scenes because empty space is traversed voxel-by-voxel without skipping [S2, unofficial].

## Background
Voxel Grid Raycasting is based on the Digital Differential Analyzer (DDA) algorithm for grid traversal, originally described by Amanatides and Woo in 1987 [S3, unofficial]. The method distinguishes itself from general volume raycasting by operating on discrete integer grid coordinates rather than continuous scalar fields, requiring rounding of floating-point coordinates to integer voxel indices [S3, unofficial].

## Sources
[S1] newDINO/voxel_ray_demo, https://github.com/newDINO/voxel_ray_demo, fetched 2026-10-24 (unofficial)
[S2] SamCZ/RayTracer, https://github.com/SamCZ/RayTracer, fetched 2026-10-24 (unofficial)
[S3] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S4] michschw/GpuPro3Vox, https://github.com/michschw/GpuPro3Vox, fetched 2026-10-26 (unofficial)
[S5] voxel/voxel-engine-stackgl, https://github.com/voxel/voxel-engine-stackgl, fetched 2026-10-27 (unofficial)
[S6] Kurble/amethyst_voxel, https://github.com/Kurble/amethyst_voxel, fetched 2026-10-27 (unofficial)
[S7] feat(render): voxels splatted to the pixels their footprints cover (ADR-0061), https://github.com/SugalAbubaker/nepheline/pull/115, fetched 2026-10-27 (unofficial)
[S8] Rendering piecewise approximations of SDFs through analytic intersections, https://doi.org/10.1016/j.cag.2024.103981, fetched 2026-10-27
[S9] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
