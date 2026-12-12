# Ray-AABB Intersection and Grid Traversal Setup

Also called: Grid Intersection, Ray-Grid Intersection, Voxel Grid Ray Traversal (AABB Intersection), traverse_grids initialization

## Overview
This method computes the entry and exit distances of rays relative to a voxel grid's axis-aligned bounding box (AABB) and initializes the step parameters for a subsequent DDA-like traversal [S2, unofficial]. It builds on [Slab-based AABB Intersection](19515-slab-based-aabb-intersection.md) to determine intersection validity and calculates the initial distances to the next grid boundaries along each axis [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origins $\mathbf{o} = (o_x, o_y, o_z)$, ray directions $\mathbf{d} = (d_x, d_y, d_z)$, grid bounds $\mathbf{b}_{min}$ and $\mathbf{b}_{max}$, and a `miss_value` [S1, unofficial].
*   **Outputs:** For each ray, entry distance $t_{min}$, exit distance $t_{max}$, a hit flag, and traversal setup variables ($t_{maxX}, t_{maxY}, t_{maxZ}$ for next boundary distances and $t_{deltaX}, t_{deltaY}, t_{deltaZ}$ for step sizes) [S1, S2, unofficial].

**Data Structures:**
*   Arrays for $t_{min}$, $t_{max}$, and hit flags, sized to the number of rays [S1, unofficial].
*   Arrays for traversal state: $t_{maxX}, t_{maxY}, t_{maxZ}$ and $t_{deltaX}, t_{deltaY}, t_{deltaZ}$ [S2, unofficial].

**Steps:**
1.  **Ray-AABB Intersection:** Compute the intersection of each ray with the grid's AABB using the slab method described in [Slab-based AABB Intersection](19515-slab-based-aabb-intersection.md) to find the intersection point with the boundaries [S2, unofficial]. This yields $t_{min}$ and $t_{max}$ for each ray [S1, unofficial].
2.  **Clamping and Miss Handling:** Clamp $t_{min}$ and $t_{max}$ to the near and far planes of the volume if applicable [S1, unofficial]. If a ray does not intersect the AABB (hit flag is false), set $t_{min}$ and $t_{max}$ to `miss_value` [S1, unofficial].
3.  **Traversal Initialization (for intersecting rays):**
    *   Calculate the step sizes to the next grid boundary for each axis [G]. These are constant for a regular grid and depend on the ray direction components and grid spacing [G]. Let $\Delta x, \Delta y, \Delta z$ be the grid cell sizes [G]. The step sizes are:
        $$ t_{deltaX} = \frac{\Delta x}{|d_x|}, \quad t_{deltaY} = \frac{\Delta y}{|d_y|}, \quad t_{deltaZ} = \frac{\Delta z}{|d_z|} $$
        [G: If $d_i = 0$, $t_{deltaI}$ is set to infinity or a large value to prevent division by zero, effectively disabling traversal along that axis.]
    *   Calculate the initial distance to the next grid boundary for each axis [S2, unofficial].
        *   Determine the voxel coordinate $v_i$ containing the ray origin component $o_i$ [S2, unofficial]. This involves floor/ceiling operations based on the sign of $o_i$ and potentially adjusting by 0.5 depending on the coordinate system definition [S2, unofficial].
        *   Determine the next grid boundary $gridBound_i$ [S2, unofficial]. If $d_i > 0$, the next boundary is at $v_i + 1$ (or the next integer coordinate) [S2, unofficial]. If $d_i < 0$, it is at $v_i$ (or the previous integer coordinate) [S2, unofficial].
        *   Calculate the initial distance:
            $$ t_{maxX} = \frac{|o_x - gridBound_x|}{d_x}, \quad t_{maxY} = \frac{|o_y - gridBound_y|}{d_y}, \quad t_{maxZ} = \frac{|o_z - gridBound_z|}{d_z} $$
            [S2, unofficial]
4.  **Sorting (Optional/Context Dependent):** In some implementations, $t_{min}$ and $t_{max}$ values for multiple grids or rays are sorted to prepare for traversal order [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def setup_grid_traversal(origins, directions, bmin, bmax, miss_value=float('inf'), cell_size=1.0):
    """
    Sets up ray-grid traversal parameters.
    
    Args:
        origins: List of (ox, oy, oz) tuples.
        directions: List of (dx, dy, dz) tuples.
        bmin: (xmin, ymin, zmin) tuple.
        bmax: (xmax, ymax, zmax) tuple.
        miss_value: Value to assign to t_min/t_max if ray misses.
        cell_size: Grid cell spacing (assumed uniform across axes) [G].
        
    Returns:
        t_mins, t_maxs, hits, t_maxX, t_maxY, t_maxZ, t_deltaX, t_deltaY, t_deltaZ
    """
    num_rays = len(origins)
    t_mins = [0.0] * num_rays
    t_maxs = [0.0] * num_rays
    hits = [False] * num_rays
    t_maxX = [0.0] * num_rays
    t_maxY = [0.0] * num_rays
    t_maxZ = [0.0] * num_rays
    t_deltaX = [0.0] * num_rays
    t_deltaY = [0.0] * num_rays
    t_deltaZ = [0.0] * num_rays
    
    for i in range(num_rays):
        ox, oy, oz = origins[i]
        dx, dy, dz = directions[i]
        
        # 1. Ray-AABB Intersection (Slab Method)
        inv_dx = 1.0 / dx if dx != 0 else float('inf')
        inv_dy = 1.0 / dy if dy != 0 else float('inf')
        inv_dz = 1.0 / dz if dz != 0 else float('inf')
        
        t1_x = (bmin[0] - ox) * inv_dx
        t2_x = (bmax[0] - ox) * inv_dx
        if t1_x > t2_x:
            t1_x, t2_x = t2_x, t1_x
            
        t1_y = (bmin[1] - oy) * inv_dy
        t2_y = (bmax[1] - oy) * inv_dy
        if t1_y > t2_y:
            t1_y, t2_y = t2_y, t1_y
            
        t1_z = (bmin[2] - oz) * inv_dz
        t2_z = (bmax[2] - oz) * inv_dz
        if t1_z > t2_z:
            t1_z, t2_z = t2_z, t1_z
            
        t_in = max(t1_x, t1_y, t1_z)
        t_out = min(t2_x, t2_y, t2_z)
        
        # 2. Clamping and Miss Handling
        if t_in > t_out:
            hits[i] = False
            t_mins[i] = miss_value
            t_maxs[i] = miss_value
        else:
            hits[i] = True
            t_mins[i] = t_in
            t_maxs[i] = t_out
            
            # 3. Traversal Initialization
            # Step sizes [G: Standard DDA calculation for unit/uniform grid]
            t_deltaX[i] = cell_size / abs(dx) if dx != 0 else float('inf')
            t_deltaY[i] = cell_size / abs(dy) if dy != 0 else float('inf')
            t_deltaZ[i] = cell_size / abs(dz) if dz != 0 else float('inf')
            
            # Initial distances to next boundary [S2, unofficial]
            def get_voxel_coord(s):
                # Handles negative coordinates by checking sign, returns result - 0.5 [S2, unofficial]
                if s >= 0:
                    return math.floor(s) - 0.5
                else:
                    return math.ceil(s) - 0.5

            def get_next_boundary(s, d):
                v = get_voxel_coord(s)
                if d > 0:
                    return v + 1.0
                else:
                    return v

            if dx != 0:
                gridBound_x = get_next_boundary(ox, dx)
                t_maxX[i] = abs(ox - gridBound_x) / dx
            else:
                t_maxX[i] = 0.0
                
            if dy != 0:
                gridBound_y = get_next_boundary(oy, dy)
                t_maxY[i] = abs(oy - gridBound_y) / dy
            else:
                t_maxY[i] = 0.0
                
            if dz != 0:
                gridBound_z = get_next_boundary(oz, dz)
                t_maxZ[i] = abs(oz - gridBound_z) / dz
            else:
                t_maxZ[i] = 0.0
            
    return t_mins, t_maxs, hits, t_maxX, t_maxY, t_maxZ, t_deltaX, t_deltaY, t_deltaZ
```

**Parameters:**
*   `miss_value`: The value assigned to $t_{min}$ and $t_{max}$ when a ray misses an AABB [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Direction Components:** If $d_i = 0$, the ray is parallel to the slabs. $r_i$ and $t_{deltaI}$ must be handled to avoid division by zero [G].
*   **Coordinate System:** The calculation of `gridBound` depends on the specific coordinate system and how voxel indices are defined [S2, unofficial]. The `GetVoxelCoordinates` function in [S2, unofficial] handles negative coordinates by checking the sign and adjusting the floor/ceiling logic, returning `result - 0.5f`, which suggests a specific coordinate alignment.
*   **Precision:** Floating-point precision issues can arise when calculating $t_{max}$ values, especially for rays starting very close to grid boundaries [G].

## Subtopics

### Ray Truncation to Volume Bounds
This variant focuses on truncating a ray to the volume's AABB, returning a line segment defined by voxel-space origin and step count [S3, unofficial]. It calls an AABB intersection function with the ray source and detector points and volume bounds [S3, unofficial]. If no intersection is found, it returns an empty result [S3, unofficial]. The source and detector are converted to voxel coordinates, and the number of steps is calculated as the integer distance from the voxel source to the voxel origin plus one: $steps = \lfloor \|v_{source} - v_{origin}\| \rfloor + 1$ [S3, unofficial]. A pitfall is that truncating the floating-point distance to an integer may slightly underestimate or overestimate the exact number of voxels traversed [S3, unofficial].

## Operating characteristics
Not given in the sources.

## Background
This method is used in voxel-based rendering and ray tracing pipelines to prepare rays for structured grid traversal [S1, S2, S3, unofficial]. Implementation details such as boundary coordinate calculation and traversal initialization are derived from voxel game engine architectures and neural rendering frameworks [S1, S2, S3, unofficial].

## Sources
[S1] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
[S2] TerryLyons16/MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
[S3] jwbuurlage/TPT, https://github.com/jwbuurlage/TPT, fetched 2026-10-26 (unofficial)
