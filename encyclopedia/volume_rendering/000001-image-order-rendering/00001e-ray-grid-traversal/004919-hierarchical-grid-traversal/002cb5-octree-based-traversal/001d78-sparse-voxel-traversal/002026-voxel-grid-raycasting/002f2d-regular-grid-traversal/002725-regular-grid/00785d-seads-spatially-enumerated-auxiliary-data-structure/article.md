# SEADS (Spatially Enumerated Auxiliary Data Structure)
Also called: Spatial Enumeration, Spatially Enumerated Auxiliary Data Structure

## Overview
SEADS is a spatial acceleration structure for ray tracing that encodes the scene domain into a fixed, axis-aligned hexahedron grid of voxels, providing 3D traversal coherency analogous to the 2D coherency of a raster grid [S1]. It differs from its sibling [Regular Grid](3950-regular-grid.md) by explicitly serving as the auxiliary data structure for the 3DDDA traversal algorithm, and from [Empty-Space Skipping Grid](22874-empty-space-skipping-grid.md) by maintaining a uniform grid density rather than skipping empty regions, which results in higher traversal coherency at the cost of object shape independence [S1].

## How it works
**Inputs:** A set of scene primitives (e.g., polygons approximating B-rep models) and a defined Axis-Aligned Bounding Box (AABB) representing the scene domain [S1].
**Outputs:** A SEADS structure mapping each voxel to the primitives enumerated within it, and a traversal state for 3DDDA [S1].

**Data Structures:**
The SEADS structure consists of a 3D array of cells (voxels) [S1]. Each cell is an orthogonal cuboid [S1].
*   **Grid Layout:** A fixed hexahedron domain is divided into $N_x \times N_y \times N_z$ cells [S1]. The dimensions can be tailored to fit the scene shape to reduce cell count, though fixed dimensions are often used for comparison with octrees [S1].
*   **Cell Content:** Each cell stores references to the primitives enumerated within it [S1].
*   **Bit Packing/Fields:** Not given in the sources.

**Parameters:**
*   **Grid Resolution ($N_x, N_y, N_z$):** There exists an optimum number of cells for which calculation time reaches its minimum [S1]. This optimum depends on scene coherency, object size, and the number of objects [S1].
*   **Domain Dimensions:** The overall hexahedron domain dimensions [S1].

**Steps:**
1.  **Domain Definition:** Define the 3D hexahedron domain encompassing the scene [S1].
2.  **Grid Initialization:** Divide the domain into a uniform grid of orthogonal cuboidal voxels [S1].
3.  **Primitive Enumeration:** Assign each primitive to every voxel it intersects [S1].
4.  **Ray Traversal (3DDDA):** Use the 3DDDA algorithm to traverse the grid [S1].
    *   Calculate the initial voxel coordinates from the ray origin [S1].
    *   Step through adjacent voxels along the ray direction using boundary crossing distances [S1].
    *   For each visited voxel, test the ray against the primitives stored in that voxel [S1].
    *   Continue until a hit is found or the domain is exited [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_seads(primitives, domain_min, domain_max, nx, ny, nz):
    """
    Builds the SEADS structure by enumerating primitives into a 3D grid.
    """
    dx = (domain_max[0] - domain_min[0]) / nx
    dy = (domain_max[1] - domain_min[1]) / ny
    dz = (domain_max[2] - domain_min[2]) / nz
    
    # Initialize empty grid [G]
    grid = [[[] for _ in range(nz)] for _ in range(ny)]
    
    for prim in primitives:
        # [G] Standard bounding-box voxel assignment
        p_min = prim.bounding_box_min
        p_max = prim.bounding_box_max
        ix_start = max(0, int((p_min[0] - domain_min[0]) / dx))
        ix_end = min(nx - 1, int((p_max[0] - domain_min[0]) / dx))
        iy_start = max(0, int((p_min[1] - domain_min[1]) / dy))
        iy_end = min(ny - 1, int((p_max[1] - domain_min[1]) / dy))
        iz_start = max(0, int((p_min[2] - domain_min[2]) / dz))
        iz_end = min(nz - 1, int((p_max[2] - domain_min[2]) / dz))
        
        for i in range(ix_start, ix_end + 1):
            for j in range(iy_start, iy_end + 1):
                for k in range(iz_start, iz_end + 1):
                    grid[j][k].append(prim)
                    
    return grid, (dx, dy, dz)

def trace_ray_seads(ray_origin, ray_direction, grid, domain_min, domain_max, nx, ny, nz):
    """
    Traces a ray through the SEADS structure using 3DDDA.
    """
    dx, dy, dz = (domain_max[0] - domain_min[0]) / nx, (domain_max[1] - domain_min[1]) / ny, (domain_max[2] - domain_min[2]) / nz
    
    # Initial voxel coordinates [G]
    ix = int((ray_origin[0] - domain_min[0]) / dx)
    iy = int((ray_origin[1] - domain_min[1]) / dy)
    iz = int((ray_origin[2] - domain_min[2]) / dz)
    ix = max(0, min(ix, nx - 1))
    iy = max(0, min(iy, ny - 1))
    iz = max(0, min(iz, nz - 1))
    
    # Step directions
    step_x = 1 if ray_direction[0] > 0 else -1
    step_y = 1 if ray_direction[1] > 0 else -1
    step_z = 1 if ray_direction[2] > 0 else -1
    
    # t_max: distance to next voxel boundary
    t_max_x = ((domain_min[0] + (ix + step_x) * dx) - ray_origin[0]) / ray_direction[0] if ray_direction[0] != 0 else float('inf')
    t_max_y = ((domain_min[1] + (iy + step_y) * dy) - ray_origin[1]) / ray_direction[1] if ray_direction[1] != 0 else float('inf')
    t_max_z = ((domain_min[2] + (iz + step_z) * dz) - ray_origin[2]) / ray_direction[2] if ray_direction[2] != 0 else float('inf')
    
    # t_delta: distance between voxel boundaries
    t_delta_x = dx / abs(ray_direction[0]) if ray_direction[0] != 0 else float('inf')
    t_delta_y = dy / abs(ray_direction[1]) if ray_direction[1] != 0 else float('inf')
    t_delta_z = dz / abs(ray_direction[2]) if ray_direction[2] != 0 else float('inf')
    
    while 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
        # Test primitives in current voxel
        for prim in grid[iy][iz]:
            hit = prim.intersect(ray_origin, ray_direction)
            if hit:
                return hit
        # Advance to next voxel using 3DDDA logic
        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                ix += step_x
                t_max_x += t_delta_x
            else:
                iz += step_z
                t_max_z += t_delta_z
        else:
            if t_max_y < t_max_z:
                iy += step_y
                t_max_y += t_delta_y
            else:
                iz += step_z
                t_max_z += t_delta_z
    return None
```

**Edge Cases and Pitfalls:**
*   **Reencoding:** Reencoding is necessary only when object topology changes; it is not necessary for rigid body transformations (rotation/translation) or viewpoint changes [S1].
*   **Optimum Resolution:** An optimum number of cells exists for minimum calculation time; deviating from this optimum degrades performance [S1].
*   **Object Coherency:** SEADS is independent of object shape and topology, failing to take advantage of object coherency, which may lead to inefficiency in scenes with large empty areas compared to octrees [S1].

## Operating characteristics
*   **Time Complexity:** The rendering time is virtually independent of the number of objects in the scene [S1]. The encoding time is an order of magnitude shorter than octree encoding [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:**
    *   Encoding 46,000 polygons (Mazda RX-7 model) took less than 1.5 minutes on a VAX 11/785 [S1].
    *   Rendering the Mazda RX-7 model took 25 minutes on the ART system [S1].
    *   SEADS encoding for the DNA model took 17 seconds, while octree encoding took 207 seconds [S1].
    *   SEADS combined with 3DDDA outpaces hybrid octree approaches by an order of magnitude [S1].
*   **Scaling:** Performance remains stable as the number of objects increases, making it suitable for scenes with tens of thousands of polygons [S1].
*   **Strengths:** High traversal coherency, fast encoding, rendering speed independent of object count [S1].
*   **Limitations:** Does not exploit object coherency or empty space skipping, potentially leading to higher memory usage or traversal steps in sparse scenes compared to octrees [S1].
*   **When to use:** Scenes with many objects where encoding time and traversal coherency are prioritized over empty space optimization [S1].
*   **When not to use:** Scenes with large empty areas where octree's ability to skip empty space provides a significant advantage [S1].

## Background
SEADS was introduced in the Arts (Accelerated Ray-Tracing System) project [S1]. The research was motivated by the complex processing overhead of octree traversal, aiming to provide a structure with higher coherency similar to raster grids but in 3D [S1]. Experiments were conducted on a VAX 11/785 and the ART system, using models like the Mazda RX-7 and DNA structures [S1].

## Sources
[S1] Arts: Accelerated ray-tracing system, https://ieeexplore.ieee.org/abstract/document/4056861/, fetched 2026-10-25
