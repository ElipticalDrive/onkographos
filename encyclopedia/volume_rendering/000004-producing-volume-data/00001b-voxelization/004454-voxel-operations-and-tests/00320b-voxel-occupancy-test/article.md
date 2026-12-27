# Voxel Occupancy Test

Also called: Voxel Mask, Voxel Mask Output

## Overview
The Voxel Occupancy Test determines whether discrete query points lie within occupied voxels of a pre-constructed 3D grid, returning a binary mask indicating inclusion [S1, S5]. It solves the problem of mapping continuous point clouds or sample positions onto a discrete volumetric representation for spatial analysis, differing from [Voxel Collision Test](5774-voxel-collision-test.md) which tests continuous volumes or primitives against the grid, and from [Sparse AABB Collision Test](3047-sparse-aabb-collision-test.md) by operating on direct grid lookups rather than bounding volume hierarchies [G].

## How it works
**Inputs:**
1.  **Voxel Grid**: A discrete 3D structure representing occupied space [G].
2.  **Query Points**: An $(N, 3)$ array of continuous 3D coordinates $(x, y, z)$ representing the points to test [S1, S5].

**Outputs:**
1.  **Occupancy Mask**: A boolean array or binary `UInt8` array of length $N$, where index $i$ is `1` (or `True`) if the $i$-th query point lies within an occupied voxel, and `0` (or `False`) otherwise [S1, S5]. Duplicate points or multiple points mapping to the same voxel collapse to a single `1` in the mask output [S4, unofficial].

**Data Structures:**
*   **Voxel Grid**: A discrete 3D structure representing occupied space [G]. Dense implementations store occupancy flags in a 3D array or texture [G].
*   **Query Array**: A contiguous buffer of coordinates storing $x, y, z$ for each point [S1].

**Steps:**
1.  **Coordinate Mapping**: Convert continuous world coordinates $(x, y, z)$ to discrete voxel indices $(i, j, k)$ by subtracting the grid origin and dividing by the voxel spacing [G].
2.  **Boundary Validation**: Verify if the computed indices fall within the valid extents $[0, W) \times [0, H) \times [0, D)$ [G]. If any component of the position is $< 0$ or $\ge$ the grid dimension size, the point is outside the grid [S2, unofficial].
3.  **Occupancy Lookup**: Query the grid at $(i, j, k)$ to determine if it is occupied [G]. For dense textures, read the value at `voxel_world[vec3<i32>(pos.zyx)]` and clamp to binary using `min(f32(voxel.r & 0xFFu), 1.0)` [S2, unofficial].
4.  **Result Evaluation**: Set the output mask for the corresponding point index to `True`/`1` if the voxel is occupied, and `False`/`0` otherwise [S1][S4, unofficial].

**Formulas:**
*   Index mapping: $i = \lfloor (x - x_{\text{origin}}) / s \rfloor$, $j = \lfloor (y - y_{\text{origin}}) / s \rfloor$, $k = \lfloor (z - z_{\text{origin}}) / s \rfloor$, where $s$ is the voxel spacing [G].
*   Sphere inclusion test (for kernel generation variants): $\sqrt{x^2 + y^2 + z^2} < r$, where $r = CS / 2$ [S3, unofficial].

**Parameters:**
*   **Voxel Size/Spacing**: $s$ defines the physical size of one voxel unit [G].
*   **Origin**: $(x_{\text{origin}}, y_{\text{origin}}, z_{\text{origin}})$ marks the world coordinate of the $(0,0,0)$ voxel index, defaulting to $\{0,0,0\}$ [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Out-of-Bounds Points**: Points outside the grid bounds are silently dropped with no warning, resulting in `0` in the mask [S4, unofficial].
*   **Non-Finite Coordinates**: Points with `NaN` or `Inf` coordinates are skipped and marked as not occupied [S4, unofficial].
*   **I/O Performance**: If the output mask is written in point order and the input point cloud is spatially unsorted, writes to the output buffer (especially in out-of-core storage) can be I/O-bound; pre-sorting the point cloud spatially helps [S4, unofficial].
*   **Mismatched Geometry**: Incorrect origin or spacing parameters produce an all-zero mask with no warning [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxel_occupancy_test(voxel_grid, query_points, origin, voxel_size, dimensions):
    """
    Tests if query points lie within occupied voxels.
    
    Args:
        voxel_grid: 3D list or array where voxel_grid[i][j][k] is truthy if occupied.
        query_points: List of (x, y, z) tuples.
        origin: (x0, y0, z0) world coordinates of the grid origin.
        voxel_size: Physical size of one voxel unit.
        dimensions: (W, H, D) grid extents in voxel indices.
        
    Returns:
        List of integers (0 or 1) indicating occupancy.
    """
    n = len(query_points)
    mask = [0] * n
    W, H, D = dimensions
    x0, y0, z0 = origin
    
    for idx in range(n):
        x, y, z = query_points[idx]
        # Skip non-finite coordinates
        if math.isnan(x) or math.isnan(y) or math.isnan(z) or math.isinf(x) or math.isinf(y) or math.isinf(z):
            mask[idx] = 0
            continue
        # Transform to voxel indices
        ix = math.floor((x - x0) / voxel_size)
        iy = math.floor((y - y0) / voxel_size)
        iz = math.floor((z - z0) / voxel_size)
        # Boundary check
        if ix < 0 or ix >= W or iy < 0 or iy >= H or iz < 0 or iz >= D:
            mask[idx] = 0
            continue
        # Occupancy lookup
        is_occupied = voxel_grid[ix][iy][iz]
        mask[idx] = 1 if is_occupied else 0
    return mask
```

## Subtopics

### [Point-in-Box Inclusion Test](1400-point-in-box-inclusion-test.md)
Partitions a point array about an orthogonal bounding box, returning the count of points inside or on its boundary. It differs from sibling methods like [3D Filled Circle Kernel Generation](1520-3d-filled-circle-kernel-generation.md) or [Sparse AABB Collision Test](3047-sparse-aabb-collision-test.md) by performing a direct, dimension-aware containment check optimized for in-place array partitioning rather than spatial acceleration or kernel approximation [G].

### [3D Filled Circle Kernel Generation](1520-3d-filled-circle-kernel-generation.md)
Produces binary occupancy masks or synthetic volume data representing a sphere within a voxel grid. It differs from its sibling [Point-in-Box Inclusion Test](1400-point-in-box-inclusion-test.md) by using a radial distance threshold rather than axis-aligned bounds, and from [Voxel Filled Check](1705-voxel-filled-check.md) by explicitly generating the kernel data structure rather than querying an existing one [G]. The method supports two distinct output modes: a static binary occupancy field for general sphere representation and directional entry/exit offset arrays for optimized traversal.

### [Voxel Filled Check](1705-voxel-filled-check.md)
Determines whether a specific voxel, brick, or chunk within a structured grid is occupied by geometry or data. It performs a direct lookup against a precomputed bitmask to verify existence.

### [Sparse AABB Collision Test](3047-sparse-aabb-collision-test.md)
Finds all voxels within a given Axis-Aligned Bounding Box (AABB) in world space, accounting for the voxel's local transformation and size. It filters a set of existing voxel positions to return only those intersecting the AABB.

### [Solidity Check](4229-solidity-check.md)
Determines whether a specific voxel coordinate $(x, y, z)$ in a 3D grid is occupied by solid material or is empty (void). It serves as the fundamental query primitive for voxel-based collision detection, culling, and surface detection. Unlike simple point-in-box tests, this method explicitly handles boundary conditions, coordinate wrapping for horizontal axes, and chunk-based memory layouts to ensure consistent behavior at world edges. It distinguishes itself from siblings like [Voxel Filled Check](1705-voxel-filled-check.md) by incorporating specific boundary logic (e.g., treating out-of-bounds as solid) rather than just querying raw occupancy bits.

### [Sphere-Clamped Voxel Neighbor Search](5131-sphere-clamped-voxel-neighbor-search.md)
Retrieves the voxel cell whose center is closest to a query point, restricted to a spherical search radius and bounded by the grid extents. It finds the nearest valid material cell within a local neighborhood. It differs from [Point-in-Box Inclusion Test](1400-point-in-box-inclusion-test.md) by enforcing a spherical distance constraint rather than an axis-aligned bounding box, and from [Moore Neighbourhood Sampling](16763-moore-neighbourhood-sampling.md) by returning only the single closest valid cell rather than all 27 neighbors.

### [Voxel Collision Test](5774-voxel-collision-test.md)
Determines if a specific spatial region within a voxel grid contains any occupied (solid) voxels. It solves the problem of detecting intersections between geometric primitives (such as vertical slabs or particles) and a discrete voxelized environment. Unlike the parent [Voxel Occupancy Test](1281-voxel-occupancy-test.md), which tests individual points for containment, this method tests a continuous range or volume against the grid structure [G]. It differs from [Raycasting](1281-voxel-occupancy-test.md) (often implemented as line rasterization) by evaluating a column or volume rather than a single line, and from [Sparse AABB Collision Test](3047-sparse-aabb-collision-test.md) by operating on dense or structured grid coordinates rather than bounding volume hierarchies.

### [Mask Cache Lookup](6434-mask-cache-lookup.md)
Determines the occupancy status of a set of 3D points by querying a pre-computed 3D boolean grid. It converts continuous world coordinates into discrete grid indices and performs a direct memory lookup to return a boolean array indicating whether each point lies within an occupied voxel.

### [Voxel Visibility Culling](8235-voxel-visibility-culling.md)
Identifies and excludes voxels from the rendering pipeline because they are geometrically occluded, topologically concealed, or fall outside a defined viewing volume. It solves the performance bottleneck of processing large volumes where a significant portion of the data does not contribute to the final image, thereby reducing the computational load during projection and compositing. It operates directly on discrete voxel occupancy and structural metrics rather than continuous bounding volumes or Gaussian centers.

### [Half-open Voxel Occupancy Test](17432-half-open-voxel-occupancy-test.md)
Uses a half-open interval $[min, max)$ along the depth normal to ensure each voxel belongs to exactly one of two consecutive fills, preventing gaps or overlaps at boundaries. Unlike the open interval which varies layer count by plane position (giving one layer more or less), the half-open interval of width $F$ holds exactly $F / T_v$ layers regardless of the plane's position between two layers.

### Voxel Contains Scene Geometry Test
Determines if any scene geometry exists inside a voxel, used to flag voxels for subdivision [S6, unofficial]. It samples scene depth at the voxel corners, using only some cubemap texels to test for intersection, or alternatively places the camera at the voxel center and renders into each face of a cubemap (first drawing quads for the voxel face, then the scene) to check if any draw calls pass an occlusion query [S6, unofficial].

### Depth Sample Filtering via Occupancy Query
Normalizes sample XYZ coordinates to the $[-1, 1]$ range, queries the occupancy structure for these points to obtain valid indices `pidx`, and filters samples by keeping only those with `pidx > -1` (valid points inside the structure) [S7, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N)$ for $N$ query points, as each point undergoes a constant-time coordinate transformation and grid lookup [G].
*   **Memory Complexity**: $O(N)$ for the output mask, plus the storage cost of the voxel grid itself [G].
*   **Performance**: Lookup speed depends on grid implementation; sparse structures reduce memory footprint for sparse scenes, while dense arrays provide direct indexing [G].
*   **Strengths**: Simple, fast point containment check; useful for spatial analysis and data validation [S1].
*   **Limitations**: Binary output only (no partial occupancy); sensitive to coordinate system and spacing mismatches [S4, unofficial].

## Background
The Voxel Occupancy Test is a fundamental operation in voxel-based graphics and geometry processing, enabling the transition from continuous point clouds to discrete volumetric representations [G]. It is implemented in libraries like Open3D (`check_if_included`) and custom voxel engines [S1, S5][S2, unofficial]. Variants like "Voxel Contains Scene Geometry" were introduced in the context of irradiance volumes for games to optimize lighting calculations [S6, unofficial].

## Sources
[S1] Voxelization — Open3D 0.12.0 documentation, https://www.open3d.org/docs/0.12.0/tutorial/geometry/voxelization.html, fetched 2026-10-26
[S2] ria8651/bevy-voxel-engine, https://github.com/ria8651/bevy-voxel-engine, fetched 2026-10-27 (unofficial)
[S3] tonadr1022/vulkan_voxels, https://github.com/tonadr1022/vulkan_voxels, fetched 2026-10-27 (unofficial)
[S4] FILT: Voxelize Point Cloud, https://github.com/BlueQuartzSoftware/simplnx/pull/1724, fetched 2026-10-27 (unofficial)
[S5] Voxelization - Open3D 0.19.0 documentation, https://www.open3d.org/docs/release/tutorial/geometry/voxelization.html, fetched 2026-10-28
[S6] PDF Irradiance Volumes for Games, https://chrisoat.com/papers/Oat_GDC2005_IrradianceVolumesForGames.pdf, fetched 2026-10-28 (unofficial)
[S7] hku-mars/GS-SDF, https://github.com/hku-mars/GS-SDF, fetched 2026-10-27 (unofficial)
