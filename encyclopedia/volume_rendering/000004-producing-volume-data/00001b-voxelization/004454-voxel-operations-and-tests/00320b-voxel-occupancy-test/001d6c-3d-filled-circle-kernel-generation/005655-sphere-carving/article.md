# Sphere Carving

Also called: Carve Sphere, SVO Sphere Carving

## Overview

Sphere Carving is a method for removing solid voxels within a spherical radius from a center point in a voxel chunk or Sparse Voxel Octree (SVO), primarily used for destructible terrain scenarios and haptic carving simulations [S2, S4, unofficial][S1, book]. It differs from its sibling [3D Binary Sphere Kernel Generation](4654-3d-binary-sphere-kernel-generation.md), which generates a static binary mask, by actively modifying the volume data structure to remove voxels and return the count of removed elements [S2, S4, unofficial]. It also differs from [Voxel Deformation with Spherical Falloff](4413-voxel-deformation-with-spherical-falloff.md), which uses continuous soft falloff for gradual mass modification, by performing discrete binary removal of solid voxels [S1, book][S2, unofficial].

## How it works

Sphere Carving operates in two distinct contexts: direct voxel removal for destructible volumes [S2, S4, unofficial][S1, book] and iterative bounding volume computation for Signed Distance Fields (SDFs) [S3]. The following details cover the direct voxel removal method, which is the primary implementation for volume data modification [S2, S4, unofficial][S1, book].

### Inputs and Outputs
*   **Inputs**:
    *   `chunk`: The voxel chunk (or SVO) to modify [S2, S4, unofficial].
    *   `cx, cy, cz`: The world-space or local-space center coordinates of the carving sphere [S2, S4, unofficial].
    *   `radius`: The radius of the sphere to carve [S2, S4, unofficial].
    *   `vox_size`: The world size of a single voxel [S4, unofficial].
*   **Outputs**:
    *   Modified chunk/SVO with voxels set to 0 (air) within the sphere [S2, S4, unofficial].
    *   `removed_count`: The number of solid voxels removed [S2, S4, unofficial].
    *   `gib_positions`: A list of world positions of removed voxels, used for spawning debris [S4, unofficial].

### Data Structures
*   **Voxel Chunk**: A dense 3D array or sparse structure where each element represents a voxel. A value of 0 indicates air; any non-zero value indicates solid material [S2, S4, unofficial].
*   **VoxObject (SVO Context)**:
    *   `origin: Vec3`: World center [S4, unofficial].
    *   `rotation: Quat`: Unused axis-aligned rotation [S4, unofficial].
    *   `vox_size: f32`: World units per voxel [S4, unofficial].
    *   `grid_dim: usize`: Power-of-two grid size [S4, unofficial].
    *   `svo: SVO`: Sparse octree holding voxel data [S4, unofficial].
    *   `solid_count: u32`: Current count of solid voxels [S4, unofficial].
    *   `dirty: bool`: Flag indicating if the mesh needs rebuilding [S4, unofficial].

### Algorithm Steps

1.  **Coordinate Transformation**:
    *   If the input center is in world space, transform it to the object's local space by subtracting the origin and applying the inverse rotation [S4, unofficial].
    *   Convert the local impact point to voxel grid coordinates $(cx, cy, cz)$ by adding half the grid extent and dividing by `vox_size` [S4, unofficial].
    *   Calculate the carving radius in grid units: $r_{grid} = \frac{radius}{vox\_size}$ [S4, unofficial].
    *   Compute the squared radius: $r2 = r_{grid} \times r_{grid}$ [S2, S4, unofficial].

2.  **Bounding Box Calculation**:
    *   Determine the axis-aligned bounding box (AABB) for the sphere in grid indices, clamped to the grid bounds $[0, grid\_dim - 1]$ [S4, unofficial].
    *   For each axis $v \in \{x, y, z\}$:
        *   $lo(v) = \max(0, \lfloor v - r_{grid} \rfloor)$ [S4, unofficial].
        *   $hi(v) = \min(grid\_dim, \lceil v + r_{grid} \rceil)$ [S4, unofficial].

3.  **Voxel Iteration and Removal**:
    *   Iterate $z$ from $lo(z)$ to $hi(z)$, $y$ from $lo(y)$ to $hi(y)$, and $x$ from $lo(x)$ to $hi(x)$ [S2, S4, unofficial].
    *   For each voxel $(x, y, z)$:
        *   Calculate the squared distance from the voxel center to the sphere center. The voxel center in grid units is $(x + 0.5, y + 0.5, z + 0.5)$ [S4, unofficial].
        *   $dx = x + 0.5 - cx$
        *   $dy = y + 0.5 - cy$
        *   $dz = z + 0.5 - cz$
        *   $dist2 = dx^2 + dy^2 + dz^2$ [S2, S4, unofficial].
        *   If $dist2 \le r2$:
            *   Check if the voxel is solid (value $\neq 0$) [S2, S4, unofficial].
            *   If solid:
                *   Set `chunk.set(x, y, z, 0)` to remove the voxel [S2, unofficial].
                *   Increment `removed_count` [S2, S4, unofficial].
                *   Calculate the world position of the voxel and add it to `gib_positions` [S4, unofficial].
                *   (Optional) If using a queue-based system, push coordinates to a removal queue for asynchronous processing by the graphics thread [S1, book].

4.  **Post-Processing**:
    *   Update `solid_count` by subtracting `removed_count` [S4, unofficial].
    *   Mark the mesh/object as `dirty` if `removed_count > 0` to trigger a rebuild or remeshing [S2, S4, unofficial].
    *   Return `removed_count` [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sphere_carving(chunk, center_world, radius, vox_size, grid_dim):
    # 1. Transform center to local grid coordinates
    # Assuming chunk is already in local space or center_world is relative to chunk origin
    cx = center_world.x / vox_size
    cy = center_world.y / vox_size
    cz = center_world.z / vox_size
    
    # 2. Calculate grid radius and squared radius
    r_grid = radius / vox_size
    r2 = r_grid * r_grid
    
    # 3. Determine bounding box
    lo_x = max(0, floor(cx - r_grid))
    hi_x = min(grid_dim, ceil(cx + r_grid))
    lo_y = max(0, floor(cy - r_grid))
    hi_y = min(grid_dim, ceil(cy + r_grid))
    lo_z = max(0, floor(cz - r_grid))
    hi_z = min(grid_dim, ceil(cz + r_grid))
    
    removed_count = 0
    gib_positions = []
    
    # 4. Iterate and remove
    for z in range(lo_z, hi_z + 1):
        for y in range(lo_y, hi_y + 1):
            for x in range(lo_x, hi_x + 1):
                # Calculate squared distance from voxel center
                dx = (x + 0.5) - cx
                dy = (y + 0.5) - cy
                dz = (z + 0.5) - cz
                dist2 = dx*dx + dy*dy + dz*dz
                
                if dist2 <= r2:
                    # Check if voxel is solid (non-zero)
                    if chunk.get(x, y, z) != 0:
                        chunk.set(x, y, z, 0)
                        removed_count += 1
                        
                        # Calculate world position for gib spawning
                        world_x = (x + 0.5) * vox_size
                        world_y = (y + 0.5) * vox_size
                        world_z = (z + 0.5) * vox_size
                        gib_positions.append((world_x, world_y, world_z))
                        
    return removed_count, gib_positions
```

### Parameters and Edge Cases
*   **Radius Scaling**: The radius must be converted to grid units to match the voxel coordinate system [S4, unofficial].
*   **Boundary Clamping**: The bounding box must be clamped to $[0, grid\_dim - 1]$ to prevent out-of-bounds memory access [S4, unofficial].
*   **Voxel Center Offset**: Distance calculations must account for the voxel center being at $(x+0.5, y+0.5, z+0.5)$ relative to the grid index [S4, unofficial].
*   **Haptic Feedback**: In haptic systems, a threshold of $0.75 \times burr\_radius$ is sometimes used to determine if a voxel is "cut" to provide smoother force feedback, though the geometric boundary is the full radius [S1, book].
*   **Asynchronous Processing**: For real-time haptics, voxel removal may be queued in a `removalQueue` to be processed by the graphics thread, while the haptic thread skips these voxels for collision detection until the queue is emptied [S1, book].

## Subtopics

### [Voxel Deformation with Spherical Falloff](4413-voxel-deformation-with-spherical-falloff.md)
Voxel Deformation with Spherical Falloff modifies scalar voxel values within a spherical region around a 3D hit point to add or remove terrain mass, creating smooth edges for digging or building operations. It differs from [Sphere Carving](2377-sphere-carving.md), which removes solid voxels within a binary radius, by using a continuous soft falloff to allow gradual mass modification and reversible editing. It serves as the core mechanism for [Voxel Edit Brush Operations](6271-voxel-edit-brush-operations.md), enabling real-time interaction with the density field.

### [Bounding Ellipsoids from SDFs](4529-bounding-ellipsoids-from-sdfs.md)
This method generates a conservative Signed Distance Function (SDF) for a shape by approximating its geometry with a minimum-volume enclosing ellipsoid. It replaces the convex hull generation step in the Sphere Carving pipeline with an ellipsoid bounding volume, offering constant-time evaluation and a compact memory footprint compared to $n$-face convex polyhedra.

### [Voxel Edit Brush Operations](6271-voxel-edit-brush-operations.md)
Voxel Edit Brush Operations provide a set of interactive tools (Place, Carve, Fill, Paint) for modifying unbounded 3D voxel grids using world-space spherical or cylindrical selection volumes. The method solves the problem of real-time, view-independent sculpting and material insertion in volumetric data, ensuring consistent behavior across chunk boundaries by addressing voxels via unbounded world-grid coordinates rather than local indices. Unlike parent methods that may rely on sparse structures or offline processing, this approach utilizes dense 3D textures for mask lookups to enable O(1) per-fragment operations.

### [Procedural Sphere Placement](8171-procedural-sphere-placement.md)
Procedural Sphere Placement populates a 3D voxel grid with spherical voids (density 0) inside a background field (density 255), using random grid traversal for seed points and random radii.

### [VoxelDestruct Destruction](21431-voxeldestruct-destruction.md)
VoxelDestruct is a method for performing voxelated destruction on specific parts or mesh parts, returning generated debris and affected walls. It differs from its sibling [Sphere Carving](2377-sphere-carving.md) by operating on arbitrary `Part` or `MeshPart` geometries rather than spherical volumes, and from [Voxel Deformation with Spherical Falloff](4413-voxel-deformation-with-spherical-falloff.md) by focusing on discrete destruction events rather than continuous deformation.

#### Voxel Annihilation
Removes all solid voxels from the entire SVO grid, used when a hit's effective power is overwhelmingly larger than the object's hp [S4, unofficial]. It iterates through all grid indices $(x, y, z)$ from 0 to $grid\_dim$ [S4, unofficial]. If the voxel at $(x, y, z)$ is solid, it is removed from the SVO, its world position is calculated, and it is added to `gib_positions` [S4, unofficial]. After the loop, `solid_count` is set to 0 and `dirty` is set to true [S4, unofficial].

#### Collision and Destructibility with Empty Zones
Method to integrate Kernel-Reflection Sequences (KRS) into collision detection by creating empty zones via unbounding spheres and substituting them with physically simulated kernel instances [S6]. It creates empty zones by specifying unbounding spheres over subsets of the KRS, skips these regions during sphere tracing, substitutes the subset with instances of kernel geometry rendered incrementally, and applies physical simulation to these solid instances [S6]. A pitfall is that KRS is not locally controllable [S6]. Example: A tree branch breaks by covering the complete tree with an empty sphere and building an identical tree of rigid body branches and leaves independently [S6].

#### Boolean Geometry Terrain Subtraction
Supports perfect spherical or smooth tunnel generation by subtracting geometric primitives from the terrain using boolean operations [S7, unofficial]. It defines a center point and radius to subtract a sphere, or defines a line to subtract voxels based on distance from the line to create a pill shape (line with spherical ends) [S7, unofficial].

#### Spherical Voxel Modification with Boundary Handling
Modifies voxel materials in a spherical radius around a world point, correctly handling chunk boundaries to prevent gaps [S8, unofficial]. It converts the world point to voxel coordinates (`vertexOrigin`) and skips if `vertexOrigin.y + y >= MAX_HEIGHT / 2` or `<= -MAX_HEIGHT / 2` [S8, unofficial]. It calculates distance and skips if `distance > range` [S8, unofficial]. A key edge case is handling chunk boundaries: if `vertexChunk.x == 0 && vertexChunk.z == 0`, it modifies adjacent chunks $(-1,-1)$, $(-1,0)$, and $(0,-1)$ by adjusting `hitChunk` and setting `vertexChunk.x/z` to `CHUNK_SIZE` [S8, unofficial]. If `vertexChunk.x == 0`, it modifies chunk $(-1,0)$ with `vertexChunk.x = CHUNK_SIZE` [S8, unofficial]. If `vertexChunk.z == 0`, it modifies chunk $(0,-1)$ with `vertexChunk.z = CHUNK_SIZE` [S8, unofficial].

## Operating characteristics

*   **Time Complexity**: The direct voxel removal method iterates over the bounding box of the sphere, resulting in $O(r^3)$ complexity where $r$ is the radius in voxels [S2, S4, unofficial]. The iterative bounding volume computation variant has a time complexity of $O(n^3)$ for sphere intersection routines, where $n$ is the number of spheres, due to checking all triplets [S3].
*   **Memory Complexity**: Not given in the sources. [G] The direct removal method uses $O(1)$ auxiliary space excluding the output list of gib positions.
*   **Performance**: The direct method is efficient for real-time destruction. The bounding volume method requires a small number of field function queries (few thousand for complex objects, <100 for exact SDFs) and accelerates queries in Sphere Tracing and polygonization by 3.3 to 4.9 times for queries outside the bounding volume [S3].
*   **Strengths**: Simple implementation, agnostic of function representation (for bounding volume variant), provides strict bounding guarantees (for bounding volume variant), and enables real-time haptic feedback [S1, book][S3].
*   **Limitations**: Discrete nature of voxels causes 'blocky' surface contact, preventing users from distinguishing between different material textures in the voxel-only approach [S1, book]. Overly conservative SDFs require more iterations and processing time, potentially taking several seconds for complex models [S3]. The bounding guarantee does not hold if the SDF overestimates the distance to the object [S3].

## Background

Sphere Carving was introduced as a method for automatically computing bounding volumes that closely bound a procedurally defined implicit surface, agnostic of its representation, by iteratively carving space using spheres defined by a conservative signed distance field [S3]. It was developed by researchers at Adobe Research [S3]. The method draws inspiration from sphere tracing but discards empty spheres in space to define a bounding volume rather than discarding empty segments along a ray [S3]. It is used to generate bounding volumes for sphere tracing, polygonization, and simulation [S3].

## Sources

[S1] Haptic-Based 3D Carving Simulator, https://doi.org/10.5772/8682, fetched 2026-10-26 (book)
[S2] m2-md/voxel-greedy-meshing-typescript, https://github.com/m2-md/voxel-greedy-meshing-typescript, fetched 2026-10-26 (unofficial)
[S3] Sphere Carving: Bounding Volumes for Signed Distance ..., https://research.adobe.com/publication/sphere-carving-bounding-volumes-for-signed-distance-fields/, fetched 2026-11-05
[S4] elyssov/prometheus-engine, https://github.com/elyssov/prometheus-engine, fetched 2026-10-28 (unofficial)
[S5] Enhanced Sphere Tracing | Request PDF - ResearchGate, https://www.researchgate.net/publication/265020476_Enhanced_Sphere_Tracing, fetched 2026-11-03 (abstract only, unofficial)
[S6] Kernel-Reflection Sequences, https://doi.org/10.2312/stag.20161364, fetched 2026-10-26
[S7] How Does It Work?, https://www.voxelquest.com/news/how-does-it-work, fetched 2026-10-29 (unofficial)
[S8] Javier-Garzo/Marching-cubes-on-Unity-3D, https://github.com/Javier-Garzo/Marching-cubes-on-Unity-3D, fetched 2026-10-26 (unofficial)
