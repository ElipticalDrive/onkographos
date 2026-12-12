# Sparse Voxel Brick Set

Also called: Brick-based SDF, Dreams-style SDF, Sparse Brick Set

## Overview
The Sparse Voxel Brick Set is a sparse volume representation that groups Signed Distance Field (SDF) data into fixed-size cubic blocks ("bricks") to balance memory efficiency with real-time constructibility [S1, unofficial]. It distinguishes itself from Sparse Voxel Octrees (SVOs) by using a flat, uniform grid of bricks, which improves cache coherency and reduces memory overhead in constrained scenarios, while avoiding the boundary interpolation artifacts that plague naive grid-based SDFs through explicit boundary padding [S1, unofficial]. Builds on [Brick-based structures](21349-brick-based-structures.md) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of analytical SDF primitives (edits) defining geometry [S1, unofficial].
*   **Output:** A sparse collection of bricks, each containing a 3D texture of distance values and an associated Axis-Aligned Bounding Box (AABB) for ray traversal [S1, unofficial].

**Data Structures:**
1.  **Brick:** A cubic volume of $8^3 = 512$ voxels [S1, unofficial].
    *   **Core Data:** The inner $6^3 = 216$ voxels contain the actual distance field samples [S1, unofficial].
    *   **Boundary Padding:** The outer shell (296 voxels) consists of a one-voxel neighborhood duplicated from adjacent bricks to support hardware linear texture sampling without crossing boundaries [S1, unofficial].
    *   **Total Samples:** $8^3$ samples per brick [S1, unofficial].
2.  **Spatial Index:** A low-resolution sparse index (e.g., a hash map or sparse grid) mapping spatial regions to the presence of bricks [G].
3.  **AABB:** Each brick is associated with a raytracing AABB representing its spatial extent [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Define the brick size $B = 8$ voxels [S1, unofficial]. Initialize the spatial index [G].
2.  **Construction (Parallel):**
    *   For each analytical SDF primitive (edit), determine the spatial extent of its influence [G].
    *   Identify the set of bricks that intersect this extent [G].
    *   Process each affected brick using a thread group of $8^3 = 512$ threads to compute the distance field values for the inner $6^3$ voxels [S1, unofficial].
    *   Compute the boundary padding voxels by duplicating the one-voxel neighborhood from adjacent bricks to ensure continuity [S1, unofficial].
    *   Store the resulting $8^3$ texture in the brick resource [G].
    *   Register the brick's AABB and texture reference in the spatial index [G].
3.  **Rendering (Ray Tracing):**
    *   For each ray, traverse the spatial index to find candidate bricks [G].
    *   Perform ray-brick intersection tests using the stored AABBs [G].
    *   If a brick is hit, perform sphere tracing or texture sampling within the brick's volume, using hardware linear filtering on the $8^3$ texture [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_bricks(edits, spatial_index, brick_size=8):
    core_size = brick_size - 2  # 6
    for edit in edits:
        brick_coords = get_intersecting_bricks(edit.aabb, brick_size)
        for coord in brick_coords:
            brick = allocate_brick(brick_size)
            # Compute core distance field
            for x, y, z in core_voxel_indices(brick_size):
                world_pos = coord * brick_size + [x, y, z]
                brick.core[x, y, z] = edit.sdf(world_pos)
            # Duplicate boundary padding
            for x, y, z in boundary_voxel_indices(brick_size):
                neighbor_coord = get_neighbor_brick(coord, x, y, z)
                neighbor_voxel = get_voxel_from_brick(neighbor_coord, x, y, z)
                brick.boundary[x, y, z] = neighbor_voxel
            spatial_index[coord] = brick
    return spatial_index

def render_bricks(rays, spatial_index):
    for ray in rays:
        brick_coords = traverse_spatial_index(ray, spatial_index)
        for coord in brick_coords:
            brick = spatial_index[coord]
            if ray_intersects_aabb(ray, brick.aabb):
                # Use hardware linear filtering on the padded 8^3 texture
                t = sphere_trace_or_sample(ray, brick.texture)
                record_intersection(ray, t, brick)
```

**Formulas:**
*   **Brick Volume:** $V_{brick} = B^3 = 8^3 = 512$ voxels [S1, unofficial].
*   **Core Samples:** $V_{core} = (B-2)^3 = 6^3 = 216$ voxels [S1, unofficial].
*   **Padding Ratio:** $\frac{V_{brick} - V_{core}}{V_{brick}} = \frac{512 - 216}{512} \approx 58\%$ of the brick is dedicated to adjacency data [S1, unofficial].

**Parameters:**
*   **Brick Size:** $8^3$ voxels [S1, unofficial].
*   **Padding:** 1 voxel on all sides [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Linear Filtering Artifacts:** If the boundary padding is not implemented, linear filtering across brick boundaries will interpolate between unrelated distance values, causing visual artifacts. The duplication of the one-voxel neighborhood is mandatory [S1, unofficial].
*   **Memory Usage:** The padding increases memory usage by 58% relative to the core data. In memory-constrained scenarios, this overhead must be weighed against the benefits of cache coherency [S1, unofficial].
*   **Asynchronous Construction:** To support simultaneous construction and rendering, two full sets of resources are required (double buffering), doubling the memory footprint per object [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Construction is parallelizable, with each brick processed by a thread group of $8^3$ threads [S1, unofficial]. Rendering performance depends on the spatial index traversal and ray-brick intersection tests [G].
*   **Memory Complexity:** Uses less memory than SVOs in memory-constrained scenarios due to compact storage and reduced pointer overhead, but higher than a dense grid due to sparsity and padding [S1, unofficial].
*   **Performance:** Outperforms grid sphere-tracing in complex scenes due to improved cache coherency [S1, unofficial]. Performs comparably to SVOs in complex scenes but is faster in memory-constrained scenarios [S1, unofficial]. The sparse voxel set (SVO) outperformed all other methods in general by leveraging DXR hardware for custom intersection shaders [S1, unofficial].
*   **Strengths:** Real-time constructibility, cache coherency, suitability for user-generated content (e.g., Dreams) [S1, unofficial].
*   **Limitations:** High padding overhead (58%), double buffering required for async construction, less flexible than SVOs for highly irregular geometries [S1, unofficial].
*   **When to Use:** Complex scenes, memory-constrained environments, real-time construction of SDF-based geometry [S1, unofficial].
*   **When Not to Use:** Open/simple scenes (grid sphere-tracing is better), scenarios requiring highly flexible hierarchical traversal [S1, unofficial].

## Background
The Sparse Voxel Brick Set was popularized by the game *Dreams* (Evans, 2015), where it was used for user-generated content sculpting [S1, unofficial]. It was analyzed in detail by Evans (2022) in the context of real-time rendering and construction of SDFs [S1, unofficial]. The method is also used in research applications leveraging DirectX 12 and DXR [S1, unofficial].

## Sources
[S1] Real-time Rendering and Construction of Signed Distance Fields, https://jambuttenshaw.github.io/devportfolio/Dissertation.pdf, fetched 2026-10-28 (unofficial)
