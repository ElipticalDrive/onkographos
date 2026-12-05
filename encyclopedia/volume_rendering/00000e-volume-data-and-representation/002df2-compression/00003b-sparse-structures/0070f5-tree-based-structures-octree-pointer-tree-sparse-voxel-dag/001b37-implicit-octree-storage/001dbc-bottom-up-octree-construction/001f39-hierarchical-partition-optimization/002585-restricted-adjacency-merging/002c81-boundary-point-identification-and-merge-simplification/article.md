# Boundary Point Identification and Merge Simplification


## Overview
Boundary Point Identification and Merge Simplification is a geometric merging process used when combining independently extracted isosurface blocks [S1]. It identifies shared boundary points, merges duplicate vertices using Marching Cubes edge properties, and simplifies the joined area to maintain surface quality [S1]. It differs from its parent, Restricted Adjacency Merging, which handles the logical and ancestry-based eligibility of blocks to merge; this method handles the geometric realization of those merges [S1].

## How it works
The method operates on the triangulated surfaces generated independently by parallel workers for each spatial block [S1]. It ensures that the final global surface is watertight and free of artifacts at block boundaries [S1].

### Inputs and Outputs
- **Input**: A set of triangulated surfaces, one for each leaf block in the octree. Each surface is a set of triangles defined by vertices and edges [S1].
- **Output**: A simplified, merged global surface where boundary vertices are unified and geometric errors are minimized [S1].

### Data Structures
- **Block Surface**: A list of triangles $T_i = (v_a, v_b, v_c)$, where $v$ are 3D coordinates [S1].
- **Boundary Edge**: An edge shared by two adjacent blocks [S1].
- **Vertex Map**: A hash map or spatial index mapping vertex coordinates to a canonical representative vertex [S1]. Due to floating-point inaccuracies, exact coordinate comparison is insufficient [S1].

### Steps
1. **Identify Common Points**: For each pair of adjacent blocks sharing a boundary, identify vertices that lie on the shared boundary [S1].
2. **Merge Points**: For every shared boundary edge, identify the corresponding vertices in both adjacent blocks and merge these vertices into a single canonical vertex [S1]. This leverages the property that a cell edge generates at most one point, making points on common edges identical [S1].
3. **Simplify Pasted Area**: Apply simplification to the merged surface using the same error criterion $E_0$ used during the initial surface extraction [S1].
4. **Edge Contraction Guard**: When simplifying, the contraction of an edge $ab$ is prevented as long as the sphere centered on the midpoint of $ab$ with radius $rad(c)$ is not totally included in the merged blocks [S1].
5. **Dump Components**: Write the finished, simplified surface components to disk [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def boundary_point_identification_and_merge_simplification(block_surfaces, adjacency_map):
    """
    block_surfaces: dict mapping block_id to list of triangles (v1, v2, v3)
    adjacency_map: dict mapping block_id to list of adjacent block_ids
    """
    vertex_map = {}  # Maps original vertex to canonical representative

    # Step 1 & 2: Identify and merge boundary points
    for block_id, triangles in block_surfaces.items():
        for tri in triangles:
            for vertex in tri:
                # [G] Check if vertex lies on the geometric boundary of the block
                if is_boundary_vertex(vertex, block_id, adjacency_map):
                    # [G] Search adjacent blocks for the matching vertex
                    match = find_adjacent_vertex(vertex, block_id)
                    # Merge into canonical vertex
                    canonical = vertex if vertex < match else match
                    vertex_map[vertex] = canonical
                    vertex_map[match] = canonical
                else:
                    vertex_map[vertex] = vertex

    # Step 3 & 4: Simplify pasted area with edge contraction guard
    simplified_triangles = []
    for block_id, triangles in block_surfaces.items():
        for tri in triangles:
            v1 = vertex_map[tri.v1]
            v2 = vertex_map[tri.v2]
            v3 = vertex_map[tri.v3]

            # [G] Check if triangle lies on the boundary between merged blocks
            if is_in_pasted_area(tri, block_id):
                # [G] Check if sphere centered on edge midpoint with radius rad(c) is inside merged blocks
                if not sphere_included(tri, block_id):
                    # [G] Apply simplification using error criterion E0
                    simplified_triangles.append(simplify_triangle(v1, v2, v3, E0))
                else:
                    simplified_triangles.append((v1, v2, v3))
            else:
                simplified_triangles.append((v1, v2, v3))

    # Step 5: Dump finished components to disk
    dump_to_disk(simplified_triangles)
```

### Parameters
- **$E_0$**: The error criterion for simplification, identical to the one used during initial surface extraction [S1]. Not given in the sources.
- **$rad(c)$**: Radius of the sphere used in the edge contraction guard [S1]. Not given in the sources.

### Edge Cases and Pitfalls
- **Numerical Inaccuracy**: Simple coordinate comparison fails for boundary points; the method relies on the Marching Cubes property that points on common cell edges are identical [S1].
- **Edge Contraction Artifacts**: If the sphere condition is not checked, edge contraction can create holes or non-manifold geometry at block boundaries [S1].
- **Time Lag Effect**: Applying simplification near boundaries without care can lead to poor triangulation quality; the method suggests using a "time lag" method to exclude edges from simplification if they are too close to the boundary, improving quality [S1].

## Subtopics

### [Valley Cell Simplification](7572-valley-cell-simplification.md)
Valley Cell Simplification is a topological noise reduction method that removes insignificant "valley cells" from a Morse complex decomposition by merging adjacent cells based on boundary persistence thresholds. It differs from standard watershed transformations by operating in a hierarchical sense, using persistence to determine the order of merges, thereby preserving significant semantic features while eliminating noise-induced artifacts.

### Boundary Persistence
Boundary Persistence is a metric that quantifies the degree of separability between two adjacent valley cells to guide noise suppression and cell merging [S2]. The process computes the boundary persistence value for every pair of adjacent valley cells in the initial clustering, generates a histogram of all values, and determines a merging threshold using heuristic analysis [S2]. All cell boundaries whose persistence values fall below the threshold are successively eliminated and the corresponding adjacent cells are merged together to suppress noise artifacts [S2]. Noise in the original volume data generates a large number of small, spurious valley cells that degrade visualization quality; this is handled by merging cells with low boundary persistence [S2].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Ensures watertight surfaces across parallel partitions; reduces triangle count via simplification; handles numerical inaccuracies robustly by leveraging topological properties rather than coordinate tolerances [S1].
- **Limitations**: Requires accurate adjacency information; simplification quality depends on the error criterion $E_0$ and the sphere guard condition [S1].
- **When to Use**: When extracting isosurfaces from large volumes in parallel, especially when using spatial partitioning [S1].
- **When Not to Use**: When single-threaded extraction is used and no boundary merging is needed [S1].

## Background
The method is part of a parallel extraction and simplification framework for large isosurfaces [S1]. It addresses the challenge of merging surfaces generated independently by parallel workers by using Marching Cubes edge properties for point identification and a sphere-based contraction guard to maintain geometric integrity [S1].

## Sources
[S1] Parallel extraction and simplification of large isosurfaces using an extended tandem algorithm, https://doi.org/10.1016/j.cad.2009.04.016, fetched 2026-10-26
[S2] Automating Transfer Function Design with Valley Cell‐Based Clustering of 2D Density Plots, https://doi.org/10.1111/j.1467-8659.2012.03122.x, fetched 2026-11-01
