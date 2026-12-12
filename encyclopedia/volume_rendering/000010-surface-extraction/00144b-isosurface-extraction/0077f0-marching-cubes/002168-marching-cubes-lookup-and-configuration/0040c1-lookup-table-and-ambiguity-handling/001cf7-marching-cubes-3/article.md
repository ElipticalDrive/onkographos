# Marching Cubes 3

## Overview
Marching Cubes 3 is a specific implementation variant of the Marching Cubes algorithm for isosurface extraction [S1, unofficial]. It builds on the standard lookup table and ambiguity handling principles defined in [Lookup Table and Ambiguity Handling](10327-lookup-table-and-ambiguity-handling.md). It follows the standard preparation and execution flow of the Marching Cubes family [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   `lower`, `upper`: Scalar field bounds or accessors [S1, unofficial].
*   `numx`, `numy`, `numz`: Integer dimensions of the 3D grid [S1, unofficial].
*   `get_field_value`: Callable returning the scalar value at grid coordinates (e.g., `PyArrayToCFunc` wrapper) [S1, unofficial].
*   `isovalue`: Scalar threshold for surface extraction [S1, unofficial].
*   `vertices`, `polygons`: Output containers for the resulting mesh vertices and triangle indices [S1, unofficial].
*   Outputs are populated lists of 3D vertex coordinates and triangle index triplets.

**Data Structures:**
The method relies on the precomputed structures from [Lookup Table and Ambiguity Handling](10327-lookup-table-and-ambiguity-handling.md):
1.  **Edge Intersection Table (`edge_table`)**: Array of 256 integers. Each entry is a 12-bit bitmask where bit $k$ is set if the isosurface intersects the $k$-th edge [G].
2.  **Triangle Connection Table (`triangle_table`)**: 2D array of size $256 \times 16$. Rows are indexed by case $C$. Columns store edge indices grouped in triplets, terminated by `-1` [G].

**Algorithm Steps:**
1.  **Validation & Preparation**: Validate that the input represents a 3D volume. Extract the shape and compute the grid bounds and dimensions ($N_x, N_y, N_z$). Initialize output vectors for vertices and polygons [S1, unofficial].
2.  **Iteration**: Iterate over each voxel $(x, y, z)$ where $0 \le x < N_x-1$, $0 \le y < N_y-1$, $0 \le z < N_z-1$.
3.  **Case Index**: Retrieve scalar values $V_i$ at the 8 corner vertices $v_i$ ($i=0..7$). Compute the case index $C$ using $C = \sum_{i=0}^{7} b_i 2^i$, where $b_i = 1$ if $V(v_i) < \text{isovalue}$, else $0$ [G].
4.  **Skip Empty/Full**: If $C = 0$ or $C = 255$, skip to the next voxel [G].
5.  **Edge Intersections**: Compute the bitmask $M = \text{edge\_table}[C]$. For each edge $k$ ($0 \le k \le 11$) where bit $k$ of $M$ is set, calculate the intersection point $P_k$ via linear interpolation [G].
6.  **Triangle Generation**: Look up the row $\text{triangle\_table}[C]$. Read triplets $(e_1, e_2, e_3)$ until a `-1` terminator is encountered. Append triangles formed by $(P_{e_1}, P_{e_2}, P_{e_3})$ to the output [G].
7.  **Completion**: Return the populated `vertices` and `polygons` lists [S1, unofficial].

**Formulas:**
*   Case index: $C = \sum_{i=0}^{7} \mathbb{I}(V_i < I) \cdot 2^i$
*   Interpolation parameter: $t = \frac{I - V_1}{V_2 - V_1}$
*   Intersection point: $P = P_1 + t(P_2 - P_1)$
where $I$ is `isovalue`, $(V_1, P_1)$ and $(V_2, P_2)$ are the scalar values and coordinates at the edge endpoints.

**Parameters & Edge Cases:**
*   Typical `isovalue` is the midpoint of the scalar field range [G].
*   **Degenerate edges**: If $V_1 = V_2$, set $t = 0.5$ to avoid division by zero [G].
*   **Precision**: Floating-point comparisons should use a small epsilon for boundary cases where $V_i \approx I$ [G].
*   **Boundary handling**: Loop bounds $N-1$ ensure voxel corners stay within grid limits [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_cubes_3(lower, upper, numx, numy, numz, get_field_value, isovalue, vertices, polygons, edge_table, triangle_table):
    # Step 1 & 2: Preparation handled by caller or wrapper
    for z in range(numz - 1):
        for y in range(numy - 1):
            for x in range(numx - 1):
                # Step 3: Retrieve scalar values at 8 corners
                vals = [
                    get_field_value(x, y, z),
                    get_field_value(x + 1, y, z),
                    get_field_value(x + 1, y + 1, z),
                    get_field_value(x, y + 1, z),
                    get_field_value(x, y, z + 1),
                    get_field_value(x + 1, y, z + 1),
                    get_field_value(x + 1, y + 1, z + 1),
                    get_field_value(x, y + 1, z + 1)
                ]
                
                # Compute case index
                case_index = 0
                for i in range(8):
                    if vals[i] < isovalue:
                        case_index |= (1 << i)
                
                # Step 4: Skip empty or full cases
                if case_index == 0 or case_index == 255:
                    continue
                
                # Step 5: Compute edge intersections
                edge_points = [None] * 12
                edge_mask = edge_table[case_index]
                edges = [
                    (0, 1), (1, 2), (2, 3), (3, 0),
                    (4, 5), (5, 6), (6, 7), (7, 4),
                    (0, 4), (1, 5), (2, 6), (3, 7)
                ]
                base = (x, y, z)
                
                for k in range(12):
                    if (edge_mask >> k) & 1:
                        v1_idx, v2_idx = edges[k]
                        val1, val2 = vals[v1_idx], vals[v2_idx]
                        
                        # Vertex coordinates from bit decomposition
                        p1 = (base[0] + (v1_idx & 1), base[1] + ((v1_idx >> 1) & 1), base[2] + (v1_idx >> 2))
                        p2 = (base[0] + (v2_idx & 1), base[1] + ((v2_idx >> 1) & 1), base[2] + (v2_idx >> 2))
                        
                        # Linear interpolation
                        if abs(val2 - val1) > 1e-9:
                            t = (isovalue - val1) / (val2 - val1)
                        else:
                            t = 0.5
                        edge_points[k] = (
                            p1[0] + t * (p2[0] - p1[0]),
                            p1[1] + t * (p2[1] - p1[1]),
                            p1[2] + t * (p2[2] - p1[2])
                        )
                
                # Step 6: Extract triangles
                tri_indices = triangle_table[case_index]
                for i in range(0, 16, 3):
                    e1 = tri_indices[i]
                    if e1 == -1:
                        break
                    e2 = tri_indices[i + 1]
                    e3 = tri_indices[i + 2]
                    polygons.append((edge_points[e1], edge_points[e2], edge_points[e3]))
```

## Subtopics

### SurfaceExtractorMC
A variant implementation found in the `gtengine-js` port [S2, unofficial]. It performs Marching Cubes extraction over an `Image3` data structure, built upon the standard 256-entry Marching Cubes lookup table [S2, unofficial]. Its API replaces the standard `Extract` overloads with `extractVoxel(level, perturb, F)` (returning a validity flag and a mesh object) and `extract(level, perturb)` [S2, unofficial]. Only the canonical query retains the plain name [S2, unofficial].

## Operating characteristics
*   **Complexity**: Time complexity is $O(N_x N_y N_z)$, linear with the number of voxels. Memory complexity is proportional to the output mesh size.
*   **Limitations**: Inherits standard topological ambiguities in cases 46, 47, 98, 99, 210, 213, 214, 215 unless resolved by external logic [G].
*   **When to use**: Suitable for standard isosurface extraction where manifold output is not strictly required or ambiguity resolution is handled downstream.
*   **When not to use**: Avoid when exact topological correctness across shared faces is mandatory without additional disambiguation passes [G].

## Background
Marching Cubes 3 is referenced in the context of the `differentiable_volumetric_rendering` repository [S1, unofficial]. It is not a distinct theoretical variant from the 1987 original but rather a specific code implementation or module identifier (`mc::marching_cubes3`) within a larger rendering framework [S1, unofficial].

## Sources
[S1] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S2] Port B46: surface extractors batch, https://github.com/gradientspaceai/gtengine-js/pull/131, fetched 2026-10-27 (unofficial)
