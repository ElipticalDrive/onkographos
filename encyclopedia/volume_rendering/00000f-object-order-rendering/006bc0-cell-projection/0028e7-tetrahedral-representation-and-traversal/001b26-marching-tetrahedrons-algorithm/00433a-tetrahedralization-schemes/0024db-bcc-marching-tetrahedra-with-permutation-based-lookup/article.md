# BCC Marching Tetrahedra with Permutation-Based Lookup

Also called: BCC MT with Reference Tetrahedron, GPU BCC Isosurface Extraction, Marching Tetrahedra on BCC

## Overview
This method extracts explicit, connected triangle mesh isosurfaces from Body-Centered Cubic (BCC) volume datasets on a GPU [S1]. It solves the problem of large lookup tables and complex branching in standard Marching Tetrahedra by using a single reference tetrahedron and applying 3D permutation transformations to handle all six cell types [S1]. Unlike the triangle-soup output of classic MT, this method produces a manifold mesh with shared vertices, enabling efficient downstream applications such as curvature rendering [S1]. It builds on [Tetrahedralization Schemes](10948-tetrahedralization-schemes.md) by defining a specific BCC connectivity and GPU-optimized data structures [S1].

## How it works
**Inputs:**
*   A 3D scalar field $S$ defined on a BCC lattice [S1].
*   An isosurface threshold $T$ [S1].

**Outputs:**
*   A Vertex Buffer containing intersection points $P$ [S1].
*   An Index Buffer defining the connectivity of triangles [S1].

**Data Structures:**
1.  **Intersection Buffer:** Stores 5-bit keys indicating which edges of a cell intersect the isosurface. The size is dynamic and depends on the isosurface shape, making pre-calculation of the exact size difficult [S1].
2.  **Reference Lookup Tables:** Stored in GPU Constant Memory [S1].
    *   **Table 3 (Connectivity):** Defines which edges form triangles for each of the 32 possible intersection patterns (5-bit key) for the *Reference Tetrahedron* [S1].
    *   **Table 4 (Reference Edges):** Defines the 6 edges of the reference tetrahedron using Lattice Offsets and Directions [S1].

**Reference Tetrahedron Edges (Table 4):**
The reference tetrahedron has 6 edges. Each edge $e_i$ is defined by a lattice offset $(o_x, o_y, o_z)$ and a direction vector $(d_x, d_y, d_z)$:

| Edge | Lattice Offset | Direction |
| :--- | :--- | :--- |
| e0 | $(0, 0, 0)$ | $(-1, 1, 1)$ |
| e1 | $(-1, 1, 1)$ | $(1, -1, 1)$ |
| e2 | $(0, 0, 2)$ | $(1, 1, -1)$ |
| e3 | $(0, 0, 0)$ | $(1, 1, 1)$ |
| e4 | $(0, 0, 0)$ | $(0, 0, 2)$ |
| e6 | $(-1, 1, 1)$ | $(2, 0, 0)$ |

*Note: The source lists 'e6' as the sixth edge, implying indices 0-5 [S1].*

**Algorithm Steps:**

1.  **Cell Classification and Permutation:**
    The BCC lattice contains 6 distinct cell types [S1]. Instead of storing lookup tables for all 6 types, the algorithm stores only the Reference Tetrahedron's connectivity [S1]. For any other cell type, the lattice offsets and edge directions from the reference table are transformed using a 3D permutation matrix specific to that cell type [S1]. This transformation maps the reference tetrahedron's local geometry to the global lattice coordinates for that specific cell type [S1].

2.  **Intersection Detection (Marking Phase):**
    *   Iterate through all BCC cells [S1].
    *   Evaluate the scalar field values at the 4 vertices of the tetrahedron [S1].
    *   Determine the intersection pattern (5-bit key) based on the signs of $(S_i - T)$ for each vertex [S1].
    *   If the pattern indicates intersection, store the 5-bit key in the Intersection Buffer [S1].
    *   *Optimization:* Use space skipping (min/max blocks) to avoid processing empty cells [S1].

3.  **Vertex Buffer Generation:**
    *   Create one thread per intersection point [S1].
    *   The thread reads the 5-bit key to determine the specific edge(s) intersecting the isosurface for the reference tetrahedron (using Table 3) [S1].
    *   Apply the permutation transformation corresponding to the current cell type to the reference edge's Lattice Offset and Direction [S1].
    *   Calculate the opposite lattice point: $P_{opp} = P_{current} + \text{Transformed Offset} + \text{Transformed Direction}$ [S1].
    *   Read scalar values $S_1$ and $S_2$ at the two ends of the intersected edge [S1].
    *   Compute the intersection point $P$ using linear interpolation:
        $$ P = V_1 + \frac{T - S_1}{S_2 - S_1} (V_2 - V_1) $$
        where $V_1, V_2$ are the 3D coordinates of the lattice vertices at the edge endpoints [S1].
    *   Store $P$ in the Vertex Buffer [S1].

4.  **Triangle Buffer (Index) Generation:**
    *   Create one thread per intersecting cell [S1].
    *   Determine the cell type and the 5-bit intersection key [S1].
    *   Use the Reference Lookup Table (Table 3) to identify which edges form the triangles for this pattern [S1].
    *   Apply the cell-specific permutation to the edge indices/offsets to map them to the actual lattice edges [S1].
    *   Generate the indices for the triangle vertices using the positions stored in the Vertex Buffer [S1].
    *   Store the indices in the Index Buffer [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
# Table 4: Reference Tetrahedron Edges
# Each entry: (lattice_offset, direction)
REF_EDGES = [
    ((0, 0, 0), (-1, 1, 1)),  # e0
    ((-1, 1, 1), (1, -1, 1)), # e1
    ((0, 0, 2), (1, 1, -1)),  # e2
    ((0, 0, 0), (1, 1, 1)),   # e3
    ((0, 0, 0), (0, 0, 2)),   # e4
    ((-1, 1, 1), (2, 0, 0))   # e6 (index 5)
]

# Table 3: Standard Marching Tetrahedra connectivity
# Maps 5-bit key to list of edge indices forming triangles
MT_CONNECTIVITY = {
    0: [], 1: [0], 2: [1], 3: [0, 1], 4: [2], 5: [0, 2], 6: [1, 2], 7: [0, 1, 2],
    8: [3], 9: [0, 3], 10: [1, 3], 11: [0, 1, 3], 12: [2, 3], 13: [0, 2, 3], 14: [1, 2, 3], 15: [0, 1, 2, 3],
    16: [4], 17: [0, 4], 18: [1, 4], 19: [0, 1, 4], 20: [2, 4], 21: [0, 2, 4], 22: [1, 2, 4], 23: [0, 1, 2, 4],
    24: [3, 4], 25: [0, 3, 4], 26: [1, 3, 4], 27: [0, 1, 3, 4], 28: [2, 3, 4], 29: [0, 2, 3, 4], 30: [1, 2, 3, 4], 31: [0, 1, 2, 3, 4]
}

# Permutations for 6 BCC cell types (axis permutations)
CELL_PERMS = [
    (0, 1, 2), (1, 2, 0), (2, 0, 1),
    (0, 2, 1), (1, 0, 2), (2, 1, 0)
]

def apply_permutation(vec, perm):
    return (vec[perm[0]], vec[perm[1]], vec[perm[2]])

def linear_interpolate(p1, p2, s1, s2, T):
    denom = s2 - s1
    if abs(denom) < 1e-9: return None
    t = (T - s1) / denom
    return (p1[0] + t * (p2[0] - p1[0]),
            p1[1] + t * (p2[1] - p1[1]),
            p1[2] + t * (p2[2] - p1[2]))

def extract_isosurface(grid, dims, T):
    vertices = []
    indices = []
    vertex_map = {} # Ensures manifold mesh by deduplicating identical intersection points

    # Pass 1: Vertex Buffer Generation
    for z in range(dims[2] - 1):
        for y in range(dims[1] - 1):
            for x in range(dims[0] - 1):
                # Determine cell type based on BCC lattice parity
                cell_type = (x + y + z) % 6
                perm = CELL_PERMS[cell_type]

                # Reference tetrahedron vertices relative to (x,y,z)
                V0 = (x, y, z)
                V1 = (x - 1, y + 1, z + 1)
                V2 = (x, y, z + 2)
                V3 = (x + 1, y + 1, z + 1)

                # Evaluate scalar field at 4 vertices
                s_vals = [grid[v[0]][v[1]][v[2]] for v in [V0, V1, V2, V3]]

                # Determine intersection pattern (5-bit key)
                key = 0
                if s_vals[0] < T: key |= 1
                if s_vals[1] < T: key |= 2
                if s_vals[2] < T: key |= 4
                if s_vals[3] < T: key |= 8

                if key == 0 or key == 15: continue

                # Get intersected edges for this key
                edge_indices = MT_CONNECTIVITY.get(key, [])

                for idx in edge_indices:
                    if idx >= len(REF_EDGES): continue
                    offset, direction = REF_EDGES[idx]

                    # Apply permutation to edge geometry
                    p_offset = apply_permutation(offset, perm)
                    p_direction = apply_permutation(direction, perm)

                    # Calculate edge endpoints in global coordinates
                    v1 = (x + p_offset[0], y + p_offset[1], z + p_offset[2])
                    v2 = (v1[0] + p_direction[0], v1[1] + p_direction[1], v1[2] + p_direction[2])

                    # Read scalar values at edge endpoints
                    s1 = grid[v1[0]][v1[1]][v1[2]]
                    s2 = grid[v2[0]][v2[1]][v2[2]]

                    # Linear interpolation
                    p = linear_interpolate(v1, v2, s1, s2, T)
                    if p is None: continue

                    # Store vertex with deduplication for manifold output
                    key_coord = (round(p[0]), round(p[1]), round(p[2]))
                    if key_coord not in vertex_map:
                        vertex_map[key_coord] = len(vertices)
                        vertices.append(p)

    # Pass 2: Triangle Buffer (Index) Generation
    for z in range(dims[2] - 1):
        for y in range(dims[1] - 1):
            for x in range(dims[0] - 1):
                cell_type = (x + y + z) % 6
                perm = CELL_PERMS[cell_type]

                V0 = (x, y, z)
                V1 = (x - 1, y + 1, z + 1)
                V2 = (x, y, z + 2)
                V3 = (x + 1, y + 1, z + 1)
                s_vals = [grid[v[0]][v[1]][v[2]] for v in [V0, V1, V2, V3]]

                key = 0
                if s_vals[0] < T: key |= 1
                if s_vals[1] < T: key |= 2
                if s_vals[2] < T: key |= 4
                if s_vals[3] < T: key |= 8

                if key == 0 or key == 15: continue

                edge_indices = MT_CONNECTIVITY.get(key, [])
                for idx in edge_indices:
                    if idx >= len(REF_EDGES): continue
                    offset, direction = REF_EDGES[idx]
                    p_offset = apply_permutation(offset, perm)
                    p_direction = apply_permutation(direction, perm)

                    v1 = (x + p_offset[0], y + p_offset[1], z + p_offset[2])
                    v2 = (v1[0] + p_direction[0], v1[1] + p_direction[1], v1[2] + p_direction[2])

                    key_coord1 = (round(v1[0]), round(v1[1]), round(v1[2]))
                    key_coord2 = (round(v2[0]), round(v2[1]), round(v2[2]))

                    # Retrieve vertex indices from the map
                    idx1 = vertex_map.get(key_coord1)
                    idx2 = vertex_map.get(key_coord2)
                    if idx1 is not None and idx2 is not None:
                        indices.extend([idx1, idx2])

    return vertices, indices
```

**Parameters:**
*   **Isosurface Threshold $T$:** User-defined [S1].
*   **Memory Allocation:** Pre-allocate a sufficiently large fixed memory space for the triangle mesh, as the mesh size is dynamic and depends on the isosurface shape [S1].

**Edge Cases and Pitfalls:**
*   **Dynamic Mesh Size:** The extracted triangle mesh size varies with the isosurface shape [S1]. Pre-calculating the exact size is difficult [S1]. For iterative processes (e.g., simulations), pre-allocating a large fixed buffer is more efficient than reallocating every frame [S1].
*   **Space Skipping Ineffectiveness:** The method relies on space skipping (empty space culling) [S1]. This is ineffective for datasets with high noise or complex isosurfaces with few empty spaces [S1].
*   **GPU Memory Usage:** The method is more complex and requires more GPU memory than existing methods due to the index buffer and permutation logic [S1].

## Subtopics

### [Optimized FCC Data Fetching](3418-optimized-fcc-data-fetching.md)
A branchless, lookup-table-free algorithm for FCC lattices. It differs by operating on FCC datasets and using rotation vectors instead of permutation tables, minimizing coordinate changes between adjacent stencils.

### [BCC GPU Marching Tetrahedra with Min/Max Block Skipping](5418-bcc-gpu-marching-tetrahedra-with-min-max-block-skipping.md)
Extends this method by adding a hierarchical culling stage (min/max blocks) to boost performance on high-resolution data, avoiding the triangle soup format.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** At low resolutions, the method is >2x slower than classic MT due to overhead from creating the triangle mesh structure and low space skipping rates [S1]. At high resolutions, it is significantly faster (up to ~5x) due to high space skipping rates [S1]. The time increase with resolution is small [S1].
*   **Memory:** Requires more GPU memory than existing methods due to the index buffer and constant memory for lookup tables [S1].

**Measured Performance:**
*   **Hardware:** Intel Core i5 2500 CPU @ 3.30GHz and NVIDIA GeForce RTX 2080 Ti GPU [S1].
*   **Datasets:** Genus-3 (G1-G5) and Three-Tori (T1-T5) with resolutions ranging from $128^3$ to $1024 \times 512 \times 512$ (Genus-3) and $128^3$ to $512^3$ (Three-Tori) [S1].
*   **Results:** At high resolutions (e.g., G5, T5), the method shows up to ~5x speedup over classic MT [S1].

**Strengths and Limitations:**
*   **Strengths:** Produces a connected manifold mesh with shared vertices, reducing data size and enabling efficient indexing [S1]. High performance on high-resolution data with significant empty space [S1].
*   **Limitations:** High memory usage [S1]. Ineffective on noisy data or data with complex, space-filling isosurfaces lacking empty space [S1]. More complex implementation than classic MT [S1].

**When to Use:**
*   High-resolution BCC volume data with significant empty space [S1].
*   Applications requiring manifold meshes (e.g., curvature rendering) [S1].

**When Not to Use:**
*   Low-resolution data where overhead dominates [S1].
*   Noisy data or data with complex, space-filling isosurfaces where space skipping is ineffective [S1].

## Background
**Origin:**
The method is a GPU-based isosurface extraction technique for BCC volume datasets that uses a single reference tetrahedron lookup table and applies 3D permutation transformations to handle all six cell types, avoiding a large lookup table [S1]. It aims to provide a real-time GPU technique for extracting mesh isosurfaces from BCC volume datasets [S1].

**History and Development:**
The method builds on the principles of Marching Tetrahedra, specifically adapting them to the BCC lattice structure [S1]. It addresses the limitation of large lookup tables in standard BCC MT by using permutation transformations [S1]. The extracted mesh can be used for curvature rendering, leveraging Griffin's technique to estimate Gaussian curvature on the shared vertices of the triangle mesh [S1].

**Applications:**
*   Curvature rendering (Gaussian curvature estimation) [S1].
*   Visualization of high-resolution BCC volume data [S1].

## Sources
[S1] Real-Time GPU Technique for Extracting Mesh Isosurfaces from BCC Volume Datasets, https://doi.org/10.15701/kcgs.2020.26.4.17, fetched 2026-10-26
[S2] Isosurfaces on Optimal Regular Samples, https://doi.org/10.2312/vissym/vissym03/039-048, fetched 2026-10-29
