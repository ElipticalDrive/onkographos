# Marching Cubes Tetrahedron Decomposition

Also called: Cube-to-Tet Decomposition, Decomposition in 6 tetrahedra, First Algorithm, MarchCubeTetrahedron, Marching Tetrahedra (First Algorithm)

## Overview
Marching Cubes Tetrahedron Decomposition is an isosurface extraction method that resolves the topological ambiguities of standard Marching Cubes by decomposing each voxel cube into six tetrahedra and applying a 16-case lookup table to determine surface topology [S3, S5, unofficial]. It generates fewer triangles and executes faster than the alternative "Second Algorithm" (5-tetrahedra decomposition) and produces lower radius, area, and volume error for tested geometries [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field defined on a regular grid. For each voxel (cube) at grid position $(x, y, z)$, the method requires the scalar values $v_0 \dots v_7$ at the 8 vertices and their world coordinates $p_0 \dots p_7$ [S5, unofficial].
*   **Output:** A list of triangles (vertices and indices) approximating the isosurface at a specified threshold $T$ [S5, unofficial].

**Data Structures:**
The core decomposition is defined by a lookup table mapping 6 tetrahedra to the 8 vertices of a cube. The table `tetrahedronsInACube` is a $6 \times 4$ integer array, where each row contains the indices of the 4 vertices forming a tetrahedron [S5, unofficial]:

$$
\text{tetrahedronsInACube} = \begin{bmatrix}
0 & 5 & 1 & 6 \\
0 & 1 & 2 & 6 \\
0 & 2 & 3 & 6 \\
0 & 3 & 7 & 6 \\
0 & 7 & 4 & 6 \\
0 & 4 & 5 & 6
\end{bmatrix}
$$

The edge connectivity for a tetrahedron (indices 0–5 corresponding to edges $(0,1), (1,2), (2,0), (0,3), (1,3), (2,3)$ in a local tetrahedron frame) is used to generate the triangle list [S5, unofficial]:

$$
\text{EdgeConnection} = \begin{bmatrix}
0 & 1 \\
1 & 2 \\
2 & 0 \\
0 & 3 \\
1 & 3 \\
2 & 3
\end{bmatrix}
$$

**Algorithm Steps:**

1.  **Grid Traversal:** Iterate through all voxels in the 3D grid. For each voxel, retrieve the 8 vertex positions and scalar values [S5, unofficial].
2.  **Decomposition:** Split the voxel into 6 tetrahedra using `tetrahedronsInACube` [S5, unofficial].
3.  **Tetrahedron Processing:** For each of the 6 tetrahedra:
    a.  Extract the 4 vertex positions and scalar values [S5, unofficial].
    b.  Classify each vertex as "inside" (value $< T$) or "outside" (value $\ge T$) [S2, unofficial].
    c.  Compute a 4-bit configuration index (mask) based on the classification [S5, unofficial].
    d.  Look up the intersected edges using a precomputed `tetrahedronEdgeFlags` table of size 16 [S5, unofficial].
    e.  If no edges are intersected, skip the tetrahedron [G].
    f.  For each intersected edge, compute the intersection point using linear interpolation [G].
    g.  Generate triangles from the intersection points based on the configuration case [S2, unofficial].
4.  **Vertex Memoization:** Use edge-based vertex memoization to ensure that shared vertices between adjacent tetrahedra (and thus adjacent cubes) are identical, preventing gaps or overlaps in the final mesh [S3, unofficial].
5.  **Coordinate Mapping:** Apply spatial transforms to map chunk/grid coordinates to world coordinates [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
TETRAHEDRONS_IN_A_CUBE = [
    [0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6],
    [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6]
]

EDGE_CONNECTION = [
    [0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]
]

# Triangle table for the 16 configurations.
# Each entry is a list of edge indices to connect.
# Format: [[e1, e2, e3], [e4, e5, e6]] for two triangles, or [[e1, e2, e3]] for one, or [] for none.
TRIANGLE_TABLE = [
    [], [[0, 2, 3]], [[0, 1, 4]], [[2, 3, 4], [4, 1, 2]],
    [[1, 2, 5]], [[0, 1, 5], [5, 3, 0]], [[0, 2, 5], [5, 4, 0]], [[0, 2, 3]],
    [[3, 4, 5]], [[0, 1, 2], [2, 5, 4]], [[0, 2, 5], [5, 3, 0]], [[2, 3, 5]],
    [[0, 1, 4], [4, 3, 0]], [[0, 1, 4]], [[0, 2, 3]], []
]

def linear_interpolate(p1, p2, v1, v2, threshold):
    """Computes the intersection point on the edge between p1 and p2."""
    if abs(v2 - v1) < 1e-9:
        return (p1 + p2) / 2.0
    t = (threshold - v1) / (v2 - v1)
    return p1 + t * (p2 - p1)

def march_tetrahedron(tet_pos, tet_val, threshold):
    """Processes a single tetrahedron and returns a list of triangles."""
    triangles = []
    config = 0
    for i in range(4):
        if tet_val[i] < threshold:
            config |= (1 << i)

    edge_indices = TRIANGLE_TABLE[config]
    if not edge_indices:
        return triangles

    # Compute intersection points for needed edges
    points = {}
    for e in edge_indices:
        if e not in points:
            u, v = EDGE_CONNECTION[e]
            points[e] = linear_interpolate(tet_pos[u], tet_pos[v], tet_val[u], tet_val[v], threshold)

    # Generate triangles
    for tri_edges in edge_indices:
        triangles.append([points[tri_edges[0]], points[tri_edges[1]], points[tri_edges[2]]])
    return triangles

def march_cubes_tetrahedron_decomposition(grid, threshold):
    """Main function to extract isosurface using 6-tetrahedra decomposition."""
    all_triangles = []
    edge_memo = {}

    for x in range(grid.width - 1):
        for y in range(grid.height - 1):
            for z in range(grid.depth - 1):
                cube_positions = []
                cube_values = []
                for i in range(8):
                    vx = x + (i & 1)
                    vy = y + ((i >> 1) & 1)
                    vz = z + ((i >> 2) & 1)
                    cube_positions.append(grid.get_vertex_position(vx, vy, vz))
                    cube_values.append(grid.get_vertex_value(vx, vy, vz))

                for tet_idx in range(6):
                    tet_vertices_indices = TETRAHEDRONS_IN_A_CUBE[tet_idx]
                    tet_positions = [cube_positions[i] for i in tet_vertices_indices]
                    tet_values = [cube_values[i] for i in tet_vertices_indices]

                    triangles = march_tetrahedron(tet_positions, tet_values, threshold)
                    all_triangles.extend(triangles)

    return all_triangles
```

**Parameters:**
*   **Threshold ($T$):** The scalar value defining the isosurface [S5, unofficial].
*   **Grid Resolution:** Affects performance and detail. Higher resolution increases accuracy but also memory and time [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Ambiguity Resolution:** The decomposition resolves the topological ambiguities of Marching Cubes by ensuring that the surface within a cube is consistent across all tetrahedra [S3, S5, unofficial].
*   **Precision:** Linear interpolation assumes linear variation along edges. For highly non-linear fields, this may introduce error [S1, unofficial].
*   **Degenerate Input:** When vertex values exactly equal the threshold, the interpolation denominator approaches zero; a small epsilon tolerance or midpoint fallback must be applied to avoid division-by-zero errors [G].
*   **5-Tetrahedra Requirement:** If using a 5-tetrahedra decomposition, adjacent cells must be flipped to avoid anomalous, unconnected surfaces [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** $O(N)$, where $N$ is the number of voxels. Each voxel is processed independently, and the constant factor is lower than the Second Algorithm (5-tetrahedra) [S1, unofficial].
*   **Memory:** $O(N)$ for storing the grid and output mesh. The number of triangles generated is fewer than the Second Algorithm (ratio between 1.5 and 3), leading to lower memory requirements for the mesh [S1, unofficial].

**Measured Performance:**
*   In a test case with a 256x256x109 volume, the First Algorithm (6-tetrahedra) took 11 seconds, while the Second Algorithm (5-tetrahedra) took 48 seconds [S1, unofficial].
*   Binary MT (6-tetrahedra) took ~13-15 seconds on a 3.5M mm³ MRI T1 dataset, compared to ~161.5 seconds for CA Smoothing MT [S3, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Faster execution, fewer triangles, simpler implementation (no adjacent cell flipping), resolves topological ambiguities [S1, S2, S3, unofficial].
*   **Limitations:** Generates more triangles per cube than Marching Cubes, resulting in higher rendering time compared to MC [S2, unofficial].

**When to Use:**
*   When topological correctness is critical and performance is a concern.
*   When a simpler implementation than Marching Cubes is desired [S2, unofficial].
*   When the scene is complex and the visual impression of the Second Algorithm is not required [S1, unofficial].

**When Not to Use:**
*   When maximum geometric accuracy (lowest radius error) is required, and the Second Algorithm is preferred despite its slower speed [S1, unofficial].

## Background
The Marching Tetrahedra algorithm was introduced as an alternative to Marching Cubes to resolve topological ambiguities [S3, S5, unofficial]. The decomposition of a cube into 6 tetrahedra is known as the "First Algorithm" [S1, unofficial]. It was developed to provide a more manageable codebase with fewer cases (3 real cases due to symmetry) compared to Marching Cubes (15 cases) [S2, unofficial]. The method is widely used in medical imaging and scientific visualization [S3, S4, unofficial].

## Sources
[S1] Two Methods for Iso-Surface Extraction from Volumetric Data and Their Comparison, https://arxiv.org/abs/2201.03446v1, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S3] Marching Tetrahedra (new-feature): implemented with spatial transforms, https://github.com/invesalius/invesalius3/pull/1301, fetched 2026-10-27 (unofficial)
[S4] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S5] Marching Cubes algorithm, https://github.com/thejasonfisher/marchingCubes/blob/master/MarchingCubes.cs, fetched 2026-10-30 (unofficial)
