# Marching Cubes Tetrahedron Decomposition

Also called: Cube-to-Tet Decomposition, Decomposition in 6 tetrahedra, First Algorithm, MarchCubeTetrahedron, Marching Tetrahedra (First Algorithm)

## Overview
Marching Cubes Tetrahedron Decomposition is an isosurface extraction method that resolves the topological ambiguities of standard Marching Cubes by decomposing each voxel cube into six tetrahedra and applying a 16-case lookup table to determine surface topology [S3, unofficial][S5, unofficial]. It executes faster and produces lower radius, area, and volume error than the alternative "Second Algorithm" (5-tetrahedra decomposition) on tested geometries [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field defined on a regular grid. For each voxel (cube) at grid position $(x, y, z)$, the method requires the scalar values $v_0 \dots v_7$ at the 8 vertices and their world coordinates $p_0 \dots p_7$ [S5, unofficial].
*   **Output:** A list of triangles (vertices and indices) approximating the isosurface at a specified threshold $T$ [S5, unofficial].

**Data Structures:**
The core decomposition is defined by a lookup table mapping 6 tetrahedra to the 8 vertices of a cube [S5, unofficial]. The table `tetrahedronsInACube` is a $6 \times 4$ integer array, where each row contains the indices of the 4 vertices forming a tetrahedron [S5, unofficial]:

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

1.  **Grid Traversal:** Iterate through all voxels in the 3D grid [S5, unofficial]. For each voxel, retrieve the 8 vertex positions and scalar values [S5, unofficial].
2.  **Decomposition:** Split the voxel into 6 tetrahedra using `tetrahedronsInACube` [S5, unofficial].
3.  **Tetrahedron Processing:** For each of the 6 tetrahedra:
    a.  Extract the 4 vertex positions and scalar values [S5, unofficial].
    b.  Classify each vertex as "inside" (value $< T$) or "outside" (value $\ge T$) [S2, unofficial].
    c.  Compute a 4-bit configuration index (mask) based on the classification [S5, unofficial].
    d.  Look up the intersected edges using a precomputed `TRIANGLE_TABLE` of size 16 [S5, unofficial].
    e.  If no edges are intersected, skip the tetrahedron [G].
    f.  For each intersected edge, compute the intersection point using linear interpolation, retrieving or creating a cached vertex to ensure shared grid edges yield identical points [S3, unofficial].
    g.  Generate triangles from the cached intersection points based on the configuration case [S2, unofficial].
4.  **Coordinate Mapping:** Apply spatial transforms to map chunk/grid coordinates to world coordinates [S3, unofficial].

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

# Standard MT triangle table for the given edge ordering.
# Maps configuration (0-15) to a list of edge triples forming triangles.
# Edges: 0:(0,1), 1:(1,2), 2:(2,0), 3:(0,3), 4:(1,3), 5:(2,3)
TRIANGLE_TABLE = [
    [], [], [], [0, 2, 3], [], [0, 1, 5, 5, 3, 0], [0, 2, 5, 5, 4, 0], [0, 2, 3],
    [3, 4, 5], [0, 1, 2, 2, 5, 4], [0, 2, 5, 5, 3, 0], [2, 3, 5],
    [0, 1, 4, 4, 3, 0], [0, 1, 4], [0, 2, 3], []
]

def linear_interpolate(p1, p2, v1, v2, threshold):
    """Computes the intersection point on the edge between p1 and p2."""
    if abs(v2 - v1) < 1e-9:
        return (p1 + p2) / 2.0
    t = (threshold - v1) / (v2 - v1)
    return p1 + t * (p2 - p1)

def march_cubes_tetrahedron_decomposition(grid, threshold):
    """Main function to extract isosurface using 6-tetrahedra decomposition."""
    vertices = []
    triangles = []
    vertex_cache = {}  # Key: (grid_x, grid_y, grid_z, edge_idx) -> (world_pos, vertex_index)

    # Vertex offsets matching tetrahedronsInACube indices [S5, unofficial]
    offsets = [(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0,0,1), (1,0,1), (1,1,1), (0,1,1)]

    for x in range(grid.width - 1):
        for y in range(grid.height - 1):
            for z in range(grid.depth - 1):
                cube_positions = [grid.get_vertex_position(x + ox, y + oy, z + oz) for ox, oy, oz in offsets]
                cube_values = [grid.get_vertex_value(x + ox, y + oy, z + oz) for ox, oy, oz in offsets]

                for tet_idx in range(6):
                    tet_vertices_indices = TETRAHEDRONS_IN_A_CUBE[tet_idx]
                    tet_positions = [cube_positions[i] for i in tet_vertices_indices]
                    tet_values = [cube_values[i] for i in tet_vertices_indices]

                    config = 0
                    for i in range(4):
                        if tet_values[i] < threshold:
                            config |= (1 << i)

                    tri_edges = TRIANGLE_TABLE[config]
                    if not tri_edges:
                        continue

                    # Compute cached intersection points for needed edges
                    edge_points = {}
                    for tri in range(0, len(tri_edges), 3):
                        for e in tri_edges[tri:tri+3]:
                            if e not in edge_points:
                                u, v = EDGE_CONNECTION[e]
                                p1, p2 = tet_positions[u], tet_positions[v]
                                v1, v2 = tet_values[u], tet_values[v]
                                world_pt = linear_interpolate(p1, p2, v1, v2, threshold)
                                
                                # Cache key uses grid coordinates and local edge index to ensure sharing
                                edge_key = (x, y, z, e)
                                if edge_key in vertex_cache:
                                    edge_points[e] = vertex_cache[edge_key][1]
                                else:
                                    idx = len(vertices)
                                    vertices.append(world_pt)
                                    vertex_cache[edge_key] = (world_pt, idx)
                                    edge_points[e] = idx

                    # Generate triangles from cached indices
                    for tri in range(0, len(tri_edges), 3):
                        triangles.append([edge_points[tri_edges[tri]], edge_points[tri_edges[tri+1]], edge_points[tri_edges[tri+2]]])

    return vertices, triangles
```

**Parameters:**
*   **Threshold ($T$):** The scalar value defining the isosurface [S5, unofficial].
*   **Grid Resolution:** Affects performance and detail [S2, unofficial]. Higher resolution increases accuracy but also memory and time [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Ambiguity Resolution:** The decomposition resolves the topological ambiguities of Marching Cubes by ensuring that the surface within a cube is consistent across all tetrahedra [S3, unofficial][S5, unofficial].
*   **Precision:** Linear interpolation assumes linear variation along edges. When a vertex value exactly equals the threshold, the interpolation denominator approaches zero; a small epsilon tolerance or midpoint fallback must be applied to avoid division-by-zero errors [G].
*   **5-Tetrahedra Requirement:** If using a 5-tetrahedra decomposition, adjacent cells must be flipped to avoid anomalous, unconnected surfaces [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** $O(N)$, where $N$ is the number of voxels. The First Algorithm (6-tetrahedra) executes faster than the Second Algorithm (5-tetrahedra) [S1, unofficial].
*   **Memory:** $O(N)$ for storing the grid and output mesh. The number of triangles generated is fewer than the Second Algorithm (ratio between 1.5 and 3), leading to lower memory requirements for the mesh [S1, unofficial].

**Measured Performance:**
*   In a test case with a 256x256x109 volume, the First Algorithm (6-tetrahedra) took 11 seconds, while the Second Algorithm (5-tetrahedra) took 48 seconds [S1, unofficial].
*   Binary MT (6-tetrahedra) took ~13-15 seconds on a 3.5M mm³ MRI T1 dataset, compared to ~161.5 seconds for CA Smoothing MT [S3, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Faster execution, fewer triangles than the 5-tet variant, simpler implementation (no adjacent cell flipping), resolves topological ambiguities [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Limitations:** Generates more triangles per cube than Marching Cubes, resulting in higher rendering time compared to MC [S2, unofficial].

**When to Use:**
*   When topological correctness is critical and performance is a concern [S2, unofficial].
*   When a simpler implementation than Marching Cubes is desired [S2, unofficial].
*   When the scene is complex and the visual impression of the Second Algorithm is not required [S1, unofficial].

**When Not to Use:**
*   When maximum geometric accuracy (lowest radius error) is required, and the Second Algorithm is preferred despite its slower speed [S1, unofficial].

## Background
The Marching Tetrahedra algorithm was introduced as an alternative to Marching Cubes to resolve topological ambiguities [S3, unofficial][S5, unofficial]. The decomposition of a cube into 6 tetrahedra is known as the "First Algorithm" [S1, unofficial]. It was developed to provide a more manageable codebase with fewer cases (3 real cases due to symmetry) compared to Marching Cubes (15 cases) [S2, unofficial]. The method is widely used in medical imaging and scientific visualization [S3, unofficial][S4, unofficial].

## Sources
[S1] Two Methods for Iso-Surface Extraction from Volumetric Data and Their Comparison, https://arxiv.org/abs/2201.03446v1, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S3] Marching Tetrahedra (new-feature): implemented with spatial transforms, https://github.com/invesalius/invesalius3/pull/1301, fetched 2026-10-27 (unofficial)
[S4] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S5] Marching Cubes algorithm, https://github.com/thejasonfisher/marchingCubes/blob/master/MarchingCubes.cs, fetched 2026-10-30 (unofficial)
