# Marching Cubes (Lewiner variant)

Also called: MCB

## Overview
The Marching Cubes (Lewiner variant) is a surface extraction algorithm that resolves topological ambiguities in the standard Marching Cubes method by performing local topology tests on ambiguous cube configurations [S1, unofficial]. Unlike the standard lookup table approach which uses fixed triangulations for ambiguous cases (leading to potential cracks), this variant dynamically selects the correct triangulation based on the scalar field gradient and connectivity, ensuring a watertight and topologically correct mesh [S1, unofficial].

## How it works
The method extends the standard Marching Cubes pipeline by adding a topology verification step for specific ambiguous cases [S1, unofficial].

**Inputs and Outputs**
*   **Input**: A 3D scalar field defined on a grid with dimensions `dim[3]`, processing bounds `lo[3]` and `hi[3]`, and an `isolevel` threshold [S1, unofficial].
*   **Output**: A mesh consisting of a list of triangles, where each triangle is defined by three vertex indices [S1, unofficial].

**Data Structures**
1.  **Triangle Struct**: Stores mesh connectivity with three integer fields `v1`, `v2`, `v3` [S1, unofficial].
2.  **Vertex Storage**: Pre-computed vertex indices are stored to avoid redundant interpolation across shared edges, accessed via `get_x_vert`, `get_y_vert`, `get_z_vert` and set via `set_x_vert`, `set_y_vert`, `set_z_vert` [S1, unofficial].
3.  **Test Tables**: Auxiliary tables (e.g., `test3`) define which face to test and the specific triangulations for ambiguous cases [S1, unofficial].

**Algorithm Steps**
1.  **Volume Traversal**: Iterate through all voxels within the bounds `lo` to `hi` [S1, unofficial].
2.  **Case Index Calculation**: For each voxel, compute the 8-bit case index $C$ by comparing the scalar values $V$ at the 8 vertices against the `isolevel` [S1, unofficial].
3.  **Standard Processing**: If $C$ is not ambiguous, use the standard `triangleTable` to generate triangles [S1, unofficial].
4.  **Ambiguity Detection**: If $C$ matches an entry in the auxiliary test table, invoke the topology test [S1, unofficial].
5.  **Topology Test**:
    *   Call `test_interior` or `test_face` to evaluate the cube interior or specific faces [S1, unofficial].
    *   The test determines the correct connectivity by analyzing the scalar field gradient or local topology [S1, unofficial].
    *   Select the appropriate triangulation from the auxiliary tiling table based on the test result [S1, unofficial].
6.  **Intersection Calculation**: Compute intersection points on the cube edges using linear interpolation between scalar values at the vertices [S1, unofficial].
7.  **Triangle Generation**: Append the generated triangles to the output mesh using `add_triangle` [S1, unofficial].

**Formulas**
*   **Linear Interpolation**: The intersection point $P$ on an edge between vertices $V_1$ and $V_2$ with scalar values $S_1$ and $S_2$ is calculated as:
    $$ P = V_1 + \frac{I - S_1}{S_2 - S_1} (V_2 - V_1) $$
    where $I$ is the `isolevel` [S1, unofficial].
*   **Gradient Computation**: Gradient components at voxel coordinates $(i,j,k)$ are computed using `get_x_grad`, `get_y_grad`, `get_z_grad` for normal estimation [S1, unofficial].

**Parameters**
*   `isolevel`: Float scalar threshold [S1, unofficial].
*   `dim[3]`, `lo[3]`, `hi[3]`: Integer volume dimensions and bounds [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Ambiguous Cases**: The Lewiner variant explicitly handles ambiguous configurations using auxiliary test and tiling tables [S1, unofficial].
*   **Gradient Accuracy**: Incorrect gradient computation can lead to incorrect topology tests. Use central differences or higher-order interpolation if available [G].
*   **Shared Vertices**: Ensure vertex indices are shared across adjacent cubes to maintain mesh connectivity. The `get/set_x/y/z_vert` routines handle this [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def march_cubes_lewiner(volume, isolevel, dim, lo, hi):
    triangles = []
    vertex_cache = {}
    # Standard edge-to-vertex index mapping for a unit cube
    edge_vertices = [
        (0,1), (4,5), (2,3), (6,7), (0,4), (1,5), (2,6), (3,7),
        (0,2), (1,3), (5,7), (4,6)
    ]
    for k in range(lo[2], hi[2]):
        for j in range(lo[1], hi[1]):
            for i in range(lo[0], hi[0]):
                # Get scalar values at 8 vertices
                values = [volume[i+x, j+y, k+z] for x in (0,1) for y in (0,1) for z in (0,1)]
                
                # Compute case index
                case_index = sum(1 << v_idx for v_idx in range(8) if values[v_idx] < isolevel)
                
                # Check if ambiguous using test table
                if case_index in test3:
                    # Perform topology test
                    test_result = test_interior(volume, i, j, k, case_index)
                    # Select triangulation based on test result
                    tri_indices = tiling_table[case_index][test_result]
                else:
                    # Standard lookup
                    tri_indices = standard_triangle_table[case_index]
                
                # Compute intersection points
                intersections = compute_intersection_points(values, case_index, isolevel, edge_vertices)
                
                # Generate triangles
                for tri in tri_indices:
                    if tri == -1:
                        break
                    add_triangle(triangles, tri, intersections)
    return triangles

def compute_intersection_points(values, case_index, isolevel, edge_vertices):
    intersections = [None] * 12
    for edge_idx in range(12):
        if case_index & (1 << edge_idx):
            v1_idx, v2_idx = edge_vertices[edge_idx]
            s1, s2 = values[v1_idx], values[v2_idx]
            t = (isolevel - s1) / (s2 - s1)
            # Interpolate 3D coordinates based on vertex indices
            x1, y1, z1 = (i + (v1_idx & 1), j + ((v1_idx >> 1) & 1), k + ((v1_idx >> 2) & 1))
            x2, y2, z2 = (i + (v2_idx & 1), j + ((v2_idx >> 1) & 1), k + ((v2_idx >> 2) & 1))
            intersections[edge_idx] = (x1 + t*(x2-x1), y1 + t*(y2-y1), z1 + t*(z2-z1))
    return intersections

def test_interior(volume, i, j, k, case_index):
    # Computes gradient components using get_x_grad, get_y_grad, get_z_grad
    # and evaluates topology to resolve ambiguity based on test3 table
    # Returns 0 or 1
    # The sources do not give the exact gradient evaluation logic.
    return 0
```

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: Produces topologically correct, watertight meshes even in ambiguous regions [S1, unofficial].
*   **Limitations**: More complex to implement than standard Marching Cubes [S1, unofficial].

## Background
The Marching Cubes (Lewiner variant) was developed by Thomas Lewiner at PUC-Rio and released as version 0.2 on 12/08/2002 [S1, unofficial]. It was translated to C by Ziad S. Saad on November 30, 2004 [S1, unofficial]. The variant addresses the topological ambiguities inherent in the original Marching Cubes algorithm by introducing local topology tests [S1, unofficial].

## Sources
[S1] neurolabusc/nii2mesh, https://github.com/neurolabusc/nii2mesh, fetched 2026-10-26 (unofficial)
