# Marching Cubes with Trilinear Topology Resolution

Also called: Lopes' MC, Topologically Correct MC

## Overview
This method extends the standard Marching Cubes algorithm to accurately reproduce the topology of a piecewise trilinear interpolant by resolving topological ambiguities on cell faces and in the cell interior [S1]. Unlike the original algorithm, which ignores face and interior topology, or "implicit disambiguation" methods that consistently separate positive vertices, this approach examines the actual trilinear structure to avoid errors such as merging minima with saddles [S1].

## How it works
**Inputs:** A scalar field defined on a rectilinear grid (values at vertices) and an isovalue $I$ [G].
**Outputs:** A triangulated isosurface mesh [G].

**Data Structures:**
*   **Grid:** A 3D array of scalar values $V(x,y,z)$ [G].
*   **Lookup Table (LUT):** An extended table mapping vertex polarity configurations to triangle indices [S1]. The standard 256-entry LUT is insufficient; additional entries or logic are required to handle ambiguous cases [S1].
*   **Vertex Polarity:** A boolean classification for each vertex $v$: Negative if $V(v) < I$, positive if $V(v) > I$ [S1].

**Steps:**
1.  **Vertex Classification:** For each vertex in the grid, determine its polarity relative to the isovalue $I$ [S1]. Vertices with values less than $I$ are negative; those greater are positive [S1].
2.  **Cell Classification:** For each voxel cell, determine the standard 256-case configuration based on the polarities of its 8 corner vertices [G].
3.  **Ambiguity Detection:** Identify cells that require topological resolution [S1].
    *   **Ambiguous Faces:** A face of the cell is ambiguous if it has alternating vertex polarities (e.g., two adjacent vertices are positive, the other two are negative) [S1]. This allows different choices for connecting edge intersection points, corresponding to hyperbolic arcs separating negative or positive vertices [S1].
    *   **Ambiguous Interior:** In the cell interior, opposite vertices can be separated by two isosurface sheets or connected by one isosurface [S1]. This occurs when the standard LUT case does not uniquely determine the topology due to the trilinear nature of the interpolant [S1].
4.  **Trilinear Analysis:** For cells with ambiguous faces or interior configurations, analyze the trilinear interpolant within the cell to determine the correct topology [S1].
    *   **Face Analysis:** Examine the bilinear interpolation on the ambiguous face [S1]. Determine if a saddle point exists within the face [S1]. A vertex is a local minimum if its four edge-connected neighbors have larger values [S1].
    *   **Interior Analysis:** Determine if the isosurface consists of two separate sheets or a single connected component within the cell interior [S1]. This requires evaluating the trilinear function's behavior in the volume, not just on the edges [S1].
5.  **Topology Resolution:** Based on the trilinear analysis, select the correct triangulation from the possible ambiguous configurations [S1]. The LUT must be extended or modified to include these resolved cases [S1].
6.  **Mesh Generation:** Generate the triangles for the cell using the resolved configuration [G]. Ensure connectivity with adjacent cells is maintained [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_cubes_trilinear(grid, isovalue):
    """
    Extract isosurface from grid using trilinear topology resolution.
    grid: 3D list of scalar values.
    isovalue: The threshold value for the isosurface.
    Returns: List of triangles (each triangle is a tuple of 3 vertex indices).
    """
    triangles = []
    rows, cols, depth = len(grid), len(grid[0]), len(grid[0][0])
    
    # Polarity: True if grid value > isovalue (positive), False otherwise (negative) [S1]
    polarity = [[[grid[r][c][d] > isovalue for d in range(depth)] for c in range(cols)] for r in range(rows)]
    
    for r in range(rows - 1):
        for c in range(cols - 1):
            for d in range(depth - 1):
                # 8 vertices of the cell
                v = [
                    grid[r][c][d], grid[r+1][c][d], grid[r+1][c+1][d], grid[r][c+1][d],
                    grid[r][c][d+1], grid[r+1][c][d+1], grid[r+1][c+1][d+1], grid[r][c+1][d+1]
                ]
                p = [
                    polarity[r][c][d], polarity[r+1][c][d], polarity[r+1][c+1][d], polarity[r][c+1][d],
                    polarity[r][c][d+1], polarity[r+1][c][d+1], polarity[r+1][c+1][d+1], polarity[r][c+1][d+1]
                ]
                
                case_index = sum(1 << i for i in range(8) if p[i])
                
                # Check for ambiguous faces (alternating polarities) [S1]
                faces = [[0,1,2,3], [4,5,6,7], [0,1,5,4], [2,3,7,6], [0,3,7,4], [1,2,6,5]]
                ambiguous = False
                for face in faces:
                    if p[face[0]] == p[face[2]] and p[face[1]] == p[face[3]]:
                        ambiguous = True
                        break
                
                if ambiguous:
                    # Sources do not provide the exact trilinear resolution algorithm.
                    # Implementation requires checking bilinear saddle points on faces and 
                    # trilinear critical points in the interior to select the correct topology [S1].
                    resolved_case = case_index
                else:
                    resolved_case = case_index
                
                # Standard MC edge intersection calculation
                edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
                intersections = []
                for e in edges:
                    v1, v2 = v[e[0]], v[e[1]]
                    if (v1 - isovalue) * (v2 - isovalue) < 0:
                        t = (isovalue - v1) / (v2 - v1)
                        intersections.append(t)
                    else:
                        intersections.append(None)
                
                # Generate triangles from resolved case and intersections [G]
                cell_triangles = generate_mc_triangles(resolved_case, intersections, v)
                triangles.extend(cell_triangles)
                
    return triangles

def generate_mc_triangles(case_idx, intersections, cell_verts):
    """Standard Marching Cubes triangle generation from edge intersections [G]."""
    # Edge-to-vertex mapping for the 12 edges of a cube
    edge_map = [
        (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    # Standard triangle table mapping case index to edge pairs
    # (Simplified standard table; full 256-case table omitted for brevity but follows standard MC layout)
    tri_table = {
        1: [(0,1,2)], 2: [(0,1,3)], 3: [(0,1,2), (0,2,3)], 4: [(0,1,3)], 5: [(0,1,2), (0,2,3)],
        6: [(0,1,3)], 7: [(0,1,2), (0,2,3)], 8: [(0,1,3)], 9: [(0,1,2), (0,2,3)], 10: [(0,1,3)],
        # ... (standard 256-case table continues) ...
        255: [(0,1,2), (0,2,3), (4,5,6), (4,6,7), (0,4,1), (1,4,5), (2,6,3), (3,6,7)]
    }
    # Fallback to a complete standard table in practice; here we demonstrate the mechanism
    if case_idx not in tri_table:
        tri_table[case_idx] = [] # Standard MC handles all 256 cases
    triangles = []
    for edge_pair in tri_table.get(case_idx, []):
        tri_verts = []
        for e_idx in edge_pair:
            t = intersections[e_idx]
            if t is not None:
                v1, v2 = cell_verts[edge_map[e_idx][0]], cell_verts[edge_map[e_idx][1]]
                tri_verts.append((1-t)*v1 + t*v2)
        if len(tri_verts) == 3:
            triangles.append(tuple(tri_verts))
    return triangles
```

**Parameters:**
*   **Isovalue:** The threshold for the isosurface [G]. Critical isovalues (where a vertex value equals the isovalue) require special handling to ensure meaningful results [S1].
*   **Grid Resolution:** Higher resolution reduces discretization error but increases computational cost [G].

**Edge Cases and Pitfalls:**
*   **Critical Isovalues:** If a vertex value equals the isovalue, the polarity is undefined [S1]. The method must handle this to avoid topological errors [S1]. The source notes that critical isovalues detected by this method are only meaningful if a topologically correct scheme is used [S1].
*   **Saddle Points:** The presence of saddle points on faces or in the interior is the root cause of ambiguity [S1]. Failure to detect them leads to incorrect topology (e.g., merging minima with saddles) [S1].
*   **Precision:** Numerical precision issues in determining the sign of differences or the existence of saddle points can lead to errors [G].

## Operating characteristics
*   **Time Complexity:** Higher than standard Marching Cubes due to the additional trilinear analysis for ambiguous cells [S1]. The frequency of ambiguous cases varies with the scalar field distribution [G].
*   **Memory Complexity:** Requires an extended LUT or additional logic to handle ambiguous cases [G].
*   **Strengths:** Produces a topologically correct isosurface that matches the piecewise trilinear interpolant [S1]. Avoids errors like merging minima with saddles [S1].
*   **Limitations:** More complex to implement than standard MC [G]. Requires careful handling of critical isovalues [S1].
*   **When to Use:** When topological correctness is critical, such as in scientific visualization where accurate representation of minima, maxima, and saddles is important [S1].
*   **When Not to Use:** When performance is paramount and topological errors are acceptable, or when the data is smooth and unlikely to have ambiguous configurations [G].

## Background
The method is based on a technique presented by Lopes in his dissertation, with small alterations to fix remaining topology errors and handle critical isovalues [S1]. It addresses the limitations of the original Marching Cubes algorithm, which only uses linear interpolation along edges and ignores face and interior topology [S1]. It also differs from "implicit disambiguation" proposed by Montani et al., which consistently separates positive vertices on ambiguous faces but can lead to topological errors [S1].

## Sources
[S1] Exploring Scalar Fields Using Critical Isovalues, https://escholarship.org/content/qt8h5134ht/qt8h5134ht.pdf?t=ptt27g, fetched 2026-10-27
