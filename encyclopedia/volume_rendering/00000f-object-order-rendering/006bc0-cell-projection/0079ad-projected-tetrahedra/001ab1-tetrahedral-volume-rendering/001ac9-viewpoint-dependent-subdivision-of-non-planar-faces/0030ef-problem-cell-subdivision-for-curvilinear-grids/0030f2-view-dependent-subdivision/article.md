# View-Dependent Subdivision

Also called: Adaptive Tetrahedralization, Dynamic Mesh Refinement, Selective Tetrahedral Subdivision

## Overview
View-Dependent Subdivision is a strategy to limit the computational overhead of full tetrahedral subdivision by only subdividing cells that are intersected by a viewing ray in more than one segment [S1]. It serves as a refinement step within the broader framework of handling non-planar faces in curvilinear grids, ensuring that only "problem cells" undergo the expensive conversion to tetrahedral representation while leaving other cells as quadrilaterals [S1][S2, unofficial]. This approach balances rendering quality and performance by adapting the mesh resolution based on view-dependent criteria such as screen-space error or depth [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A curvilinear grid mesh containing hexahedral or quadrilateral cells, a specific viewpoint $V$, and a subdivision criterion (e.g., screen-space error or depth) [S1][S2, unofficial].
*   **Output:** A hybrid mesh where "problem cells" are subdivided into tetrahedra, and non-problem cells remain as quadrilaterals or are processed via their original projection [S1][S2, unofficial].

**Data Structures:**
The mesh is represented as a collection of cells, where each cell stores its vertex coordinates and topology [G]. For hexahedral cells, the structure includes 8 vertices [G]. When subdivided, the cell is replaced by a set of tetrahedra [S1]. The sources note that a single hexahedron subdivided into six tetrahedra increases the polygon count from 7 to 22 and the vertex count from 41 to 66 (counting repetitions for hardware rendering) [S1].

**Steps:**
1.  **Iterate through the mesh:** The engine iterates through each cell in the unstructured volume data [S2, unofficial].
2.  **Evaluate Subdivision Criterion:** For each cell $A$ and viewpoint $V$, determine if it is a "problem cell" [S1].
    *   **Intersection Test:** Check if a viewing ray intersects the cell in more than one segment [S1].
    *   **Problem Face Detection:** For a cell $A$ with a quadrilateral face $F$ divided into triangles $S$ and $T$ by a diagonal from vertex $L$, $F$ is a problem face if:
        1.  The outward normal to $S$ has a positive dot product with the vector $\vec{VL}$ [S1].
        2.  The outward normal to $T$ has a negative dot product with $\vec{VL}$ [S1].
        3.  Both $V$ and the interior of triangle $S$ lie on the same side of the plane of triangle $T$ [S1].
    *   **Assumption:** This detection assumes distortion is mild enough that multiple intersections occur only when the viewing ray intersects a single curved face more than once [S1].
3.  **Subdivide if Necessary:** If the criterion is met, subdivide the cell into smaller tetrahedra [S2, unofficial].
    *   For a hexahedron, this typically involves dividing it into six tetrahedra [S1].
    *   New vertices are computed based on the subdivision scheme [S2, unofficial].
4.  **Update Mesh:** The mesh structure is updated to reflect the new tetrahedral elements [S2, unofficial].
5.  **Scan Conversion and Compositing:** The geometry is passed to the scan conversion and compositing stages [S2, unofficial]. The subdivision ensures that only relevant parts of the volume are rendered at high detail [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def view_dependent_subdivision(mesh, viewpoint):
    """
    Subdivides problem cells in the mesh based on the viewpoint.
    """
    for cell in mesh.cells:
        if is_problem_cell(cell, viewpoint):
            subdivided_tets = subdivide_hexahedron(cell)
            mesh.replace_cell(cell, subdivided_tets)
    return mesh

def is_problem_cell(cell, viewpoint):
    """
    Checks if a cell is a problem cell by detecting multiple ray intersections.
    Assumes mild distortion [S1].
    """
    for face in cell.faces:
        if is_problem_face(face, cell, viewpoint):
            return True
    return False

def is_problem_face(face, cell, viewpoint):
    """
    Determines if a quadrilateral face is a problem face.
    Face is divided into triangles S and T by diagonal from vertex L [S1].
    """
    L, S, T = decompose_quadrilateral(face)
    VL = L - viewpoint
    n_S = outward_normal(S)
    n_T = outward_normal(T)
    
    cond1 = dot(n_S, VL) > 0
    cond2 = dot(n_T, VL) < 0
    
    # Plane of T defined by normal n_T and a vertex of T
    T_vertex = T.vertices[0]
    dist_V = dot(n_T, viewpoint - T_vertex)
    # Point inside S not on shared edge
    S_vertex = S.vertices[0] if S.vertices[0] not in T.vertices else S.vertices[1]
    dist_S = dot(n_T, S_vertex - T_vertex)
    cond3 = (dist_V * dist_S) > 0
    
    return cond1 and cond2 and cond3

def decompose_quadrilateral(face):
    """Returns vertex L and two triangles S, T formed by a diagonal."""
    v = face.vertices
    L = v[0]
    S = Triangle(v[0], v[1], v[2])
    T = Triangle(v[0], v[2], v[3])
    return L, S, T

def outward_normal(tri):
    """Returns normalized outward normal for a triangle."""
    e1 = tri.vertices[1] - tri.vertices[0]
    e2 = tri.vertices[2] - tri.vertices[0]
    return normalize(cross(e1, e2))

def subdivide_hexahedron(hex_cell):
    """
    Subdivides a hexahedron into six tetrahedra [S1].
    """
    v = hex_cell.vertices
    # Standard decomposition into 6 tetrahedra [G]
    return [
        Tetrahedron(v[0], v[1], v[2], v[3]),
        Tetrahedron(v[0], v[2], v[3], v[4]),
        Tetrahedron(v[0], v[3], v[4], v[7]),
        Tetrahedron(v[0], v[4], v[7], v[5]),
        Tetrahedron(v[0], v[5], v[7], v[6]),
        Tetrahedron(v[0], v[6], v[7], v[3])
    ]
```

**Parameters:**
*   **Subdivision Criterion:** Can be based on screen-space error or depth [S2, unofficial].
*   **Maximum Depth:** The process is recursive or iterative until the desired resolution is reached or a maximum depth is exceeded [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The dot product checks for problem faces rely on precise normal calculations [S1].
*   **Boundaries:** The assumption of mild distortion may fail for highly curved or distorted cells, leading to missed problem cells or false positives [S1].
*   **Geometry Overhead:** Full subdivision significantly increases polygon and vertex counts (7 to 22 polygons, 41 to 66 vertices for a hexahedron), increasing rasterization effort [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the number of problem cells [S1]. In the worst case (all cells are problem cells), it approaches the complexity of full tetrahedral subdivision [S1]. In the best case (no problem cells), it is minimal [S1].
*   **Memory Complexity:** Increases due to the storage of additional tetrahedral elements for subdivided cells [S1].
*   **Measured Performance:** Full subdivision of a hexahedron into six tetrahedra increases rasterization effort because most pixels in the projection are covered by multiple triangles [S1].
*   **Strengths:** Reduces computational overhead compared to full tetrahedral subdivision by only processing problematic cells [S1].
*   **Limitations:** Requires additional logic to detect problem cells [S1]. May still incur significant overhead if many cells are problematic [S1].
*   **When to Use:** When dealing with curvilinear grids with mild distortion where full tetrahedral subdivision is too expensive [S1].

## Background
*   **Origin:** The concept is described in the context of approximate volume rendering for curvilinear and unstructured grids using hardware-assisted polyhedron projection [S1]. It is also part of the LLNL High Accuracy Volume Renderer for unstructured data [S2, unofficial].
*   **History:** The method addresses the challenge of rendering non-planar faces in curvilinear grids, which can cause self-intersection or multiple intersections with viewing rays [S1][S2, unofficial].
*   **Usage:** Used in high-accuracy volume rendering systems for unstructured data, particularly in scientific visualization contexts [S2, unofficial].

## Sources
[S1] Approximate volume rendering for curvilinear and unstructured grids by hardware-assisted polyhedron projection, https://doi.org/10.1002/(sici)1098-1098(2000)11:1<53::aid-ima6>3.0.co;2-7, fetched 2026-10-25
[S2] The LLNL High Accuracy Volume Renderer for Unstructured Data: Capabilities, Current Limits, and Potential for ASCI/VIEWS Deployment, https://digital.library.unt.edu/ark:/67531/metadc1418933/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
