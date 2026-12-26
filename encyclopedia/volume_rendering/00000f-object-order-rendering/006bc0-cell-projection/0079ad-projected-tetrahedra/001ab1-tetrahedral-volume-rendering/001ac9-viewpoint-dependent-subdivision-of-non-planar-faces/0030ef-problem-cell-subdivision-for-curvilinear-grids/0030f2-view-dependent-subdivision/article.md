# View-Dependent Subdivision

Also called: Adaptive Tetrahedralization, Dynamic Mesh Refinement, Selective Tetrahedral Subdivision

## Overview
View-Dependent Subdivision is a strategy to limit the computational overhead of full tetrahedral subdivision by only subdividing cells that are intersected by a viewing ray in more than one segment [S1]. It adapts the mesh resolution based on view-dependent criteria such as screen-space error or depth to balance rendering quality and performance [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A curvilinear or unstructured grid mesh, a specific viewpoint $V$, and a subdivision criterion (e.g., screen-space error or depth) [S1][S2, unofficial].
*   **Output:** A modified mesh where only the identified "problem cells" are subdivided into tetrahedra, while other cells retain their original topology [S1][S2, unofficial].

**Data Structures:**
The mesh stores cells with their vertex coordinates and topology [G]. A hexahedral cell contains 8 vertices [G]. When subdivided, a hexahedron is replaced by six tetrahedra [S1]. This increases the polygon count from 7 to 22 and the vertex count from 41 to 66 (counting repetitions for hardware rendering) [S1].

**Steps:**
1.  **Iterate through the mesh:** The engine processes each cell in the unstructured volume data [S2, unofficial].
2.  **Evaluate Subdivision Criterion:** For each cell $A$ and viewpoint $V$, determine if it is a "problem cell" [S1].
    *   **Intersection Test:** Check if a viewing ray intersects the cell in more than one segment [S1].
    *   **Problem Face Detection:** For a cell $A$ with a quadrilateral face $F$ divided into triangles $S$ and $T$ by a diagonal from vertex $L$, $F$ is a problem face if and only if: (1) the outward normal to $S$ has a positive dot product with the vector $\vec{VL}$, (2) the outward normal to $T$ has a negative dot product with $\vec{VL}$, and (3) both $V$ and the interior of triangle $S$ lie on the same side of the plane of triangle $T$ [S1].
    *   **Assumption:** This detection assumes distortion is mild enough that multiple intersections occur only when the viewing ray intersects a single curved face more than once [S1].
3.  **Subdivide if Necessary:** If the criterion is met, subdivide the cell into smaller tetrahedra [S2, unofficial]. For a hexahedron, this involves dividing it into six tetrahedra [S1]. New vertices are computed based on the subdivision scheme [S2, unofficial].
4.  **Update Mesh:** The mesh structure is updated to reflect the new tetrahedral elements [S2, unofficial].
5.  **Scan Conversion and Compositing:** The geometry is passed to the scan conversion and compositing stages [S2, unofficial]. The subdivision ensures that only relevant parts of the volume are rendered at high detail [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# dot, cross, normalize are standard vector operations [G]

class Triangle:
    def __init__(self, v0, v1, v2):
        self.vertices = [v0, v1, v2]
    def normal(self):
        e1 = self.vertices[1] - self.vertices[0]
        e2 = self.vertices[2] - self.vertices[0]
        return normalize(cross(e1, e2))

class Tetrahedron:
    def __init__(self, v0, v1, v2, v3):
        self.vertices = [v0, v1, v2, v3]

def view_dependent_subdivision(mesh, viewpoint):
    for cell in mesh.cells:
        if is_problem_cell(cell, viewpoint):
            subdivided_tets = subdivide_hexahedron(cell)
            mesh.replace_cell(cell, subdivided_tets)
    return mesh

def is_problem_cell(cell, viewpoint):
    for face in cell.faces:
        if is_problem_face(face, cell, viewpoint):
            return True
    return False

def is_problem_face(face, cell, viewpoint):
    L, S, T = decompose_quadrilateral(face)
    VL = L - viewpoint
    n_S = S.normal()
    n_T = T.normal()
    
    cond1 = dot(n_S, VL) > 0
    cond2 = dot(n_T, VL) < 0
    
    T_vertex = T.vertices[0]
    dist_V = dot(n_T, viewpoint - T_vertex)
    S_interior = (S.vertices[0] + S.vertices[1] + S.vertices[2]) / 3.0
    dist_S = dot(n_T, S_interior - T_vertex)
    cond3 = (dist_V * dist_S) > 0
    
    return cond1 and cond2 and cond3

def decompose_quadrilateral(face):
    v = face.vertices
    L = v[0]
    S = Triangle(v[0], v[1], v[2])
    T = Triangle(v[0], v[2], v[3])
    return L, S, T

def subdivide_hexahedron(hex_cell):
    v = hex_cell.vertices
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
*   **Geometry Overhead:** Full subdivision significantly increases polygon and vertex counts (7 to 22 polygons, 41 to 66 vertices for a hexahedron), increasing rasterization effort [S1].
*   **Assumption Limits:** The detection assumes mild distortion so that multiple intersections only occur when a viewing ray intersects a single curved face more than once [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Full subdivision of a hexahedron into six tetrahedra increases rasterization effort because most pixels in the projection are covered by at least three triangles [S1].
*   **Strengths:** Reduces computational overhead compared to full tetrahedral subdivision by only processing problematic cells [S1].
*   **Limitations:** Requires additional logic to detect problem cells [S1].
*   **When to Use:** When dealing with curvilinear grids where full tetrahedral subdivision is too expensive [S1].

## Background
*   **Origin:** The concept is described in the context of approximate volume rendering for curvilinear and unstructured grids using hardware-assisted polyhedron projection [S1].
*   **History:** The method addresses the challenge of rendering non-planar faces in curvilinear grids, which can cause self-intersection or multiple intersections with viewing rays [S1].
*   **Usage:** Used in high-accuracy volume rendering systems for unstructured data [S2, unofficial].

## Sources
[S1] Approximate volume rendering for curvilinear and unstructured grids by hardware-assisted polyhedron projection, https://doi.org/10.1002/(sici)1098-1098(2000)11:1<53::aid-ima6>3.0.co;2-7, fetched 2026-10-25
[S2] The LLNL High Accuracy Volume Renderer for Unstructured Data: Capabilities, Current Limits, and Potential for ASCI/VIEWS Deployment, https://digital.library.unt.edu/ark:/67531/metadc1418933/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
