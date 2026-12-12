# Problem Cell Subdivision for Curvilinear Grids

Also called: Problem face detection, Temporary tetrahedral subdivision

## Overview
Problem Cell Subdivision is a method for volume rendering curvilinear hexahedral grids that handles non-planar quadrilateral faces by temporarily subdividing only those cells ("problem cells") that cause self-intersection or multiple ray intersections, while leaving other cells as quadrilaterals [S1]. It solves the visibility sort failure and bow-tie projection artifacts inherent in projecting distorted hexahedra directly [S1]. Unlike [Hexahedron Projection for Curvilinear Grids](1111-hexahedron-projection-for-curvilinear-grids.md), which projects all cells as quads, and [Consistent Tetrahedral Subdivision](6378-consistent-tetrahedral-subdivision.md), which subdivides all cells permanently, this method adapts the representation per-viewpoint to balance rendering quality and performance [S1].

## How it works
**Inputs:** Curvilinear hexahedral mesh (topology and vertex positions), scalar data, viewpoint $V$, transfer functions [S1].
**Outputs:** Sorted list of primitives (quadrilaterals and tetrahedra) for compositing [S1].

**Data Structures:**
*   **Face:** Each quadrilateral face $F$ is associated with two triangular subfaces $S$ and $T$, defined by a diagonal from the smallest vertex [S1]. Each subface stores:
    *   Plane equation coefficients $(A, B, C, D)$ [S1].
    *   Two cell pointers: references to the two cells sharing the face (or one if exterior) [S1].
*   **Cell:** References to its six faces [S1].
*   **Subdivision Block:** When a cell is subdivided, new tetrahedra and their internal separating faces are stored in memory blocks [S1]. Four block sizes exist: 2, 3, 5, or 6 tetrahedra, corresponding to the four possible subdivision cases based on the number of problem faces [S1]. These blocks are allocated from four large arrays, managed with lists of used and unused blocks for reuse [S1].
*   **Parent Pointer:** New tetrahedra store a pointer to the original parent cell to facilitate restoration [S1].

**Algorithm Steps:**

1.  **Preprocessing (Static):**
    *   Permanently subdivide all exterior non-planar quadrilaterals into triangles to construct an accurate BSP tree for the domain boundary [S1].
    *   Determine the diagonal for every interior quadrilateral face (from the smallest vertex) to define the two triangular subfaces $S$ and $T$ [S1].

2.  **Viewpoint Update (Dynamic):**
    *   For each cell $A$ in the grid:
        *   Examine each of its six faces $F$.
        *   Determine if $F$ is a "problem face" for viewpoint $V$ using the criteria below [S1].
        *   If any face is a problem face, mark cell $A$ as a "problem cell" [S1].

3.  **Problem Face Detection:**
    *   Let $F$ be a quadrilateral face shared by cell $A$ and adjacent cell $B$ [S1].
    *   Let $F$ be divided into triangles $S$ and $T$ by a diagonal from vertex $L$ [S1].
    *   Let $\mathbf{n}_S$ and $\mathbf{n}_T$ be the outward-pointing normals of $S$ and $T$ respectively [S1].
    *   Let $\mathbf{v}_L$ be the vector from the viewpoint $V$ to vertex $L$ ($\mathbf{v}_L = L - V$) [S1].
    *   $F$ is a problem face if and only if all three conditions are met [S1]:
        1.  $\mathbf{n}_S \cdot \mathbf{v}_L > 0$ [S1]
        2.  $\mathbf{n}_T \cdot \mathbf{v}_L < 0$ [S1]
        3.  The viewpoint $V$ and the interior of triangle $S$ lie on the same side of the plane defined by triangle $T$ [S1].

4.  **Temporary Subdivision:**
    *   If cell $A$ is a problem cell:
        *   Subdivide $A$ into tetrahedra according to the standard subdivision scheme for the identified problem faces [S1].
        *   Update the cell pointers in the face data structure: the pointers previously pointing to $A$ are revised to point to the new tetrahedra [S1].
    *   For the adjacent cell $B$ sharing the problem face $F$:
        *   Do **not** subdivide the volume of $B$ [S1].
        *   Temporarily replace the quadrilateral face $F$ of $B$ with the two triangles $S$ and $T$ for the purpose of sorting and projection from the current viewpoint [S1].
    *   If cell $B$ is also determined to be a problem cell (due to a different face), subdivide the rest of $B$ consistently into tetrahedra [S1].
    *   Cells that are not problem cells remain as quadrilaterals [S1].

5.  **Visibility Sort:**
    *   Run the BSP-XMPVO algorithm on the modified data structure (containing both quadrilaterals and tetrahedra) [S1].
    *   The BSP tree, built from the permanently subdivided exterior boundaries, guides the sort [S1]. The interior problem faces are handled by the temporary triangulation [S1].

6.  **Restoration:**
    *   When the viewpoint changes or the frame updates, problem cells that are no longer problematic are restored to their original quadrilateral state [S1].
    *   The memory blocks containing the temporary tetrahedra are returned to the unused lists for reuse [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_problem_face(face, viewpoint):
    """
    Determines if a quadrilateral face is a 'problem face' for a given viewpoint.
    face: object with attributes .triangles (list of two triangles S, T), .outward_normals (list of two vectors n_S, n_T), .diagonal_vertex_L
    viewpoint: 3D vector V
    Returns: boolean
    """
    S, T = face.triangles
    n_S, n_T = face.outward_normals
    L = face.diagonal_vertex_L
    v_L = L - viewpoint  # Vector from viewpoint to vertex L [S1]

    # Condition 1: Outward normal to S has positive dot product with vector VL [S1]
    if dot(n_S, v_L) <= 0:
        return False

    # Condition 2: Outward normal to T has negative dot product with vector VL [S1]
    if dot(n_T, v_L) >= 0:
        return False

    # Condition 3: Both V and the interior of triangle S lie on the same side of the plane of triangle T [S1]
    P_T = T.vertices[0]
    dist_V = dot(n_T, viewpoint - P_T)
    centroid_S = (S.vertices[0] + S.vertices[1] + S.vertices[2]) / 3.0
    dist_S = dot(n_T, centroid_S - P_T)

    if dist_V == 0 or dist_S == 0:
        return False  # Degenerate case: viewpoint or centroid on plane [G]

    if (dist_V > 0 and dist_S > 0) or (dist_V < 0 and dist_S < 0):
        return True

    return False

def process_viewpoint(mesh, viewpoint):
    """
    Identifies problem cells and prepares the data structure for sorting.
    """
    problem_cells = []
    for cell in mesh.cells:
        is_problem = False
        for face in cell.faces:
            if is_problem_face(face, viewpoint):
                is_problem = True
                break
        if is_problem:
            problem_cells.append(cell)

    # Apply temporary subdivisions [S1]
    for cell in problem_cells:
        subdivide_cell_temporarily(cell)

    # Handle adjacent cells sharing problem faces [S1]
    for cell in problem_cells:
        for face in cell.faces:
            if is_problem_face(face, viewpoint):
                neighbor = face.get_neighbor_cell(cell)
                if neighbor not in problem_cells:
                    # Neighbor is not a problem cell, but shares a problem face.
                    # Replace neighbor's quad face with triangles S and T for sorting/projection [S1]
                    neighbor.replace_face_with_triangles(face)
                # If neighbor IS a problem cell, it is fully subdivided consistently [S1]

    # Run BSP-XMPVO visibility sort on the modified data structure [S1]
    # sorted_primitives = bsp_xmpvo_sort(mesh.primitives)  # Not given in the sources.
    return mesh.primitives

def subdivide_cell_temporarily(cell):
    """
    Subdivides a hexahedron cell into tetrahedra based on its problem faces.
    Allocates memory from pre-defined block arrays.
    """
    # Determine subdivision case (2, 3, 5, or 6 tetrahedra) based on problem faces [S1]
    # case = determine_subdivision_case(cell)  # Not given in the sources.

    # Allocate block from appropriate array with used/unused lists [S1]
    # block = allocate_block(case)  # Not given in the sources.

    # Generate tetrahedra and internal separating faces [S1]
    # tetrahedra = generate_tetrahedra(cell, case)  # Not given in the sources.

    # Update face pointers: old cell pointers -> new tetrahedra [S1]
    for face in cell.faces:
        if face.is_interior():
            # Update pointers to point to new tetrahedra [S1]
            face.cell_pointers = [tet for tet in tetrahedra if tet.shares_face(face)]

    # Store parent pointer in new tetrahedra for restoration [S1]
    for tet in tetrahedra:
        tet.parent = cell

    # Add tetrahedra to the active primitive list [S1]
    # add_to_render_list(tetrahedra)  # Not given in the sources.
```

## Subtopics

### [View-Dependent Subdivision](6396-view-dependent-subdivision.md)
A strategy to limit computational overhead by only subdividing cells intersected by a viewing ray in more than one segment. It serves as a refinement step, balancing quality and performance by adapting mesh resolution based on view-dependent criteria.

## Operating characteristics
*   **Time Complexity:** The method requires examining all cells and faces for every new viewpoint to detect problem cells [S1]. The cost is proportional to the number of cells and faces examined per viewpoint [S1]. Sorting uses BSP-XMPVO, which is efficient for large datasets but depends on the BSP tree construction [S1].
*   **Memory Complexity:** Memory usage increases only for problem cells [S1]. Subdivided cells use blocks of 2, 3, 5, or 6 tetrahedra [S1]. The overhead is significantly lower than full tetrahedral subdivision [S1]. Full subdivision of a hexahedron into six tetrahedra requires 22 polygons and 66 vertices, whereas the problem-cell strategy only subdivides necessary cells [S1].
*   **Performance:** Reduces rasterization effort because most pixels are covered by fewer triangles compared to full subdivision [S1]. In full subdivision, most pixels in the projection of the original hexahedron are covered by at least three triangles, and some by four [S1].
*   **Strengths:** Handles non-planar faces correctly; avoids bow-tie projections; efficient for mild distortions where only a subset of cells are problematic [S1].
*   **Limitations:** Requires per-viewpoint recomputation of problem cell status. If mesh topology changes, the adjacency graph must be rebuilt [S1]. If geometry changes, face plane equations and BSP tree must be recomputed [S1]. If viewpoint moves, edge directions and problem cells must be redetermined [S1].
*   **When to use:** When rendering curvilinear grids with mild distortions where most cells project correctly as quadrilaterals, but some cause visibility issues [S1].
*   **When not to use:** When the mesh has severe distortions causing most cells to be problematic (overhead approaches full subdivision), or when topology changes frequently during interaction [S1].

## Background
The method was introduced by Comba et al. in 2000 as part of an approximate volume rendering technique for curvilinear and unstructured grids using hardware-assisted polyhedron projection [S1]. It addresses the limitations of projecting non-planar quadrilaterals directly, which can lead to self-intersections and incorrect visibility sorting [S1]. The approach builds on the BSP-XMPVO sorting algorithm [S1].

## Sources
[S1] Approximate volume rendering for curvilinear and unstructured grids by hardware-assisted polyhedron projection, https://doi.org/10.1002/(sici)1098-1098(2000)11:1<53::aid-ima6>3.0.co;2-7, fetched 2026-10-25
