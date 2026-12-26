# Problem Cell Subdivision for Curvilinear Grids
Also called: Problem face detection, Temporary tetrahedral subdivision

## Overview
Problem Cell Subdivision is a method for rendering curvilinear hexahedral grids by temporarily subdividing only those cells that cause visibility sort failures due to non-planar faces [S1]. It solves the problem of self-intersecting or multi-segment ray intersections in distorted meshes by identifying "problem cells" and converting them into tetrahedra, while leaving the rest of the mesh as quadrilaterals [S1]. Unlike [Consistent Tetrahedral Subdivision](6378-consistent-tetrahedral-subdivision.md), which subdivides all cells, this approach minimizes rasterization overhead by avoiding the conversion of non-problematic cells, which would otherwise increase polygon counts and pixel coverage significantly [S1].

## How it works
**Inputs:** Curvilinear hexahedral mesh (topology and geometry), viewing position $V$, scalar data [S1].
**Outputs:** Sorted list of cells (hexahedra and tetrahedra) for compositing [S1].

**Data Structures:**
1.  **Face Structure:** Each quadrilateral face $F$ is associated with two triangular subfaces $S$ and $T$, defined by a diagonal from a specific vertex (typically the "smallest" vertex) [S1].
    *   Each subface stores plane equation coefficients $(A, B, C, D)$ and two cell pointers to the sharing cells (or one pointer if exterior) [S1].
2.  **Subdivision Blocks:** New tetrahedra and internal separating faces are stored in memory blocks [S1].
    *   Block sizes are 2, 3, 5, or 6 tetrahedra, corresponding to the four subdivision cases based on the number of problem faces [S1].
    *   Allocated in four large arrays with lists of used and unused blocks for reuse [S1].
3.  **Parent Pointers:** New tetrahedra store a pointer to the original cell they subdivide, enabling restoration to the original state [S1].

**Algorithm Steps:**

1.  **Preprocessing:** Exterior nonplanar quadrilaterals are permanently subdivided into triangles for BSP tree construction [S1]. Determine the two triangular subfaces for every interior quadrilateral face based on mesh topology [S1].
2.  **Viewpoint Update:** For each cell $A$ and viewpoint $V$, examine each quadrilateral face $F$ [S1]. Determine if $F$ is a problem face using the geometric test below [S1]. If any face is a problem face, mark $A$ as a problem cell [S1].
3.  **Problem Face Test:** Let face $F$ be divided into triangles $S$ and $T$ by a diagonal from vertex $L$ [S1]. Let $\mathbf{n}_S$ and $\mathbf{n}_T$ be the outward normals of $S$ and $T$ respectively [S1]. Let $\mathbf{v}_L$ be the vector from the viewpoint $V$ to vertex $L$ [S1]. Face $F$ is a problem face if and only if all three conditions are met [S1]: (1) $\mathbf{n}_S \cdot \mathbf{v}_L > 0$, (2) $\mathbf{n}_T \cdot \mathbf{v}_L < 0$, (3) $V$ and the interior of triangle $S$ lie on the same side of the plane defined by triangle $T$ [S1].
4.  **Temporary Subdivision:** If cell $A$ is a problem cell, subdivide $A$ into tetrahedra according to the identified problem faces [S1]. Allocate a block from the appropriate size array [S1]. Update the cell pointers in the face structures to point to the new tetrahedra [S1]. For the adjacent cell $B$ sharing the problem face $F$, do not subdivide $B$'s volume unless $B$ is also a problem cell due to a different face [S1]. Instead, temporarily replace the quadrilateral face $F$ of $B$ with the two triangles $S$ and $T$ for sorting and projection [S1]. If a cell was a problem cell in the previous frame but is no longer, restore it to its original state and return its subdivision block to the unused list [S1].
5.  **Sorting:** Run the BSP-XMPVO visibility sort on the modified data structure [S1]. The sort lists the cells in the correct order for compositing [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_problem_face(subface_S, subface_T, viewpoint_V, vertex_L):
    """Checks if a quadrilateral face, split into S and T by diagonal from L,
    is a problem face for viewpoint V [S1]."""
    vec_VL = vertex_L - viewpoint_V
    if dot(subface_S.outward_normal, vec_VL) <= 0:
        return False
    if dot(subface_T.outward_normal, vec_VL) >= 0:
        return False
    # Condition 3: V and interior of S lie on same side of plane of T
    dist_V = dot(subface_T.outward_normal, viewpoint_V - subface_T.point_on_plane)
    dist_S = dot(subface_T.outward_normal, subface_S.centroid - subface_T.point_on_plane)
    return (dist_V > 0 and dist_S > 0) or (dist_V < 0 and dist_S < 0)

def process_viewpoint(mesh, viewpoint_V, previous_problem_cells, unused_lists):
    """Identifies problem cells and prepares data structure for sorting [S1]."""
    current_problem_cells = set()
    for cell in mesh.cells:
        is_problem = False
        for face in cell.faces:
            if is_problem_face(face.subface_S, face.subface_T, viewpoint_V, face.diagonal_vertex_L):
                is_problem = True
                break
        if is_problem:
            current_problem_cells.add(cell)

    for cell in current_problem_cells:
        # [G] Step not given in sources: subdivide cell A into tetrahedra based on identified problem faces
        tetrahedra = []  # [G] Standard tetrahedral decomposition logic
        block_size = len(tetrahedra)
        if unused_lists[block_size]:
            block = unused_lists[block_size].pop()
        else:
            block = allocate_new_block(block_size)  # [G] Fallback allocation
        cell.block = block
        cell.is_subdivided = True
        for face in cell.faces:
            face.cell_pointers = tetrahedra[:2]  # [G] Revised to point to new tetrahedra
        for neighbor in cell.neighbors:
            if neighbor not in current_problem_cells:
                shared_face = None
                for f in cell.faces:
                    if f.other_cell == neighbor:
                        shared_face = f
                        break
                if shared_face and is_problem_face(shared_face.subface_S, shared_face.subface_T, viewpoint_V, shared_face.diagonal_vertex_L):
                    neighbor.temp_faces = [shared_face.subface_S, shared_face.subface_T]

    for cell in previous_problem_cells:
        if cell not in current_problem_cells:
            unused_lists[cell.block_size].append(cell.block)
            for face in cell.faces:
                face.cell_pointers = [cell, face.other_cell]  # [G] Revert pointers to original cells
            cell.is_subdivided = False

    # [G] BSP-XMPVO visibility sort from Comba et al. (1999) [S1]
    sorted_cells = bsp_xmpvo_sort(mesh.cells)
    return sorted_cells, current_problem_cells

def allocate_new_block(size):
    """[G] Allocates a new memory block when unused lists are exhausted."""
    return [None] * size

def bsp_xmpvo_sort(cells):
    """[G] Standard BSP tree traversal and depth-sorted projection not detailed in sources."""
    return sorted(cells, key=lambda c: c.depth)  # [G] Placeholder for actual sort logic
```

## Subtopics

### [View-Dependent Subdivision](6396-view-dependent-subdivision.md)
A strategy to limit computational overhead by only subdividing cells intersected by a viewing ray in more than one segment, adapting mesh resolution based on view-dependent criteria such as screen-space error or depth to balance rendering quality and performance.

## Operating characteristics
**Time Complexity:**
- Preprocessing depends on mesh topology and requires permanent subdivision of exterior nonplanar quadrilaterals into triangles [S1].
- Per-frame cost is proportional to the number of cells, as every cell must be examined to check for problem faces [S1].
- Sorting uses the BSP-XMPVO algorithm [S1].

**Memory Complexity:**
- Additional memory is required for subdivision blocks [S1].
- Blocks are allocated in four arrays (sizes 2, 3, 5, 6 tetrahedra) and reused via used/unused lists [S1].
- Memory locality is improved by storing new tetrahedra and their separating faces in the same block [S1].

**Performance and Trade-offs:**
- **Advantage:** Significantly reduces rasterization overhead compared to full tetrahedral subdivision [S1]. Subdividing a hexahedron into six tetrahedra requires 22 polygons and 66 vertices, covering most pixels with at least three triangles, whereas problem-cell subdivision only affects necessary cells [S1].
- **Limitation:** Requires recomputing face plane equations and the BSP tree when mesh geometry changes, and rebuilding the adjacency graph when topology changes [S1].

## Background
The method is described in a 2000 paper on approximate volume rendering for curvilinear and unstructured grids using hardware-assisted polyhedron projection [S1]. It addresses the limitations of projecting non-planar quadrilaterals directly, which can lead to self-intersections and incorrect visibility sorting [S1]. The approach builds on the BSP-XMPVO sorting algorithm of Comba et al. (1999) [S1]. It is designed to handle Lagrangian meshes that may deform or remesh during simulations [S1].

## Sources
[S1] Approximate volume rendering for curvilinear and unstructured grids by hardware-assisted polyhedron projection, https://doi.org/10.1002/(sici)1098-1098(2000)11:1<53::aid-ima6>3.0.co;2-7, fetched 2026-10-25
