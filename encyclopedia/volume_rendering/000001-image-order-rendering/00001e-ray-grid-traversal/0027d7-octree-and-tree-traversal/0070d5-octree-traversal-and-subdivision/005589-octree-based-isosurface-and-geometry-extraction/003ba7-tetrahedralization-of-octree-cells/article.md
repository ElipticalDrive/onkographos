# Tetrahedralization of Octree Cells

Also called: Dual Tetrahedralization, Octree Tetrahedralization

## Overview
Tetrahedralization of Octree Cells is a method for extracting manifold isosurfaces from adaptive octrees by constructing a dual tetrahedral mesh [S1]. It solves the problem of self-intersections and non-manifold vertices inherent in other dual-based approaches on adaptive grids by leveraging the convexity of the primal octree cells [S1]. Unlike Dual Marching Tetrahedra (DMC), which can produce self-intersecting "flaps" due to non-convex dual structures, this method guarantees a manifold topology [S1]. Compared to Dual Contouring (DC), it samples the function at a higher effective resolution by utilizing edge, face, and cell centers, though at the cost of increased computation time [S1].

## How it works
The method constructs a dual mesh where vertices are associated with octree primitives: edges ($v_{edge}$), faces ($v_{face}$), and cells ($v_{cell}$) [S1]. These dual vertices are placed on or near the isosurface [S1]. The core mechanism involves identifying minimal edges in the octree, creating line segments between primal octree vertices and their dual counterparts, and connecting these to form tetrahedra [S1]. Each tetrahedron is then contoured using a table-based method [S1].

### Inputs and Outputs
*   **Input:** An adaptive octree where leaf cells contain scalar field values $f(\mathbf{v})$ at vertices [S1]. An isovalue $iso$ is used to define signed distances $s = f(\mathbf{v}) - iso$ [S1].
*   **Output:** A manifold triangular mesh representing the isosurface [S1].

### Data Structures
*   **Octree:** Standard adaptive octree structure [S1].
*   **Dual Vertices:**
    *   $v_{edge}$: Associated with octree edges [S1].
    *   $v_{face}$: Associated with octree faces [S1].
    *   $v_{cell}$: Associated with octree cells (central dual vertex) [S1].
*   **Auxiliary Data:** None required beyond the octree itself and the dual vertices [S1].

### Algorithm Steps

1.  **Recursive Traversal and Minimal Edge Identification:**
    Perform a recursive octree traversal to find leaves surrounding a minimal edge [S1]. Identify the cube at the deepest depth containing the minimal edge of the tree [S1]. Among the up to four cubes surrounding a minimal edge, the one at the deepest depth is selected [S1].

2.  **Line Segment Creation:**
    For the identified minimal edge, create two line segments: one corresponding to the octree vertices of the minimal edge, and one to its dual vertex [S1].

3.  **Triangle Construction:**
    For each pair of face-adjacent cubes surrounding the minimal edge, connect the two line segments to the vertex dual to the minimal face between these cubes [S1]. This creates two triangles for each minimal face [S1].

4.  **Tetrahedron Formation:**
    Connect each of these triangles to the vertex dual to the cube they are adjacent to [S1]. This forms four tetrahedra for each face-adjacent cube [S1].

5.  **Contouring:**
    Contour each tetrahedron using a table-based method based on the sign configuration of the tetrahedron vertices [S1]. The method uses a simplex table which is easy to compute and has size $2m+1$ for dimension $m$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tetrahedralize_octree(octree, isovalue):
    """
    Extracts isosurface from octree using tetrahedralization.
    
    Args:
        octree: Root node of the adaptive octree.
        isovalue: Scalar value for the isosurface.
        
    Returns:
        List of triangles forming the manifold mesh.
    """
    triangles = []
    
    # Iterate through all minimal edges in the octree structure
    for minimal_edge in octree.get_all_minimal_edges():
        # Step 1: Identify the deepest cube containing this minimal edge
        deepest_cube = find_deepest_cube_containing_edge(octree, minimal_edge)
        
        # Step 2: Create line segments
        # Segment 1: Octree vertices of the minimal edge
        p1, p2 = minimal_edge.vertices
        
        # Segment 2: Dual vertex of the edge to the dual vertex of the cube
        v_edge = compute_dual_vertex_edge(minimal_edge)
        v_cell = compute_dual_vertex_cell(deepest_cube)
        
        # Step 3 & 4: Form Tetrahedra
        # Find face-adjacent cubes surrounding the minimal edge
        face_adjacent_cubes = get_face_adjacent_cubes(deepest_cube, minimal_edge)
        
        for i in range(len(face_adjacent_cubes)):
            cube_a = face_adjacent_cubes[i]
            cube_b = face_adjacent_cubes[(i + 1) % len(face_adjacent_cubes)]
            
            # Identify the minimal face between these pairs of cubes
            shared_face = get_shared_face(cube_a, cube_b)
            v_face = compute_dual_vertex_face(shared_face)
            
            # Create two triangles for the minimal face
            # Triangle 1: p1, v_edge, v_face
            tri1 = [p1, v_edge, v_face]
            # Triangle 2: p2, v_edge, v_face
            tri2 = [p2, v_edge, v_face]
            
            # Connect each triangle to the vertex dual to the cube
            # Tetrahedron 1: p1, v_edge, v_face, v_cell_a
            tet1 = [p1, v_edge, v_face, compute_dual_vertex_cell(cube_a)]
            # Tetrahedron 2: p2, v_edge, v_face, v_cell_a
            tet2 = [p2, v_edge, v_face, compute_dual_vertex_cell(cube_a)]
            # Tetrahedron 3: p1, v_edge, v_face, v_cell_b
            tet3 = [p1, v_edge, v_face, compute_dual_vertex_cell(cube_b)]
            # Tetrahedron 4: p2, v_edge, v_face, v_cell_b
            tet4 = [p2, v_edge, v_face, compute_dual_vertex_cell(cube_b)]
            
            # Step 5: Contour each tetrahedron
            triangles.extend(contour_tetrahedron(tet1, isovalue))
            triangles.extend(contour_tetrahedron(tet2, isovalue))
            triangles.extend(contour_tetrahedron(tet3, isovalue))
            triangles.extend(contour_tetrahedron(tet4, isovalue))
            
    return triangles

def find_deepest_cube_containing_edge(octree, edge):
    """Finds the cube at the deepest depth containing the minimal edge."""
    # Traverse down the octree from the root, checking which child cubes contain the edge.
    # Return the leaf cube at the maximum depth.
    current = octree
    while current.has_children():
        children = current.get_children()
        containing = [c for c in children if edge.is_inside(c.bbox)]
        if len(containing) == 1:
            current = containing[0]
        else:
            break
    return current

def compute_dual_vertex_edge(edge):
    """Computes the dual vertex for an edge [G]."""
    # Standard practice places this vertex on the isosurface via bisection or linear interpolation if the edge crosses.
    # If the edge does not cross, it may be placed at the edge center or handled via sign check.
    return edge.center()

def compute_dual_vertex_face(face):
    """Computes the dual vertex for a face [G]."""
    return face.center()

def compute_dual_vertex_cell(cube):
    """Computes the central dual vertex for a cube [G]."""
    return cube.center()

def get_face_adjacent_cubes(cube, edge):
    """Returns the list of face-adjacent cubes surrounding the minimal edge."""
    # Returns up to four cubes sharing the edge, filtered for face adjacency.
    return cube.get_adjacent_cubes_sharing_edge(edge)

def get_shared_face(cube_a, cube_b):
    """Returns the face shared between two adjacent cubes."""
    return cube_a.get_shared_face_with(cube_b)

def contour_tetrahedron(tet, isovalue):
    """
    Contours a tetrahedron using a simplex table based on sign configuration.
    
    Args:
        tet: List of 4 vertices [v0, v1, v2, v3].
        isovalue: The isovalue.
        
    Returns:
        List of triangles.
    """
    # Calculate signs
    signs = []
    for v in tet:
        val = evaluate_scalar_field(v, isovalue)
        signs.append(1 if val > 0 else 0)
        
    # Map signs to simplex table entry
    case_index = signs_to_index(signs)
    triangles = simplex_table_lookup(case_index)
    
    # Interpolate vertices on edges where signs differ
    final_triangles = []
    for tri in triangles:
        new_tri = []
        for edge_idx in tri:
            v1 = tet[edge_idx[0]]
            v2 = tet[edge_idx[1]]
            s1 = evaluate_scalar_field(v1, isovalue)
            s2 = evaluate_scalar_field(v2, isovalue)
            
            if (s1 < 0) != (s2 < 0):
                # Linear interpolation
                t = s1 / (s1 - s2)
                intersection = v1 + t * (v2 - v1)
                new_tri.append(intersection)
        final_triangles.append(new_tri)
        
    return final_triangles

def evaluate_scalar_field(vertex, isovalue):
    """Evaluates f(v) - iso for a given vertex."""
    # Assumes scalar field evaluation is available via octree lookup or function call.
    return vertex.scalar_value - isovalue

def signs_to_index(signs):
    """Converts sign list [s0, s1, s2, s3] to integer index 0-15."""
    return signs[0] * 8 + signs[1] * 4 + signs[2] * 2 + signs[3] * 1

def simplex_table_lookup(case_index):
    """Returns list of edge pairs to connect for a given sign configuration."""
    # Standard simplex contouring table for tetrahedra (16 cases)
    table = {
        0: [], 1: [[0,1]], 2: [[0,2]], 3: [[0,2],[1,2]], 4: [[0,3]], 5: [[0,3],[1,3]],
        6: [[0,3],[1,3],[2,3]], 7: [[0,3],[1,3],[2,3]], 8: [[1,2]], 9: [[1,2],[0,1]],
        10: [[1,2],[0,2]], 11: [[0,1],[0,2]], 12: [[1,3]], 13: [[1,3],[0,1]],
        14: [[1,3],[0,1],[0,3]], 15: [[0,1],[0,3],[1,3]]
    }
    return table.get(case_index, [])
```

### Parameters and Edge Cases
*   **Dual Vertex Placement:** Placing the central dual vertex ($v_{cell}$) on the isosurface is critical [S1]. If portions of the contour on the cell boundary are not connected, placing the vertex on the isosurface pinches the surface to a point, creating a non-manifold vertex [S1].
*   **Same Sign Vertices:** If the cell boundary does not contain the isosurface (all vertices have the same sign), placing the central dual vertex on the isosurface collapses a topological sphere to a point or creates an isolated point [S1]. The test still works in this case [S1].
*   **Resolution:** The method samples the function at one higher resolution than DC or DMC due to extra samples on edges, faces, and cells [S1].

## Operating characteristics
*   **Time Complexity:** The method is approximately 1.5x slower than Dual Marching Cubes (DMC) and 2x slower than Dual Contouring (DC) for comparable sampling densities [S1].
*   **Measured Performance:**
    *   **Armadillo Man (Depth 8):** Ours 2.58s, DMC 1.85s, DC 1.35s [S1].
    *   **Mechanical Part (Depth 9):** Ours 4.81s, DMC 3.54s, DC 2.97s [S1].
    *   **Lens (Depth 10):** Ours 9.72s, DMC 6.42s, DC 5.99s [S1].
    *   **Tank (Depth 8):** Total Time 8.78s, Triangles 3.63M. DMC Total Time 5.29s, Triangles 1.16M. DC Total Time 3.78s, Triangles 727k [S1].
*   **Strengths:**
    *   Guarantees manifold topology and avoids self-intersections (flaps) common in DMC [S1].
    *   Recovers sharp features and details smaller than grid resolution by forming a piecewise linear approximation [S1].
    *   Detects small details (e.g., tank antenna) even at lower octree depths compared to DC [S1].
*   **Limitations:**
    *   Slower execution time than DC and DMC [S1].
    *   Generates more triangles than DC, though triangulation improvements can reduce this count [S1].
*   **When to Use:** When manifold topology is required and self-intersections from DMC are unacceptable, and higher resolution sampling is beneficial despite the performance cost [S1].
*   **When Not to Use:** When maximum performance is critical and non-manifold artifacts are tolerable (use DC or DMC) [S1].

## Background
The method was introduced in "Isosurfaces Over Simplicial Partitions of Multiresolution Grids" [S1]. It extends the concept of marching tetrahedra to adaptive octrees [S1]. Unlike Marching Cubes (MC), which uses a complex table with $2^m$ entries for dimension $m$, this method uses a simplex table that is easy to compute and has size $2m+1$ [S1]. The construction and proofs of correctness are inductive, allowing the algorithm to be applied to higher dimensions, which is useful for time-dependent simulations, surface reconstruction of moving objects, or robotics path planning [S1].

## Sources
[S1] Isosurfaces Over Simplicial Partitions of Multiresolution Grids, http://faculty.cs.tamu.edu/schaefer/research/iso_simplicial.pdf, fetched 2026-10-29
