# Tetrahedralization of Octree Cells

Also called: Dual Tetrahedralization, Octree Tetrahedralization

## Overview
Tetrahedralization of Octree Cells is a technique to generate a tetrahedralization of an octree to enable manifold isosurface extraction [S1]. It solves the problem of self-intersections and non-manifold vertices in adaptive octrees by creating a dual structure that ensures convexity and manifold topology [S1]. Unlike Dual Marching Tetrahedra (DMC), which can produce self-intersecting "flaps" due to non-convex primal cells, this method leverages the octree hierarchy to guarantee a watertight, manifold mesh [S1]. It builds on [Octree-based Isosurface and Geometry Extraction](15494-octree-based-isosurface-and-geometry-extraction.md) by providing a topological construction that maintains manifold properties across varying octree depths [S1].

## How it works
The method constructs a tetrahedralization of the octree space to enable table-based isosurface extraction. It operates on an adaptive octree where nodes store scalar field values or implicit function evaluators [G].

### Inputs and Outputs
- **Input:** An adaptive octree where each leaf node contains a scalar field value (or an evaluator). The octree may be generated via bottom-up pruning or surface intersection refinement [S1].
- **Output:** A manifold triangle mesh representing the isosurface (typically $f(x)=0$).

### Data Structures
- **Octree:** Standard adaptive octree structure. Nodes store scalar values. No auxiliary data structures are required beyond the octree itself and the computed dual vertices [S1].
- **Dual Vertices:** For each octree vertex, face, edge, and cell, a dual vertex is computed. Dual vertices are placed based on minimizing error functions to position surface vertices at sharp features [S1].

### Algorithm Steps
1. **Recursive Traversal:** Perform a recursive traversal of the octree to identify all "minimal edges" [S1]. A minimal edge is an edge in the octree hierarchy that is not shared by a deeper (finer) node [S1].
2. **Identify Minimal Cube:** For each minimal edge, identify the cube at the deepest depth in the octree that contains this edge [S1].
3. **Create Line Segments:** For the identified minimal edge, create two line segments: one corresponding to the octree vertices of the minimal edge, and one to its dual vertex [S1].
4. **Form Triangles:** For each pair of face-adjacent cubes surrounding the minimal edge: connect the two line segments to the vertex dual to the minimal face between these cubes. This creates two triangles for each minimal face [S1].
5. **Form Tetrahedra:** Connect each of the triangles formed in Step 4 to the vertex dual to the cube they are adjacent to. This forms four tetrahedra for each face-adjacent cube [S1].
6. **Contouring:** Contour each tetrahedron using a table-based method based on the sign configuration of the tetrahedron vertices [S1]. The table size is $2m+1$ for dimension $m$ (in 3D, this is small and easy to compute) [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_field(point):
    """Evaluates the scalar field at a given 3D point. [G]"""
    pass

def get_sign(point, isosurface_value):
    """Returns 1 if field > isosurface_value, else -1. [G]"""
    return 1 if evaluate_field(point) > isosurface_value else -1

def get_dual_vertex(entity_type, entity):
    """Computes the dual vertex position for an octree entity. [G]"""
    # Dual vertices are placed based on minimizing error functions to position
    # surface vertices at sharp features. [S1]
    pass

def find_minimal_edges(octree):
    """Finds edges in the octree hierarchy not shared by a deeper node. [S1]"""
    # Uses recursive octree traversal to identify leaves surrounding minimal edges.
    pass

def get_deepest_cube_containing_edge(octree, edge):
    """Returns the cube at the deepest depth containing the minimal edge. [S1]"""
    pass

def get_face_adjacent_cubes(cube, edge):
    """Returns the up to four cubes surrounding the minimal edge. [S1]"""
    pass

def get_common_face(cube_a, cube_b):
    """Returns the shared face between two adjacent cubes. [G]"""
    pass

def compute_simplex_case(signs):
    """Maps vertex signs to a simplex table index. [G]"""
    pass

def get_triangles_from_table(case, tet):
    """Returns triangles for the given simplex case and tetrahedron vertices. [G]"""
    pass

def tetrahedralize_octree(octree, isosurface_value):
    tetrahedra = []
    minimal_edges = find_minimal_edges(octree)
    for edge in minimal_edges:
        cube = get_deepest_cube_containing_edge(octree, edge)
        v1, v2 = edge.vertices
        seg1 = [v1, v2]
        dual_edge = get_dual_vertex('edge', edge)
        dual_cube = get_dual_vertex('cell', cube)
        seg2 = [dual_edge, dual_cube]
        adjacent_cubes = get_face_adjacent_cubes(cube, edge)
        for i in range(len(adjacent_cubes)):
            for j in range(i + 1, len(adjacent_cubes)):
                cube_a = adjacent_cubes[i]
                cube_b = adjacent_cubes[j]
                face = get_common_face(cube_a, cube_b)
                dual_face = get_dual_vertex('face', face)
                tri1 = [seg1[0], seg2[0], dual_face]
                tri2 = [seg1[1], seg2[1], dual_face]
                dual_cube_a = get_dual_vertex('cell', cube_a)
                dual_cube_b = get_dual_vertex('cell', cube_b)
                tetrahedra.append([tri1[0], tri1[1], tri1[2], dual_cube_a])
                tetrahedra.append([tri1[0], tri1[1], tri1[2], dual_cube_b])
                tetrahedra.append([tri2[0], tri2[1], tri2[2], dual_cube_a])
                tetrahedra.append([tri2[0], tri2[1], tri2[2], dual_cube_b])
    return tetrahedra

def contour_tetrahedra(tetrahedra, isosurface_value):
    triangles = []
    for tet in tetrahedra:
        signs = [get_sign(v, isosurface_value) for v in tet]
        case = compute_simplex_case(signs)
        triangles.extend(get_triangles_from_table(case, tet))
    return triangles
```

### Parameters and Edge Cases
- **Dual Vertex Placement:** Placing the central dual vertex on the isosurface is critical. If portions of the contour on the cell boundary are not connected, placing the dual vertex on the isosurface pinches the surface to a point, creating a non-manifold vertex [S1].
- **Uniform Sign Cells:** If the cell boundary does not contain the isosurface (all vertices have the same sign), placing the central dual vertex on the isosurface collapses a topological sphere to a point or creates an isolated point. The test still works in this case [S1].
- **Resolution:** The method samples the function at one higher resolution than Dual Contouring (DC) or DMC because of extra samples on edges, faces, and cells [S1].

## Operating characteristics
- **Time Complexity:** Approximately 1.5x slower than Dual Marching Tetrahedra (DMC) and 2x slower than Dual Contouring (DC) for comparable sampling densities [S1].
- **Measured Performance:**
  - **Armadillo Man (Depth 8):** 2.58s (Ours) vs 1.85s (DMC) vs 1.35s (DC) [S1].
  - **Mechanical Part (Depth 9):** 4.81s (Ours) vs 3.54s (DMC) vs 2.97s (DC) [S1].
  - **Lens (Depth 10):** 9.72s (Ours) vs 6.42s (DMC) vs 5.99s (DC) [S1].
  - **Tank (Depth 8):** Total time 8.78s (Ours) vs 5.29s (DMC) vs 3.78s (DC). Triangle count: 3.63M (Ours) vs 1.16M (DMC) vs 727k (DC) [S1].
- **Strengths:**
  - Guarantees manifold topology, avoiding self-intersections ("flaps") common in DMC [S1].
  - Can recover sharp features and details smaller than grid resolution by forming a piecewise linear approximation [S1].
  - Extends easily to higher dimensions with a simple simplex table ($2m+1$ entries) compared to the complex $2^m$ table of Marching Cubes [S1].
- **Limitations:**
  - Generates more triangles than DC, though triangulation improvements can reduce this [S1].
  - Requires careful placement of dual vertices to avoid non-manifold artifacts [S1].

## Background
The method was introduced in "Isosurfaces Over Simplicial Partitions of Multiresolution Grids" [S1]. It addresses the limitations of Marching Cubes (MC) and Dual Marching Tetrahedra (DMC) in adaptive settings [S1]. While MC uses a complex table with $2^m$ entries for dimension $m$, this method uses a simplex table of size $2m+1$, which is easier to compute [S1]. It extends to higher dimensions, making it useful for time-dependent simulations, surface reconstruction of moving objects, or robotics path planning [S1]. The octree generation can be bottom-up (pruning uniform cells) or surface-intersection based [S1].

## Sources
[S1] Isosurfaces Over Simplicial Partitions of Multiresolution Grids, http://faculty.cs.tamu.edu/schaefer/research/iso_simplicial.pdf, fetched 2026-10-29
