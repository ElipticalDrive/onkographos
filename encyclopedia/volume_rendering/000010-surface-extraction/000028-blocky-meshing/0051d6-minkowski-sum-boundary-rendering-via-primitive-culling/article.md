# Minkowski Sum Boundary Rendering via Primitive Culling

Also called: GPU-based Minkowski Sum Boundary Rendering via Primitive Culling, Minkowski Sum Rendering, Surface Primitive Culling

## Overview
This method renders the outer boundary of the Minkowski sum of two 2-manifold triangular meshes, $A$ and $B$, by generating a superset of surface primitives (triangles and quadrilaterals) and culling invalid ones using geometric propositions, without computing a complete boundary representation (B-rep) [S1]. It differs from B-rep based algorithms by avoiding complex 3D Boolean operations and high combinatorial complexity, instead leveraging GPU rasterization and parallel culling to generate the volumetric representation [S1]. It builds on [Blocky meshing](31-blocky-meshing.md) by providing a geometric culling mechanism for Minkowski sum boundaries [S1].

## How it works
**Inputs:** Two input polyhedra $A$ and $B$, defined as 2-manifold triangular meshes [S1]. Let $F_A = \{f_A\}$ and $F_B = \{f_B\}$ be the boundary triangle sets, $E_A = \{e_A\}$ and $E_B = \{e_B\}$ be the edge sets, and $V_A = \{v_A\}$ and $V_B = \{v_B\}$ be the vertex sets of $A$ and $B$ respectively [S1].

**Outputs:** A Vertex Buffer Object (VBO) containing only valid surface primitives and their computed normals, ready for OpenGL rendering [S1].

**Data Structures:**
1.  **Flag Array:** One entry per generated surface primitive [S1].
    *   `0`: Invalid (culled) [S1].
    *   `1`: Valid triangle primitive [S1].
    *   `1` or `-1`: Valid quadrilateral primitive (`1` if normal is $e_A \times e_B$, `-1` if normal is $-e_A \times e_B$) [S1].
2.  **Vertex Memory Layout:** For coalesced global memory access, vertices are stored in a Structure of Arrays (SoA) format: all x-coordinates first, then all y-coordinates, then all z-coordinates ($x_1 \dots x_n, y_1 \dots y_n, z_1 \dots z_n$) [S1].

**Definitions:**
*   **Valid Surface Primitive:** A primitive is valid if its intersection with the Minkowski sum boundary has a non-zero area [S1]. Primitives sharing only an edge or vertex with the boundary are invalid (area zero) [S1].
*   **Concave Edge/Vertex:** An edge or vertex is concave if the interior angle is greater than 180 degrees [G]. Implementation typically involves checking the dot product of the edge direction with the cross product of incident face normals, or checking if the vertex lies inside the convex hull of its neighbors [G].

**Numbered Steps:**

1.  **Generate Triangle Primitives:** For each triangle $f_A \in F_A$ and each vertex $v_B \in V_B$, compute the triangle primitive $f_A \oplus v_B$ [S1]. The vertices of this primitive are $\{v_A + v_B \mid v_A \in f_A\}$ [S1].
2.  **Generate Quadrilateral Primitives:** For each edge $e_A \in E_A$ and each edge $e_B \in E_B$, compute the quadrilateral primitive $e_A \oplus e_B$ [S1]. The vertices are $\{u_A + u_B, u_A + v_B, v_A + u_B, v_A + v_B\}$ where $e_A = (u_A, v_A)$ and $e_B = (u_B, v_B)$ [S1].
3.  **Parallel Culling Test:** For each generated primitive, determine validity using the following propositions [S1]. Perform this in parallel on the GPU [S1].
    *   **Proposition 1 (Triangle Culling):** Given $f_A \in F_A$ with outward normal $n_A$, and $e_i$ the $i$-th incident edge of $f_A$ pointing away from $v_B$ [S1]. If $f_A \oplus v_B$ is valid, then $n_A \cdot e_i \le 0$ for all $e_i$ [S1]. If $n_A \cdot e_i > 0$ for any $e_i$, the primitive is invalid [S1].
    *   **Proposition 2 (Quadrilateral Culling):** Given $e_A \in E_A$ with incident triangles $f_0, f_1$ and edges $e_0, e_1$ pointing away from $e_A$; and $e_B \in E_B$ with incident triangles $f_2, f_3$ and edges $e_2, e_3$ pointing away from $e_B$ [S1]. If $e_A \oplus e_B$ is valid, then either $(e_A \times e_B) \cdot e_i \le 0$ for all $i \in \{0,1,2,3\}$ OR $(e_A \times e_B) \cdot e_i \ge 0$ for all $i \in \{0,1,2,3\}$ [S1]. If the signs of $(e_A \times e_B) \cdot e_i$ differ among the four edges, the primitive is invalid [S1].
    *   **Proposition 3 (Quadrilateral Culling):** If either $e_A$ or $e_B$ is a concave edge, then $e_A \oplus e_B$ cannot be a valid quadrilateral primitive [S1].
    *   **Proposition 4 (Triangle Culling):** If $v_B$ is a concave vertex, then $f_A \oplus v_B$ cannot be a valid triangle primitive [S1].
4.  **Compute Normals:** For remaining valid primitives, compute the surface normal to enable back-face culling during rendering [S1].
    *   For triangle $f_A \oplus v_B$, the normal is $n_A$ (outward normal of $f_A$) [S1].
    *   For quadrilateral $e_A \oplus e_B$, the normal is $e_A \times e_B$ if $(e_A \times e_B) \cdot e_i \le 0$ for all $e_i$, otherwise $-e_A \times e_B$ [S1].
5.  **Write Output:** Write primitives with non-zero flags and their computed normals to a Vertex Buffer Object (VBO) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def minkowski_sum_boundary_rendering(mesh_A, mesh_B):
    """
    Renders the boundary of the Minkowski sum of two triangular meshes.
    mesh_A, mesh_B: Objects containing vertices, triangles, and edges.
    Returns: List of valid primitives with normals.
    """
    valid_primitives = []
    
    # [G] Standard geometric predicates for concavity checks (not detailed in sources)
    def is_vertex_concave(v, mesh):
        # Returns True if the vertex interior angle > 180 degrees [G]
        pass

    def is_edge_concave(e, mesh):
        # Returns True if the dihedral angle > 180 degrees [G]
        pass

    def edge_vector_away_from(edge, target_vertex):
        # Returns the edge vector oriented away from the target vertex [G]
        v1, v2 = edge.vertices
        if dot(v1 - target_vertex, v1 - target_vertex) < dot(v2 - target_vertex, v2 - target_vertex):
            return v2 - v1
        return v1 - v2

    def incident_edges_away_from_edge(edge, mesh):
        # Returns the two edges from adjacent faces pointing away from the given edge [G]
        f0, f1 = edge.incident_faces
        # Collect edges from f0 and f1 that are not the given edge
        other_edges = []
        for f in [f0, f1]:
            for e in f.edges:
                if e != edge:
                    other_edges.append(e)
        return other_edges

    # 1. Generate and cull triangle primitives: f_A + v_B
    for f_A in mesh_A.triangles:
        n_A = f_A.normal
        for v_B in mesh_B.vertices:
            # Prop 4: Check if v_B is concave
            if is_vertex_concave(v_B, mesh_B):
                continue
            
            # Prop 1: Check n_A . e_i <= 0 for all edges e_i of f_A pointing away from v_B
            valid = True
            for e in f_A.edges:
                e_vec = edge_vector_away_from(e, v_B)
                if dot(n_A, e_vec) > 0:
                    valid = False
                    break
            if valid:
                verts = [v_A + v_B for v_A in f_A.vertices]
                valid_primitives.append({'type': 'triangle', 'verts': verts, 'normal': n_A, 'flag': 1})

    # 2. Generate and cull quadrilateral primitives: e_A + e_B
    for e_A in mesh_A.edges:
        # Prop 3: Check if e_A is concave
        if is_edge_concave(e_A, mesh_A):
            continue
        for e_B in mesh_B.edges:
            # Prop 3: Check if e_B is concave
            if is_edge_concave(e_B, mesh_B):
                continue
                
            cross_prod = cross(e_A.vector, e_B.vector)
            # Prop 2: Get incident edges pointing away from e_A and e_B
            e_inc_A = incident_edges_away_from_edge(e_A, mesh_A)
            e_inc_B = incident_edges_away_from_edge(e_B, mesh_B)
            all_e = e_inc_A + e_inc_B
            
            # Prop 2: Check sign consistency of (e_A x e_B) . e_i
            signs = []
            for e in all_e:
                proj = dot(cross_prod, e.vector)
                if proj > 0:
                    signs.append(1)
                elif proj < 0:
                    signs.append(-1)
            if len(set(signs)) > 1:
                continue # Prop 2 violated: signs differ
            
            # Determine normal and flag based on Prop 2 condition
            if all(dot(cross_prod, e.vector) <= 0 for e in all_e):
                normal = cross_prod
                flag = 1
            else:
                normal = -cross_prod
                flag = -1
                
            u_A, v_A = e_A.vertices
            u_B, v_B = e_B.vertices
            verts = [u_A+u_B, u_A+v_B, v_A+u_B, v_A+v_B]
            valid_primitives.append({'type': 'quad', 'verts': verts, 'normal': normal, 'flag': flag})
            
    return valid_primitives
```

## Subtopics

### [GPU-based Voxelization of 3D Minkowski Sum](14572-gpu-based-voxelization-of-3d-minkowski-sum.md)
This method computes the solid and surface voxelization of the Minkowski sum of two arbitrary polyhedra directly on the GPU, bypassing the construction of a complete boundary representation (B-rep). It differs from B-rep based algorithms by avoiding complex 3D Boolean operations and high combinatorial complexity, instead leveraging GPU rasterization and depth testing to generate the volumetric representation. It builds on [Minkowski Sum Boundary Rendering via Primitive Culling](14570-minkowski-sum-boundary-rendering-via-primitive-culling.md) by extending the primitive culling concept to a full volumetric voxelization pipeline.

## Operating characteristics
**Time Complexity:** Not given in the sources [S1].

**Memory Complexity:** Memory layout optimized for coalesced access: vertices stored in Structure of Arrays format ($x_1 \dots x_n, y_1 \dots y_n, z_1 \dots z_n$) [S1]. Block shared memory holds 16 triangles and 16 vertices (or 32 edges) [S1]. Asymptotic memory complexity not given in the sources.

**Performance:** On a Quadro FX 5800 GPU (30 multiprocessors, compute capacity 1.3), the CUDA implementation achieves a 25-30x speedup over a sequential CPU implementation on a Pentium 4 at 3 GHz [S1]. Using coalesced global memory and shared memory provides an additional 3x speedup over an unoptimized GPU version [S1].

**Culling Efficiency:** For models with 500 triangles each, 1.82% of triangle primitives and 0.46% of quadrilateral primitives remain after culling [S1]. For models with 12,396 triangles each, 2.16% of triangles and 0.59% of quads remain [S1].

**Strengths:** Avoids complex B-rep construction; highly parallelizable; efficient culling reduces the number of primitives to render significantly [S1].

**Limitations:** The culling propositions provide necessary but not sufficient conditions for validity [S1]. Some invalid primitives (those hidden inside the boundary) may remain after culling, requiring a subsequent step (like 3D flood fill) if a complete solid voxelization is needed [S1].

## Background
The method was introduced in the paper "A GPU-based voxelization approach to 3D Minkowski sum computation" [S1]. It is designed for applications such as motion planning, penetration depth computation, and polyhedron interpolation/morphing [S1]. The algorithm leverages the fact that the boundary of the Minkowski sum of two convex polyhedra consists of triangles and quadrilaterals derived from the faces and edges of the input polyhedra [S1].

## Sources
[S1] A GPU-based voxelization approach to 3D Minkowski sum computation, https://doi.org/10.1145/1839778.1839783, fetched 2026-11-05
