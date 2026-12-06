# Mesh Quality Maintenance via Edge Collapse/Split

Also called: Dynamic Triangulation, Twinned Meshes Mechanical Update

## Overview
This method maintains mesh quality during dynamic simulation by dynamically modifying topology via edge collapse and split operations based on edge lengths, preventing excessive stretching or compression of triangular elements [S1]. It differs from mechanical criteria-based approaches by using geometric edge length checks for faster computation [S1].

## How it works
**Inputs and Outputs:**
*   Input: Current mesh vertex positions $x$, previous vertex positions $x_{t-1}$, desired rest edge length $\hat{e}$, stretching threshold multiplier $e_{max}$, compression threshold multiplier $e_{min}$, and oscillation guard $\epsilon_e$ [S1].
*   Output: Modified mesh topology and vertex positions ready for the next integration step [S1].

**Data Structures:**
*   Mesh: Set of vertices $V$ and triangles $T$. Each triangle $j$ has vertices $v_1, v_2, v_3$.
*   Edge List: Set of unique edges $E$. Each edge $e$ connects two vertices.
*   Flags: Boolean flag `modifiable_next_step` for each edge, initialized to `true` [S1].

**Formulas:**
*   Rest shape: Equilateral triangle with edge length $\hat{e}$ [S1].
*   Stiffness matrix $K$: Precomputed for the equilateral triangle element [S1].
*   Rest position vector $x_0$: Vertices of the equilateral triangle [S1].
*   Rotation matrix $R_j$: Aligns the local element $j$ with the global coordinate system [S1].
*   Force on element $j$: $f_j(x) = R_j K (R_j^T x - x_0)$ [S1].
*   Stretching condition: Split if $|e| > e_{max} \times \hat{e}$ AND $|e_t| - |e_{t-1}| > \epsilon_e \times \hat{e}$ [S1].
*   Compression condition: Collapse if $|e| < e_{min} \times \hat{e}$ AND $|e_t| - |e_{t-1}| < -\epsilon_e \times \hat{e}$ [S1].

**Parameters:**
*   $e_{max}$: Maximal edge stretching threshold multiplier. Typical value: 1.2 to 2.0 [S1].
*   $e_{min}$: Maximal edge compression threshold multiplier. Typical value: 0.6 to 1.0 [S1].
*   $\epsilon_e$: Threshold for change in edge length to prevent oscillation [S1].
*   $\hat{e}$: Desired mechanical edge length (rest shape size) [S1].

**Steps:**
1.  Initialize all edge flags `modifiable_next_step` to `true` [S1].
2.  Loop through all edges $e$ in the mesh [S1].
3.  Calculate current edge length $|e_t|$ and previous edge length $|e_{t-1}|$ [S1].
4.  Check if stretching condition is met: $|e_t| > e_{max} \times \hat{e}$ AND $|e_t| - |e_{t-1}| > \epsilon_e \times \hat{e}$ [S1].
    *   If true, perform Edge Split on $e$ [S1].
    *   Flag all edges modified by the split as `modifiable_next_step = false` [S1].
5.  Else, check if compression condition is met: $|e_t| < e_{min} \times \hat{e}$ AND $|e_t| - |e_{t-1}| < -\epsilon_e \times \hat{e}$ [S1].
    *   If true, check if collapse would create a non-manifold mesh (edge shared by more than two triangles) [S1].
    *   If non-manifold, forbid collapse and flag $e$ as `modifiable_next_step = false` [S1].
    *   If manifold, perform Edge Collapse on $e$ [S1].
    *   Flag all edges modified by the collapse as `modifiable_next_step = false` [S1].
6.  Proceed to quasi-static integration step [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def maintain_mesh_quality(mesh, prev_positions, rest_length, e_max, e_min, epsilon_e):
    # Initialize flags for the next time step
    for edge in mesh.edges:
        edge.modifiable_next_step = True

    splits = []
    collapses = []
    modified_edges = set()

    for edge in mesh.edges:
        curr_len = edge.length()
        prev_len = edge.length_at(prev_positions)
        length_diff = curr_len - prev_len

        # Check stretching condition
        if curr_len > e_max * rest_length and length_diff > epsilon_e * rest_length:
            splits.append(edge)
            modified_edges.add(edge)
            for adj in edge.adjacent_edges():
                modified_edges.add(adj)

        # Check compression condition
        elif curr_len < e_min * rest_length and length_diff < -epsilon_e * rest_length:
            # Check non-manifold condition: edge shared by >2 triangles
            if not is_non_manifold_collapse(mesh, edge):
                collapses.append(edge)
                modified_edges.add(edge)
                for adj in edge.adjacent_edges():
                    modified_edges.add(adj)

    # Apply splits
    for edge in splits:
        split_edge(mesh, edge)

    # Apply collapses
    for edge in collapses:
        collapse_edge(mesh, edge)

    # Flag modified edges as unmodifiable for the next time step
    for edge in modified_edges:
        edge.modifiable_next_step = False

    return mesh

def is_non_manifold_collapse(mesh, edge):
    # Returns True if collapse would create a non-manifold mesh (edge shared by >2 triangles)
    triangle_count = 0
    for tri in mesh.triangles:
        if edge in tri.edges:
            triangle_count += 1
    return triangle_count > 2

def split_edge(mesh, edge):
    # Standard edge split: insert a new vertex at the midpoint, split adjacent triangles
    new_vertex = mesh.insert_vertex_at_midpoint(edge)
    for tri in edge.adjacent_triangles():
        mesh.split_triangle(tri, new_vertex)

def collapse_edge(mesh, edge):
    # Standard edge collapse: merge two vertices into one, remove the edge and adjacent triangles
    mesh.merge_vertices(edge.vertices)
    mesh.remove_edge(edge)
```

**Edge Cases and Pitfalls:**
*   Non-manifold mesh generation: Collapsing an edge can create a non-manifold mesh where an edge is shared by more than two triangles [S1]. This is handled by forbidding the collapse in such cases [S1].
*   Oscillation: Flagging modified edges as unmodifiable for the next time step avoids oscillation during the search of equilibrium state with the new created mesh [S1].

## Subtopics

### [Edge Split](23010-edge-split.md)
Edge split (vertex split) is a topological refinement operation that increases mesh density in regions where normal deviation exceeds a user-defined threshold. It serves as the inverse of edge collapse, expanding a single vertex into an edge to provide additional degrees of freedom for subsequent vertex relocation or geometry adaptation. Unlike edge collapse, which reduces complexity in smooth regions, edge split is applied when the mesh lacks sufficient resolution to capture curvature or concave creases accurately.

## Operating characteristics
*   Time Complexity: Linear in the number of edges $O(|E|)$ per time step, as it loops on all edges [S1].
*   Memory Complexity: Linear in the number of vertices and edges for storing mesh and flags [S1].
*   Performance: Faster than mechanical criteria-based methods because geometric edge length checks are faster to compute than deformation direction calculations [S1].
*   Strengths: Maintains mesh quality dynamically during simulation; prevents excessive stretching/compression; ensures manifold mesh [S1].
*   Limitations: Requires careful tuning of thresholds ($e_{max}, e_{min}$); may introduce topological changes that affect continuity if not handled properly [S1].
*   When to use: Dynamic simulation of implicit surfaces or deformable meshes where quality maintenance is critical [S1].

## Background
Originated in the context of dynamic triangulation of implicit surfaces using "twinned meshes" [S1]. The method was developed to handle the deformation of meshes in real-time simulations, ensuring that elements do not become too distorted [S1]. It is used in computer graphics for animating deformable objects and implicit surfaces [S1].

## Sources
[S1] Twinned meshes for dynamic triangulation of implicit surfaces, https://doi.org/10.1145/1268517.1268521, fetched 2026-10-26
