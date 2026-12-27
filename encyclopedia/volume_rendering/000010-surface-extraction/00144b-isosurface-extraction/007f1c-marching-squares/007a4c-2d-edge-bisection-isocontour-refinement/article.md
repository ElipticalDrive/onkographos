# 2D Edge-Bisection Isocontour Refinement


## Overview
This method extracts isocontours from 2D scalar fields defined on triangular meshes by progressively refining the mesh via edge-bisection and directly updating the isocontour representation [S1]. Unlike [Marching Squares](918-marching-squares.md), which recomputes contour segments for each cell independently, this algorithm augments the output structure incrementally, creating a multi-resolution hierarchy that supports adaptive traversal and guaranteed response times for dynamic or time-critical applications [S1].

## How it works
**Inputs:**
*   A 2D triangular mesh partitioning the region of interest [S1].
*   A scalar field $\mathcal{F}(\mathbf{x})$ defined by function values associated with each mesh vertex [S1].
*   An isovalue $I$ (scalar threshold) [S1].

**Outputs:**
*   A progressive, multi-resolution data structure representing the isocontour [S1].
*   The refined triangular mesh with inserted vertices [S1].

**Data Structures:**
*   **Mesh:** A collection of triangles. Each triangle is defined by three vertices. Each vertex stores spatial coordinates $(x, y)$, scalar function value $f$, and color status `BLACK` if $f > I$ or `WHITE` if $f \le I$ [S1].
*   **Isocontour Representation:** Implicitly maintained by the connectivity of the refined mesh and the color states of vertices, where the isocontour consists of edges connecting vertices of different colors [S1].

**Algorithm Steps:**

1.  **Initialization:**
    *   Construct the initial coarse triangular mesh [S1].
    *   Assign input function values to all vertices [S1].
    *   Compute the color status for all vertices based on the isovalue $I$ [S1].
    *   Identify all edges where the endpoint colors differ ($c \neq d$); these edges currently intersect the isocontour [S1].

2.  **Refinement Selection:**
    *   Select an edge $\overline{CD}$ for bisection [S1]. This can be chosen globally (uniform refinement) or locally (adaptive refinement based on error metrics or user interaction) [G]. In adaptive scenarios, priority is often given to edges near the isocontour or in regions of high gradient [G].

3.  **Edge Bisection:**
    *   Insert a new vertex $E$ at the midpoint of edge $\overline{CD}$ [S1].
    *   Calculate the function value $f_E$ for vertex $E$ using linear interpolation:
        $$ f_E = \frac{f_C + f_D}{2} $$
        [S1]
    *   Determine the color status of $E$: `BLACK` if $f_E > I$, `WHITE` if $f_E \le I$ [S1].
    *   Split the triangles adjacent to $\overline{CD}$ [S1].
        *   If $\overline{CD}$ is an internal edge shared by triangles $\widehat{ACD}$ and $\widehat{BCD}$, replace them with four new triangles: $\widehat{AED}, \widehat{AEC}, \widehat{BED}, \widehat{BEC}$ [S1].
        *   If $\overline{CD}$ is a boundary edge (part of only one triangle, e.g., $\widehat{ACD}$), replace it with two new triangles: $\widehat{AED}$ and $\widehat{AEC}$ [S1].

4.  **Isocontour Update (Case Analysis):**
    The update logic depends on the colors of the original endpoints $C, D$ (denoted $c, d$) and the new vertex $E$ (denoted $e$) [S1]. The fundamental rule is: an edge intersects the isocontour if and only if its endpoints have different colors [S1].
    *   **Case 1: $c \neq d$ (Edge originally intersected).** The isocontour originally crossed $\overline{CD}$. After bisection, it must cross either $\overline{CE}$ or $\overline{ED}$, but not both [S1]. If $e = c$, the intersection moves to $\overline{ED}$ [S1]. If $e = d$, the intersection moves to $\overline{CE}$ [S1].
    *   **Case 2: $c = d = e$ (Edge originally did not intersect, new vertex same color).** No new intersections are created on the new edges $\overline{CE}$ or $\overline{ED}$ [S1].
    *   **Case 3: $c = d \neq e$ (Edge originally did not intersect, new vertex different color).** This creates two new intersections: one on $\overline{CE}$ and one on $\overline{ED}$ [S1].
    *   **Sub-cases for $a$ and $b$ (Neighbors):** The source notes that for each main case, sub-cases arise depending on the colors of the other vertices $A$ and $B$ of the adjacent triangles [S1]. Specifically, if $a = b = e$ in Case 1, only two triangles intersect the isocontour [S1]. If $a \neq b$ in Case 1, symmetric cases occur [S1].

5.  **Atomic Execution:**
    *   Each refinement step must be executed within a critical section as an atomic transaction [S1]. This ensures the data structure remains consistent and can be safely accessed at any time, solving the "hard deadline" problem for dynamic scenes [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def refine_edge(mesh, edge, isovalue):
    """
    Refines a single edge in the mesh and updates the isocontour representation.
    Assumes mesh provides: get_triangles_sharing_edge(v1, v2), 
    remove_triangles(tris), add_triangles(tris), add_vertex(v),
    remove_isocontour_segment(v1, v2), add_isocontour_segment(v1, v2).
    """
    # Define local data structures and helpers
    BLACK = 1
    WHITE = 0
    
    class Vertex:
        def __init__(self, pos, f):
            self.pos = pos
            self.f = f
            self.color = BLACK if f > isovalue else WHITE

    class Triangle:
        def __init__(self, v1, v2, v3):
            self.v1, self.v2, self.v3 = v1, v2, v3

    def get_color(v, iso):
        return BLACK if v.f > iso else WHITE

    # 1. Identify vertices and colors
    C, D = edge.vertices
    c = get_color(C, isovalue)
    d = get_color(D, isovalue)
    
    # 2. Insert new vertex E
    E = Vertex((C.pos + D.pos) / 2.0, (C.f + D.f) / 2.0)
    e = get_color(E, isovalue)
    
    # 3. Find adjacent triangles and split
    triangles = mesh.get_triangles_sharing_edge(C, D)
    new_triangles = []
    
    for tri in triangles:
        # Identify the third vertex (A or B)
        if tri.v1 == C or tri.v1 == D:
            A = tri.v2
        else:
            A = tri.v1
        # Split triangle ACD into AED and AEC
        new_triangles.append(Triangle(A, E, D))
        new_triangles.append(Triangle(A, E, C))
        
    # 4. Update Isocontour Logic
    if c != d:
        mesh.remove_isocontour_segment(C, D)
    if c != e:
        mesh.add_isocontour_segment(C, E)
    if e != d:
        mesh.add_isocontour_segment(E, D)
        
    # 5. Update Mesh Structure
    mesh.remove_triangles(triangles)
    mesh.add_triangles(new_triangles)
    mesh.add_vertex(E)
```

**Parameters:**
*   **Isovalue ($I$):** The scalar threshold. Typical values depend on the specific scalar field (e.g., density, temperature) [G].

**Edge Cases and Pitfalls:**
*   **Boundary Edges:** If the bisected edge is a boundary edge, only one triangle is split. The logic for Case 1 and 2 remains the same, but the number of resulting triangles is 2 instead of 4 [S1].
*   **Precision:** Floating-point precision errors in calculating $f_E$ or comparing $f_E$ to $I$ can lead to inconsistent coloring [G]. A small epsilon tolerance should be used when determining color status if strict equality is not guaranteed [G].
*   **Self-Intersections:** The source claims that independent refinements in non-overlapping regions guarantee no self-intersections in the isocontour hierarchy [S1]. However, adaptive traversal must respect the hierarchy to avoid inconsistencies [G].

## Operating characteristics
*   **Time Complexity:** Refining a single edge is $O(1)$ assuming constant-time mesh lookups and updates [G]. The total time depends on the number of refinements [G].
*   **Memory Complexity:** Increases linearly with the number of refinements. Each refinement adds one vertex and two triangles (per adjacent triangle) [G].
*   **Performance:** The method is designed for time-critical applications [S1]. By maintaining a consistent data structure and allowing incremental updates, it guarantees a response time regardless of the total mesh size, solving the "hard deadline" problem [S1].
*   **Strengths:** Progressive refinement allows for adaptive level-of-detail [S1]. Direct update of the isocontour avoids recomputation [S1]. Atomic transactions ensure data consistency [S1].
*   **Limitations:** Requires a triangular mesh input [S1]. Adaptive traversal must be carefully managed to avoid topological errors [G]. Quality may degrade if modifications are too frequent relative to the refinement depth [S1].

## Background
The method was introduced in the paper "Time Critical Isosurface Refinement and Smoothing" [S1]. It is designed for progressive extraction of boundary curves from pictures and 2D spatial hierarchy refinement [S1]. The approach extends the concept of edge-bisection from mesh refinement to isocontour extraction, creating a multi-resolution data structure that is equivalent to a pre-determined order (octree-like) for reading vertices on regular grids [S1]. It addresses the need for dynamic, time-critical isosurface extraction where the isosurface may change or the deadline is unknown [S1].

## Sources
[S1] Time Critical Isosurface Refinement and Smoothing, https://digital.library.unt.edu/ark:/67531/metadc718086/?q=isosurface extraction, fetched 2026-10-28
