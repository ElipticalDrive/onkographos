# Extended Trilinear Triangulation

Also called: Extended MC33, Extended Marching Cubes 33, Extended triangulation to the Marching Cubes 33 algorithm

## Overview
Extended Trilinear Triangulation is a topologically correct isosurface extraction method that extends the Marching Cubes 33 algorithm by introducing a three-state vertex classification ('+', '-', '=') to eliminate degenerate triangles while preserving the topology of the trilinear interpolant [S1]. It distinguishes itself from standard Marching Cubes 33 by explicitly handling zero-valued vertices to prevent degenerate geometry, and from the Raman and Wenger extended lookup table by covering all 33 topological behaviors of the trilinear interpolant using interior connectivity tests rather than a limited lookup table [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field $f$ sampled on a rectilinear grid $H$, and an isovalue $\alpha$.
*   **Output:** A triangular mesh approximating the isosurface $\bar{S}_\alpha = \{x \in \mathbb{R}^3 | g(x) = \alpha\}$, where $g$ is the trilinear interpolant [S1].

**Data Structures:**
*   **Vertex Labels:** Each vertex $v_i$ of a cube is labeled with a character:
    *   `'+'` if $f(v_i) > \alpha$
    *   `'-'` if $f(v_i) < \alpha$
    *   `'='` if $f(v_i) = \alpha$
*   **Groups:**
    *   **Group of Vertices (GV):** A set of vertices in a cube connected by a path of vertices with the same sign (positive or negative) along the edges or faces of the cube.
    *   **Group of Edges (GE):** A set of edges intersected by the isosurface that are incident to vertices in the same GV.
*   **Face Tracking:** A boolean flag or set tracking which grid faces have already been triangulated to prevent duplicates between adjacent cubes [S1].

**Formulas:**
The trilinear interpolant $g(x,y,z)$ for a unit cube with vertices $v_0$ to $v_7$ is [S1]:
$$
\begin{aligned}
g(x,y,z) &= (1-x)(1-y)(1-z)f(v_0) + (1-x)(1-y)zf(v_4) \\
&\quad + (1-x)y(1-z)f(v_3) + (1-x)yzf(v_7) \\
&\quad + x(1-y)(1-z)f(v_1) + x(1-y)zf(v_5) \\
&\quad + xy(1-z)f(v_2) + xyzf(v_6)
\end{aligned}
$$
Intersection points on edges are typically calculated as midpoints for the purpose of constructing convex hulls in this method, though exact linear interpolation positions can be used for the final mesh [S1].

**Algorithm Steps:**

1.  **Vertex Classification:** For each vertex $v_i$ of the current cube, determine its label:
    ```python
    if f(v_i) > alpha:
        label = '+'
    elif f(v_i) < alpha:
        label = '-'
    else:
        label = '='
    ```

2.  **Cube Classification:** Determine if the cube is 'positive' or 'negative' based on the count of non-negative vertices [S1]:
    ```python
    count_non_negative = sum(1 for v in vertices if label(v) in ['+', '='])
    if count_non_negative <= 4:
        cube_type = 'positive'
    else:
        cube_type = 'negative'
    ```

3.  **Group Identification:** Identify Groups of Vertices (GV) and Groups of Edges (GE) [S1]:
    *   For a positive cube, find connected components of '+' vertices using only '+' paths along edges and faces. Each component is a GV.
    *   Identify intersected edges (edges where endpoints have different labels, or one is '=' and the other is not '-', or specifically where the isosurface crosses).
    *   Assign each intersected edge to a GE based on the GV of its incident '+' (or '=') vertices.
    *   *Note:* If a vertex is labeled '=', it is treated as part of the positive region for connectivity purposes in positive cubes (and negative for negative cubes) [S1].

4.  **Interior Test:** Determine the topological category of the cube using the interior test (Chernyaev/Custodio) [S1]. This test distinguishes between configurations that have identical vertex/edge groups but different internal topology (e.g., Case 6.1.1 vs 6.1.2). The test classifies the cube into one of three categories:
    *   **Simple Leaf:** The groups are separated inside the cube.
    *   **Tunnel:** The groups are joined inside the cube, forming a tunnel-like structure.
    *   **Interior Point:** A specific complex configuration (often associated with Case 13 subcases) where the isosurface forms a closed patch inside the cube.

5.  **Triangulation:** Generate triangles based on the cube type, groups, and interior test result [S1]:

    *   **Case: Simple Leaf**
        For each Group $i$ (with vertices $GV_i$ and edges $GE_i$):
        1.  Let $W_i$ be the set of intersection points (midpoints of edges in $GE_i$) and vertices in $GV_i$ labeled '=' or '+'.
        2.  Compute the convex hull $C_i = \text{conv}(W_i)$.
        3.  If $C_i$ is 3D (has volume):
            *   Triangulate the boundary $\partial C_i$.
            *   Remove any triangles that lie entirely on the faces of the cube.
        4.  If $C_i$ is 2D (contained in cube faces):
            *   Return the triangulation of $C_i$.
            *   *Exception:* If all cube vertices are '=', do not generate triangulation (to avoid duplicates).
            *   *Guard:* Check if the cube face has already been triangulated by an adjacent cube. If so, skip.

    *   **Case: Tunnel**
        1.  Let $W$ be the set of midpoints of all intersected edges in the cube.
        2.  Compute $C = \text{conv}(W)$.
        3.  If $C$ is 3D:
            *   Triangulate the boundary $\partial C$.
            *   Remove triangles where all three vertices belong to the same Group of Edges $GE_i$.

    *   **Case: Interior Point Leaves**
        1.  Identify faces where all four edges are intersected.
        2.  On such faces, connect pairs of intersected edges based on the bilinear interpolant behavior to form a polygonal curve.
        3.  Add a vertex at the cube center.
        4.  Form triangles connecting the center vertex to the segments of the polygonal curve.

    *   **Case 13 Subcases (Complex Combinations) [S1]:**
        *   **13.3:** One group of 4 positive vertices. Use the incident negative vertex. Apply Interior Point Leaves triangulation combined with Simple Leaves triangulation on the single negative vertex group.
        *   **13.5.1:** Two groups of vertices. Apply Simple Leaves triangulation to both groups.
        *   **13.5.2:** Two groups of vertices connected by interior, with signal change diagonally opposite to one vertex group. Apply Tunnel triangulation combined with Simple Leaves triangulation in the region diagonally opposite to the one vertex positive group.

**Edge Cases and Pitfalls:**
*   **Degenerate Triangles:** Standard Marching Cubes creates degenerate triangles when a vertex equals the isovalue because it is classified as positive, causing three incident edges to be intersected at the same point. This method avoids this by labeling such vertices '=' and handling them via the convex hull construction, which collapses degenerate edges naturally or excludes them from 3D hulls [S1].
*   **Skinny Triangles:** Can still occur if two vertices are close to a grid vertex and the third is far. The method improves quality but does not guarantee optimal aspect ratios [S1].
*   **Duplicate Faces:** If a cube has all vertices '=', no triangulation is generated. Additionally, the algorithm must track grid faces to ensure a face is not triangulated by two adjacent cubes [S1].
*   **Topology Ambiguity:** Cases 6.1.1 and 6.1.2 have identical vertex/edge groups but different topologies. The interior test is mandatory to distinguish them [S1].

## Operating characteristics
*   **Time Complexity:** The method requires an interior test for ambiguous cases (primarily Case 6 and Case 13 subcases). The interior test involves evaluating the trilinear interpolant at specific points, which is $O(1)$ per cube but adds constant overhead compared to a simple lookup table. The convex hull construction is also $O(1)$ due to the fixed number of vertices/edges (max 8 vertices, 12 edges).
*   **Memory Complexity:** Requires storage for vertex labels, group identifiers, and face tracking flags. Minimal additional memory compared to standard Marching Cubes.
*   **Performance:** The method produces topologically correct meshes with correct Betti numbers (e.g., $b_0=1, b_1=0, b_2=1$ for a single object) where Raman and Wenger's method fails (e.g., producing $b_0=4, b_2=4$) [S1]. It avoids the degenerate triangles inherent in standard MC and the topological errors of the 23-case extended table [S1].
*   **Strengths:** Topologically correct for all 33 cases; avoids degenerate triangles; handles zero-valued vertices explicitly.
*   **Limitations:** More complex implementation than standard MC due to group identification and interior tests; potential for skinny triangles; requires careful handling of face duplication.

## Background
*   **Origin:** The method was proposed by Cirne and Pedrini in 2019 [S1].
*   **History:**
    *   Marching Cubes was proposed by Lorensen and Cline in 1987 [S1].
    *   Marching Cubes 33 (topologically correct) was proposed by Chernyaev in 1995 [S1].
    *   Raman and Wenger introduced an extended lookup table with '+'/'-'/'=' labels in 2008, but it only covered 23 of 33 behaviors, leading to topological errors [S1].
    *   Extended Trilinear Triangulation extends Chernyaev's MC33 by integrating the '=' label and using interior connectivity tests to cover all 33 cases correctly [S1].
*   **Usage:** Used in volume rendering and scientific visualization where topological correctness and mesh quality (absence of degenerate triangles) are critical [S1].

## Sources
[S1] An extended triangulation to the Marching Cubes 33 algorithm, https://doi.org/10.1186/s13173-019-0086-6, fetched 2026-10-26
