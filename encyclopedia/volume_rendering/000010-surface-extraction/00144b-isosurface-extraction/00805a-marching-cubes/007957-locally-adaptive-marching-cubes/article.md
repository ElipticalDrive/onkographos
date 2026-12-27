# Locally Adaptive Marching Cubes


## Overview
Locally Adaptive Marching Cubes is an isosurface extraction method that replaces the single global threshold of standard Marching Cubes with a per-vertex iso-value field [S1, unofficial]. This allows the algorithm to compensate for measurement biases such as low-frequency noise, contrast drifts, and local density variations, which typically cause holes, thinned regions, or volume artifacts in standard extraction [S1, unofficial].

## How it works
**Inputs:**
1. A structured 3D volumetric dataset $V$ of scalar density values [S1, unofficial].
2. An iso-value field $I$, where each vertex $v$ in the grid has an associated scalar iso-value $I(v)$ [S1, unofficial].
3. A connectivity structure defining the cells (typically cubes) of the grid [G].

**Outputs:**
A triangle mesh representing the iso-surface [G].

**Data Structures:**
*   **Grid:** A 3D array of vertices. Each vertex stores its spatial coordinates $(x, y, z)$ and its local iso-value $I_v$ [G].
*   **Cell:** A cube defined by 8 vertices [G].
*   **Case Index:** An integer $0-255$ derived from the signs of the density values relative to the local iso-values [G].

**Algorithm Steps:**
1. **Grid Partitioning:** Divide the volumetric dataset into cubic cells [S1, unofficial]. Iterate through each cell $C$ in the grid [G].
2. **Case Identification:** For each cell $C$ with vertices $v_0, \dots, v_7$:
    *   For each vertex $v_i$, determine its sign $s_i$ relative to its local iso-value:
        $$ s_i = \begin{cases} 1 & \text{if } V(v_i) \ge I(v_i) \\ 0 & \text{if } V(v_i) < I(v_i) \end{cases} $$
    *   Compute the case index $K$ by summing the signs weighted by powers of 2:
        $$ K = \sum_{i=0}^{7} s_i 2^i $$
    *   *Note:* The source describes this as a "slightly different case identification process than standard marching cubes" due to the per-vertex iso-value comparison [S1, unofficial]. The exact topology mapping is not detailed in the sources [G].
3. **Edge Intersection Computation:** For each edge of the cell where the case index indicates a surface crossing (i.e., the two endpoints have different signs $s_a \neq s_b$):
    *   Let the edge connect vertex $A$ and vertex $B$ [G].
    *   Let $D_A = V(A)$ and $D_B = V(B)$ be the density values [G].
    *   Let $I_A = I(A)$ and $I_B = I(B)$ be the local iso-values [G].
    *   The surface is defined where the density equals the local iso-value [S1, unofficial]. The intersection point $P$ lies on the line segment between $A$ and $B$ [G].
    *   The source states that intersections are computed by "intersecting two general line segments defined by two density values and two iso-values" [S1, unofficial]. In the context of a single edge, this implies solving for the parameter $t \in [0, 1]$ where the linearly interpolated density equals the linearly interpolated iso-value [S1, unofficial].
    *   Linear interpolation of density along the edge: $D(t) = (1-t)D_A + tD_B$ [G].
    *   Linear interpolation of iso-value along the edge: $I(t) = (1-t)I_A + tI_B$ [G].
    *   Solve $D(t) = I(t)$ for $t$:
        $$ (1-t)D_A + tD_B = (1-t)I_A + tI_B $$
        $$ t = \frac{I_A - D_A}{(I_A - I_B) - (D_A - D_B)} $$
    *   *Pitfall:* If the denominator is zero, the density and iso-value gradients are parallel, and no unique intersection exists on this edge (or the edge is entirely on the surface) [G].
    *   Compute the intersection point $P = A + t(B - A)$ [G].
4. **Polygon Generation:** Generate the set of triangles for the cell based on the computed intersections [S1, unofficial].
5. **Iteration:** Repeat for all cells. Handle shared vertices and edges to ensure mesh connectivity [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def locally_adaptive_marching_cubes(V, I, grid_shape):
    triangles = []
    for z in range(grid_shape[0] - 1):
        for y in range(grid_shape[1] - 1):
            for x in range(grid_shape[2] - 1):
                # 1. Identify cell vertices
                verts = get_cell_vertices(x, y, z, grid_shape)
                # 2. Case identification using local iso-values
                case_index = 0
                for i, v in enumerate(verts):
                    if V[v] >= I[v]:
                        case_index |= (1 << i)
                # 3. Edge intersections
                intersections = []
                for edge in get_edges_for_case(case_index):
                    A, B = edge
                    DA, DB = V[A], V[B]
                    IA, IB = I[A], I[B]
                    denom = (IA - IB) - (DA - DB)
                    if abs(denom) > 1e-9:
                        t = (IA - DA) / denom
                        P = A + t * (B - A)
                        intersections.append(P)
                # 4. Generate triangles (topology mapping not specified in sources)
                # triangles.extend(triangle_lookup(case_index, intersections))
                triangles.extend(intersections)
    return triangles
```

**Parameters:**
*   **Iso-value Field $I$:** A field where every vertex has its own iso-value. Typical values depend on the specific dataset's noise characteristics and desired contrast [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Global Iso-value Bias:** Using a global iso-value on biased datasets results in unsatisfactory surfaces with holes, thinned regions, or added volume [S1, unofficial].
*   **Degenerate Edges:** If the denominator in the intersection formula is zero, the edge does not cross the surface in a unique way. Standard handling (e.g., skipping or snapping) is required [G].
*   **Blending:** The iso-value field supports blending between various iso-surfaces by linearly interpolating between iso-values [S1, unofficial].

## Operating characteristics
**Time Complexity:** $O(N)$, where $N$ is the number of cells, similar to standard Marching Cubes [G]. The per-cell computation is slightly more expensive due to the per-vertex iso-value lookup and the more complex intersection formula [G].
**Memory Complexity:** $O(V)$, where $V$ is the number of vertices, to store the additional iso-value field [G].
**Strengths:** Compensates for measurement errors like low-frequency noise, contrast drifts, and local density variations [S1, unofficial]. Prevents artifacts such as holes and thinned regions common in standard MC on biased data [S1, unofficial].
**Limitations:** Requires the storage and generation of an additional iso-value field [S1, unofficial]. The source does not provide specific performance benchmarks or hardware scaling data [S1, unofficial].

## Background
The algorithm was proposed to address biases in volumetric datasets, such as noise-induced streaks, aliasing, beam-hardening, and scattered radiation effects [S1, unofficial]. It builds on the foundational Marching Cubes algorithm published by Lorensen and Cline in 1987 [S1, unofficial]. The specific modification allowing an iso-value field is detailed in the work on Feature Centric Volume Visualization [S1, unofficial].

## Sources
[S1] Feature Centric Volume Visualization, https://doi.org/10.2312/diss.20098222, fetched 2026-10-26 (unofficial)
