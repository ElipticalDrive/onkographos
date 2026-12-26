# Labelle and Shewchuk Mesh Quality Improvement

Also called: Labelle-Shewchuk, vertex collapse for quality

## Overview
A preprocessing technique that improves the aspect ratio of Marching Cubes meshes by collapsing edge intersection points to the nearest grid vertex when they are sufficiently close, thereby eliminating skinny triangles [S1]. It differs from post-processing remeshing by modifying the scalar field values during extraction to preserve the geometric representation of the initial isosurface, though it requires careful handling to avoid topological errors [S1].

## How it works
**Inputs:**
*   Scalar field grid values $V$ at vertices [S1].
*   Isovalue $\alpha$ [S1].
*   Grid edge length $L$ [S1].
*   Quality parameter $\lambda \in [0, 0.5]$ [S1].

**Outputs:**
*   Modified scalar field grid $V'$ with collapsed vertices set to $\alpha$ [S1].
*   A restoration map linking collapsed grid vertices to their original intersection points [S1].

**Data Structures:**
*   A list of intersected edges, identified by the standard Marching Cubes case index logic [G].
*   For each intersected edge, the intersection point $P$ and the two grid vertices $V_1, V_2$ defining the edge [G].

**Steps:**
1.  **Detect Intersections:** Identify all grid edges where the scalar field values at the endpoints straddle the isovalue $\alpha$ [S1].
2.  **Calculate Distances:** For each intersected edge $e$ with intersection point $P_e$, calculate the Euclidean distance to the nearest grid vertex $V_{nearest}$ of that edge [S1].
3.  **Collapse Condition:** If the distance $d_e < \lambda L$, collapse the intersection point to $V_{nearest}$ by setting the scalar field value at $V_{nearest}$ to exactly $\alpha$ [S1].
4.  **Mesh Generation:** Run the standard Marching Cubes algorithm on the modified grid [G]. The sources do not provide the mesh generation algorithm [S1].
5.  **Geometry Restoration:** After mesh generation, move each isosurface vertex located on a grid vertex to the location of the closest isosurface vertex in the original grid to preserve geometry [S1].

**Quality Measure:**
Triangle quality $q(t)$ is measured by the radii ratio:
$$ q(t) = \frac{r_{in}}{r_{out}} $$
where $r_{in}$ is the incircle radius and $r_{out}$ is the circumcircle radius of triangle $t$ [S1]. The range is $q(t) \in [0, 0.5]$, where $0.5$ indicates an equilateral triangle and values near $0$ indicate degenerate or very skinny triangles [S1].

**Pitfalls:**
*   **Topological Changes:** Collapsing vertices can merge distinct components or change the genus of the isosurface [S1].
*   **Geometric Error:** While the restoration step helps, collapsing intersections to vertices inherently approximates the surface position [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dist(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)**0.5

def lerp(a, b, t):
    return (a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), a[2]+t*(b[2]-a[2]))

def labelle_shewchuk_improvement(grid_vertices, grid_values, isovalue, lambda_param, edge_length, edges):
    """
    grid_vertices: list of 3D coordinates
    grid_values: list of scalar values at each vertex
    isovalue: threshold alpha
    lambda_param: collapse threshold lambda
    edge_length: uniform grid edge length L
    edges: list of (v1_idx, v2_idx) pairs defining grid edges
    """
    modified_values = list(grid_values)
    restoration_map = {}

    for v1_idx, v2_idx in edges:
        val1 = grid_values[v1_idx]
        val2 = grid_values[v2_idx]
        if (val1 - isovalue) * (val2 - isovalue) < 0:
            t = (isovalue - val1) / (val2 - val1)
            p = lerp(grid_vertices[v1_idx], grid_vertices[v2_idx], t)
            d1 = dist(p, grid_vertices[v1_idx])
            d2 = dist(p, grid_vertices[v2_idx])
            if d1 < d2:
                nearest_idx, d = v1_idx, d1
            else:
                nearest_idx, d = v2_idx, d2
            if d < lambda_param * edge_length:
                modified_values[nearest_idx] = isovalue
                if nearest_idx not in restoration_map or d < dist(p, grid_vertices[nearest_idx]):
                    restoration_map[nearest_idx] = p

    # Step 4: Mesh generation is performed on the modified grid using standard Marching Cubes [G].
    # The sources do not provide the mesh generation algorithm [S1].
    # Step 5: After generation, surface vertices coincident with grid vertices are moved
    # to restoration_map[grid_idx] to restore geometric accuracy [S1].
    return modified_values, restoration_map
```

## Subtopics

### Topological Verification
An optional extension that blocks cubes where topology changes are detected, preventing genus errors while allowing quality improvements in safe regions [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of intersected edges, requiring a single pass to detect intersections and a second pass to apply collapses [G].
*   **Memory Complexity:** Requires storage for the modified grid values and a restoration map [G].
*   **Strengths:** Significantly reduces the number of skinny triangles without post-processing artifacts [S1]. Preserves the isosurface representation better than generic remeshing [S1].
*   **Limitations:** Collapsing vertices can cause topological changes, such as merging components or changing genus [S1]. Requires careful bookkeeping to restore geometric accuracy [S1].
*   **When to use:** When mesh quality is critical and topological integrity can be monitored [G].
*   **When not to use:** When strict topological conservation is required without verification steps, or when grid resolution already minimizes skinny triangles [G].

## Background
The method was proposed by Labelle and Shewchuk [S1]. It is cited in the context of combining with Extended Marching Cubes 33 to achieve both topological consistency and improved mesh quality [S1]. The technique is specifically designed to address the "skinny triangle" problem inherent in standard Marching Cubes outputs [S1].

## Sources
[S1] An extended triangulation to the Marching Cubes 33 algorithm, https://scispace.com/pdf/an-extended-triangulation-to-the-marching-cubes-33-algorithm-2lni9glcct.pdf, fetched 2026-11-05
