# Fiber Surface Extraction

Also called: Fiber Surface Control Polygon (FSCP) extraction, Fiber Surface of a Line, Isosurface of weighted sum

## Overview
Fiber Surface Extraction extracts the boundary of domain points whose vector field values fall within a specified region in the range space, generalizing isosurface extraction from scalar to bivariate data [S1]. It solves the problem of visualizing features defined by relationships between multiple scalar fields by mapping domain vertices to the range space and performing point-in-polygon tests against a Fiber Surface Control Polygon (FSCP) [S1]. It differs from standard isosurface extraction by replacing scalar isovalue comparisons with geometric containment tests in the range and computing edge intersections via range-space line intersections rather than scalar interpolation [S1].

## How it works
**Inputs and Outputs:**
- Input: A vector field function $f: \mathbb{R}^3 \to \mathbb{R}^2$, defined as $f(x) = (f_1(x), f_2(x))$; a computational mesh $M$ in the domain; a closed polygon $P$ (the FSCP) in the range $\mathbb{R}^2$ [S1].
- Output: A triangular mesh approximating the fiber surface $f^{-1}(P)$ [S1].

**Data Structures:**
- The mesh $M$ consists of cubic cells (or tetrahedra), each containing 8 vertices [S1].
- Vertex classification: Each vertex $V$ is classified as `black` (inside $P$) or `white` (outside $P$) [S1].
- Lookup Tables: The standard Marching Cubes `edgeTable` and `triangleTable` are used to determine connectivity based on the binary vertex classification [G].

**Formulas:**
1. **Line in Range (Special Case):** For a fiber surface defined by a line $\vec{n} \cdot p = c$ in the range, where $\vec{n} = (n_1, n_2)$ is the normal vector and $c$ is the scaled perpendicular distance from the origin, the derived scalar field is $g(x) = n_1 f_1(x) + n_2 f_2(x)$ [S1]. The fiber surface is the isosurface $g(x) = c$ [S1].
2. **Gradient for Normals:** The gradient of the derived field $g$ is $\nabla g = n_1 \nabla f_1 + n_2 \nabla f_2$ [S1]. Normal vectors at intersection points can be computed using $\nabla g$ or by linear combination of $\nabla f_1$ and $\nabla f_2$ [S1].

**Algorithm Steps:**
1. **Vertex Classification:** For each cell $C$ in mesh $M$: For each vertex $V$ in $C$: Evaluate $f(V)$ and perform a point-in-polygon test against $P$ [S1]. If inside, classify $V$ as `black`; otherwise, classify $V$ as `white` [S1].
2. **Case Determination:** Compute the Marching Cubes case index from the 8-bit vertex classification pattern using the standard `edgeTable` [S1].
3. **Edge Intersection and Triangulation:** For each triangle $T$ in the Marching Cubes case: For each cell edge $(u, v)$ intersected by the case: Map endpoints to range space $p_u = f(u)$, $p_v = f(v)$ [S1]. Find the intersection point $w$ of the line segment $p_u p_v$ with the boundary of polygon $P$ [S1]. Determine the parameter $t \in [0, 1]$ along the segment $p_u p_v$ such that $w = (1-t)p_u + t p_v$ [S1]. Interpolate the domain position $e = u + t(v - u)$ and the normal vector at $e$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_fiber_surface(f, mesh, polygon):
    output_triangles = []
    # Standard Marching Cubes edge-to-vertex mapping (12 edges, 2 vertices each)
    EDGE_VERTS = [
        (0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4),
        (0,4), (1,5), (2,6), (3,7)
    ]
    # Standard 256-entry Marching Cubes triangle table [G]
    MC_TRIANGLE_TABLE = [...] 

    for cell in mesh:
        vertex_flags = []
        vertex_positions = []
        vertex_range_vals = []
        
        for i, v in enumerate(cell):
            range_val = f(v)
            vertex_range_vals.append(range_val)
            vertex_positions.append(v)
            if is_inside_polygon(range_val, polygon):
                vertex_flags.append(1)
            else:
                vertex_flags.append(0)
                
        case_index = sum(vertex_flags[i] << i for i in range(8))
        triangles_for_case = MC_TRIANGLE_TABLE[case_index]
        
        if triangles_for_case is None:
            continue
            
        for tri_edges in triangles_for_case:
            triangle_vertices = []
            for edge_idx in tri_edges:
                if edge_idx == -1:
                    break
                v1_idx, v2_idx = EDGE_VERTS[edge_idx]
                u = vertex_positions[v1_idx]
                v = vertex_positions[v2_idx]
                p_u = vertex_range_vals[v1_idx]
                p_v = vertex_range_vals[v2_idx]
                
                w, t = find_segment_polygon_intersection(p_u, p_v, polygon)
                e = lerp(u, v, t)
                triangle_vertices.append(e)
            output_triangles.append(triangle_vertices)
    return output_triangles

def is_inside_polygon(point, polygon):
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside

def find_segment_polygon_intersection(p1, p2, polygon):
    min_t = float('inf')
    best_w = None
    for i in range(len(polygon)):
        edge_start = polygon[i]
        edge_end = polygon[(i + 1) % len(polygon)]
        w, t = intersect_segments_2d(p1, p2, edge_start, edge_end)
        if w is not None and 0.0 <= t <= 1.0:
            if t < min_t:
                min_t = t
                best_w = w
    if best_w is not None:
        return best_w, min_t
    return p1, 0.0

def intersect_segments_2d(p1, p2, p3, p4):
    x1, y1 = p1; x2, y2 = p2; x3, y3 = p3; x4, y4 = p4
    denom = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)
    if abs(denom) < 1e-9:
        return None, None
    ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / denom
    ub = ((x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)) / denom
    if 0.0 <= ua <= 1.0 and 0.0 <= ub <= 1.0:
        x = x1 + ua * (x2 - x1)
        y = y1 + ua * (y2 - y1)
        return (x, y), ua
    return None, None

def lerp(a, b, t):
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
```

**Optimization (Signed Distance Field):**
Standard geometric tests (point-in-polygon, line intersection) are computationally expensive [S1]. This can be mitigated by precomputing the signed distance field (SDF) of the FSCP in the range space [S1]. The fiber surface corresponds to the zero-contour of the SDF [S1]. During extraction, evaluate the SDF at vertices $u$ and $v$ in the range, then interpolate the SDF values linearly to find the parameter $t$ where the SDF is zero [S1]. This avoids explicit geometric intersection tests and point-in-polygon queries during the main loop [S1].

**Edge Cases and Pitfalls:**
- **Precision:** Standard geometric tests for intersection and containment are computationally expensive [S1]. Using the SDF approach replaces these with faster distance field interpolations [S1].
- **Degenerate Input:** If the vector field $f$ is constant or the polygon $P$ is degenerate, the surface may be empty or ill-defined [G].
- **Boundary Conditions:** The algorithm assumes the surface is a closed 2-manifold if the domain does not touch the boundary of $f^{-1}(P)$ [S1].

## Operating characteristics
- **Time Complexity:** $O(N \cdot E)$, where $N$ is the number of cells and $E$ is the average number of edges per cell (typically 12 for cubes) [G].
- **Memory Complexity:** $O(N)$ for storing the mesh and intermediate classifications [G]. The SDF of the FSCP requires $O(R^2)$ space if discretized on a 2D grid in the range, where $R$ is the resolution of the range grid [G].
- **Strengths:** Generalizes isosurface extraction to bivariate data; allows visualization of complex features defined by ranges in the parameter space; compatible with standard Marching Cubes infrastructure [S1].
- **Limitations:** Computationally more expensive than scalar isosurface extraction due to range-space geometric tests; requires evaluation of the vector field at every vertex; performance depends on the complexity of the FSCP [S1].
- **When to use:** When the feature of interest is defined by a region in the range space of a bivariate field (e.g., specific stress states, turbulence characteristics) [S1].
- **When not to use:** For simple scalar thresholding (use standard Marching Cubes); when real-time performance is critical and the FSCP is complex (consider SDF optimization or simplified range regions) [G].

## Background
Fiber Surface Extraction was introduced by Hamish Carr, Zhao Geng, Julien Tierny, Amit Chattopadhyay, and Aaron Knoll in 2015 [S1]. It generalizes the concept of isosurfaces to bivariate data by defining surfaces as the pre-image of a region in the range space [S1]. The method builds on the topological logic of Marching Cubes, adapting the vertex classification and edge intersection steps to operate in the range space [S1].

## Sources
[S1] Fiber Surfaces: Generalizing Isosurfaces to Bivariate Data, https://doi.org/10.1111/cgf.12636, fetched 2026-10-26
