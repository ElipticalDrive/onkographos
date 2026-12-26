# Silhouette Splatting
## Overview
Silhouette Splatting is a volume rendering technique that projects irregular grid cells by triangulating their convex hulls and rendering them as geometric primitives [S2, unofficial]. Unlike standard splatting which treats data as point samples, this method operates on the cells between sample points [S2, unofficial]. It was developed for rendering irregular grids but was ultimately abandoned due to visual artifacts and lack of performance gain over simpler methods [S1][S2, unofficial].
## How it works
**Inputs:** Irregular grid cells defined by their 3D vertices and associated scalar values at those vertices [S2, unofficial].
**Outputs:** A 2D rendered image [G].

**Data Structures:**
*   **Cell:** A collection of vertices in 3D space with associated scalar values [S2, unofficial].
*   **Convex Hull Vertices:** The subset of cell vertices that form the outer boundary polygon [S2, unofficial].
*   **Centroid:** The geometric center of the cell [S2, unofficial].

**Steps:**
1.  **Identify Convex Hull:** Determine which vertices of the current cell lie on the convex hull relative to the current view direction [S2, unofficial].
2.  **Form Polygon:** Connect the convex hull vertices to form a closed polygon [S2, unofficial].
3.  **Compute Centroid:** Find the centroid of the cell [S2, unofficial].
4.  **Estimate Properties:** Determine the depth and the estimated scalar value for the centroid [S2, unofficial].
5.  **Triangulate:** Create a set of triangles by connecting the centroid to each convex hull vertex [S1][S2, unofficial].
6.  **Project and Render:** Transform the vertices of these triangles into screen space and rasterize them [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def silhouette_splatting(cell_vertices, cell_values, view_direction, projection_matrix):
    # 1. Find convex hull vertices [G]
    projected = [v - (v @ view_direction) * view_direction for v in cell_vertices]
    hull_indices = convex_hull_2d(projected)
    hull_vertices = [cell_vertices[i] for i in hull_indices]
    # 2. Connect hull vertices to form polygon (implicit in hull order)
    # 3. Find centroid
    centroid = sum(cell_vertices, start=type(cell_vertices[0])()) / len(cell_vertices)
    # 4. Estimate depth and value at centroid
    depth = centroid @ view_direction
    value = sum(cell_values) / len(cell_values)
    # 5. Triangulate by connecting centroid to convex hull vertices
    triangles = []
    for i in range(len(hull_vertices)):
        v1 = hull_vertices[i]
        v2 = hull_vertices[(i + 1) % len(hull_vertices)]
        triangles.append((centroid, v1, v2))
    # 6. Send triangles to screen
    for tri in triangles:
        rasterize_triangle(tri, depth, value, projection_matrix)

def convex_hull_2d(points):
    # Standard 2D convex hull algorithm (Graham scan) [G]
    n = len(points)
    if n <= 2: return list(range(n))
    sorted_pts = sorted(enumerate(points), key=lambda p: p[1][0])
    hull = []
    for p in sorted_pts:
        while len(hull) >= 2 and cross(hull[-2][1], hull[-1][1], p[1]) <= 0:
            hull.pop()
        hull.append(p)
    lower = hull
    hull = []
    for p in reversed(sorted_pts):
        while len(hull) >= 2 and cross(hull[-2][1], hull[-1][1], p[1]) <= 0:
            hull.pop()
        hull.append(p)
    return [idx for idx, _ in lower[:-1] + hull[:-1]]

def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

def rasterize_triangle(tri, depth, value, proj_mat):
    # Standard GPU rasterization step: transforms vertices, clips, and writes depth/value to framebuffer [G]
    pass
```

**Edge Cases and Pitfalls:**
*   **Blotchiness:** Images produced are very blotchy from oblique angles on irregular grids [S1][S2, unofficial].
*   **Performance:** The method was not much faster than Cell Face Projection with Depth [S2, unofficial].
*   **Overlap:** Unlike standard splatting, where overlapping splats can reduce blotchiness, this method's rigid triangulation does not easily allow for overlapping primitives without significant additional calculation (e.g., moving the convex hull away from the centroid) [S2, unofficial].
## Operating characteristics
*   **Time Complexity:** Dominated by convex hull computation and triangulation per cell [G]. The method was not significantly faster than cell face projection [S2, unofficial].
*   **Memory Complexity:** Low, as it processes cells individually without complex data structures [G].
*   **Visual Quality:** Poor on irregular grids, especially at oblique angles, resulting in blotchy images [S1][S2, unofficial].
*   **Strengths:** Simple to implement; conceptually similar to standard splatting but applied to cells [S2, unofficial].
*   **Limitations:** Visual artifacts; no substantial performance benefit over alternatives; abandoned in favor of other methods [S2, unofficial].
*   **When to use:** Not recommended. The method was abandoned due to poor results [S2, unofficial].
## Background
Silhouette Splatting was proposed in the context of rapid exploration of irregular grids using direct volume rendering [S1][S2, unofficial]. It was mentioned primarily to document that the approach was tried and found unsuccessful, saving others from repeating the effort [S2, unofficial]. It is distinct from standard splatting (e.g., [Splatting](23-splatting.md)) because it operates on cells rather than sample points [S2, unofficial].
## Sources
[S1] Rapid Exploration of Curvilinear Grids Using Direct Volume Rendering, https://ntrs.nasa.gov/api/citations/19930015755/downloads/19930015755.pdf, fetched 2026-10-24
[S2] NASA Technical Reports Server (NTRS) 19930015755: Rapid exploration of curvilinear grids using direct volume rendering, https://archive.org/details/NASA_NTRS_Archive_19930015755, fetched 2026-10-26 (unofficial)
