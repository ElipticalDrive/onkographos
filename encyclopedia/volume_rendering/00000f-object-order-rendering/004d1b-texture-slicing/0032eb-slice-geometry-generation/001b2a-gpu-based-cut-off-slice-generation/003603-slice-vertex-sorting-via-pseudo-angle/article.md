# Slice Vertex Sorting via Pseudo-Angle

Also called: Pseudo-Angle Metric Sorting, Pseudo-Angle Sorting

## Overview
This method sorts the intersection vertices of a volume slice around their centroid in counter-clockwise order using a custom pseudo-angle metric [S1, unofficial]. It solves the problem of generating a valid vertex sequence for rendering convex polygons derived from the intersection of a slicing plane and the volume bounding box [S1, unofficial].

## How it works
**Inputs:** A list of 3D vertices representing the intersection polygon of a slice with the volume bounding box [S1, unofficial].
**Outputs:** A sorted list of vertices suitable for rendering [S1, unofficial].

**Data Structures:**
- `vertices`: A list/array of 3D points [S1, unofficial].
- `center`: A 3D point representing the centroid [S1, unofficial].
- `angleVertex`: A list storing each vertex and its computed pseudo-angle [S1, unofficial].

**Steps:**

1.  **Compute Centroid:** Calculate the centroid ($C$) by averaging the coordinates of all input vertices [S1, unofficial].
    $$ C = \frac{1}{N} \sum_{i=0}^{N-1} V_i $$
    where $N$ is the number of vertices and $V_i$ is the $i$-th vertex [S1, unofficial].

2.  **Compute Pseudo-Angle:** For each vertex $V_i$, compute the delta vector $\Delta = V_i - C$ [S1, unofficial]. Calculate the pseudo-angle $A(\Delta)$ using the following piecewise function [S1, unofficial]:
    $$ A(\Delta) = \begin{cases} -1 & \text{if } \Delta x = 0 \text{ and } \Delta y = 0 \\ 2.0 - \frac{\Delta y}{|\Delta x| + |\Delta y|} & \text{if } \Delta x < 0 \\ 4.0 + \frac{\Delta y}{|\Delta x| + |\Delta y|} & \text{if } \Delta x \ge 0 \end{cases} $$
    where $\Delta x$ and $\Delta y$ are the x and y components of $\Delta$ [S1, unofficial].

3.  **Sort Vertices:** Sort the vertices based on their computed pseudo-angle values in ascending order [S1, unofficial].

4.  **Generate Geometry:** If the number of sorted vertices is greater than 3, generate triangles by iterating through the sorted list [S1, unofficial]. For each index $i$ from $0$ to $N-1$, let $j = (i+1) \pmod N$ [S1, unofficial]. Create a triangle using vertices $V_i$, $C$, and $V_j$ [S1, unofficial]. If the number of vertices is 3 or fewer, push the vertices in sorted order [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_centroid(vertices):
    n = len(vertices)
    if n == 0:
        return (0.0, 0.0, 0.0)
    return (sum(v.x for v in vertices) / n,
            sum(v.y for v in vertices) / n,
            sum(v.z for v in vertices) / n)

def compute_pseudo_angle(dx, dy):
    if dx == 0.0 and dy == 0.0:
        return -1.0
    ratio = dy / (abs(dx) + abs(dy))
    if dx < 0.0:
        return 2.0 - ratio
    else:
        return 4.0 + ratio

def sort_and_generate(vertices):
    if not vertices:
        return [], None
    center = compute_centroid(vertices)
    vertex_angles = []
    for v in vertices:
        dx = v.x - center[0]
        dy = v.y - center[1]
        angle = compute_pseudo_angle(dx, dy)
        vertex_angles.append((v, angle))
    vertex_angles.sort(key=lambda item: item[1])
    sorted_vertices = [item[0] for item in vertex_angles]
    n = len(sorted_vertices)
    triangles = []
    if n > 3:
        for i in range(n):
            j = (i + 1) % n
            triangles.append((sorted_vertices[i], center, sorted_vertices[j]))
    else:
        triangles = sorted_vertices
    return triangles, center
```

**Parameters:** None explicitly defined [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Coincident Vertices:** If a vertex coincides with the centroid ($\Delta x = 0, \Delta y = 0$), the pseudo-angle is $-1$ [S1, unofficial]. This vertex will be sorted to the beginning of the list [S1, unofficial].
- **Precision:** Floating-point precision issues may arise when $\Delta x$ and $\Delta y$ are very small but not exactly zero [G].

## Subtopics

### [Dynamic Slice Generation](18041-dynamic-slice-generation.md)
Dynamic Slice Generation is a method for generating the geometry of volume rendering slices by treating the volume as a bounding box intersected by a series of parallel planes aligned with the view vector. It solves the problem of efficiently constructing the vertex and index buffers for these slices without pre-computing all possible intersections, by dynamically managing the lifecycle of edges that cross slice boundaries using a priority queue. It differs from static slicing methods by adapting the active edge set to the current view direction and slice spacing in real-time, and from vertex-sorting methods like [Slice Vertex Sorting via Pseudo-Angle](7642-slice-vertex-sorting-via-pseudo-angle.md) by relying on edge traversal rather than post-hoc vertex ordering.

### [Convex Polygon Point Sorting](18324-convex-polygon-point-sorting.md)
This method sorts a set of 3D intersection points that form a convex polygon into a counter-clockwise order around a pivot point, producing a vertex sequence suitable for rendering. It relies on a view-dependent cross-product metric to determine angular order rather than computing a geometric polar angle in a local 2D plane. A variant constructs an origin outside the polygon and uses dot-product comparisons to order vertices into a triangle fan.

## Operating characteristics

## Background

## Sources
[S1] Conradyen/Slice-Base-Volume-Rendering, https://github.com/Conradyen/Slice-Base-Volume-Rendering, fetched 2026-10-27 (unofficial)
