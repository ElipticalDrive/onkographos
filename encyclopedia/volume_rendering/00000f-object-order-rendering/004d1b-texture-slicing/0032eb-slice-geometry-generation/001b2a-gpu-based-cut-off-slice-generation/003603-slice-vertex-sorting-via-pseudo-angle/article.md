# Slice Vertex Sorting via Pseudo-Angle

Also called: Pseudo-Angle Metric Sorting, Pseudo-Angle Sorting

## Overview
This method sorts the intersection vertices of a volume slice around their centroid in counter-clockwise order using a custom pseudo-angle metric [S1, unofficial]. It generates a valid vertex sequence for rendering from the unordered points produced by [GPU-based Cut-off Slice Generation](948-gpu-based-cut-off-slice-generation.md) [S1, unofficial].

## How it works
**Inputs:** A list of 3D vertices $V = \{v_0, v_1, \dots, v_{n-1}\}$ representing the intersection polygon of the slicing plane with the volume bounding box [S1, unofficial].
**Outputs:** A sorted list of vertices ordered counter-clockwise around the centroid, suitable for rendering as a triangle fan or polygon [S1, unofficial].

**Data Structures:**
- `vertices`: List of 3D vectors $(x, y, z)$ [S1, unofficial].
- `centroid`: Single 3D vector representing the average position of all vertices [S1, unofficial].
- `angles`: List of floats corresponding to the pseudo-angle of each vertex [S1, unofficial].

**Steps:**
1. **Compute Centroid:** Calculate the centroid $C$ by averaging the coordinates of all vertices in $V$ [S1, unofficial].
2. **Calculate Pseudo-Angle:** For each vertex $v_i$, compute the delta vector $\Delta = v_i - C$ [S1, unofficial]. Calculate the pseudo-angle $A(\Delta)$ using the formula below [S1, unofficial].
3. **Sort Vertices:** Sort the vertices in $V$ based on their calculated pseudo-angles in ascending order [S1, unofficial].
4. **Generate Geometry:** If the number of vertices $n > 3$, generate triangles by iterating $i$ from $0$ to $n-1$, setting $j = (i+1) \pmod n$, and pushing triangles formed by $v_{sorted}[i]$, $C$, and $v_{sorted}[j]$ [S1, unofficial]. If $n \le 3$, push the vertices in sorted order [S1, unofficial].

**Formula:**
The pseudo-angle metric $A(p)$ for a delta vector $p = (\Delta x, \Delta y, \Delta z)$ is defined as [S1, unofficial]:
$$ A(p) = \begin{cases} -1 & \text{if } \Delta x = 0 \text{ and } \Delta y = 0 \\ 2.0 - \frac{\Delta y}{|\Delta x| + |\Delta y|} & \text{if } \Delta x < 0 \\ 4.0 + \frac{\Delta y}{|\Delta x| + |\Delta y|} & \text{if } \Delta x \ge 0 \end{cases} $$
where $\Delta x$ and $\Delta y$ are the $x$ and $y$ components of $p$ [S1, unofficial]. The $z$-component is ignored in the calculation [S1, unofficial].

**Parameters:**
Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Delta:** If a vertex coincides with the centroid ($\Delta x = 0, \Delta y = 0$), the pseudo-angle is defined as $-1$ [S1, unofficial].
- **Degenerate Input:** If all vertices are collinear or identical, the sorting order is arbitrary but stable [G]. The triangle generation will produce degenerate triangles [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_centroid(vertices):
    n = len(vertices)
    if n == 0:
        return (0.0, 0.0, 0.0)
    sum_x = sum(v[0] for v in vertices)
    sum_y = sum(v[1] for v in vertices)
    sum_z = sum(v[2] for v in vertices)
    return (sum_x / n, sum_y / n, sum_z / n)

def pseudo_angle(delta):
    dx = delta[0]
    dy = delta[1]
    if dx == 0.0 and dy == 0.0:
        return -1.0
    denom = abs(dx) + abs(dy)
    val = dy / denom
    if dx < 0.0:
        return 2.0 - val
    else:
        return 4.0 + val

def sort_vertices_by_pseudo_angle(vertices):
    centroid = compute_centroid(vertices)
    vertices_with_angle = []
    for v in vertices:
        delta = (v[0] - centroid[0], v[1] - centroid[1], v[2] - centroid[2])
        angle = pseudo_angle(delta)
        vertices_with_angle.append((v, angle))
    vertices_with_angle.sort(key=lambda item: item[1])
    return [item[0] for item in vertices_with_angle]

def generate_triangle_fan(sorted_vertices, centroid):
    triangles = []
    n = len(sorted_vertices)
    if n > 3:
        for i in range(n):
            j = (i + 1) % n
            triangles.append((sorted_vertices[i], centroid, sorted_vertices[j]))
    else:
        triangles.append(tuple(sorted_vertices))
    return triangles
```

## Subtopics

### [Dynamic Slice Generation](18041-dynamic-slice-generation.md)
Dynamic Slice Generation generates mesh vertices and indices by slicing a bounding box along the view vector, extracting edges where the view distance crosses slice boundaries, and managing edge lifetimes via a priority queue. It differs from static slicing methods by adapting the active edge set to the current view direction in real-time, and from vertex-sorting methods like [Slice Vertex Sorting via Pseudo-Angle](7642-slice-vertex-sorting-via-pseudo-angle.md) by relying on edge traversal rather than post-hoc vertex ordering.

### [Convex Polygon Point Sorting](18324-convex-polygon-point-sorting.md)
This method sorts a set of 3D intersection points that form a convex polygon into a counter-clockwise order around a pivot point, producing a vertex sequence suitable for rendering. It relies on a view-dependent cross-product metric to determine angular order rather than computing a geometric polar angle in a local 2D plane. A variant constructs an origin outside the polygon and uses dot-product comparisons to order vertices into a triangle fan.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Simple to implement; does not require complex geometric projections or local coordinate system transformations [G].
- **Limitations:** The pseudo-angle metric is an approximation and may not perfectly preserve angular order for all convex polygons, especially those with vertices far from the centroid or in specific orientations [G]. It assumes the polygon is roughly planar and convex [G].
- **When to use:** Suitable for real-time volume rendering where simplicity and speed are prioritized over perfect geometric accuracy for complex slice shapes [G].

## Background
This method is derived from the implementation in the repository [Conradyen/Slice-Base-Volume-Rendering](https://github.com/Conradyen/Slice-Base-Volume-Rendering) [S1, unofficial]. It is used in GPU-based volume rendering pipelines to prepare slice geometry for rendering [S1, unofficial].

## Sources
[S1] Conradyen/Slice-Base-Volume-Rendering, https://github.com/Conradyen/Slice-Base-Volume-Rendering, fetched 2026-10-27 (unofficial)
