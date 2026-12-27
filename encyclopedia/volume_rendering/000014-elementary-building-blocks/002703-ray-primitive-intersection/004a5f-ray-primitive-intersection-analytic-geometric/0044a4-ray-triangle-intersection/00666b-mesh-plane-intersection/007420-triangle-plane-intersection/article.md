# Triangle-Plane Intersection

Also called: Plane Intersection Computation

## Overview
Triangle-plane intersection determines whether a triangle intersects a plane, calculating the resulting intersection segment(s) and handling degenerate cases where vertices lie on the plane [S1, unofficial]. It serves as the core geometric primitive for mesh-plane intersection, enabling the extraction of cutting lines from polygonal meshes [S1, unofficial].

## How it works
**Inputs:**
- Triangle vertices: $v_0, v_1, v_2$ (3D points) [S1, unofficial].
- Plane defined by origin $p_{origin}$ and normal $n$ (normalized) [S1, unofficial].

**Outputs:**
- A list of intersection points [S1, unofficial].
- If two distinct points exist, they form an `IntersectionSegment` [S1, unofficial].

**Data Structures:**
- `IntersectionSegment`: struct with fields `Vertex start`, `Vertex end`, `int planeIndex` [S1, unofficial].
- `PlaneIntersection`: struct with fields `std::vector<IntersectionSegment> segments`, `bool visible` [S1, unofficial].
- `Vertex`: 3D point $(x, y, z)$ [S1, unofficial].

**Steps:**
1. **Calculate Distances:** Compute distances $d_0, d_1, d_2$ for vertices $v_0, v_1, v_2$ from the plane [S1, unofficial].
2. **Check for No Intersection:** If $(d_0 > 0 \land d_1 > 0 \land d_2 > 0)$ or $(d_0 < 0 \land d_1 < 0 \land d_2 < 0)$, return false [S1, unofficial].
3. **Identify On-Plane Vertices:** If a vertex's absolute distance is less than $10^{-6}$, mark it as on-plane [S1, unofficial].
4. **Compute Edge Intersections:** For each edge $(v_0, v_1), (v_1, v_2), (v_2, v_0)$, if neither vertex is on the plane and the product of their distances is $\le 0$, calculate the intersection point using $t = d_{start} / (d_{start} - d_{end})$ and add it to the intersections list [S1, unofficial].
5. **Add On-Plane Vertices:** Add all vertices marked as on-plane to the intersections list [S1, unofficial].
6. **Remove Duplicates:** Iterate through the intersections list; if the squared distance between two points is $< 10^{-10}$, remove one, using nested loops where the inner index increments only if no removal occurs [S1, unofficial].
7. **Form Segments:** If the intersections list contains $\ge 2$ points, set `segment.start` to the first point and `segment.end` to the second point, then return true [S1, unofficial]. If exactly 1 point exists, set both `segment.start` and `segment.end` to that point, add $0.0001$ to each coordinate of `segment.end` to create a tiny segment, and return true [S1, unofficial]. If 0 points exist, return false [S1, unofficial].

**Formulas:**
- Point-to-Plane Distance: $d_i = (v_i - p_{origin}) \cdot n$ for $i \in \{0, 1, 2\}$ [S1, unofficial].
- Linear Interpolation: $p_{intersect} = v_{start} + t \cdot (v_{end} - v_{start})$, where $t = \frac{d_{start}}{d_{start} - d_{end}}$ [S1, unofficial].

**Parameters:**
- On-Plane Tolerance: Vertices with absolute distance $< 10^{-6}$ are considered on the plane [S1, unofficial].
- Duplicate Removal Threshold: $10^{-10}$; points with squared distance $< 10^{-10}$ are considered duplicates [S1, unofficial].
- Degenerate Segment Extension: $0.0001$; added to each coordinate of a degenerate segment's end point [S1, unofficial].

**Edge Cases and Pitfalls:**
- Degenerate 1 intersection: If only 1 intersection point exists, set `segment.start` and `segment.end` to that point, then add $0.0001$ to each coordinate of `segment.end` to create a tiny segment [S1, unofficial].
- Precision: Floating-point tolerance thresholds may cause precision issues with very large or very small coordinates [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vertex:
    x: float
    y: float
    z: float
    def __sub__(self, other): return Vertex(self.x - other.x, self.y - other.y, self.z - other.z)
    def __add__(self, other): return Vertex(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, scalar): return Vertex(self.x * scalar, self.y * scalar, self.z * scalar)

class IntersectionSegment:
    start: Vertex
    end: Vertex
    planeIndex: int

def dot(a: Vertex, b: Vertex) -> float:
    return a.x * b.x + a.y * b.y + a.z * b.z

def squared_distance(a: Vertex, b: Vertex) -> float:
    dx = a.x - b.x
    dy = a.y - b.y
    dz = a.z - b.z
    return dx*dx + dy*dy + dz*dz

def triangle_plane_intersection(v0, v1, v2, plane_origin, plane_normal, plane_index):
    # Step 1: Calculate distances
    d0 = dot(v0 - plane_origin, plane_normal)
    d1 = dot(v1 - plane_origin, plane_normal)
    d2 = dot(v2 - plane_origin, plane_normal)

    # Step 2: Check for no intersection
    if (d0 > 0 and d1 > 0 and d2 > 0) or (d0 < 0 and d1 < 0 and d2 < 0):
        return False

    intersections = []
    epsilon = 1e-6

    # Step 4: Compute Edge Intersections
    edges = [(v0, v1, d0, d1), (v1, v2, d1, d2), (v2, v0, d2, d0)]
    for v_start, v_end, d_start, d_end in edges:
        if abs(d_start) < epsilon or abs(d_end) < epsilon:
            continue
        if d_start * d_end <= 0:
            t = d_start / (d_start - d_end)
            p_intersect = v_start + (v_end - v_start) * t
            intersections.append(p_intersect)

    # Step 5: Add On-Plane Vertices
    if abs(d0) < epsilon: intersections.append(v0)
    if abs(d1) < epsilon: intersections.append(v1)
    if abs(d2) < epsilon: intersections.append(v2)

    # Step 6: Remove duplicates
    unique_intersections = []
    for i in range(len(intersections)):
        is_dup = False
        for j in range(len(unique_intersections)):
            if squared_distance(intersections[i], unique_intersections[j]) < 1e-10:
                is_dup = True
                break
        if not is_dup:
            unique_intersections.append(intersections[i])

    # Step 7: Form segments
    if len(unique_intersections) >= 2:
        return [IntersectionSegment(unique_intersections[0], unique_intersections[1], plane_index)]
    elif len(unique_intersections) == 1:
        p = unique_intersections[0]
        seg_end = Vertex(p.x + 0.0001, p.y + 0.0001, p.z + 0.0001)
        return [IntersectionSegment(p, seg_end, plane_index)]
    else:
        return False
```

## Operating characteristics
Not given in the sources.

## Background
The method is described in the context of an exploded volume visualization tool, where mesh-plane intersection is used to cut meshes along cutting planes [S1, unofficial]. For each triangle in the mesh and each cutting plane, the intersection segment is computed using this method [S1, unofficial]. The specific implementation details, including tolerance values and degenerate handling, are derived from the `explodedvolumes` repository [S1, unofficial].

## Sources
[S1] KillaWan/explodedvolumes, https://github.com/KillaWan/explodedvolumes, fetched 2026-10-27 (unofficial)
