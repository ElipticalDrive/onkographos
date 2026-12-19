# Mesh-Plane Intersection

Also called: Parallel Mesh-Plane Intersection, computePlaneIntersections

## Overview
Mesh-Plane Intersection computes the geometric intersection segments between a polygonal mesh and a set of cutting planes [S1, unofficial]. Unlike [Ray-Triangle Intersection](11312-ray-triangle-intersection.md), which yields a single point or none for a single ray, this method yields line segments representing the cross-section of each triangle by the plane [S1, unofficial].

## How it works
**Inputs:**
- `mesh`: A polygonal mesh containing a list of vertices and a list of triangle indices.
- `planes`: A list of cutting planes.

**Outputs:**
- `intersection`: A structure containing a list of `IntersectionSegment` objects and a boolean `visible` flag.

**Data Structures:**
- `Vertex`: A 3-component float vector $(x, y, z)$.
- `IntersectionSegment`: Contains `start` (Vertex), `end` (Vertex), and `planeIndex` (size_t).
- `threadSafeSegments`: A shared vector of `IntersectionSegment` used for parallel accumulation.

**Algorithm Steps:**
1. **Validation**: Check if `mesh.vertices` or `mesh.indices` is empty. If so, set `intersection.visible = false` and return immediately to prevent crashes [S1, unofficial].
2. **Parallel Iteration**: Iterate over each plane in `planes` using parallel execution (e.g., OpenMP) [S1, unofficial].
3. **Triangle Iteration**: For each plane, iterate over the mesh indices in steps of 3. Let the current index be $i$. The triangle vertices are $v_0 = \text{mesh.vertices}[\text{mesh.indices}[i]]$, $v_1 = \text{mesh.vertices}[\text{mesh.indices}[i+1]]$, and $v_2 = \text{mesh.vertices}[\text{mesh.indices}[i+2]]$ [S1, unofficial].
4. **Triangle-Plane Intersection**: Call `trianglePlaneIntersection(v0, v1, v2, plane, segment)` to compute the intersection segment [S1, unofficial].
5. **Segment Assignment**: If an intersection exists, assign `segment.planeIndex = planeIdx` (the current plane's index) [S1, unofficial].
6. **Accumulation**: Push the valid segment into a local buffer `localSegments` [S1, unofficial].
7. **Merge**: After processing all triangles for a plane, merge `localSegments` into the shared `threadSafeSegments` vector under a critical section [S1, unofficial].
8. **Result Assignment**: Assign the merged segments to the result: `intersection.segments = std::move(threadSafeSegments)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vertex:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

class IntersectionSegment:
    def __init__(self, start, end):
        self.start = start
        self.end = end
        self.planeIndex = None

class Intersection:
    def __init__(self, visible, segments):
        self.visible = visible
        self.segments = segments

def meshPlaneIntersection(mesh, planes):
    if not mesh.vertices or not mesh.indices:
        return Intersection(visible=False, segments=[])
    
    threadSafeSegments = []
    
    for planeIdx in range(len(planes)):
        plane = planes[planeIdx]
        localSegments = []
        
        for i in range(0, len(mesh.indices), 3):
            v0 = mesh.vertices[mesh.indices[i]]
            v1 = mesh.vertices[mesh.indices[i+1]]
            v2 = mesh.vertices[mesh.indices[i+2]]
            
            segment = trianglePlaneIntersection(v0, v1, v2, plane)
            if segment is not None:
                segment.planeIndex = planeIdx
                localSegments.append(segment)
                
        for seg in localSegments:
            threadSafeSegments.append(seg)
            
    return Intersection(visible=True, segments=threadSafeSegments)

def trianglePlaneIntersection(v0, v1, v2, plane):
    # Compute signed distances from vertices to plane [G]
    d0 = v0.x * plane.normal.x + v0.y * plane.normal.y + v0.z * plane.normal.z - plane.d
    d1 = v1.x * plane.normal.x + v1.y * plane.normal.y + v1.z * plane.normal.z - plane.d
    d2 = v2.x * plane.normal.x + v2.y * plane.normal.y + v2.z * plane.normal.z - plane.d
    
    # If all vertices are strictly on the same side, no intersection
    if (d0 > 0 and d1 > 0 and d2 > 0) or (d0 < 0 and d1 < 0 and d2 < 0):
        return None
        
    points = []
    if (d0 >= 0) != (d1 >= 0):
        t = d0 / (d0 - d1)
        points.append(Vertex(v0.x*(1-t) + v1.x*t, v0.y*(1-t) + v1.y*t, v0.z*(1-t) + v1.z*t))
    if (d1 >= 0) != (d2 >= 0):
        t = d1 / (d1 - d2)
        points.append(Vertex(v1.x*(1-t) + v2.x*t, v1.y*(1-t) + v2.y*t, v1.z*(1-t) + v2.z*t))
    if (d2 >= 0) != (d0 >= 0):
        t = d2 / (d2 - d0)
        points.append(Vertex(v2.x*(1-t) + v0.x*t, v2.y*(1-t) + v0.y*t, v2.z*(1-t) + v0.z*t))
        
    if len(points) < 2:
        return None
    return IntersectionSegment(start=points[0], end=points[1])
```

## Subtopics

### [Triangle-Plane Intersection](22936-triangle-plane-intersection.md)
Triangle-plane intersection determines whether a triangle intersects a plane, calculating the resulting intersection segment(s) and handling degenerate cases where vertices lie on the plane. It serves as the core geometric primitive for mesh-plane intersection, enabling the extraction of cutting lines from polygonal meshes. Unlike ray-triangle intersection which yields a single point or none, this method yields a line segment (or points) representing the cross-section of the triangle by the plane.

## Operating characteristics
**Time Complexity:** $O(N \cdot P)$, where $N$ is the number of triangles and $P$ is the number of planes. The parallel implementation distributes the plane iteration across threads [S1, unofficial].
**Memory Complexity:** $O(S)$, where $S$ is the number of resulting intersection segments [S1, unofficial].
**Strengths:** Parallelizable across planes [S1, unofficial].
**Limitations:** Requires a critical section for merging results, which may limit scalability on many-core architectures [S1, unofficial].

## Background
The method is described in the context of the `explodedvolumes` project [S1, unofficial].

## Sources
[S1] KillaWan/explodedvolumes, https://github.com/KillaWan/explodedvolumes, fetched 2026-10-27 (unofficial)
