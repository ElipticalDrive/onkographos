# Mesh-Plane Intersection

Also called: Parallel Mesh-Plane Intersection, computePlaneIntersections

## Overview
Mesh-Plane Intersection computes the geometric intersection segments between a polygonal mesh and a set of cutting planes [S1, unofficial]. It serves as the core geometric primitive for mesh-plane intersection, enabling the extraction of cutting lines from polygonal meshes [S1, unofficial].

## How it works
**Inputs:**
- `mesh`: A polygonal mesh containing a list of vertices and a list of triangle indices.
- `planes`: A list of cutting planes, each defined by a normal vector $\mathbf{n}$ and a scalar offset $D$.

**Outputs:**
- `intersection`: A structure containing a list of `IntersectionSegment` objects and a boolean `visible` flag.

**Data Structures:**
- `Vertex`: A 3-component float vector $(x, y, z)$.
- `IntersectionSegment`: Contains `start` (Vertex), `end` (Vertex), and `planeIndex` (size_t).
- `threadSafeSegments`: A shared vector of `IntersectionSegment` used for parallel accumulation.

**Algorithm Steps:**
1. **Validation**: Check if `mesh.vertices` or `mesh.indices` is empty. If so, set `intersection.visible = false` and return immediately to prevent crashes [S1, unofficial].
2. **Parallel Iteration**: Iterate over each cutting plane in parallel using OpenMP [S1, unofficial].
3. **Triangle Iteration**: For each plane, iterate over the mesh indices in steps of 3 [S1, unofficial].
4. **Triangle-Plane Intersection**: Call `trianglePlaneIntersection(v0, v1, v2, plane, segment)` to compute the intersection segment [S1, unofficial].
5. **Segment Assignment**: If an intersection exists, assign `segment.planeIndex = planeIdx` and push to `localSegments` [S1, unofficial].
6. **Merge**: After processing all triangles for a plane, merge `localSegments` into the shared `threadSafeSegments` vector under a critical section [S1, unofficial].
7. **Result Assignment**: Assign the merged segments to the result: `intersection.segments = std::move(threadSafeSegments)` [S1, unofficial].

**Formulas:**
The distance of a vertex $\mathbf{v}$ from a plane is computed as $d = \mathbf{v} \cdot \mathbf{n} - D$ [G]. Intersection points along an edge between vertices $\mathbf{v}_a$ and $\mathbf{v}_b$ with signed distances $d_a$ and $d_b$ are interpolated as $\mathbf{p} = \mathbf{v}_a + \frac{d_a}{d_a - d_b}(\mathbf{v}_b - \mathbf{v}_a)$ [G].

**Parameters:**
- Parallelization: OpenMP `#pragma omp parallel for` [S1, unofficial].
- Thread safety: `#pragma omp critical` for segment merging [S1, unofficial].

**Edge Cases and Pitfalls:**
- Empty meshes trigger an early return with `intersection.visible = false` to prevent crashes [S1, unofficial].
- Degenerate cases (vertices on the plane, coplanar triangles) are handled by the triangle-plane intersection primitive, which returns `None` or a single point when fewer than two intersection points are found [G].
- Precision limits near coplanar configurations may cause missed intersections; standard epsilon checks are recommended but not specified in the sources [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mesh_plane_intersection(mesh, planes):
    # Validation: Check if mesh.vertices or mesh.indices is empty [S1, unofficial]
    if not mesh.vertices or not mesh.indices:
        return Intersection(visible=False, segments=[])

    thread_safe_segments = []

    # Parallel iteration over planes [S1, unofficial]
    for plane_idx in range(len(planes)):
        plane = planes[plane_idx]
        local_segments = []

        # Triangle iteration in steps of 3 [S1, unofficial]
        for i in range(0, len(mesh.indices), 3):
            v0 = mesh.vertices[mesh.indices[i]]
            v1 = mesh.vertices[mesh.indices[i+1]]
            v2 = mesh.vertices[mesh.indices[i+2]]

            # Triangle-plane intersection [S1, unofficial]
            segment = triangle_plane_intersection(v0, v1, v2, plane)

            if segment is not None:
                segment.plane_index = plane_idx
                local_segments.append(segment)

        # Merge localSegments into shared threadSafeSegments under a critical section [S1, unofficial]
        for seg in local_segments:
            thread_safe_segments.append(seg)

    # Result assignment [S1, unofficial]
    return Intersection(visible=True, segments=thread_safe_segments)

def triangle_plane_intersection(v0, v1, v2, plane):
    # Standard plane-triangle intersection algorithm [G]
    d0 = dot(v0, plane.normal) - plane.d
    d1 = dot(v1, plane.normal) - plane.d
    d2 = dot(v2, plane.normal) - plane.d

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
Triangle-plane intersection determines whether a triangle intersects a plane, calculating the resulting intersection segment(s) and handling degenerate cases where vertices lie on the plane. It serves as the core geometric primitive for mesh-plane intersection, enabling the extraction of cutting lines from polygonal meshes.

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Strengths:** Parallelizable across planes [S1, unofficial].
**Limitations:** Not given in the sources.

## Background
The method is described in the context of the `explodedvolumes` project [S1, unofficial].

## Sources
[S1] KillaWan/explodedvolumes, https://github.com/KillaWan/explodedvolumes, fetched 2026-10-27 (unofficial)
