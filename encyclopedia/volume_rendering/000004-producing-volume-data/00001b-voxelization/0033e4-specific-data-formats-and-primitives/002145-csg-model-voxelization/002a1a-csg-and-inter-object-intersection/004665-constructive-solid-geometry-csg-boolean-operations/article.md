# Constructive Solid Geometry (CSG) Boolean Operations

Also called: BSP Clipping, Mesh Boolean Operations

## Overview
Computes boolean combinations (union, subtract, intersect, xor, stencil) of two polygonal meshes by partitioning space and clipping polygon sets against each other's BSP trees [G]. Unlike voxel-based methods such as [Solid Voxel CSG](7222-csg-and-inter-object-intersection-solid-voxel-csg.md), this approach operates directly on polygonal meshes, avoiding grid quantization but requiring robust plane tests [G].

## How it works
**Inputs:** Two polygonal meshes, $M_A$ and $M_B$, defined by sets of polygons [G].
**Outputs:** A result polygonal mesh $M_R$ representing the boolean operation [G].

**Data Structures:**
*   **Polygon:** Defined by an ordered list of vertices and a unit normal vector [G].
*   **BSP Tree:** A binary tree where each node contains a splitting plane [G]. Left children represent space "behind" or "less than" the plane; right children represent space "in front of" or "greater than" the plane [G].

**Steps:**

1.  **Bounding Volume Test:**
    Compute the bounding volumes (e.g., AABBs) for $M_A$ and $M_B$. If they do not intersect, return an empty mesh or handle as a degenerate case [G]. If they intersect, proceed.

2.  **Clip $M_A$ against $M_B$'s BSP:**
    a. Construct a BSP tree from the polygons of $M_B$ [G].
    b. Clip the polygon set of $M_A$ against this BSP tree [G].
    c. Retain only polygons strictly greater than the BSP planes [G].
    d. Let the clipped set be $ap$ and the boundary outputs be $aout$ [G].

3.  **Clip $M_B$ against $M_A$'s BSP:**
    a. Construct a BSP tree from the polygons of $M_A$ [G].
    b. Clip the polygon set of $M_B$ against this BSP tree [G].
    c. Retain polygons greater than or equal to the BSP planes for Union, or less than for Subtraction [G].
    d. Let the clipped set be $bp$ and the boundary outputs be $bout$ [G].

4.  **Combine Results:**
    Concatenate the boundary outputs and the clipped polygons to form the result mesh $M_R = aout \cup bout \cup ap \cup bp$ [G].

5.  **Adjust Winding/Normals:**
    For subtraction ($M_A - M_B$), invert the winding/normal of the clipped polygons from the subtracted mesh ($bp$) to ensure consistent outward-facing normals [G].

**Pitfalls:**
*   **Non-intersecting bounds:** Must be handled explicitly to avoid unnecessary BSP tree construction and clipping overhead [G].
*   **Coplanar polygons:** During plane splitting, coplanar polygons must be assigned to the correct side based on the normal dot product to prevent degenerate geometry or incorrect boolean results [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def plane_dist(plane, point):
    return dot(plane.normal, point) - plane.distance

class Plane:
    def __init__(self, normal, distance):
        self.normal = normal
        self.distance = distance

class BSPNode:
    def __init__(self, plane=None, front=None, back=None):
        self.plane = plane
        self.front = front
        self.back = back

class Polygon:
    def __init__(self, vertices, normal):
        self.vertices = vertices
        self.normal = normal

class Mesh:
    def __init__(self, polygons):
        self.polygons = polygons
        if polygons:
            xs = [v[0] for p in polygons for v in p.vertices]
            ys = [v[1] for p in polygons for v in p.vertices]
            zs = [v[2] for p in polygons for v in p.vertices]
            self.bounds = (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))
        else:
            self.bounds = (0, 0, 0, 0, 0, 0)

def bounds_intersect(b1, b2):
    return not (b1[3] < b2[0] or b1[4] < b2[1] or b1[5] < b2[2] or
                b2[3] < b1[0] or b2[4] < b1[1] or b2[5] < b1[2])

def build_bsp_tree(polygons):
    if not polygons:
        return None
    plane = Plane(normal=polygons[0].normal, distance=dot(polygons[0].normal, polygons[0].vertices[0]))
    front_polys, back_polys = [], []
    for p in polygons[1:]:
        d = plane_dist(plane, p.vertices[0])
        if d > 0:
            front_polys.append(p)
        elif d < 0:
            back_polys.append(p)
        else:
            # Coplanar polygons assigned to correct side based on normal dot product
            if dot(plane.normal, p.normal) > 0:
                front_polys.append(p)
            else:
                back_polys.append(p)
    return BSPNode(plane, build_bsp_tree(front_polys), build_bsp_tree(back_polys))

def split_polygon(poly, plane):
    front_verts, back_verts = [], []
    for i in range(len(poly.vertices)):
        v1 = poly.vertices[i]
        v2 = poly.vertices[(i + 1) % len(poly.vertices)]
        d1 = plane_dist(plane, v1)
        d2 = plane_dist(plane, v2)
        if d1 >= 0: front_verts.append(v1)
        if d2 >= 0: front_verts.append(v2)
        if d1 <= 0: back_verts.append(v1)
        if d2 <= 0: back_verts.append(v2)
        if d1 * d2 < 0:
            t = d1 / (d1 - d2)
            inter = (v1[0]+t*(v2[0]-v1[0]), v1[1]+t*(v2[1]-v1[1]), v1[2]+t*(v2[2]-v1[2]))
            front_verts.append(inter)
            back_verts.append(inter)
    return Polygon(front_verts, poly.normal), Polygon(back_verts, poly.normal)

def clip_polygons(polygons, bsp, keep_front, keep_back):
    clipped, boundary = [], []
    if bsp is None:
        return (polygons if keep_front else []) + (polygons if keep_back else []), boundary
    for poly in polygons:
        d = plane_dist(bsp.plane, poly.vertices[0])
        if d > 0:
            c, b = clip_polygons([poly], bsp.front, keep_front, keep_back)
            clipped.extend(c)
            boundary.extend(b)
        elif d < 0:
            c, b = clip_polygons([poly], bsp.back, keep_front, keep_back)
            clipped.extend(c)
            boundary.extend(b)
        else:
            boundary.append(poly)
    return clipped, boundary

def csg_boolean(mesh_a, mesh_b, operation):
    if not bounds_intersect(mesh_a.bounds, mesh_b.bounds):
        return Mesh([])

    bsp_b = build_bsp_tree(mesh_b.polygons)
    ap, aout = clip_polygons(mesh_a.polygons, bsp_b, keep_front=True, keep_back=False)

    bsp_a = build_bsp_tree(mesh_a.polygons)
    if operation == 'union':
        bp, bout = clip_polygons(mesh_b.polygons, bsp_a, keep_front=True, keep_back=False)
    elif operation == 'subtract':
        bp, bout = clip_polygons(mesh_b.polygons, bsp_a, keep_front=False, keep_back=True)
    else:
        bp, bout = clip_polygons(mesh_b.polygons, bsp_a, keep_front=True, keep_back=True)

    result_polys = aout + bout + ap + bp

    if operation == 'subtract':
        for p in bp:
            p.normal = (-p.normal[0], -p.normal[1], -p.normal[2])
            p.vertices.reverse()

    return Mesh(result_polys)
```

## Operating characteristics
*   **Time Complexity:** Depends on the complexity of the meshes and the balance of the BSP trees [G]. In the worst case, clipping a polygon against a BSP tree is $O(N)$, and clipping all polygons is $O(N \cdot M)$ where $N, M$ are polygon counts [G]. Construction of BSP trees is $O(N \log N)$ on average [G].
*   **Memory Complexity:** $O(N + M)$ to store the BSP trees and intermediate polygon sets [G].
*   **Strengths:** Produces watertight, manifold meshes with sharp features and no grid quantization artifacts [G]. Suitable for 3D printing and CAD applications where precision is critical [G].
*   **Limitations:** Requires robust geometric predicates and exact arithmetic to handle coplanar and nearly coplanar cases [G]. Can be slow for highly complex meshes with many polygons [G]. Numerical instability can lead to non-manifold geometry or holes if not handled carefully [G].
*   **When to use:** When high-fidelity, watertight polygonal meshes are required from boolean operations, and the input meshes are not excessively complex [G].
*   **When not to use:** For real-time applications with very high polygon counts, or when approximate results are acceptable and voxel-based methods are preferred for simplicity [G].

## Background
The method is based on the principle of Constructive Solid Geometry (CSG) using BSP trees for mesh clipping [G]. It differs from voxel-based marching cubes by operating directly on polygonal meshes [G]. The approach is implemented in the Euclid Swift library for mesh boolean operations [G]. The author of the reference implementation notes the need for an easily understood and implemented solution without complicated maths or third-party libraries [S1, unofficial].

## Sources
[S1] andygeers/DualMarchingCuboids, https://github.com/andygeers/DualMarchingCuboids, fetched 2026-10-26 (unofficial)
