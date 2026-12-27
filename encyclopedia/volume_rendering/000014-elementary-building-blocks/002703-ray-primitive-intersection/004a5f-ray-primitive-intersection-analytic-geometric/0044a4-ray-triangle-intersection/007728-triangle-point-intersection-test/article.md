# Triangle-Point Intersection Test
Also called: Barycentric Point-in-Triangle Test, Point-in-Triangle Test, TriangleIntersectLine
## Overview
The Triangle-Point Intersection Test determines whether a specific point lies within the interior or boundary of a triangle [G]. It serves as the final validation step in ray-triangle intersection algorithms to verify if a computed intersection point falls inside the triangle's bounds [G]. It distinguishes itself from [Ray-Triangle Intersection](11312-ray-triangle-intersection.md) by operating on a known point rather than solving for the intersection parameter $t$, and from [Point-Triangle Distance](2776-point-triangle-distance.md) by returning a boolean existence check rather than a metric [G].
## How it works
**Inputs:** Triangle vertices $V_0, V_1, V_2 \in \mathbb{R}^3$, test point $P \in \mathbb{R}^3$ [G].
**Outputs:** Boolean indicating whether $P$ is contained within the triangle [G].
**Data Structures:** Edge vectors $E_1 = V_1 - V_0$ and $E_2 = V_2 - V_0$, and offset vector $V = P - V_0$ [G].
**Steps:**
1. Compute edge vectors $E_1$ and $E_2$ originating from $V_0$ [G].
2. Compute vector $V$ from $V_0$ to $P$ [G].
3. Solve for barycentric coordinates $s$ and $t$ such that $V = s E_1 + t E_2$ [G]. This requires projecting onto the triangle's plane and solving the resulting linear system using dot products [G]:
   - $dot00 = E_1 \cdot E_1$
   - $dot01 = E_1 \cdot E_2$
   - $dot02 = E_2 \cdot E_2$
   - $dot11 = E_1 \cdot V$
   - $dot12 = E_2 \cdot V$
   - $invDenom = 1 / (dot00 \cdot dot02 - dot01^2)$
   - $s = (dot02 \cdot dot11 - dot01 \cdot dot12) \cdot invDenom$
   - $t = (dot00 \cdot dot12 - dot01 \cdot dot11) \cdot invDenom$
4. Check bounds: The point is inside the triangle if $s > 0$, $t > 0$, and $s + t \le 1$ [S1, S2].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def triangle_point_intersection(V0, V1, V2, P):
    EPSILON = 1e-9
    def dot(a, b):
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    E1 = (V1[0]-V0[0], V1[1]-V0[1], V1[2]-V0[2])
    E2 = (V2[0]-V0[0], V2[1]-V0[1], V2[2]-V0[2])
    V = (P[0]-V0[0], P[1]-V0[1], P[2]-V0[2])
    dot00 = dot(E1, E1)
    dot01 = dot(E1, E2)
    dot02 = dot(E2, E2)
    dot11 = dot(E1, V)
    dot12 = dot(E2, V)
    denom = dot00 * dot02 - dot01 * dot01
    if abs(denom) < EPSILON:
        return False
    invDenom = 1.0 / denom
    # Solve V = s*E1 + t*E2 using standard barycentric projection [G]
    s = (dot02 * dot11 - dot01 * dot12) * invDenom
    t = (dot00 * dot12 - dot01 * dot11) * invDenom
    return (s > 0) and (t > 0) and (s + t <= 1)
```
**Edge Cases and Pitfalls:**
- Degenerate triangles: If vertices are collinear, the denominator is zero [G].
- Precision: Floating point errors may cause boundary points to fail strict checks; use a small tolerance if necessary [G].
- Coplanarity: The test assumes $P$ lies on the triangle's plane; non-coplanar points yield invalid barycentric coordinates for 3D containment [G].
## Operating characteristics
Not given in the sources.
## Background
The method relies on barycentric coordinate representation, a standard technique in computer graphics for interpolation and containment testing [G]. It is cited in the context of voxelization algorithms for geospatial applications, specifically within the `TriangleIntersectLine` function used to determine if a curve segment intersects a triangle mesh [S1, S2]. The implementation note suggests it can replace higher-level library calls like Rhinocommon's Curve-Mesh intersection when curves are approximated as polylines [S1, S2].
## Sources
[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] Voxelization Algorithms for Geospatial Applications, https://www.researchgate.net/publication/290507635_Voxelization_Algorithms_for_Geospatial_Applications, fetched 2026-11-07
