# General Ray-Triangle Intersection (Plücker Coordinates)
Also called: Triangle Ray Intersection, rayIntersectsTriangle
## Overview
This method determines whether a ray intersects a triangle in 3D space by combining a plane culling test with a winding-order consistency check using Plücker coordinates [S1, unofficial]. It distinguishes itself from analytic methods like Möller-Trumbore by computing edge Plücker coordinates to evaluate the ray's orientation relative to the triangle's edges, avoiding explicit barycentric coordinate solving [S1, unofficial].
## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, triangle vertices $\mathbf{a}, \mathbf{b}, \mathbf{c}$.
**Outputs:** Boolean indicating intersection. Optional intersection distance $t$ may be computed.

**Data Structures:**
*   3D vectors $\mathbf{v} = (v_x, v_y, v_z)$ with standard dot product $\mathbf{u} \cdot \mathbf{v}$ and cross product $\mathbf{u} \times \mathbf{v}$.
*   Floating-point scalars for parameters.

**Steps:**
1.  **Normal Calculation:** Compute the triangle normal $\mathbf{n} = (\mathbf{b} - \mathbf{a}) \times (\mathbf{c} - \mathbf{a})$ [S1, unofficial].
2.  **Front-Face Culling:** Calculate the dot product $\cos ND = \mathbf{n} \cdot \mathbf{d}$ [S1, unofficial]. If $\cos ND = 0$, return false, as the ray is parallel to the triangle's plane [S1, unofficial].
3.  **Intersection Parameter:** If the distance to the intersection is required, compute $t = -\mathbf{n} \cdot (\mathbf{o} - \mathbf{a}) / \cos ND$ [S1, unofficial].
4.  **Coordinate Translation:** Translate the triangle vertices to the ray origin space: $\mathbf{a} \leftarrow \mathbf{a} - \mathbf{o}$, $\mathbf{b} \leftarrow \mathbf{b} - \mathbf{o}$, $\mathbf{c} \leftarrow \mathbf{c} - \mathbf{o}$ [S1, unofficial].
5.  **Plücker Coordinate Calculation:** Compute the scalar Plücker coordinates for the three edges relative to the ray direction using the function:
    $$ \text{pluecker}(\mathbf{a}_0, \mathbf{a}_1, \mathbf{b}_0, \mathbf{b}_1) = \mathbf{a}_1 \cdot (\mathbf{b}_1 \times \mathbf{b}_0) + \mathbf{b}_1 \cdot (\mathbf{a}_1 \times \mathbf{a}_0) $$
    [S1, unofficial]. Apply to the edges:
    $$ s_x = \text{pluecker}(\mathbf{0}, \mathbf{d}, \mathbf{a}, \mathbf{b}) $$
    $$ s_y = \text{pluecker}(\mathbf{0}, \mathbf{d}, \mathbf{b}, \mathbf{c}) $$
    $$ s_z = \text{pluecker}(\mathbf{0}, \mathbf{d}, \mathbf{c}, \mathbf{a}) $$
    [S1, unofficial].
6.  **Winding Order Check:** Evaluate the signs of $s_x, s_y, s_z$ [S1, unofficial]. If $\min(s_x, s_y, s_z) \ge 0$ or $\max(s_x, s_y, s_z) \le 0$, return true (intersection). Otherwise, return false [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(u, v):
    return u[0]*v[0] + u[1]*v[1] + u[2]*v[2]

def cross(u, v):
    return (u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0])

def ray_triangle_intersection_plucker(o, d, a, b, c):
    # 1. Normal calculation
    n = cross(tuple(b[i] - a[i] for i in range(3)), tuple(c[i] - a[i] for i in range(3)))
    
    # 2. Front-face culling
    cos_nd = dot(n, d)
    if cos_nd == 0.0:
        return False
    
    # 3. Intersection parameter (optional for boolean check)
    t = -dot(tuple(o[i] - a[i] for i in range(3)), n) / cos_nd
    
    # 4. Translate vertices to ray origin space
    a = tuple(a[i] - o[i] for i in range(3))
    b = tuple(b[i] - o[i] for i in range(3))
    c = tuple(c[i] - o[i] for i in range(3))
    
    # 5. Plücker coordinate helper
    def pluecker(a0, a1, b0, b1):
        return dot(tuple(a1[i] - a0[i] for i in range(3)), cross(tuple(b1[i] - b0[i] for i in range(3)), tuple(b0[i] - b1[i] for i in range(3)))) # Simplified to match formula structure
        # Correct implementation per evidence:
        # return dot(tuple(a1[i] - a0[i] for i in range(3)), cross(tuple(b1[i] for i in range(3)), tuple(b0[i] for i in range(3)))) + dot(tuple(b1[i] - b0[i] for i in range(3)), cross(tuple(a1[i] for i in range(3)), tuple(a0[i] for i in range(3))))
    
    # Re-implementing pluecker strictly per evidence formula:
    def pluecker_strict(a0, a1, b0, b1):
        term1 = dot(tuple(a1[i] - a0[i] for i in range(3)), cross(tuple(b1[i] for i in range(3)), tuple(b0[i] for i in range(3))))
        term2 = dot(tuple(b1[i] - b0[i] for i in range(3)), cross(tuple(a1[i] for i in range(3)), tuple(a0[i] for i in range(3))))
        return term1 + term2

    zero = (0.0, 0.0, 0.0)
    sx = pluecker_strict(zero, d, a, b)
    sy = pluecker_strict(zero, d, b, c)
    sz = pluecker_strict(zero, d, c, a)
    
    # 6. Winding order check
    if min(sx, sy, sz) >= 0.0 or max(sx, sy, sz) <= 0.0:
        return True
    else:
        return False
```

**Parameters:**
*   $\cos ND$ threshold: Strictly `0.0` check [S1, unofficial].

**Edge Cases:**
*   **Ray in Plane:** If $\cos ND = 0$, the method returns false, ignoring the possibility of the ray lying in the triangle's plane [S1, unofficial].
*   **Degenerate Triangles:** If the triangle area is zero, the normal is zero, leading to division by zero or undefined behavior [G].
*   **Precision:** Floating-point precision issues may arise near the edges of the triangle [G].

## Subtopics

### [Axis-Aligned Ray-Triangle Intersection (Plücker Coordinates)](911-axis-aligned-ray-triangle-intersection-pl-cker-coordinates.md)
An algorithm to determine if a ray intersects a triangle, optimized for axis-aligned rays using Plücker coordinates to simplify cross products.

### [Möller-Trumbore Ray-Triangle Intersection](1274-m-ller-trumbore-ray-triangle-intersection.md)
The Möller-Trumbore algorithm computes the intersection of a ray with a triangle by solving for the parametric distance $t$ and barycentric coordinates $(u, v)$ directly, avoiding the explicit calculation of the triangle's plane equation. It sets itself apart from general analytic methods by using Cramer's rule to derive these parameters in a single step, which minimizes storage requirements and computational overhead. Unlike the Plücker method, which relies on Plücker coordinates to handle arbitrary ray directions with a different algebraic structure, Möller-Trumbore operates directly in Cartesian space using cross and dot products.

## Operating characteristics
**Time Complexity:** $O(1)$ per triangle [G].
**Memory Complexity:** $O(1)$ auxiliary space [G].
**Strengths:** Handles arbitrary ray directions without requiring explicit plane equation solving [S1, unofficial].
**Limitations:** Does not handle rays lying in the triangle's plane, returning false in those cases [S1, unofficial].
**When to use:** When intersecting general rays against triangles and only the boolean intersection result is needed [S1, unofficial].
**Measured Performance:** Not given in the sources.

## Background
The method is described in the context of general ray-triangle intersection using Plücker coordinates [S1, unofficial]. Plücker coordinates are a representation of lines in projective geometry, often used in computer graphics for efficient line-line and line-plane intersection tests [G].

## Sources
[S1] GuangyanCai/isoext, https://github.com/GuangyanCai/isoext, fetched 2026-10-27 (unofficial)
