# Unsigned Triangle Distance

Also called: Unsigned Triangle, udTriangle

## Overview
Computes the unsigned Euclidean distance from a query point to a triangle defined by three vertices [S1, unofficial]. It distinguishes between the case where the point projects inside the triangle's area (returning the distance to the nearest edge) and the case where it projects outside (returning the distance to the triangle's plane) [S1, unofficial]. It is distinguished from [Signed Triangle Distance](7233-signed-triangle-distance.md) by returning only the magnitude of the distance without indicating inside or outside status, and from [Point-Triangle Distance](2776-point-triangle-distance.md) by using a specific sign-based projection test rather than general quadratic programming logic [S1, unofficial].

## How it works
**Inputs:**
- `p`: `vec3`, the query point [S1, unofficial].
- `a`, `b`, `c`: `vec3`, the three vertices of the triangle [S1, unofficial].

**Outputs:**
- `float`: The unsigned Euclidean distance [S1, unofficial].

**Data Structures:**
- No complex data structures. Uses temporary `vec3` variables for edge vectors and point-to-vertex vectors [S1, unofficial].

**Steps:**
1. Compute edge vectors: $\mathbf{ba} = \mathbf{b} - \mathbf{a}$, $\mathbf{cb} = \mathbf{c} - \mathbf{b}$, $\mathbf{ac} = \mathbf{a} - \mathbf{c}$ [S1, unofficial].
2. Compute point-to-vertex vectors: $\mathbf{pa} = \mathbf{p} - \mathbf{a}$, $\mathbf{pb} = \mathbf{p} - \mathbf{b}$, $\mathbf{pc} = \mathbf{p} - \mathbf{c}$ [S1, unofficial].
3. Compute the triangle normal: $\mathbf{nor} = \mathbf{ba} \times \mathbf{ac}$ [S1, unofficial].
4. Determine if the point projects inside the triangle using the sign of the cross products with the normal [S1, unofficial]. The condition is $\text{sign}(\mathbf{ba} \times \mathbf{nor} \cdot \mathbf{pa}) + \text{sign}(\mathbf{cb} \times \mathbf{nor} \cdot \mathbf{pb}) + \text{sign}(\mathbf{ac} \times \mathbf{nor} \cdot \mathbf{pc}) < 2.0$ [S1, unofficial]. Since $\mathbf{nor}$ is perpendicular to the triangle plane, $\mathbf{ba} \times \mathbf{nor}$ is parallel to the plane and perpendicular to $\mathbf{ba}$, so the dot product with $\mathbf{pa}$ checks the barycentric coordinate sign relative to edge $\mathbf{ba}$ [G].
5. If inside: compute the squared distance to each edge [S1, unofficial]. For an edge defined by vector $\mathbf{e}$ and point-to-start vector $\mathbf{v}$, the closest point on the segment is $\mathbf{e} \cdot \text{clamp}(\frac{\mathbf{e} \cdot \mathbf{v}}{\|\mathbf{e}\|^2}, 0, 1)$ [S1, unofficial]. The squared distance is $\|\mathbf{e} \cdot \text{clamp}(\frac{\mathbf{e} \cdot \mathbf{v}}{\|\mathbf{e}\|^2}, 0, 1) - \mathbf{v}\|^2$ [S1, unofficial]. Return the minimum of the squared distances to edges $\mathbf{ba}$, $\mathbf{cb}$, and $\mathbf{ac}$ [S1, unofficial].
6. If outside: return the squared distance to the plane containing the triangle: $\frac{(\mathbf{nor} \cdot \mathbf{pa})^2}{\|\mathbf{nor}\|^2}$ [S1, unofficial].
7. Return the square root of the computed squared distance to obtain the Euclidean distance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(u, v): return u[0]*v[0] + u[1]*v[1] + u[2]*v[2]
def cross(u, v): return (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
def dot2(v): return dot(v, v)
def sign(x): return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)
def clamp(x, lo, hi): return max(lo, min(hi, x))

def udTriangle(p, a, b, c):
    ba = (b[0]-a[0], b[1]-a[1], b[2]-a[2])
    pa = (p[0]-a[0], p[1]-a[1], p[2]-a[2])
    cb = (c[0]-b[0], c[1]-b[1], c[2]-b[2])
    pb = (p[0]-b[0], p[1]-b[1], p[2]-b[2])
    ac = (a[0]-c[0], a[1]-c[1], a[2]-c[2])
    pc = (p[0]-c[0], p[1]-c[1], p[2]-c[2])
    nor = cross(ba, ac)

    s1 = sign(dot(cross(ba, nor), pa))
    s2 = sign(dot(cross(cb, nor), pb))
    s3 = sign(dot(cross(ac, nor), pc))

    if (s1 + s2 + s3) < 2.0:
        def proj_sq(e, v):
            t = clamp(dot(e, v) / dot2(e), 0.0, 1.0)
            diff = (e[0]*t - v[0], e[1]*t - v[1], e[2]*t - v[2])
            return dot2(diff)
        return math.sqrt(min(min(proj_sq(ba, pa), proj_sq(cb, pb)), proj_sq(ac, pc)))
    else:
        return math.sqrt(dot(nor, pa)**2 / dot2(nor))
```

**Parameters:**
- `a, b, c`: `vec3`, the three vertices of the triangle [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Degenerate Triangle:** If $\mathbf{a}, \mathbf{b}, \mathbf{c}$ are collinear, $\mathbf{nor}$ is zero [G]. Division by `dot2(nor)` will result in NaN or infinity [G]. The source does not explicitly handle this [S1, unofficial].
- **Precision:** The `sign` function is sensitive to floating-point errors near the edges. Points exactly on the boundary may yield inconsistent results depending on the implementation of `sign` (e.g., `sign(0)`) [G].
- **Winding:** The sign test logic depends on the winding order of $\mathbf{a}, \mathbf{b}, \mathbf{c}$ relative to the normal direction [S1, unofficial].

## Subtopics

### [Triangle Circum-Center Calculation](7233-triangle-circum-center-calculation.md)
Computes the circum-center and circum-radius of a triangle defined by three vertices $\mathbf{a}, \mathbf{b}, \mathbf{c}$. It is used to derive bounding spheres for triangle-based leaf nodes in volume rendering.

## Operating characteristics
- **Time Complexity:** $O(1)$. Constant number of arithmetic operations [G].
- **Memory Complexity:** $O(1)$. No dynamic memory allocation [G].
- **Strengths:** Simple implementation, efficient for GPU shaders [S1, unofficial].
- **Limitations:** Does not provide signed distance. Sensitive to degenerate triangles. The sign test assumes consistent winding order [S1, unofficial].
- **When to use:** When only the unsigned distance is needed and performance is critical [G].

## Background
The method is derived from the GLSL SDF primitives library by Mark Lundin [S1, unofficial]. It is commonly used in ray marching and volume rendering for mesh-based SDF generation [G]. The signed variant is discussed in the context of volume data generation from triangle meshes [S2, unofficial].

## Sources
[S1] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
[S2] Volume Data Generation from Triangle Meshes Using the Signed Distance Function, https://openalex.org/W2799335929, fetched 2026-10-26 (unofficial)
