# Barycentric Coordinate Calculation
Also called: Barycentric Coordinates, Point-in-Triangle Barycentric Coordinates
## Overview
Computes the barycentric coordinates of a 3D point relative to a triangle defined by three vertices [S1, unofficial]. It solves the problem of determining a point's position within a triangle's local coordinate system by projecting the point onto the triangle's plane and calculating the relative areas of sub-triangles [S1, unofficial]. It differs from [Point-Triangle Distance](2776-point-triangle-distance.md) by returning the raw interpolation weights rather than the closest point or distance, and from [Triangle Coverage Test](11579-triangle-coverage-test.md) by providing continuous coordinate values rather than a binary inside/outside result [G].
## How it works
**Inputs:** A 3D point $P$ and three triangle vertices $P_1, P_2, P_3$ [S1, unofficial].
**Outputs:** A triplet of barycentric coordinates $(\lambda_1, \lambda_2, \lambda_3)$ such that $P_{proj} = \lambda_1 P_1 + \lambda_2 P_2 + \lambda_3 P_3$ and $\lambda_1 + \lambda_2 + \lambda_3 = 1$ [S1, unofficial].

**Data Structures:**
- `Vector3`: A 3D vector type with components $(x, y, z)$ [G].
- `float`: 32-bit floating-point number [G].

**Steps:**
1.  **Compute Normal:** Calculate the unnormalized triangle normal vector $N$ using the cross product of two edge vectors:
    $$N = (P_2 - P_1) \times (P_3 - P_1)$$ [S1, unofficial].
2.  **Project Point:** Project the input point $P$ onto the plane defined by the triangle [S1, unofficial]. Let $D = P - P_1$. The projection $P_{proj}$ is:
    $$P_{proj} = P - \frac{D \cdot N}{\|N\|^2} N$$ [S1, unofficial].
3.  **Calculate Sub-triangle Areas:** Compute the areas of the three sub-triangles formed by $P_{proj}$ and the triangle vertices [S1, unofficial]. The area of a triangle with vertices $A, B, C$ is:
    $$\text{Area}(A, B, C) = \frac{\|(B - A) \times (C - A)\|}{2}$$ [S1, unofficial].
    Specifically:
    -   $A_1 = \text{Area}(P_{proj}, P_2, P_3)$ (opposite $P_1$) [S1, unofficial].
    -   $A_2 = \text{Area}(P_1, P_{proj}, P_3)$ (opposite $P_2$) [S1, unofficial].
    -   $A_3 = \text{Area}(P_1, P_2, P_{proj})$ (opposite $P_3$) [S1, unofficial].
4.  **Normalize:** Compute the total area $A_{total} = A_1 + A_2 + A_3$ [S1, unofficial]. The barycentric coordinates are:
    $$\lambda_1 = \frac{A_1}{A_{total}}, \quad \lambda_2 = \frac{A_2}{A_{total}}, \quad \lambda_3 = \frac{A_3}{A_{total}}$$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_barycentric_coordinates(point, p1, p2, p3):
    # Helper: cross product
    def cross(a, b):
        return (a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x)
    # Helper: dot product
    def dot(a, b):
        return a.x*b.x + a.y*b.y + a.z*b.z
    # Helper: magnitude
    def magnitude(v):
        return (v.x**2 + v.y**2 + v.z**2)**0.5

    # Step 1: Compute triangle normal
    edge1 = (p2.x - p1.x, p2.y - p1.y, p2.z - p1.z)
    edge2 = (p3.x - p1.x, p3.y - p1.y, p3.z - p1.z)
    normal = cross(edge1, edge2)

    # Step 2: Project point onto triangle plane
    d = (point.x - p1.x, point.y - p1.y, point.z - p1.z)
    proj_factor = dot(d, normal) / dot(normal, normal)
    point_proj = (point.x - proj_factor * normal.x, 
                  point.y - proj_factor * normal.y, 
                  point.z - proj_factor * normal.z)

    # Step 3: Calculate areas of sub-triangles
    a1 = magnitude(cross((p2.x - point_proj.x, p2.y - point_proj.y, p2.z - point_proj.z), 
                         (p3.x - point_proj.x, p3.y - point_proj.y, p3.z - point_proj.z))) / 2.0
    a2 = magnitude(cross((point_proj.x - p1.x, point_proj.y - p1.y, point_proj.z - p1.z), 
                         (p3.x - p1.x, p3.y - p1.y, p3.z - p1.z))) / 2.0
    a3 = magnitude(cross((p2.x - p1.x, p2.y - p1.y, p2.z - p1.z), 
                         (point_proj.x - p1.x, point_proj.y - p1.y, point_proj.z - p1.z))) / 2.0

    # Step 4: Normalize
    total_area = a1 + a2 + a3

    # Edge case: Degenerate triangle
    if total_area == 0:
        return (0.0, 0.0, 0.0)

    return (a1 / total_area, a2 / total_area, a3 / total_area)
```

**Parameters:** None [G].
**Edge Cases:**
-   **Degenerate Triangle:** If the triangle area is zero (collinear vertices), $A_{total}$ is zero, causing division by zero [S1, unofficial].
-   **Off-Plane Points:** The method explicitly projects the point onto the plane [S1, unofficial].

## Subtopics

### [Barycentric Coordinate Calculation for Tetrahedron Splatting](24576-barycentric-coordinate-calculation-for-tetrahedron-splatting.md)
Computes the 2D barycentric coordinates of a pixel relative to a projected triangle formed by three vertices to determine if the pixel lies inside the triangle for interpolation purposes. It is distinguished from standard affine barycentric calculation by its integration of perspective correction, which adjusts 2D projected coordinates to 3D-corrected values to accurately reflect depth-dependent spatial relationships, a requirement for correct SDF and depth interpolation in tetrahedron splatting.

### Barycentric Coordinate Rasterization Derivatives
A method to calculate rasterization derivatives using barycentric coordinates to overcome occlusion discontinuity by treating shapes as locally planar [S2, unofficial]. It calculates barycentric coordinates of each triangle with respect to each pixel, introducing negative values for pixels lying outside the triangle border [S2, unofficial]. This allows shapes to be treated as locally planar to approximate occlusion boundaries [S2, unofficial]. However, this approximation can pose problems when optimizing for translation or occlusion [S2, unofficial].

## Operating characteristics
**Time Complexity:** $O(1)$ per point-triangle pair, involving a constant number of vector operations (cross, dot, magnitude) [G].
**Memory Complexity:** $O(1)$ auxiliary space [G].
**Strengths:** Geometrically intuitive; provides exact interpolation weights for planar surfaces; robust to off-plane points via projection [G].
**Limitations:** Computationally more expensive than edge-function based methods due to square roots and divisions [G]. Sensitive to degenerate triangles [S1, unofficial].
**When to use:** When interpolation of vertex attributes (color, normal, texture) is required, or when the point's position relative to the triangle plane is uncertain [G].
**When not to use:** For simple visibility testing or when performance is critical and the point is guaranteed to be on the plane [G].

## Background
Originating from the geometric definition of barycentric coordinates, this method is widely used in computer graphics for texture mapping, shading, and mesh processing [G]. The specific implementation using area ratios is a standard technique in computational geometry [G].

## Sources
[S1] xandergos/unity-sparse-voxel-octrees, https://github.com/xandergos/unity-sparse-voxel-octrees, fetched 2026-10-26 (unofficial)
[S2] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
