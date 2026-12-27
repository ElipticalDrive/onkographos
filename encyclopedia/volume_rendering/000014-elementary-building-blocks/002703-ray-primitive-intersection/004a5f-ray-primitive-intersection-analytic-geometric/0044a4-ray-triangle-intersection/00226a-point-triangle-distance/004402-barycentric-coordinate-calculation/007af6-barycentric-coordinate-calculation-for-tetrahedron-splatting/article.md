# Barycentric Coordinate Calculation for Tetrahedron Splatting

Also called: 2D Barycentric Coordinates for Projected Triangle, Perspective-Corrected Barycentric Interpolation for Tetrahedra

## Overview
This method computes the 2D barycentric coordinates of a pixel relative to a projected triangle formed by three vertices of a tetrahedron, determining if the pixel lies inside the triangle for interpolation purposes [S1]. It is distinguished from standard affine barycentric calculation by its integration of perspective correction, which adjusts 2D projected coordinates to 3D-corrected values to accurately reflect depth-dependent spatial relationships, a requirement for correct SDF and depth interpolation in tetrahedron splatting [S1].

## How it works
**Inputs:**
- Pixel coordinate $v'_p \in \mathbb{R}^2$ on the image plane [S1].
- Projected vertices $v'_a, v'_b, v'_c \in \mathbb{R}^2$ corresponding to 3D vertices $v_a, v_b, v_c$ [S1].
- Depths $z_a, z_b, z_c$ of the 3D vertices [S1].
- Scalar values (e.g., SDF) $f_a, f_b, f_c$ associated with the vertices [S1].

**Outputs:**
- 2D barycentric coordinates $u', v'$ [S1].
- Boolean indicator of pixel inclusion in the triangle [S1].
- Perspective-corrected 3D barycentric coordinates $u, v$ [S1].
- Interpolated scalar $f_p$ and depth $z_p$ at the pixel [S1].

**Data Structures:**
- Vectors $v'_a, v'_b, v'_c, v'_p$ are 2D floating-point vectors [S1].
- Matrix $M$ is a $2 \times 3$ matrix constructed from the projected vertices and a row of ones [S1].

**Steps:**

1.  **Construct the system matrix:**
    Form the matrix $M$ and the target vector $b$ for the linear system:
    $$
    M = \begin{bmatrix} v'_a & v'_b & v'_c \\ 1 & 1 & 1 \end{bmatrix}, \quad b = \begin{bmatrix} v'_p \\ 1 \end{bmatrix}
    $$
    Here, $v'_a, v'_b, v'_c$ are treated as column vectors in the first two rows, and the third row consists of ones [S1].

2.  **Solve for barycentric weights:**
    Compute the vector of weights $w = [1 - u' - v', u', v']^T$ by inverting $M$:
    $$
    w = M^{-1} b
    $$
    Extract $u'$ and $v'$ from the resulting vector [S1]. Note that $M$ is $2 \times 3$, so the inversion is technically a pseudo-inverse or solved via least squares in a general context, but the source specifies direct inversion notation for the system defined by the projection [S1].

3.  **Check inclusion:**
    The pixel $p$ is considered inside the triangle if $u' \in [0, 1]$ and $v' \in [0, 1]$ [S1].

4.  **Perspective Correction:**
    Calculate the 3D-corrected barycentric coordinates $u$ and $v$ using the vertex depths $z_a, z_b, z_c$:
    $$
    u = \frac{\frac{u'}{z_b}}{\frac{1-u'-v'}{z_a} + \frac{u'}{z_b} + \frac{v'}{z_c}}, \quad v = \frac{\frac{v'}{z_c}}{\frac{1-u'-v'}{z_a} + \frac{u'}{z_b} + \frac{v'}{z_c}}
    $$
    [S1]

5.  **Interpolate Values:**
    Compute the interpolated scalar $f_p$ and depth $z_p$:
    $$
    f_p = (1 - u - v)f_a + u f_b + v f_c
    $$
    $$
    z_p = \frac{1}{\frac{1-u'-v'}{z_a} + \frac{u'}{z_b} + \frac{v'}{z_c}}
    $$
    [S1]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_barycentric_and_interpolate(v_prime_p, v_prime_a, v_prime_b, v_prime_c, z_a, z_b, z_c, f_a, f_b, f_c):
    # Step 1 & 2: Solve 2D barycentric coordinates using affine formulation
    # v'_p = v'_a + u'(v'_b - v'_a) + v'(v'_c - v'_a)
    e1 = v_prime_b - v_prime_a
    e2 = v_prime_c - v_prime_a
    diff = v_prime_p - v_prime_a
    
    det = e1.x * e2.y - e1.y * e2.x
    
    if abs(det) < 1e-9:
        return None, None, False, None, None # Degenerate triangle [G]
        
    u_prime = (diff.x * e2.y - diff.y * e2.x) / det
    v_prime = (e1.x * diff.y - e1.y * diff.x) / det
    
    # Step 3: Check inclusion
    inside = 0.0 <= u_prime <= 1.0 and 0.0 <= v_prime <= 1.0
    
    if not inside:
        return u_prime, v_prime, False, None, None

    # Step 4: Perspective Correction
    denom = (1 - u_prime - v_prime) / z_a + u_prime / z_b + v_prime / z_c
    
    if abs(denom) < 1e-9:
        return u_prime, v_prime, True, None, None # Zero depth guard [G]
        
    u = (u_prime / z_b) / denom
    v = (v_prime / z_c) / denom
    
    # Step 5: Interpolate Values
    f_p = (1 - u - v) * f_a + u * f_b + v * f_c
    z_p = 1.0 / denom
    
    return u_prime, v_prime, True, f_p, z_p
```

**Edge Cases and Pitfalls:**
- **Degenerate Triangles:** If the projected vertices are collinear, the determinant of the 2x2 system is zero [G].
- **Zero Depth:** If any $z_a, z_b, z_c$ is zero, the perspective correction division fails [G].
- **Precision:** Floating-point errors may cause $u', v'$ to slightly exceed $[0, 1]$ for points on the boundary [G].

## Subtopics

### Perspective Correction for Tetrahedron Splatting
This variant explicitly details the adjustment of 2D projected barycentric coordinates $(u', v')$ to 3D-corrected coordinates $(u, v)$ to account for depth non-preservation in 2D projection [S1]. It is chosen when accurate interpolation of depth-dependent values (like SDF or color with depth attenuation) is required, as affine 2D barycentrics do not preserve 3D spatial relationships [S1]. The correction uses vertex depths $z_a, z_b, z_c$ to compute $u$ and $v$, which are then used for interpolating $f_p$ and $z_p$ [S1].

## Operating characteristics
- **Time Complexity:** $O(1)$ per pixel per triangle, involving a constant number of arithmetic operations and a 2x2 matrix inversion (determinant calculation) [G].
- **Memory Complexity:** $O(1)$ auxiliary memory [G].
- **Strengths:** Provides accurate interpolation for perspective-corrected rendering, essential for tetrahedron splatting where depth varies significantly across the primitive [S1].
- **Limitations:** Requires access to 3D vertex depths $z_a, z_b, z_c$, which may not be available in purely 2D rasterization pipelines without additional geometry processing [S1].
- **When to use:** When rendering tetrahedra or triangles with significant perspective distortion and needing accurate interpolation of scalar fields (SDF) and depth [S1].
- **When not to use:** For orthographic projections where depth does not affect 2D position, or when performance constraints prohibit the extra division operations for perspective correction [G].

## Background
The method originates from "Tetrahedron Splatting for 3D Generation" [S1]. It builds on the standard technique of computing 2D barycentric coordinates for rasterization but extends it with perspective correction to handle the 3D-to-2D projection artifacts inherent in splatting tetrahedra [S1].

## Sources
[S1] Tetrahedron Splatting for 3D Generation, https://arxiv.org/abs/2406.01579v2, fetched 2026-10-27
