# Arc Signed Distance Function

Also called: SDF Arc, sdArc

## Overview
The Arc Signed Distance Function computes the signed distance from a query point to a 3D tube of constant radius wrapping a circular arc [S1, unofficial]. It is distinguished from the [Capsule Signed Distance Function](2439-capsule-signed-distance-function.md) by its curved path rather than a straight line segment, and from the [Torus](5346-basic-primitive-definitions.md) by its limited angular aperture [S1, unofficial].

## How it works
**Inputs:**
- Query point $p = (p_x, p_y, p_z)$ [S1, unofficial].
- Arc center $\mathbf{c} = (c_x, c_y, c_z)$ [S1, unofficial].
- Orientation angle $\theta$ in degrees [S1, unofficial].
- Aperture angle $\phi$ in degrees [S1, unofficial].
- Path radius $r_a$ [S1, unofficial].
- Inner radius $r_b$ [S1, unofficial].
- Tube radius $r_t$ [S1, unofficial].
- Global depth value $d_z$ defining the arc's Z-plane [S1, unofficial].

**Outputs:**
- Signed distance $s$ to the arc surface [S1, unofficial].

**Data Structures:**
The `Arc` struct stores the center $\mathbf{c}$, tube radius $r_t$, angles $\theta$ and $\phi$, precomputed trigonometric values $\cos\theta$, $\sin\theta$, $\cos\phi$, $\sin\phi$, path radius $r_a$, and inner radius $r_b$ [S1, unofficial].

**Steps:**
1. Construct position vector $\mathbf{pos} = (p_x, p_y, d_z)$ [S1, unofficial].
2. Translate by arc center: $\mathbf{pos} \leftarrow \mathbf{pos} - \mathbf{c}$ [S1, unofficial].
3. Rotate into local coordinates: $x \leftarrow pos_x \cos\theta - pos_y \sin\theta$, $y \leftarrow pos_x \sin\theta + pos_y \cos\theta$, then update $\mathbf{pos} = (x, y, pos_z)$ [S1, unofficial].
4. Exploit symmetry: $pos_x \leftarrow |pos_x|$ [S1, unofficial].
5. Compute intermediate value $k$: $k = pos_x \cos\phi + pos_y \sin\phi$ if $\cos\phi \cdot pos_x > \sin\phi \cdot pos_y$, else $k = \sqrt{pos_x^2 + pos_y^2}$ [S1, unofficial].
6. Compute project distance: $d_p = \sqrt{\mathbf{pos} \cdot \mathbf{pos} + r_a^2 - 2 r_a k} - r_b$ [S1, unofficial].
7. Compute final distance: $s = \sqrt{d_p^2 + p_z^2} - r_t$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sd_arc(p_x, p_y, p_z, arc_center_x, arc_center_y, arc_center_z,
           sca_cos, sca_sin, scb_cos, scb_sin, ra, rb, arc_tube_radius, depth):
    # 1. Construct position vector using global depth
    pos_x, pos_y, pos_z = p_x, p_y, depth
    
    # 2. Translate by arc center
    pos_x -= arc_center_x
    pos_y -= arc_center_y
    pos_z -= arc_center_z
    
    # 3. Rotate by orientation angle
    x = pos_x * sca_cos - pos_y * sca_sin
    y = pos_x * sca_sin + pos_y * sca_cos
    pos_x, pos_y = x, y
    
    # 4. Absolute value of x
    pos_x = abs(pos_x)
    
    # 5. Compute intermediate value k
    if scb_cos * pos_x > scb_sin * pos_y:
        k = pos_x * scb_sin + pos_y * scb_cos
    else:
        k = math.sqrt(pos_x * pos_x + pos_y * pos_y)
        
    # 6. Compute project distance
    pos_dot = pos_x * pos_x + pos_y * pos_y + pos_z * pos_z
    project_distance = math.sqrt(pos_dot + ra * ra - 2.0 * ra * k) - rb
    
    # 7. Final distance
    return math.sqrt(project_distance * project_distance + p_z * p_z) - arc_tube_radius
```

**Parameters:**
- $r_a$: Radius of the circle defining the arc path. Typical value varies by instance (e.g., 1.75) [S1, unofficial].
- $r_b$: Radius of an inner circle, used for complex shapes. Default is 0.0 [S1, unofficial].
- $r_t$: Radius of the tube running along the arc [S1, unofficial].

**Edge Cases and Pitfalls:**
- The constructor must convert $\theta$ and $\phi$ from degrees to radians by multiplying by $\pi/180.0$ before precomputing sine and cosine values [S1, unofficial].
- The method relies on a global `depth` variable to define the Z-coordinate of the arc plane; if `depth` does not match the intended plane, the distance calculation will be incorrect [S1, unofficial].

## Subtopics

### Geodesic Arc Length Calculation
Computes the exact length of a quadratic geodesic arc defined by $z = at^2$ [S2]. The integral $l(a, \rho_0) = \int \sqrt{1 + (2at)^2} dt$ is solved via substitution $u=2at$ and $x=\arctan(u)$, resulting in $l(a, \rho_0) = \frac{u\sqrt{1+u^2} + \ln(u + \sqrt{1+u^2})}{4a}$ [S2].

## Operating characteristics
Time complexity is $O(1)$ per query, involving a fixed number of arithmetic operations and precomputed trigonometric lookups [S1, unofficial]. Memory complexity is $O(1)$ for the primitive parameters [S1, unofficial]. The method is efficient for ray marching due to its analytic form [G]. Its primary limitation is the dependency on a global `depth` variable, which reduces portability in generic SDF libraries unless adapted [S1, unofficial]. It is suitable for rendering curved, tubular structures with constant cross-sections where a torus is too complex or a capsule is too straight [G].

## Background
The Arc SDF is defined within the context of Signed Distance Field primitive definitions for ray marching [S1, unofficial]. It appears in the repository [AlerianEmperor/SDF-Sphere-Tracing](https://github.com/AlerianEmperor/SDF-Sphere-Tracing) [S1, unofficial]. The geodesic arc length formula is derived in the context of Quadratic Gaussian Splatting for surface reconstruction [S2].

## Sources
[S1] AlerianEmperor/SDF-Sphere-Tracing, https://github.com/AlerianEmperor/SDF-Sphere-Tracing, fetched 2026-10-26 (unofficial)
[S2] Quadratic Gaussian Splatting: High Quality Surface Reconstruction with Second-Order Geometric Primitives, https://doi.org/10.1109/ICCV51701.2025.02624, fetched 2026-10-30
