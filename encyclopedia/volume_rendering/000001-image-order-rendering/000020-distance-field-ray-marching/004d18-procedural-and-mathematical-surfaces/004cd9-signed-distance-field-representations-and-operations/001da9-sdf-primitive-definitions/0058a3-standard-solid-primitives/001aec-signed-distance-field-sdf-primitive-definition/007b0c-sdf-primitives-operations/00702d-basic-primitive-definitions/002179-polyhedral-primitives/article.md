# Polyhedral Primitives
## Overview
This family defines Signed Distance Functions (SDFs) for convex polyhedra and prisms, enabling ray marching of complex geometric shapes without mesh intersection tests [S1, unofficial]. It differs from [Basic Primitive Definitions](5346-basic-primitive-definitions.md) by handling shapes with flat faces and sharp edges (prisms, octahedra, dodecahedra) rather than smooth surfaces or simple quadratic forms [G].
## Shared principles
All primitives in this family compute the Euclidean signed distance $d$ from a query point $p$ to the surface of a polyhedron [S1, unofficial]. The sign is negative inside and positive outside [G]. The core mechanism involves exploiting geometric symmetries to fold the query point into a "fundamental domain" (a reduced region of space where the closest feature is unique and simple to calculate), or using direct analytical formulas for specific cross-sections [S1, unofficial]. The final distance is often composed from a 2D cross-section distance and a 1D height distance using the extrusion formula: $d = \min(\max(d_{2D}, d_{cap}), 0.0) + \sqrt{\max(d_{2D}, 0.0)^2 + \max(d_{cap}, 0.0)^2}$ [S1, unofficial].
## Subtopics

### [Octahedron Signed Distance Function](2339-octahedron-signed-distance-function.md)
Computes the Euclidean signed distance to a regular octahedron centered at the origin. It exploits 48-fold symmetry to fold the query space into the first octant, then uses conditional branching to identify the closest face region, reducing the 3D calculation to a 2D distance. Choose this for regular eight-faced solids in CSG or ray marching.

### [Hexagonal Prism Signed Distance Function](2348-hexagonal-prism-signed-distance-function.md)
Computes the Euclidean signed distance to a hexagonal prism aligned with the Z-axis. It differs from the triangular prism by using a six-fold symmetry folding operation to handle the hexagonal cross-section, whereas the triangular prism uses a three-fold fold. Choose this for hexagonal columns or crystals.

### [Triangular Prism Signed Distance Function](2865-triangular-prism-signed-distance-function.md)
Computes the Euclidean signed distance to an equilateral triangular prism aligned with the Z-axis. It differs from general polyhedral SDFs by exploiting the specific symmetry of the equilateral triangle to reduce the 3D problem to a 2D triangle distance calculation via coordinate folding, avoiding iterative projection. Choose this for triangular columns or tent-like structures.

### [Dodecahedron Modulo](3737-dodecahedron-modulo.md)
Computes the Euclidean signed distance to a regular dodecahedron centered at the origin. It sets itself apart from sibling primitives by utilizing a complex sequence of rotational symmetries and polar modulo operations to fold 3D space into the dodecahedron's fundamental domain, rather than relying solely on simple axis-aligned reflections or 2D cross-section extrusions. Choose this for complex 12-faced polyhedra.

### Pyramid Signed Distance Function
Computes the signed distance for a pyramid with height $h$ [S1, unofficial]. Calculate $m_2 = h^2 + 0.25$ [S1, unofficial]. Take the absolute value of the XZ components of $p$ [S1, unofficial]. Swap X and Z if $Z > X$ to fold the pyramid into a fundamental domain [S1, unofficial]. Subtract 0.5 from X and Z [S1, unofficial]. Calculate $q = (p_z, h p_y - 0.5 p_x, h p_x + 0.5 p_y)$ [S1, unofficial]. Calculate $s = \max(-q_x, 0.0)$ [S1, unofficial]. Calculate $t = \text{clamp}((q_y - 0.5 p_z) / (m_2 + 0.25), 0.0, 1.0)$ [S1, unofficial]. Calculate $a = m_2(q_x + s)^2 + q_y^2$ [S1, unofficial]. Calculate $b = m_2(q_x + 0.5 t)^2 + (q_y - m_2 t)^2$ [S1, unofficial]. Calculate $d_2 = \min(a, b)$ or 0 if inside [S1, unofficial]. Return the final signed distance [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sd_pyramid(p, h):
    """Computes signed distance to a pyramid of height h."""
    m2 = h * h + 0.25
    x, y, z = abs(p[0]), abs(p[1]), abs(p[2])
    if z > x:
        x, z = z, x
    x -= 0.5
    z -= 0.5
    qx = z
    qy = h * y - 0.5 * x
    qz = h * x + 0.5 * y
    s = max(-qx, 0.0)
    t = clamp((qy - 0.5 * z) / (m2 + 0.25), 0.0, 1.0)
    a = m2 * (qx + s) ** 2 + qy ** 2
    b = m2 * (qx + 0.5 * t) ** 2 + (qy - m2 * t) ** 2
    # Final distance formula is cut off in the source [S1, unofficial]
    return math.sqrt(min(a, b)) # [G] inferred from standard SDF pattern
```

### Rhombus Signed Distance Function
Computes the signed distance for a rhombus with semi-axes $s$ and height $h$ [S1, unofficial]. Calculate $f = \text{clamp}(\text{dot}(s, s - 2 p_{xz}) / \text{dot}(s, s), -1.0, 1.0)$ [S1, unofficial]. Calculate $q_x = \text{length}(p_{xz} - 0.5 s (1-f, 1+f)) \cdot \text{sign}(p_x s_y + p_z s_x - s_x s_y) - r_a$ [S1, unofficial]. Calculate $q_y = p_y - h$ [S1, unofficial]. Return $\min(\max(q_x, q_y), 0.0) + \text{length}(\max(q_x, q_y, 0.0))$ [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sd_rhombus(p, s, h, ra):
    """Computes signed distance to a rhombus with semi-axes s, height h, and corner radius ra."""
    x, y, z = abs(p[0]), abs(p[1]), abs(p[2])
    sx, sy = s[0], s[1]
    dot_ss = sx * sx + sy * sy
    dot_val = sx * (sx - 2 * x) + sy * (sy - 2 * z)
    f = clamp(dot_val / dot_ss, -1.0, 1.0)
    bx = 0.5 * sx * (1.0 - f)
    by = 0.5 * sy * (1.0 + f)
    dist_edge = math.sqrt((x - bx) ** 2 + (z - by) ** 2)
    sign_val = 1.0 if (x * sy + z * sx - sx * sy) >= 0 else -1.0
    qx = dist_edge * sign_val - ra
    qy = y - h
    d = min(max(qx, qy), 0.0) + math.sqrt(max(qx, 0.0) ** 2 + max(qy, 0.0) ** 2)
    return d
```

## Background
Not given in the sources.
## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
