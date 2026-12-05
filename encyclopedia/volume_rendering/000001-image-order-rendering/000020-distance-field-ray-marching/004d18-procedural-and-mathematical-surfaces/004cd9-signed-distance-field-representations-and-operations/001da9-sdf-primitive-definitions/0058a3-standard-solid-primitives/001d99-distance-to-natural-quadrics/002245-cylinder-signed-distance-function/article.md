# Cylinder Signed Distance Function

Also called: Capped Cylinder SDF, Cylinder SDF, Finite Cylinder SDF, Signed Capped Cylinder, Signed Cylinder, Signed Distance Function (SDF) for Cylinder, sdCappedCylinder, sdCylinder

## Overview
The Cylinder Signed Distance Function computes the exact Euclidean distance from a query point to a finite cylinder defined by two endpoints and a radius [S1, S3, unofficial]. It solves the problem of determining surface proximity for ray marching in scenes containing cylindrical geometry, providing both the distance magnitude and the sign (negative inside, positive outside) [S1, S3, unofficial]. It is distinguished from the infinite cylinder SDF by its handling of the end caps, and from the capsule SDF by its flat, perpendicular caps rather than hemispherical ones [S2, S5, unofficial].

## How it works
**Inputs:**
- Query point $p$ (3D vector).
- Cylinder endpoints $a, b$ (3D vectors) [S3, unofficial]. (Note: $c_1, c_2$ in [S1, unofficial] map to $a, b$).
- Radius $r$ (scalar) [S1, S3, unofficial].

**Outputs:**
- Signed distance $d$ (scalar).

**Data Structures:**
- Vectors are standard 3D Cartesian coordinates [G].
- Scalars are floating-point numbers [G].

**Steps:**
1. Compute the cylinder axis vector $ba = b - a$ [S3, unofficial].
2. Compute the vector from the first endpoint to the query point $pa = p - a$ [S3, unofficial].
3. Compute the squared length of the axis $baba = ba \cdot ba$ [S3, unofficial].
4. Compute the dot product $paba = pa \cdot ba$ [S3, unofficial].
5. Compute the radial component $x = \| pa \cdot baba - ba \cdot paba \| - r \cdot baba$ [S3, unofficial].
6. Compute the axial component $y = | paba - baba \cdot 0.5 | - baba \cdot 0.5$ [S3, unofficial].
7. Compute squared components $x2 = x^2$ and $y2 = y^2 \cdot baba$ [S3, unofficial].
8. Combine components: $d = \begin{cases} -\min(x2, y2) & \text{if } \max(x, y) < 0.0 \\ \max(x, 0.0)^2 + \max(y, 0.0)^2 \cdot baba & \text{otherwise} \end{cases}$ [S3, unofficial].
9. Return signed distance $d_{final} = \text{sign}(d) \sqrt{|d|} / baba$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sd_cylinder(p, a, b, r):
    ba = b - a
    pa = p - a
    baba = dot(ba, ba)
    if baba < 1e-12:
        return length(p - a) - r  # [G] Degenerate zero-length axis
    paba = dot(pa, ba)
    x = length(pa * baba - ba * paba) - r * baba
    y = abs(paba - baba * 0.5) - baba * 0.5
    x2 = x * x
    y2 = y * y * baba
    if max(x, y) < 0.0:
        d = -min(x2, y2)
    else:
        d = max(x, 0.0)**2 + max(y, 0.0)**2 * baba
    return sign(d) * sqrt(abs(d)) / baba
```

**Parameters:**
- $r$: Radius of the cylinder [S1, S3, unofficial].
- $a, b$: Endpoints defining the cylinder axis [S1, S3, unofficial].

**Edge Cases:**
- **Zero-length axis:** If $a = b$, $baba = 0$ and the formula divides by zero. A guard should check for this and return $length(p - a) - r$ [G].
- **Precision:** Near the boundaries (caps or side), floating-point errors may cause slight inaccuracies. Using `max(0.0, ...)` helps stabilize the outside distance calculation [G].

## Subtopics

### Ring Signed Distance Function
Computes the signed distance to a 2D ring (annulus) with radius $r$ and thickness $th$ [S5, unofficial]. Formula: $|\|p\| - r| - th \cdot 0.5$ [S5, unofficial]. Chosen when modeling planar rings or washers [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per query [G].
- **Memory Complexity:** $O(1)$ [G].
- **Performance:** Extremely fast, suitable for real-time ray marching [G].
- **Strengths:** Exact distance, smooth gradients except at the exact boundary where the derivative is discontinuous [G].
- **Limitations:** Only applies to straight cylinders with flat caps [G].
- **When to use:** When rendering or querying distances for straight, finite cylinders with flat caps [G].
- **When not to use:** For infinite cylinders, tapered cylinders, or cylinders with rounded caps [G].

## Background
The Cylinder SDF is a standard primitive in Signed Distance Field rendering [S2, S5, unofficial]. It is derived from projecting the query point onto the cylinder axis and calculating the distance to the closest point on the capped surface [S1, unofficial]. The formulation scales intermediate values by the squared axis length to delay square roots until the final step [S3, unofficial].

## Sources
[S1] Leesan-haruki/FunctionRenderer, https://github.com/Leesan-haruki/FunctionRenderer, fetched 2026-10-26 (unofficial)
[S2] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
[S3] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S4] markpmlim/RaymarchingAndSDF, https://github.com/markpmlim/RaymarchingAndSDF, fetched 2026-10-27 (unofficial)
[S5] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
