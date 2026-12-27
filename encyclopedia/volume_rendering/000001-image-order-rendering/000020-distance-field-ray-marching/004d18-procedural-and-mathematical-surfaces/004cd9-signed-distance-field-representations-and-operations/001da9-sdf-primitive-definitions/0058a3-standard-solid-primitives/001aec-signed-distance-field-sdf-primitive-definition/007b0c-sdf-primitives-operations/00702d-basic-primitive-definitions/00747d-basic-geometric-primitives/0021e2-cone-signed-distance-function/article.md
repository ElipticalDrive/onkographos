# Cone Signed Distance Function

Also called: Cone SDF, Exact Cone SDF, Signed Capped Cone, Signed Cone, Signed Distance Function (SDF) for Cone, sdCone

## Overview
The Cone Signed Distance Function computes the exact Euclidean distance from a query point $\mathbf{p}$ to the surface of a capped cone, defined by a base radius $r$ and height $h$ [S5, unofficial]. It solves the problem of efficiently determining spatial relationships for ray marching and implicit modeling of conical primitives [G]. It is distinguished from the [Capsule Signed Distance Function](2439-capsule-signed-distance-function.md) by its linear tapering to a sharp apex rather than a rounded end, and from the [Plane Signed Distance Function](1102-plane-signed-distance-function.md) by its curved lateral surface [G].

## How it works
### Inputs and Outputs
*   **Input**: Query point $\mathbf{p} = (p_x, p_y, p_z)$ in 3D space.
*   **Parameters**:
    *   $r$: Base radius of the cone ($r > 0$).
    *   $h$: Height of the cone ($h > 0$).
*   **Output**: Signed distance $d(\mathbf{p})$.
    *   $d(\mathbf{p}) < 0$: Point is inside the cone.
    *   $d(\mathbf{p}) = 0$: Point is on the surface.
    *   $d(\mathbf{p}) > 0$: Point is outside the cone.

### Coordinate System
The standard implementation defines the cone with its apex at the origin $(0,0,0)$ and its axis aligned with the Y-axis [S5, unofficial]. The base is centered at $y = -h$ with radius $r$ [S5, unofficial]. The cone opens downward along the negative Y-axis [S5, unofficial]. To evaluate a cone in a different orientation or position, the query point must be transformed into this local space using the inverse of the cone's transformation matrix [Parent].

### Data Structures
The algorithm operates on scalar values and 2D vectors derived from the 3D input [G].

### Algorithm Steps
The method projects the 3D point onto the 2D plane containing the cone's axis and radial distance, then computes the distance to the 2D line segment representing the cone's side profile and the base cap [S5, unofficial].

1.  **Projection**: Compute the radial distance from the Y-axis and form a 2D point $q$ in the $(r, y)$ plane:
    $$ q = (\sqrt{p_x^2 + p_z^2}, p_y) $$
    Let $q_x = \sqrt{p_x^2 + p_z^2}$ and $q_y = p_y$ [S5, unofficial].

2.  **Define Geometry**: Define the tip and base points of the cone's 2D cross-section:
    *   Tip: $T = (0, 0)$
    *   Base: $B = (r, -h)$ [S5, unofficial]

3.  **Distance to Side Slope**: Calculate the distance from $q$ to the line segment connecting $T$ and $B$ [S5, unofficial].
    *   Define vector $\vec{ba} = B - T = (r, -h)$ [S5, unofficial].
    *   Compute squared length $m_2 = r^2 + h^2$ [S5, unofficial].
    *   Define vector $\vec{d_1} = q - T = (q_x, q_y)$ [S5, unofficial].
    *   Project $\vec{d_1}$ onto the segment direction $\vec{ba}$ to find the closest point parameter:
        $$ u = \text{clamp}\left( \frac{\vec{d_1} \cdot \vec{ba}}{m_2}, 0.0, 1.0 \right) $$
    *   The closest point on the segment is $P_{seg} = T + u \cdot \vec{ba} = (u \cdot r, -u \cdot h)$ [S5, unofficial].
    *   The distance to the side is:
        $$ d_{side} = \| q - P_{seg} \| = \sqrt{(q_x - u \cdot r)^2 + (q_y + u \cdot h)^2} $$

4.  **Distance to Base Cap**: Calculate the distance from $q$ to the base disk [S5, unofficial].
    *   Clamp the radial component $q_x$ to the radius $r$ to find the closest point on the base disk boundary if outside, or project onto the disk if inside [S5, unofficial].
    *   Let $q_{base\_clamp} = (\text{clamp}(q_x, 0.0, r), -h)$ [S5, unofficial].
    *   The distance to the base cap is:
        $$ d_{cap} = \| q - q_{base\_clamp} \| = \sqrt{(q_x - \text{clamp}(q_x, 0.0, r))^2 + (q_y - (-h))^2} $$
        *Note*: If $q_x \le r$, the radial difference is 0, so $d_{cap} = |q_y + h|$ [S5, unofficial].

5.  **Unsigned Distance**:
    $$ d_{unsigned} = \min(d_{side}, d_{cap}) $$ [S5, unofficial]

6.  **Inside Test**: Determine if the point is inside the cone [S5, unofficial]. A point is inside if it is below the apex ($q_y \le 0$), above the base ($q_y \ge -h$), and radially within the cone's slope [S5, unofficial]. The condition for being inside the infinite cone defined by the slope is $q_x \cdot h + q_y \cdot r \le 0$ [S5, unofficial].
    $$ \text{inside} = (q_y \le 0.0) \land (q_y \ge -h) \land (q_x \cdot h + q_y \cdot r \le 0.0) $$ [S5, unofficial]

7.  **Signed Distance**:
    $$ d(\mathbf{p}) = \begin{cases} -d_{unsigned} & \text{if inside} \\ d_{unsigned} & \text{if outside} \end{cases} $$ [S5, unofficial]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sd_cone(p_x, p_y, p_z, r, h):
    """
    Computes the signed distance from point p to a capped cone.
    Cone apex at (0,0,0), axis along Y, base at y=-h with radius r.
    """
    # Guard against degenerate cones [G]
    if r <= 0.0 or h <= 0.0:
        return math.sqrt(p_x**2 + p_y**2 + p_z**2)

    # 1. Project to 2D (radial, y)
    q_x = math.sqrt(p_x * p_x + p_z * p_z)
    q_y = p_y
    
    # 2. Define 2D geometry
    # Tip at (0, 0), Base at (r, -h)
    ba_x = r
    ba_y = -h
    m2 = r * r + h * h
    
    # Vector from Tip to q
    d1_x = q_x
    d1_y = q_y
    
    # 3. Distance to side segment
    # Project d1 onto ba
    dot_product = d1_x * ba_x + d1_y * ba_y
    u = dot_product / m2
    
    # Clamp u to [0, 1]
    if u < 0.0:
        u = 0.0
    elif u > 1.0:
        u = 1.0
        
    # Closest point on segment
    closest_x = u * ba_x
    closest_y = u * ba_y
    
    # Distance to side
    dx_side = q_x - closest_x
    dy_side = q_y - closest_y
    d_side = math.sqrt(dx_side * dx_side + dy_side * dy_side)
    
    # 4. Distance to base cap
    # Clamp q_x to [0, r]
    q_x_clamped = q_x
    if q_x_clamped > r:
        q_x_clamped = r
    elif q_x_clamped < 0.0:
        q_x_clamped = 0.0
        
    # Base is at y = -h
    dx_cap = q_x - q_x_clamped
    dy_cap = q_y - (-h)
    d_cap = math.sqrt(dx_cap * dx_cap + dy_cap * dy_cap)
    
    # 5. Unsigned distance
    d_unsigned = min(d_side, d_cap)
    
    # 6. Inside test
    inside = (q_y <= 0.0) and (q_y >= -h) and ((q_x * h + q_y * r) <= 0.0)
    
    # 7. Return signed distance
    return -d_unsigned if inside else d_unsigned
```

### Edge Cases and Pitfalls
*   **Degenerate Cone**: If $r=0$ or $h=0$, the cone degenerates to a line or point [G]. The division by $m_2$ in step 3 requires $m_2 > 0$ [G]. If $r=0$ and $h=0$, the function returns the distance to the origin [G].
*   **Precision**: The inside test uses floating-point comparisons. For points very close to the surface, the sign may flip due to precision errors [G]. This is inherent to SDFs but can cause artifacts in ray marching if the step size is not carefully managed [Parent].
*   **Axis Alignment**: This implementation assumes the cone is aligned with the Y-axis [S5, unofficial]. For other orientations, the input point must be transformed [Parent].
*   **Source Disagreement**: Source [S3, unofficial] provides a simpler formula for an infinite cone using a normalized vector $c$, but notes it is for `sdCone` while the file is `sdCappedCone`. The method above follows the clear logic of [S5, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(1)$. The calculation involves a fixed number of arithmetic operations, square roots, and comparisons [G].
*   **Memory Complexity**: $O(1)$. No auxiliary data structures are needed [G].
*   **Strengths**: Exact distance allows for efficient sphere tracing (large step sizes) [G]. Analytical gradient can be computed for normals [Parent].
*   **Limitations**: Discontinuous gradient at the apex and the base-ring junction, which can affect shading if normals are interpolated [Parent].
*   **When to use**: When rendering or modeling objects with conical features (e.g., trees, mountains, funnels) where exact distance is required for marching [G].
*   **When not to use**: If the cone is part of a highly complex CSG tree where approximation errors accumulate, or if the cone is extremely long and thin (aspect ratio issues may require careful step size management) [G].

## Background
The Cone SDF is a standard primitive in the family of Signed Distance Functions popularized by Inigo Quilez [S5, unofficial]. It is widely used in ray marching for real-time graphics and procedural generation [G]. The exact formulation for the capped cone ensures that the distance metric is valid for sphere tracing, preventing overshooting of the surface [G].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] tdhooper/glsl-marching-cubes, https://github.com/tdhooper/glsl-marching-cubes, fetched 2026-10-26 (unofficial)
[S3] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
[S4] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S5] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S6] Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces, http://graphics.cs.illinois.edu/sites/default/files/zeno.pdf, fetched 2026-10-29
