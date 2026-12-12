# Distance to Natural Quadrics

Also called: Natural Quadrics SDF, SDF for Natural Quadrics

## Overview
Distance to Natural Quadrics computes the exact Euclidean signed distance from a query point to the surfaces of standard solid primitives (sphere, cylinder, cone, torus, plane) defined by algebraic equations [S2]. It solves the proximity query required for sphere tracing in volume rendering and constructive solid geometry (CSG) [S2][S3, unofficial]. Unlike [Distance to Superquadrics](1561-distance-to-superquadrics.md), which generalizes shapes via $L_p$ norms for higher-order constructions, this method provides direct closed-form solutions for basic primitives [S2].

## How it works
**Inputs and Outputs**:
- Input: Query point $\mathbf{p} = (p_x, p_y, p_z)$ in the primitive's local coordinate system [G].
- Input: Primitive parameters (e.g., radius $r$, height $h$, major/minor radii) [G].
- Output: Scalar signed distance $d(\mathbf{p})$ [G]. Negative if inside, positive if outside, zero on the surface [G].

**Data Structures**:
- Points are represented as 3D vectors [G].
- Parameters are scalars or 2D/3D vectors depending on the primitive [G].

**Formulas and Steps**:
The primitives are defined in local space centered at the origin, as detailed in [Parent](16223-standard-solid-primitives.md). The Y-axis is typically the axis of symmetry for cylinders and cones in [S1, S3, S4, unofficial], while [S2] defines them along the Z-axis [S1, unofficial][S2][S3, S4, unofficial]. The following formulas assume the standard orientations described in the sources [S1, unofficial][S2][S4, unofficial].

1.  **Sphere**:
    For a sphere of radius $r$ centered at $\mathbf{c}$:
    $$ d(\mathbf{p}) = \|\mathbf{p} - \mathbf{c}\| - r $$
    For a unit sphere at the origin ($\mathbf{c}=\mathbf{0}, r=1$):
    $$ d(\mathbf{p}) = \|\mathbf{p}\| - 1 $$
    [S2]

2.  **Plane**:
    For a plane with unit normal $\mathbf{n}$ passing through point $\mathbf{p}_0$:
    $$ d(\mathbf{p}) = \mathbf{n} \cdot (\mathbf{p} - \mathbf{p}_0) $$
    [S2]

3.  **Cylinder**:
    The sources provide two distinct definitions for "Cylinder" [S1, S3, unofficial].
    
    *Infinite Cylinder*: For a cylinder of radius $r$ aligned with the Y-axis (implied by the use of $p_x, p_z$ in the distance calculation in [S3, S4, unofficial]):
    $$ d(\mathbf{p}) = \sqrt{p_x^2 + p_z^2} - r $$
    [S3, S4, unofficial]
    Note: [S2] describes a cylinder centered about the Z-axis, projecting to the XY plane [S2]. The implementation below follows the Y-axis alignment common in [S1, S3, S4, unofficial].

    *Capped Cylinder*: For a cylinder with radius $r$ and half-height $h$ aligned with the Y-axis:
    Let $d_{radial} = \sqrt{p_x^2 + p_z^2} - r$ [S1, unofficial].
    Let $d_{axial} = |p_y| - h$ [S1, unofficial].
    $$ d(\mathbf{p}) = \min(\max(d_{radial}, d_{axial}), 0) + \|\max(\mathbf{v}, 0)\| $$
    where $\mathbf{v} = (d_{radial}, d_{axial})$ [S1, unofficial].
    *Explanation*: This formula handles the side surface and the end caps [S1, unofficial]. If the point is within the height bounds ($|p_y| \le h$), $d_{axial}$ is negative, so $\max(d_{radial}, d_{axial})$ selects the radial distance (if outside) or 0 (if inside) [S1, unofficial]. If outside the height, it adds the distance to the nearest cap [S1, unofficial].

4.  **Cone**:
    For a cone centered at the origin, oriented along the Y-axis (consistent with the cylinder in [S1, unofficial]), with base radius $r$ and half-height $h$:
    Let $\mathbf{q} = (r, -h)$. This vector represents the point at the base edge in the 2D profile plane [S1, unofficial].
    Let $\mathbf{w} = (\sqrt{p_x^2 + p_z^2}, p_y)$ [S1, unofficial].
    Calculate the projection of $\mathbf{w}$ onto $\mathbf{q}$:
    $$ t = \frac{\mathbf{w} \cdot \mathbf{q}}{\mathbf{q} \cdot \mathbf{q}} $$
    $$ t_{clamped} = \text{clamp}(t, 0.0, 1.0) $$
    Let $\mathbf{a} = \mathbf{w} - \mathbf{q} \cdot t_{clamped}$ [S1, unofficial].
    Let $\mathbf{b} = \mathbf{w} - \mathbf{q} \cdot (\text{clamp}(\frac{w_x}{q_x}, 0.0, 1.0), 1.0)$ [S1, unofficial].
    $$ d^2 = \min(\|\mathbf{a}\|^2, \|\mathbf{b}\|^2) $$
    Let $k = \text{sign}(q_y)$ [S1, unofficial].
    Let $s = \max(k(w_x q_y - w_y q_x), k(w_y - q_y))$ [S1, unofficial].
    $$ d(\mathbf{p}) = \sqrt{d^2} \cdot \text{sign}(s) $$
    [S1, unofficial]
    *Note*: [S2] provides a simplified derivation for a cone along the Z-axis using divergence angle $\theta$, but [S1, unofficial] provides the complete closed-form GLSL implementation for a finite cone [S1, unofficial][S2].

5.  **Torus**:
    For a torus centered at the origin, aligned with the Y-axis (based on [S4, unofficial] code which uses `p[1]` for Y and `p[0], p[2]` for XZ plane), with major radius $R$ and minor radius $r$:
    Let $q_x = \sqrt{p_x^2 + p_z^2} - R$.
    Let $q_y = p_y$.
    $$ d(\mathbf{p}) = \sqrt{q_x^2 + q_y^2} - r $$
    [S4, unofficial]
    *Note*: [S2] describes a torus spun about the Z-axis [S2]. The implementation must match the axis alignment of the other primitives in the scene [G].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dist_sphere(p, center, radius):
    """Signed distance to a sphere."""
    return math.sqrt(sum((p[i] - center[i])**2 for i in range(3))) - radius

def dist_plane(p, normal, point_on_plane):
    """Signed distance to a plane. Normal must be unit length."""
    return sum(normal[i] * (p[i] - point_on_plane[i]) for i in range(3))

def dist_cylinder_infinite(p, radius):
    """Infinite cylinder aligned with Y-axis."""
    return math.sqrt(p[0]**2 + p[2]**2) - radius

def dist_cylinder_capped(p, radius, half_height):
    """Capped cylinder aligned with Y-axis."""
    radial_dist = math.sqrt(p[0]**2 + p[2]**2) - radius
    axial_dist = abs(p[1]) - half_height
    
    # min(max(d_radial, d_axial), 0)
    max_val = radial_dist if radial_dist > axial_dist else axial_dist
    min_val = max_val if max_val < 0 else 0.0
    
    # length of vector (max(d_radial, 0), max(d_axial, 0))
    v_radial = radial_dist if radial_dist > 0 else 0.0
    v_axial = axial_dist if axial_dist > 0 else 0.0
    cap_dist = math.sqrt(v_radial**2 + v_axial**2)
    
    return min_val + cap_dist

def dist_cone(p, base_radius, half_height):
    """Finite cone aligned with Y-axis."""
    qx = base_radius
    qy = -half_height
    
    wx = math.sqrt(p[0]**2 + p[2]**2)
    wy = p[1]
    
    dot_wq = wx * qx + wy * qy
    dot_qq = qx * qx + qy * qy
    
    if dot_qq == 0:
        return math.sqrt(wx**2 + wy**2)
        
    t = dot_wq / dot_qq
    t_clamped = max(0.0, min(1.0, t))
    
    ax = wx - qx * t_clamped
    ay = wy - qy * t_clamped
    dist_a = ax**2 + ay**2
    
    clamp_x = max(0.0, min(1.0, wx / qx)) if qx != 0 else 0.0
    bx = wx - qx * clamp_x
    by = wy - qy * 1.0
    dist_b = bx**2 + by**2
    
    d_sq = dist_a if dist_a < dist_b else dist_b
    
    k = 1.0 if qy > 0 else (-1.0 if qy < 0 else 0.0)
    term1 = k * (wx * qy - wy * qx)
    term2 = k * (wy - qy)
    s = term1 if term1 > term2 else term2
    
    dist = math.sqrt(d_sq)
    return dist if s >= 0 else -dist

def dist_torus(p, major_radius, minor_radius):
    """Torus aligned with Y-axis."""
    qx = math.sqrt(p[0]**2 + p[2]**2) - major_radius
    qy = p[1]
    return math.sqrt(qx**2 + qy**2) - minor_radius

def raymarch(origin, direction, max_steps=50, threshold=0.001):
    """Standard sphere tracing loop using the distance functions above."""
    pos = list(origin)
    for _ in range(max_steps):
        # Assume a scene function that returns the min distance of all primitives
        d = scene_sdf(pos) 
        if abs(d) < threshold:
            return pos
        if d <= 0:
            break # Inside geometry
        pos = [pos[i] + direction[i] * d for i in range(3)]
    return None
```

**Parameters**:
- Sphere: `radius` (float). Typical: 1.0 [S2].
- Cylinder: `radius` (float), `half_height` (float). Typical: $r=1, h=1$ [S1, unofficial].
- Cone: `base_radius` (float), `half_height` (float). Typical: $r=1, h=1$ [S1, unofficial].
- Torus: `major_radius` (float), `minor_radius` (float). Typical: $R=0.8, r=0.3$ [S4, unofficial].

**Edge Cases**:
- **Cone Apex**: If the cone apex is sharp ($r=0$), the distance function may become non-Lipschitz or numerically unstable at the tip [G].
- **Torus Axis**: The torus formula assumes the tube circle lies in a plane perpendicular to the major radius vector [G].
- **Precision**: Floating-point precision errors can cause tunneling if the Lipschitz condition is not strictly satisfied [G]. The closed-form solutions for these primitives satisfy the Lipschitz condition with constant 1 [G].

## Subtopics

### [Distance to Superquadrics](1561-distance-to-superquadrics.md)
Generalizes natural quadrics using $L_p$ norms to create shapes with rounded, square, or pinched cross-sections. Choose when non-Euclidean metrics are needed for blending or deformation.

### [Cylinder Signed Distance Function](2739-cylinder-signed-distance-function.md)
Computes distance to a finite cylinder with flat caps. Choose when explicit end-cap handling is required without the complexity of the capped cylinder formula in the main text, or when the cylinder is defined by endpoints rather than axis/height.

### [Torus Signed Distance Function](2864-torus-signed-distance-function.md)
Computes distance to a torus. Choose for closed-loop topology geometry. Distinguished by its specific algebraic form for a torus [G].

## Operating characteristics
- **Time Complexity**: $O(1)$ for all primitives [G]. Each distance calculation involves a constant number of arithmetic operations and square roots [G].
- **Memory Complexity**: $O(1)$ [G]. No auxiliary data structures are required [G].
- **Performance**: Extremely fast, suitable for real-time ray marching on GPUs [S3, unofficial].
- **Strengths**: Exact analytical solutions; robust for CSG operations (union, intersection, difference) via min/max operations [S3, unofficial]; supports sphere tracing safely due to Lipschitz continuity [G].
- **Limitations**: Limited to specific geometric shapes; cannot represent arbitrary complex geometry without CSG composition [S2].

## Background
Signed Distance Functions for standard solid primitives were popularized in the context of "Sphere Tracing" for antialiased ray tracing of implicit surfaces [S2]. The specific closed-form solutions for capped cylinders and cones are detailed in implementations such as the Torch-Sphere-Tracer library [S1, unofficial]. The torus SDF is a standard result in ray marching tutorials [S4, unofficial]. These primitives form the basis for more complex SDF constructions, including superquadrics and blends [S2].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] (PDF) Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S3] Ray Marching with Signed Distance Fields - Scribd, https://www.scribd.com/document/831412915/1-Ray-Marching-and-Signed-Distance-Fields, fetched 2026-10-27 (unofficial)
[S4] Introduction to Raymarching Distance Functions, https://observablehq.com/@gre/introduction-to-raymarching-distance-functions, fetched 2026-10-29 (unofficial)
