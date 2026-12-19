# Triangular Prism Signed Distance Function

Also called: Signed Triangle Prism, Triangular Prism SDF, sdTriPrism

## Overview
Computes the signed distance from a query point to the surface of an equilateral triangular prism aligned with the Z-axis [S2, unofficial]. It exploits the symmetry of the equilateral triangle to reduce the 3D distance calculation to a 2D cross-section distance combined with a 1D height distance [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Query point $p = (p_x, p_y, p_z)$ and parameter vector $h = (h_x, h_y)$ [S2, unofficial].
- Output: Signed distance $d$ [S2, unofficial].

**Data Structures:**
- $p$: 3D vector representing the query point [S2, unofficial].
- $h$: 2D vector where $h_x$ scales the equilateral triangle base and $h_y$ defines the half-height of the prism [S2, unofficial].

**Parameters:**
- $h_x$: Triangle size parameter. The distance from the center to the triangle edges is scaled by $h_x \cdot 0.5$ [S2, unofficial].
- $h_y$: Half-height of the prism along the Z-axis [S2, unofficial].

**Steps:**
1. Fold the query point into the fundamental domain by taking the absolute value of each component: $q = |p|$ [S2, unofficial]. This exploits symmetry across the XZ and YZ planes [G].
2. Compute the distance to the triangular cross-section in the XY plane using the folded coordinates and the original $p_y$ sign to preserve orientation: $d_{2D} = \max(q_x \cdot \frac{\sqrt{3}}{2} + p_y \cdot 0.5, -p_y) - h_x \cdot 0.5$ [S2, unofficial].
3. Compute the distance to the top and bottom caps along the Z-axis: $d_{cap} = q_z - h_y$ [S2, unofficial].
4. Combine the distances using a maximum operation: $d = \max(d_{cap}, d_{2D})$ [S2, unofficial]. This implementation uses an $L_\infty$ combination rather than the Euclidean extrusion formula $d = \min(\max(d_{2D}, d_{cap}), 0.0) + \sqrt{\max(d_{2D}, 0.0)^2 + \max(d_{cap}, 0.0)^2}$ [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sd_tri_prism(p, h):
    """
    Computes the signed distance to a triangular prism.
    Args:
        p: vec3, query point (x, y, z).
        h: vec2, parameters. h[0] relates to triangle size, h[1] is half-height.
    Returns:
        float, signed distance.
    """
    # Step 1: Fold into fundamental domain using absolute values
    q_x = abs(p.x)
    q_z = abs(p.z)
    
    # Step 2: Calculate distance to the triangular cross-section in XY plane
    # The triangle is equilateral. The formula assumes a specific orientation.
    # Constant sqrt(3)/2 approx 0.866025
    cos_pi_6 = 0.866025
    sin_pi_6 = 0.5
    
    # Distance to the triangle edges
    # Term 1: Projection onto one axis
    term1 = q_x * cos_pi_6 + p.y * sin_pi_6
    # Term 2: Projection onto another axis (uses original p.y, not q_y)
    term2 = -p.y
    
    # The 2D distance to the triangle boundary
    d_2d = max(term1, term2) - h[0] * 0.5
    
    # Step 3: Calculate distance to the caps (top/bottom)
    d_cap = q_z - h[1]
    
    # Step 4: Combine distances
    # The source uses max(d_cap, d_2d). This is an L-infinity combination, 
    # not the standard Euclidean extrusion formula.
    d = max(d_cap, d_2d)
    
    return d
```

**Edge Cases:**
- $h_x = 0$: Degenerate triangle (line or point) [G].
- $h_y = 0$: Degenerate prism (flat triangle) [G].
- Precision: The constant $0.866025$ is an approximation of $\frac{\sqrt{3}}{2}$. For high-precision requirements, use `sqrt(3)/2` [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$. Constant number of arithmetic operations [S2, unofficial].
- **Memory Complexity:** $O(1)$. No auxiliary data structures [S2, unofficial].
- **Strengths:** Extremely fast evaluation; suitable for real-time ray marching [S2, unofficial].
- **Limitations:** The implementation uses a `max` combination rather than the Euclidean extrusion formula, which results in non-Euclidean distances at the prism's edges and corners [S2, unofficial].

## Background
The Signed Distance Function for a triangular prism is a standard primitive in procedural geometry and ray tracing [S1, S2, unofficial]. The specific implementation using coordinate folding and the `max` combination is found in online GLSL SDF libraries [S1, S2, unofficial].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
