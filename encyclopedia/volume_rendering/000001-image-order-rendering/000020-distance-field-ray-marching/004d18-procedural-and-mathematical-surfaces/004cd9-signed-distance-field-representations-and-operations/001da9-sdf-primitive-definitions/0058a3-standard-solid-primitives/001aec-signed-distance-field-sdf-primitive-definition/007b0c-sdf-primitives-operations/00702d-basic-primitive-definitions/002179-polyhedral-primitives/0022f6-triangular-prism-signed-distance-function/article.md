# Triangular Prism Signed Distance Function

Also called: Signed Triangle Prism, Triangular Prism SDF, sdTriPrism

## Overview
Computes the distance from a query point to the surface of an equilateral triangular prism aligned with the Z-axis [S2, unofficial]. It reduces the 3D calculation to a 2D cross-section distance combined with a 1D height distance using coordinate folding [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Query point $p = (p_x, p_y, p_z)$ and parameter vector $h = (h_x, h_y)$ [S2, unofficial].
- Output: Distance value $d$ [S2, unofficial].

**Data Structures:**
- $p$: 3D vector representing the query point [S2, unofficial].
- $h$: 2D vector where $h_x$ scales the triangle geometry and $h_y$ defines the half-height along the Z-axis [S2, unofficial].

**Parameters:**
- $h_x$: Triangle size parameter. The distance from the center to the triangle edges is scaled by $h_x \cdot 0.5$ [S2, unofficial].
- $h_y$: Half-height of the prism along the Z-axis [S2, unofficial].

**Steps:**
1. Fold the query point into the fundamental domain by taking the absolute value of the X and Z components: $q_x = |p_x|$, $q_z = |p_z|$ [S2, unofficial]. This exploits symmetry across the XZ and YZ planes [G].
2. Compute the distance to the equilateral triangular cross-section in the XY plane using the folded $q_x$ and the original signed $p_y$ to preserve orientation: $d_{2D} = \max(q_x \cdot 0.866025 + p_y \cdot 0.5, -p_y) - h_x \cdot 0.5$ [S2, unofficial].
3. Compute the distance to the top and bottom caps along the Z-axis: $d_{cap} = q_z - h_y$ [S2, unofficial].
4. Combine the distances using a maximum operation: $d = \max(d_{cap}, d_{2D})$ [S2, unofficial].

**Formulas:**
$q = |p|$, $d = \max(q_z - h_y, \max(q_x \cdot 0.866025 + p_y \cdot 0.5, -p_y) - h_x \cdot 0.5)$ [S2, unofficial]. The constant $0.866025$ approximates $\frac{\sqrt{3}}{2}$ [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sd_tri_prism(p, h):
    """
    Computes the distance to a triangular prism.
    Args:
        p: vec3, query point (x, y, z).
        h: vec2, parameters. h[0] scales the triangle, h[1] is half-height.
    Returns:
        float, distance value.
    """
    q_x = abs(p.x)
    q_z = abs(p.z)
    
    # 2D distance to the equilateral triangle in XY plane
    # Uses original p.y to preserve orientation, not abs(p.y)
    term1 = q_x * 0.866025 + p.y * 0.5
    term2 = -p.y
    d_2d = max(term1, term2) - h[0] * 0.5
    
    # 1D distance to the caps along Z
    d_cap = q_z - h[1]
    
    # Combine using max
    d = max(d_cap, d_2d)
    
    return d
```

**Edge Cases:**
- $h_x = 0$: Degenerate triangle (line or point) [G].
- $h_y = 0$: Degenerate prism (flat triangle) [G].
- Precision: The constant $0.866025$ is a fixed-point approximation of $\frac{\sqrt{3}}{2}$ [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$. Constant number of arithmetic operations [S2, unofficial].
- **Memory Complexity:** $O(1)$. No auxiliary data structures [S2, unofficial].

## Background
The function is implemented in GLSL SDF libraries for procedural geometry [S1, S2, unofficial]. The specific coordinate-folding approach and `max` combination are documented in community-maintained shader repositories [S1, S2, unofficial].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
