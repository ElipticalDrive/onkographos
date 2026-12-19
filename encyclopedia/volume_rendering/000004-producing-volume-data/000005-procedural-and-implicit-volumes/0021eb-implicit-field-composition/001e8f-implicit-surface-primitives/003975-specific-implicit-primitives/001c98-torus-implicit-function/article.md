# Torus Implicit Function

Also called: Torus SDF, Signed Distance Function (SDF) for Torus, Signed Distance Field (SDF) Torus Primitive, Torus distance, Torus Scalar Field, sdTorus

## Overview
The Torus Implicit Function evaluates a scalar field representing the signed distance from a query point to a torus surface, defined by a major radius and a minor radius [S1, S5, S6, unofficial]. It solves the problem of efficiently determining surface proximity for ray marching or volume sampling without polygonal approximation [S4, unofficial]. It is distinguished from generic implicit evaluators by its closed-form geometric solution that exploits rotational symmetry to reduce the 3D distance calculation to a 2D problem in the radial plane [S4, unofficial].

## How it works
### Inputs and Outputs
- **Input**: Query point $\vec{p} = (p_x, p_y, p_z) \in \mathbb{R}^3$.
- **Parameters**:
  - $R$: Major radius (distance from the center of the tube to the center of the torus) [S2, S4, unofficial][S7].
  - $r$: Minor radius (radius of the tube) [S2, S4, unofficial][S7].
  - *Note*: Some implementations use diameter $D = 2R$ and thickness $T = 2r$ as parameters instead [S6, unofficial].
- **Output**: Scalar value $d \in \mathbb{R}$, the signed distance. $d < 0$ indicates the point is inside the torus, $d > 0$ indicates it is outside, and $d = 0$ lies on the surface [S6, unofficial].

### Data Structures
No complex data structures are required. The function is stateless and relies on standard floating-point arithmetic [G].

### Method
The exact signed distance function (SDF) for a torus centered at the origin and aligned with the Y-axis is derived by projecting the 3D point onto the plane containing the torus's major circle [S1, unofficial].

1. **Radial Projection**: Compute the distance of the point from the axis of revolution. For a torus in the XZ-plane (axis of revolution is Y), compute the radial distance $\rho$:
   $$ \rho = \sqrt{p_x^2 + p_z^2} $$
   [S4, S6, unofficial]

2. **2D Distance Calculation**: Transform the point into a 2D coordinate system aligned with the torus cross-section. Let $q$ be a 2D vector:
   $$ q_x = \rho - R $$
   $$ q_y = p_y $$
   [S1, S5, unofficial]

3. **Signed Distance**: The signed distance is the distance from the origin to the point $q$ in this 2D space, minus the minor radius $r$:
   $$ d = \sqrt{q_x^2 + q_y^2} - r $$
   [S1, S6, unofficial]
   Substituting the components yields the closed-form expression:
   $$ d = \sqrt{(\sqrt{p_x^2 + p_z^2} - R)^2 + p_y^2} - r $$
   [S1, S6, unofficial]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sd_torus(p: tuple, R: float, r: float) -> float:
    """
    Computes the exact signed distance from point p to a torus.
    
    Args:
        p: (px, py, pz) query point.
        R: Major radius (distance from center of tube to center of torus).
        r: Minor radius (radius of the tube).
        
    Returns:
        Signed distance. Negative if inside, positive if outside.
    """
    px, py, pz = p
    
    # 1. Calculate radial distance from the Y-axis (torus lies in XZ plane)
    rho = math.sqrt(px * px + pz * pz)
    
    # 2. Calculate 2D distance to the centerline of the tube
    qx = rho - R
    qy = py
    
    # 3. Calculate the final signed distance
    dist_to_centerline = math.sqrt(qx * qx + qy * qy)
    
    return dist_to_centerline - r
```

### Parameters
- **R (Major Radius)**: Typical values depend on scene scale. Default often 1.0 in normalized coordinates [S4, unofficial].
- **r (Minor Radius)**: Must be $0 < r < R$ for a standard ring torus [S7].

### Edge Cases and Pitfalls
- **Singularity at Axis**: When $\rho = 0$ (point lies on the axis of revolution), the term $\sqrt{p_x^2 + p_z^2}$ is zero. The SDF formula remains numerically stable as $\rho - R$ becomes $-R$ [S4, unofficial]. Gradient calculations for normals must handle $\rho=0$ carefully to avoid division by zero [S4, unofficial].
- **Parameter Confusion**: Sources vary on whether parameters are radii ($R, r$) or diameters/thickness ($D, T$) [S6, unofficial]. Implementers must verify the parameter convention used by the specific library or shader [G].
- **Approximation Failure**: Some implementations use a first-order Taylor approximation or quadratic fitting for performance. These fail or become inaccurate near the torus center or when the gradient magnitude approaches zero [S2, unofficial]. The exact formula provided above does not suffer from this approximation error.

## Operating characteristics
- **Time Complexity**: $O(1)$ per query. Requires a few additions, multiplications, and two square roots [G].
- **Memory Complexity**: $O(1)$. No auxiliary data structures [G].
- **Strengths**: Exact signed distance allows for stable sphere tracing with guaranteed convergence. No tessellation artifacts [G].
- **Limitations**: Computationally more expensive than simple bounding box checks, but cheaper than polygon intersection [G]. The square root operations can be costly on some hardware, though often unavoidable for exact SDFs [G].
- **When to use**: Ideal for ray marching implicit surfaces, procedural texturing, and collision detection where smooth distance gradients are required [G].

## Background
The torus is a classic implicit surface. The signed distance function for a torus was popularized in the context of ray marching and SDF rendering by Inigo Quilez, who provided efficient implementations for real-time graphics [S6, unofficial]. The mathematical derivation relies on the torus being a surface of revolution [S7]. It is a fundamental primitive in the family of implicit surface primitives, often used as a test case for SDF libraries [S1, S5, unofficial].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] Leesan-haruki/FunctionRenderer, https://github.com/Leesan-haruki/FunctionRenderer, fetched 2026-10-26 (unofficial)
[S3] jakeoung/ShapeFromProjections, https://github.com/jakeoung/ShapeFromProjections, fetched 2026-10-26 (unofficial)
[S4] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
[S5] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S6] Raymarching Distance Fields: Concepts and Implementation ..., https://adrianb.io/2016/10/01/raymarching.html, fetched 2026-10-27 (unofficial)
[S7] Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces, http://graphics.cs.illinois.edu/sites/default/files/zeno.pdf, fetched 2026-10-29
