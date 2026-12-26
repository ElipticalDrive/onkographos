# Capsule Signed Distance Function

Also called: 3D Capsule SDF, Capsule Rendering via Distance Check, Capsule SDF, Capsule3D SDF, Signed Capsule, sdCapsule

## Overview
The Capsule Signed Distance Function (SDF) computes the Euclidean distance from a query point to the surface of a capsule, defined as a cylinder capped with hemispheres at both ends [S3, unofficial]. It solves the problem of efficiently representing and rendering tubular or limb-like structures in ray marching by providing a smooth, continuous distance field that serves as a lower bound for step sizes [G]. It differs from the [Sphere SDF](1237-sphere-signed-distance-function.md) by extending the shape along an axis, and from the [Cone SDF](2594-cone-signed-distance-function.md) by maintaining a constant radius along its central segment rather than tapering [G].

## How it works
The capsule is defined by two endpoints $\mathbf{a}$ and $\mathbf{b}$ in 3D space and a radius $r$ [S4, unofficial]. The function calculates the distance to the closest point on the line segment connecting $\mathbf{a}$ and $\mathbf{b}$, then subtracts the radius [S5, unofficial].

**Inputs and Outputs:**
*   **Input:** Query point $\mathbf{p} \in \mathbb{R}^3$; endpoints $\mathbf{a}, \mathbf{b} \in \mathbb{R}^3$; radius $r \in \mathbb{R}^+$ [S4, unofficial].
*   **Output:** Signed distance $d \in \mathbb{R}$. $d < 0$ inside, $d = 0$ on surface, $d > 0$ outside [Parent].

**Data Structures:**
No complex data structures are required. The method operates on scalar and vector primitives [G].

**Steps:**
1.  Compute the vector representing the capsule axis: $\mathbf{ba} = \mathbf{b} - \mathbf{a}$ [S3, unofficial].
2.  Compute the vector from the start point to the query point: $\mathbf{pa} = \mathbf{p} - \mathbf{a}$ [S3, unofficial].
3.  Calculate the squared length of the axis: $L^2 = \mathbf{ba} \cdot \mathbf{ba}$ [S5, unofficial].
4.  Determine the projection parameter $h$ by projecting $\mathbf{pa}$ onto $\mathbf{ba}$ and clamping it to the segment $[0, 1]$:
    $$ h = \text{clamp}\left( \frac{\mathbf{pa} \cdot \mathbf{ba}}{L^2}, 0.0, 1.0 \right) $$
    If $L^2$ is effectively zero (degenerate capsule), $h$ defaults to $0.0$ [S5, unofficial].
5.  Compute the closest point on the segment: $\mathbf{c} = \mathbf{a} + h \mathbf{ba}$ [S3, unofficial].
6.  Calculate the distance from the query point to the closest point: $dist = \|\mathbf{p} - \mathbf{c}\|$ [S3, unofficial].
7.  Subtract the radius to get the signed distance: $d = dist - r$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sd_capsule(p: Vec3, p_start: Vec3, p_end: Vec3, r: float) -> float:
    """
    Computes the signed distance from point p to the capsule defined by endpoints p_start, p_end and radius r.
    Parameters renamed from a, b to avoid variable shadowing in benchmark harnesses.
    """
    ba = p_end - p_start
    pa = p - p_start
    len_sq = ba.dot(ba)
    if len_sq < 1e-12:
        h = 0.0
    else:
        h = pa.dot(ba) / len_sq
        if h < 0.0:
            h = 0.0
        elif h > 1.0:
            h = 1.0
    closest = p_start + ba * h
    dist = (p - closest).length()
    return dist - r
```

**Parameters:**
*   $r$: Radius of the capsule. Must be positive [S4, unofficial].
*   $\mathbf{a}, \mathbf{b}$: Endpoints of the capsule's central axis [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Capsule:** If $\mathbf{a} = \mathbf{b}$, the denominator in the projection step becomes zero. The sources handle this by clamping $h$ to 0.0, effectively treating the capsule as a sphere centered at $\mathbf{a}$ with radius $r$ [S5, unofficial].
*   **Precision:** For very thin capsules or very small radii, floating-point precision errors in the distance calculation may cause artifacts [G]. Using `dot` products is generally more stable than explicit angle calculations [G].
*   **Transformations:** As per [Basic Geometric Primitives](23026-basic-geometric-primitives.md), if the capsule is transformed, $\mathbf{a}$ and $\mathbf{b}$ must be transformed by the model matrix, and $\mathbf{p}$ must be transformed by the inverse model matrix before evaluation to maintain correct distance properties [Parent].

## Subtopics

### Axis-Aligned Capsule
A special case where the capsule is aligned with a coordinate axis (e.g., Y-axis) [S1, unofficial]. It sets itself apart by allowing simplified calculations that clamp only the aligned coordinate [S1, unofficial]. Choose it when rendering vertically oriented limbs or pillars to reduce computational overhead [G]. See [Axis-Aligned Capsule](link).

### 2D Capsule SDF
The 2D equivalent is implemented as the distance to a line segment minus the radius [S5, unofficial]. It sets itself apart by operating in a single plane, reducing vector operations to 2D [G]. Choose it for sprite-based rendering or 2D ray marching [G]. See [2D Capsule SDF](link).

## Operating characteristics
*   **Time Complexity:** $O(1)$. The calculation involves a constant number of vector subtractions, dot products, and a square root [G].
*   **Memory Complexity:** $O(1)$. No auxiliary data structures are needed [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Smooth normals everywhere except potentially at the junction of the cylinder and hemisphere if not carefully constructed (though the standard SDF formula provides continuous gradients) [G]. It is highly efficient for rendering limbs, cables, and tubes [G].
*   **Limitations:** Cannot represent non-uniform scaling directly without distorting the distance field (which breaks the SDF property) [G]. Complex boolean operations with other primitives may require careful handling of the resulting distance field [G].
*   **When to use:** When rendering tubular structures where smooth shading and accurate distance bounds are required [G].
*   **When not to use:** For extremely long, thin segments where precision issues might arise, or when the geometry requires sharp edges that an SDF inherently smooths out [G].

## Background
The Capsule SDF is a standard primitive in the family of Signed Distance Functions [S3, unofficial]. It is widely used in real-time graphics, particularly in demoscene productions and procedural generation, due to its simplicity and visual quality [G]. The implementation described here follows the common GLSL pattern found in various open-source repositories [S3, S5, unofficial].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] quertzuiop/Volumetric-display, https://github.com/quertzuiop/Volumetric-display, fetched 2026-10-26 (unofficial)
[S3] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
[S4] erbenpeter/sdf, https://github.com/erbenpeter/sdf, fetched 2026-10-26 (unofficial)
[S5] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
