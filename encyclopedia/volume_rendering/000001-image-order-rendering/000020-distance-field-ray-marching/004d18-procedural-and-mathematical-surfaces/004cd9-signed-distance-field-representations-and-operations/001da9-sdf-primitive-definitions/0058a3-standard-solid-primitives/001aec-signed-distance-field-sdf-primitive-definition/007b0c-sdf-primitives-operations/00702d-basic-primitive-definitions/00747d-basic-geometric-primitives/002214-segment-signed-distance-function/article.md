# Segment Signed Distance Function

Also called: Segment SDF, sdSegment, Distance to line segment

## Overview
The Segment Signed Distance Function computes the Euclidean distance from a query point $\mathbf{p}$ to a finite line segment defined by endpoints $\mathbf{a}$ and $\mathbf{b}$ [S1, unofficial]. Unlike infinite line distance functions, it clamps the projection parameter to the segment bounds, ensuring the closest point lies on the closed segment $[\mathbf{a}, \mathbf{b}]$ [S1, S3, unofficial]. It serves as the core geometric primitive for [Capsule Signed Distance Function](2439-capsule-signed-distance-function.md) [S3, unofficial].

## How it works
**Inputs and Outputs**:
- Input: Query point $\mathbf{p}$ and segment endpoints $\mathbf{a}$ and $\mathbf{b}$, typically 2D or 3D floating-point vectors [S2, unofficial].
- Output: Scalar distance $d(\mathbf{p})$ representing the Euclidean distance to the closest point on the segment [S1, unofficial].

**Data Structures**:
- Vectors $\mathbf{p}, \mathbf{a}, \mathbf{b}$ use standard floating-point components [G].
- Scalars are single- or double-precision floats [G].

**Steps and Formulas**:
1. Compute the segment direction vector: $\mathbf{ab} = \mathbf{b} - \mathbf{a}$ [S1, unofficial].
2. Compute the vector from the start point to the query point: $\mathbf{ap} = \mathbf{p} - \mathbf{a}$ [S1, unofficial].
3. Compute the squared length of the segment: $L^2 = \mathbf{ab} \cdot \mathbf{ab}$ [S3, unofficial].
4. Handle degenerate case: If $L^2 < \epsilon$ (e.g., $10^{-12}$ [S3, unofficial]), the segment collapses to a point. Return $\|\mathbf{ap}\|$ [S4, unofficial].
5. Compute the projection parameter $t$:
   $$ t = \text{clamp}\left( \frac{\mathbf{ap} \cdot \mathbf{ab}}{L^2}, 0.0, 1.0 \right) $$
   This projects $\mathbf{p}$ onto the infinite line defined by $\mathbf{a}$ and $\mathbf{b}$ and clamps the result to the segment bounds [S3, unofficial].
6. Compute the closest point on the segment:
   $$ \mathbf{c} = \mathbf{a} + \mathbf{ab} \cdot t $$
   [S1, unofficial]
7. Return the Euclidean distance:
   $$ d(\mathbf{p}) = \|\mathbf{p} - \mathbf{c}\| $$
   [S3, unofficial]

**Alternative Formulation (Normalized)**:
Some implementations normalize the segment direction first [S2, unofficial]:
1. $\mathbf{v} = \frac{\mathbf{b} - \mathbf{a}}{\|\mathbf{b} - \mathbf{a}\|}$ [S2, unofficial]
2. $l = \text{clamp}(\mathbf{v} \cdot (\mathbf{p} - \mathbf{a}), 0.0, \|\mathbf{b} - \mathbf{a}\|)$ [S2, unofficial]
3. $d(\mathbf{p}) = \|\mathbf{p} - \mathbf{a} - l \cdot \mathbf{v}\|$ [S2, unofficial]

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sd_segment(p, a, b):
    """
    Computes the Euclidean distance from point p to the line segment [a, b].
    Uses the unnormalized projection method to avoid division by zero and normalize overhead.
    """
    ab = b - a
    ap = p - a
    len_sq = ab.dot(ab)
    
    # Handle degenerate segment (point) to prevent division by zero [S3, S4, unofficial]
    if len_sq < 1e-12:
        return length(ap)
    
    # Projection parameter clamped to [0, 1] [S1, unofficial]
    t = ap.dot(ab) / len_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
        
    # Closest point on the segment [S1, unofficial]
    closest = a + ab * t
    
    # Euclidean distance [S3, unofficial]
    return length(p - closest)
```

**Parameters**:
- $\epsilon$: Threshold for degenerate segment detection. Set to $10^{-12}$ per standard implementations [S3, unofficial].

**Edge Cases and Pitfalls**:
- **Degenerate Segment**: If $\mathbf{a} \approx \mathbf{b}$, $L^2$ approaches zero [S3, S4, unofficial]. Failure to check this before division causes division by zero or NaN propagation [S3, S4, unofficial].
- **Precision**: The unnormalized projection method ($t \in [0,1]$) is numerically more stable than the normalized method for very short segments, as it avoids computing $\|\mathbf{b}-\mathbf{a}\|$ twice and reduces floating-point drift in the clamp bounds [G].

## Subtopics

### [Line Segment Distance](3058-line-segment-distance.md)
Computes the Euclidean distance from a query point to a line segment defined by endpoints. It differs from infinite line distance by checking projection bounds before computing the final distance, ensuring the result correctly handles points outside the segment endpoints. Choose it when rendering finite linear features in ray marching [G].

### [Point on Segment Check](3967-point-on-segment-check.md)
Determines whether a query point lies exactly on the line segment defined by endpoints. It differs from [Line Segment Distance](3058-line-segment-distance.md) and [Point-to-Segment Distance](4205-point-to-segment-distance.md) by returning a boolean rather than a scalar distance [G]. Choose it for binary collision predicates or exact intersection tests [G].

### [Point-to-Segment Distance](4205-point-to-segment-distance.md)
Computes the closest point on a line segment to a query point. It differs from infinite line projection by clamping the projection parameter to `[0, 1]`, ensuring the output lies on the closed segment. Choose it when the exact closest point location is needed for shading or physics [G].

### 2D Capsule SDF
Signed distance to a 2D capsule (stadium) between points `a` and `b` with radius `r`. Formula: $\text{segment}(p, a, b) - r$ [S3, unofficial].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```rust
pub fn capsule2d(p: Vec2, a: Vec2, b: Vec2, r: f32) -> f32 {
    segment(p, a, b) - r
}
```

## Operating characteristics
- **Time Complexity**: $O(1)$. The computation involves a fixed number of vector subtractions, dot products, and a square root [G].
- **Memory Complexity**: $O(1)$. No auxiliary data structures are required [G].
- **Strengths**: Analytically exact, robust, and efficient. It provides the correct distance metric for sphere tracing along the segment [G].
- **Limitations**: The gradient is discontinuous at the endpoints and along the line connecting the query point to the endpoints (where the closest point switches from the interior to an endpoint) [G]. This can cause artifacts in normal-based shading if not handled carefully [Parent].
- **When to use**: When rendering thin cylindrical structures, wires, or as the core component of capsules and tubes [G].
- **When not to use**: For infinite lines, use the infinite line SDF [G]. For thick segments, use the Capsule SDF [G].

## Background
The segment SDF is derived from basic vector projection geometry and is implemented consistently across various graphics programming communities and open-source implementations [S1, S3, S4, unofficial]. It forms the mathematical foundation for cylindrical primitives in procedural modeling and ray marching [G].

## Sources
[S1] TakTikFR/Volumetric-Path-Tracing, https://github.com/TakTikFR/Volumetric-Path-Tracing, fetched 2026-10-26 (unofficial)
[S2] erbenpeter/sdf, https://github.com/erbenpeter/sdf, fetched 2026-10-26 (unofficial)
[S3] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S4] jacklv123/Volumetric-photon-mapping, https://github.com/jacklv123/Volumetric-photon-mapping, fetched 2026-10-27 (unofficial)
