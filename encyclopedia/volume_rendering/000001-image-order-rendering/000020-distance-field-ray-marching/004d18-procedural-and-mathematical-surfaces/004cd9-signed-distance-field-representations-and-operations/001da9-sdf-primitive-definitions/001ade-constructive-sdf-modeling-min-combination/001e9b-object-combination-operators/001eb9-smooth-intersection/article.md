# Smooth Intersection

Also called: Round Intersection, S-Intersection, Smooth SDF Operations

## Overview
Smooth Intersection is a constructive SDF operator that blends the boolean intersection of two shapes to produce rounded internal corners instead of sharp edges [S1, unofficial][S2, unofficial][S4, unofficial]. Unlike standard boolean operators (`min` for union, `max` for intersection) which create discontinuous gradients at the boundary, this operator maintains $C^1$ continuity within a blending radius $k$ [S1, unofficial][S2, unofficial]. It is distinct from [SDF Smooth Union](1817-sdf-smooth-union.md) in that it approximates the `max` operation (intersection) rather than the `min` operation (union) [S6, unofficial].

## How it works
**Inputs:** Two signed distance field values $a$ and $b$ and a scalar blending radius $k > 0$ [S1, unofficial][S2, unofficial].
**Output:** A single scalar distance value $d$ [S1, unofficial][S2, unofficial].

**Data Structures:**
The method operates on scalar floats [G].

**Steps:**
1.  Compute the absolute difference between the two distances: $\Delta = |a - b|$ [S4, unofficial].
2.  Compute the blend factor: $h = \max(k - \Delta, 0.0)$ [S4, unofficial]. This value is non-zero only when the query point is within distance $k$ of both surfaces [S4, unofficial].
3.  Compute the base intersection distance: $m = \max(a, b)$ [S4, unofficial].
4.  Calculate the final distance: $d = m + \frac{h^2}{4k}$ [S4, unofficial].

*Alternative Formulation (Polynomial Blend):*
Some implementations use a mixing function based on the relative position of $a$ and $b$ within the blend range [S1, unofficial][S2, unofficial]:
1.  Compute $h_{mix} = \text{clamp}(0.5 - 0.5 \frac{b - a}{k}, 0.0, 1.0)$ [S1, unofficial].
2.  Compute $d = \text{mix}(b, a, h_{mix}) + k \cdot h_{mix} \cdot (1.0 - h_{mix})$, where $\text{mix}(u, v, t) = u(1-t) + vt$ [S2, unofficial].

**Parameters:**
*   $k$: The blending radius or smoothness parameter [S1, unofficial][S2, unofficial]. It controls the width of the rounded corner [G]. Guidance on appropriate scale relative to object dimensions is provided in the parent principles [Parent](1801-object-combination-operators.md).

**Edge Cases and Pitfalls:**
*   **Lipschitz Continuity:** The resulting SDF preserves the Lipschitz condition ($|\nabla d| \le 1$) only if the gradients of the two input SDFs are orthogonal [Parent](1801-object-combination-operators.md). If the angle between gradients deviates significantly or surfaces are parallel/close, continuity is lost, leading to ray marching artifacts [Parent](1801-object-combination-operators.md).
*   **Degenerate Input:** If $k=0$, the operator degenerates to the standard `max(a, b)` boolean intersection [G].
*   **Precision:** When $a$ and $b$ are very large, the subtraction in $\Delta = |a - b|$ may suffer from catastrophic cancellation if $a \approx b$ [G]. However, since $h$ becomes 0 in this case, the correction term vanishes, and the result defaults to $\max(a, b)$, which is numerically stable [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smooth_intersection(a: float, b: float, k: float) -> float:
    """
    Computes the smooth intersection of two SDF values.
    
    Args:
        a: Distance to the first surface.
        b: Distance to the second surface.
        k: Blending radius (must be > 0).
        
    Returns:
        Smoothed distance value.
    """
    if k <= 0:
        return max(a, b)
    
    # Step 1: Compute absolute difference
    diff = abs(a - b)
    
    # Step 2: Compute blend factor h
    h = max(k - diff, 0.0)
    
    # Step 3: Compute base intersection distance
    m = max(a, b)
    
    # Step 4: Add smoothing correction term
    return m + (h * h) / (4.0 * k)
```

## Subtopics

### Smooth Intersection (Point Record)
This variant extends the scalar smooth intersection to handle full point records (containing position, distance, and material properties) used in ray marching [S4, unofficial]. It performs the scalar smooth intersection on the distance fields and then interpolates material properties (albedo, diffuse, specular, reflectance) based on the blend factor [S4, unofficial]. The blend factor $r$ is computed as $r = \text{clamp}(|d_{smooth} - a|, 0.0, 1.0)$, where $d_{smooth}$ is the result of the smooth intersection and $a$ is the distance of the first object [S4, unofficial]. This allows for smooth transitions in shading and material appearance across the blended boundary [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per query [G].
*   **Memory Complexity:** $O(1)$ [G].
*   **Strengths:** Produces visually smooth, rounded corners for CSG intersections without requiring mesh modification or additional geometry [G].
*   **Limitations:** The approximation is only valid locally. It fails to maintain Lipschitz continuity if the input gradients are not orthogonal, leading to marching errors [Parent](1801-object-combination-operators.md). It does not produce a true SDF for the combined shape globally [G].
*   **When to use:** When visual smoothness is prioritized over strict geometric accuracy, and intersecting surfaces are roughly orthogonal [G].
*   **When not to use:** When precise boolean intersection is required, or when intersecting surfaces are parallel or have complex relative orientations that violate the orthogonality assumption [Parent](1801-object-combination-operators.md).

## Background
Smooth Intersection is part of the family of smooth SDF operators developed for real-time ray marching and procedural modeling [S5, unofficial]. It is the dual of the Smooth Union operator [S5, unofficial]. The polynomial formulation using $h^2/4k$ is implemented in [S4, unofficial]. The concept relies on the geometric property that the distance to the intersection of two surfaces can be approximated by blending the individual distances when they are close to each other [G].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] skmhrk1209/Sphere-Tracing-PyTorch3D, https://github.com/skmhrk1209/Sphere-Tracing-PyTorch3D, fetched 2026-10-26 (unofficial)
[S3] tdhooper/glsl-marching-cubes, https://github.com/tdhooper/glsl-marching-cubes, fetched 2026-10-26 (unofficial)
[S4] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S5] JamesRicher/TerminalSignedDistanceFieldRenderer, https://github.com/JamesRicher/TerminalSignedDistanceFieldRenderer, fetched 2026-10-27 (unofficial)
[S6] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
