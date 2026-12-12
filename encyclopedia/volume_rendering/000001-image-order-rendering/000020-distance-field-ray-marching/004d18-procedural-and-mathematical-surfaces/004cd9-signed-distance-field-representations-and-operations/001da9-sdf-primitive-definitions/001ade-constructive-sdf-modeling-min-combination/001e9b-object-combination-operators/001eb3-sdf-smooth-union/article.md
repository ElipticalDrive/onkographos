# SDF Smooth Union

Also called: Dekkers Union Operator, Dekkers smooth union, Functionally-defined transition union, LogSumExp SDF Union, Smooth Minimum, Smooth Union

## Overview
SDF Smooth Union is a $C^1$ continuous operator that blends two signed distance fields (SDFs) into a single surface with rounded transitions, avoiding the sharp edges of the boolean `min` operation [S1, S5]. It sets itself apart from the LogSumExp approximation by using a cubic polynomial spline to explicitly control gradient continuity and ensure the result remains 1-Lipschitz, whereas LogSumExp is an asymptotic approximation that can violate the Lipschitz bound [S1][S6, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: Two scalar signed distance values $a$ and $b$ from a query point to two primitive surfaces.
*   Input: A scalar blending radius $r > 0$ (also denoted as $k$ in some implementations) [S1][S3, S10, unofficial].
*   Output: A single scalar distance value $s(a, b)$ representing the combined shape [S1][S3, unofficial].

**Data Structures:**
The operator performs point-wise scalar arithmetic without requiring complex data structures [G].

**Steps:**
1. Compute the absolute difference between the two input distances: $\Delta = |b - a|$.
2. Compute the interpolation weight $h$ based on the difference and blending radius $r$.
3. Interpolate the two distances using $h$.
4. Subtract a blending correction term proportional to $r$ and $h$ from the interpolated distance.
5. Return the resulting scalar distance.

**Formulas:**
The primary definition, ensuring $C^1$ continuity and 1-Lipschitz property, is given by [S1, S5]:
$$s(a, b) = \min(a, b) - \frac{1}{6} r \left( \max(d(a, b), 0) \right)^3$$
where the auxiliary function $d(a, b)$ is defined as:
$$d(a, b) = 1 - \frac{|b - a|}{r} \quad \text{if } |b - a| < r, \text{ otherwise } 0$$
Some sources provide an equivalent formulation using linear interpolation (`mix`) [S3, S10, unofficial]:
$$h = \text{clamp}\left(0.5 + 0.5 \frac{b - a}{r}, 0.0, 1.0\right)$$
$$s(a, b) = \text{mix}(b, a, h) - r \cdot h \cdot (1.0 - h)$$
where $\text{mix}(x, y, t) = x(1-t) + yt$ [S3, unofficial].

**Parameters:**
*   $r$: The blending radius. It controls the width of the transition region between the two shapes [S3, unofficial]. Typical values depend on scene scale but should be much smaller than the object size [G]. In [S10, unofficial], a typical value is $1.0$. In [S11, unofficial], values like $0.5$ or $0.33$ are used for primitive blending.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smooth_union(a: float, b: float, r: float) -> float:
    """
    Computes the SDF Smooth Union of two distance values a and b
    with blending radius r using the mix-based formulation [S3, S10, unofficial].
    
    Args:
        a: Signed distance to first primitive.
        b: Signed distance to second primitive.
        r: Blending radius (must be > 0).
        
    Returns:
        Combined signed distance.
    """
    # Step 1 & 2: Compute interpolation weight h
    diff = b - a
    h = 0.5 + 0.5 * (diff / r)
    if h < 0.0:
        h = 0.0
    elif h > 1.0:
        h = 1.0
        
    # Step 3: Linear interpolation of distances (mix(b, a, h))
    mixed_dist = b * (1.0 - h) + a * h
    
    # Step 4: Subtract blending correction term
    blend_term = r * h * (1.0 - h)
    
    # Step 5: Return result
    return mixed_dist - blend_term
```

**Edge Cases and Pitfalls:**
*   **Lipschitz Continuity:** The operator is designed to be 1-Lipschitz if inputs are 1-Lipschitz [S1]. At the exact midpoint where $a=b$, the gradient converges to $(\nabla a + \nabla b)/2$, and the polynomial form ensures $C^1$ continuity here [S1]. Implementations must handle this smoothly [G].
*   **Blending Radius:** If $r$ is too large relative to the object size, the shapes may merge unnaturally [G]. If $r$ is too small, the transition becomes sharp, approximating the boolean min [G].

## Subtopics

### [Polynomial Smooth Minimum](1827-polynomial-smooth-minimum.md)
Uses polynomial interpolation (cubic) rather than logarithmic/exponential functions to blend SDFs. Chosen when explicit $C^1$ continuity and Lipschitz bounds are required without the computational overhead of exponentials [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per query point [G]. It involves basic arithmetic operations (add, sub, mul, div, clamp, abs) [G].
*   **Memory Complexity:** $O(1)$. No additional storage is needed beyond the input distances [G].
*   **Performance:** Extremely fast, suitable for real-time ray marching and GPU evaluation [S10, unofficial].
*   **Strengths:** Guarantees $C^1$ continuity and 1-Lipschitz property (unlike naive smoothing), providing stable ray marching steps [S1]. Produces organic, rounded transitions [G].
*   **Limitations:** The blending radius $r$ must be chosen carefully relative to scene scale [G].
*   **When to use:** When creating organic shapes, metaballs, or rounded joints between primitives where gradient continuity is important for shading or marching stability [G].
*   **When not to use:** When sharp boolean edges are desired (use `min`) [G].

## Background
The SDF Smooth Union operator was introduced by Dekkers et al. in 2004 [S1, S5]. It was proposed as a "functionally-defined" transition union, using a cubic polynomial spline to interpolate control points, ensuring $C^1$ continuity where $f_1 = f_2$ [S5]. It is a foundational operator in Constructive SDF Modeling, allowing for the creation of complex organic shapes from simple primitives [S7, S11, unofficial]. It is widely used in real-time graphics, particularly in ray marching shaders [S10, unofficial], and in implicit modeling systems [S5].

## Sources
[S1] The PhaseTree: Multiphase Signed Distance Fields, https://doi.org/10.1145/3811379, fetched 2026-10-26
[S2] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S3] skmhrk1209/Sphere-Tracing-PyTorch3D, https://github.com/skmhrk1209/Sphere-Tracing-PyTorch3D, fetched 2026-10-26 (unofficial)
[S4] tdhooper/glsl-marching-cubes, https://github.com/tdhooper/glsl-marching-cubes, fetched 2026-10-26 (unofficial)
[S5] Two-dimensional Potential Fields for Advanced Implicit Modeling Operators, https://doi.org/10.1111/1467-8659.t01-1-00643, fetched 2026-10-26
[S6] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S7] arguskern/lumina-graphics-lab, https://github.com/arguskern/lumina-graphics-lab, fetched 2026-10-26 (unofficial)
[S8] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S9] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S10] An Introduction to Raymarching - Maxime Garcia, https://typhomnt.github.io/teaching/ray_tracing/raymarching_intro/, fetched 2026-10-27 (unofficial)
[S11] cahekp/Raymarching, https://github.com/cahekp/Raymarching, fetched 2026-10-27 (unofficial)
