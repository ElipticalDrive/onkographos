# SDF Smooth Union

Also called: Dekkers Union Operator, Dekkers smooth union, Functionally-defined transition union, LogSumExp SDF Union, Smooth Minimum, Smooth Union

## Overview
SDF Smooth Union is a $C^1$ continuous blending operator that approximates the boolean union of two Signed Distance Fields (SDFs) by creating a smooth, rounded transition between shapes [S1]. It solves the problem of sharp, non-differentiable edges inherent in the standard `min` operator, enabling organic merging of primitives (e.g., metaballs) while preserving the 1-Lipschitz property required for stable sphere tracing [S1]. It sets itself apart from other combination operators by using a cubic polynomial blend that guarantees exact $C^1$ gradient continuity at the transition boundaries [S1].

## How it works
**Inputs and Outputs:**
- Input: Two scalar distance values $a$ and $b$ (outputs of 1-Lipschitz SDFs) and a scalar blending radius $r > 0$ [S1].
- Output: A scalar distance value $s(a, b)$ representing the smooth union [S1].

**Data Structures:**
No complex data structures are required; the operation is point-wise scalar arithmetic [G].

**Formulas:**
The operator is defined as [S1]:
$$
s(a, b) = \min(a, b) - \frac{1}{6} r \left( \max(d(a, b), 0) \right)^3
$$
where the blending factor $d(a, b)$ is:
$$
d(a, b) = 1 - \frac{|b - a|}{r} \quad \text{if } |b - a| < r, \text{ else } 0
$$

**Parameters:**
- $r$: Blending radius. Controls the width of the smooth transition region [S3, unofficial]. Typical values depend on scene scale; e.g., 0.5 for primitive blending [S10, unofficial].

**Steps:**
1. Compute the absolute difference $\Delta = |b - a|$ [S1].
2. If $\Delta \ge r$, return $\min(a, b)$ [S1].
3. Otherwise, compute $d = 1 - \Delta / r$ [S1].
4. Compute the correction term $c = \frac{1}{6} r d^3$ [S1].
5. Return $\min(a, b) - c$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smooth_union(a: float, b: float, r: float) -> float:
    """
    Computes the SDF Smooth Union of two distances a and b with radius r.
    Implements the C1 continuous operator from [S1].
    """
    # Step 1: Compute absolute difference
    delta = abs(b - a)
    
    # Step 2: Check if outside blend radius
    if delta >= r:
        return min(a, b)
    
    # Step 3: Compute blending factor d
    d = 1.0 - (delta / r)
    
    # Step 4: Compute correction term
    # Note: d is guaranteed to be in [0, 1] here
    correction = (1.0 / 6.0) * r * (d ** 3)
    
    # Step 5: Return blended distance
    return min(a, b) - correction
```

**Edge Cases and Pitfalls:**
- **Symmetry:** The function is symmetric with respect to $a$ and $b$ [S1].
- **Continuity Verification:** At $b - a = r$, the gradient converges to $\nabla a$ from both sides. At $b - a = 0$, the gradient converges to $(\nabla a + \nabla b)/2$ [S1].
- **Lipschitz Property:** The resulting function $s$ is always 1-Lipschitz because $\|\nabla s\| \le 1$, as $\nabla s$ interpolates $\nabla a$ and $\nabla b$ [S1].

## Subtopics

### [Polynomial Smooth Minimum](1827-polynomial-smooth-minimum.md)
A variant using a different polynomial blend for smooth unions. It sets itself apart by offering different trade-offs between blend width and computational cost, often used in shader code for simplicity. Choose it when a simpler implementation or different visual blend profile is needed.

### [LogSumExp SDF Union](1828-logsumexp-sdf-union.md)
Uses the soft-min approximation via logarithms and exponentials. It sets itself apart by providing $C^\infty$ smoothness but lacks the exact $C^1$ continuity guarantee of the cubic polynomial method at the boundaries and is computationally heavier. Choose it for organic, metaball-like effects where exact gradient continuity is less critical than smoothness.

## Operating characteristics
- **Time Complexity:** $O(1)$ per query. Requires basic arithmetic operations (abs, min, max, power) [G].
- **Memory Complexity:** $O(1)$. No auxiliary storage.
- **Strengths:** Guarantees $C^1$ continuity and 1-Lipschitz property; computationally efficient; produces visually pleasing organic blends [S1][G].
- **Limitations:** The blend radius $r$ affects the transition width and must be chosen appropriately for the scene scale [G].
- **When to use:** When creating organic shapes (metaballs) or rounded edges in procedural SDF modeling where performance and gradient stability are important [G].
- **When not to use:** When exact boolean union behavior is required (use `min`) [G].

## Background
The SDF Smooth Union operator was introduced by Dekkers et al. in 2004 [S1]. It is designed to provide a $C^1$ smooth union operation for two 1-Lipschitz signed distance fields, ensuring gradient continuity [S1]. This method is widely used in procedural geometry generation, ray marching shaders, and implicit surface modeling to blend primitives without sharp edges [S1][S6, S7, S8, S9, S10, unofficial].

## Sources
[S1] The PhaseTree: Multiphase Signed Distance Fields, https://doi.org/10.1145/3811379, fetched 2026-10-26
[S2] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S3] skmhrk1209/Sphere-Tracing-PyTorch3D, https://github.com/skmhrk1209/Sphere-Tracing-PyTorch3D, fetched 2026-10-26 (unofficial)
[S4] tdhooper/glsl-marching-cubes, https://github.com/tdhooper/glsl-marching-cubes, fetched 2026-10-26 (unofficial)
[S5] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26
[S6] arguskern/lumina-graphics-lab, https://github.com/arguskern/lumina-graphics-lab, fetched 2026-10-26 (unofficial)
[S7] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S8] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S9] An Introduction to Raymarching - Maxime Garcia, https://typhomnt.github.io/teaching/ray_tracing/raymarching_intro/, fetched 2026-10-27 (unofficial)
[S10] cahekp/Raymarching, https://github.com/cahekp/Raymarching, fetched 2026-10-27 (unofficial)
