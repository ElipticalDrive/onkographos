# Quadratic Ray-Gaussian Intersection

Also called: Gaussian Ellipsoid Intersection

## Overview
Computes the intersection between a ray and a 3D Gaussian by intersecting the ray with a confidence ellipsoid parameterized by a configurable quantile $Q$ of the $\chi^2(3)$ distribution [S1]. It approximates the cubic intersection method by intersecting the Gaussian at the one standard deviation ellipsoid ($Q=1$) [S2]. This approach transforms the ray-Gaussian intersection into a numerically stable ray-sphere intersection problem, avoiding the precision issues of cubic solvers [S1, S2]. It produces lower errors in depth and mask compared to linear and cubic methods [S2].

## How it works
**Inputs:**
- Ray origin $\mathbf{o} \in \mathbb{R}^3$ [S1].
- Ray direction $\mathbf{d} \in \mathbb{R}^3$ [S1].
- Gaussian mean $\mathbf{m}_i \in \mathbb{R}^3$ [S1].
- Gaussian covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$, decomposed into rotation matrix $R_i$ and scale matrix $S_i$ such that $\Sigma_i = R_i S_i S_i^T R_i^T$ [S1].
- Confidence parameter $Q$, the desired quantile of order $\alpha$ of the $\chi^2(3)$ distribution [S1]. For the standard deviation approximation, $Q=1$ [S2].

**Outputs:**
- Boolean indicating if an intersection exists [S1].
- The nearest intersection parameter $t_1$ (distance along the ray) [S1].

**Data Structures:**
- Vectors $\mathbf{o}, \mathbf{d}, \mathbf{m}_i$ are 3D floating-point vectors [S1].
- Matrices $R_i$ ($3 \times 3$) and $S_i$ ($3 \times 3$, diagonal) are stored explicitly or as components of $\Sigma_i$ [S1].

**Steps:**

1. **Transform Ray to Local Space:**
   Transform the ray origin and direction into the Gaussian's local coordinate system where the Gaussian is a sphere centered at the origin [S1].
   $$ \mathbf{o}' := S_i^{-1} R_i^T (\mathbf{o} - \mathbf{m}_i) $$
   $$ \mathbf{d}' := S_i^{-1} R_i^T \mathbf{d} $$
   [S1]

2. **Compute Quadratic Coefficients:**
   The intersection problem reduces to finding roots of $a t^2 + b t + c = 0$ for a sphere of radius $\sqrt{Q}$ [S1].
   $$ a := \langle \mathbf{d}', \mathbf{d}' \rangle $$
   $$ b := 2 \langle \mathbf{o}', \mathbf{d}' \rangle $$
   $$ c := \langle \mathbf{o}', \mathbf{o}' \rangle - Q $$
   [S1]

3. **Compute Discriminant Robustly:**
   To avoid precision issues with naive roots when $- \langle \mathbf{o}', \mathbf{d}' \rangle \approx \sqrt{\Delta}$, compute the discriminant $\Delta$ using a geometric formulation based on the Pythagorean theorem [S1]:
   $$ \Delta = 4 \langle \mathbf{d}', \mathbf{d}' \rangle \left( Q - \left\| \mathbf{o}' - \frac{\mathbf{d}'}{\|\mathbf{d}'\|} \left\langle \mathbf{o}', \frac{\mathbf{d}'}{\|\mathbf{d}'\|} \right\rangle \right\|^2 \right) $$
   [S1]
   If $\Delta < 0$, the ray misses the ellipsoid; clip $\Delta$ to be non-negative to produce reasonable results [S2].

4. **Compute Nearest Intersection $t_1$ using Viete's Formula:**
   Compute an intermediate value $t_*$ to ensure numerical stability:
   $$ t_* = \frac{- \langle \mathbf{o}', \mathbf{d}' \rangle - \text{sgn}(\langle \mathbf{o}', \mathbf{d}' \rangle) \sqrt{\Delta}}{2 \langle \mathbf{d}', \mathbf{d}' \rangle} $$
   [S1]
   Then determine $t_1$:
   - If $\langle \mathbf{o}', \mathbf{d}' \rangle \geq 0$:
     $$ t_1 = t_* $$
   - If $\langle \mathbf{o}', \mathbf{d}' \rangle < 0$:
     $$ t_1 = \frac{\langle \mathbf{o}', \mathbf{o}' \rangle - Q}{\langle \mathbf{d}', \mathbf{d}' \rangle t_*} $$
   [S1]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def quadratic_ray_gaussian_intersection(o, d, m, R, S, Q):
    """
    Computes the nearest intersection of a ray with a Gaussian confidence ellipsoid.
    
    Args:
        o: Ray origin (3,) tuple.
        d: Ray direction (3,) tuple.
        m: Gaussian mean (3,) tuple.
        R: Rotation matrix (3,3) list of lists.
        S: Scale matrix (3,3) diagonal list of lists.
        Q: Chi-squared quantile (float).
        
    Returns:
        t1: Nearest intersection parameter (float). Returns infinity if no intersection.
    """
    def dot(v1, v2):
        return sum(x * y for x, y in zip(v1, v2))

    def vec_sub(v1, v2):
        return tuple(x - y for x, y in zip(v1, v2))

    def vec_scale(v, s):
        return tuple(x * s for x in v)

    # Step 1: Transform ray to local space
    diff = vec_sub(o, m)
    # R^T * diff
    diff_local = tuple(sum(R[j][i] * diff[i] for i in range(3)) for j in range(3))
    o_prime = tuple(diff_local[i] / S[i][i] for i in range(3))
    d_local = tuple(sum(R[j][i] * d[i] for i in range(3)) for j in range(3))
    d_prime = tuple(d_local[i] / S[i][i] for i in range(3))

    # Step 2: Coefficients
    a = dot(d_prime, d_prime)
    b = 2 * dot(o_prime, d_prime)
    c = dot(o_prime, o_prime) - Q

    # Step 3: Robust Discriminant
    d_norm = math.sqrt(a)
    if d_norm == 0:
        return float('inf')
    d_unit = vec_scale(d_prime, 1.0 / d_norm)
    projection_length = dot(o_prime, d_unit)
    projection_vector = vec_scale(d_unit, projection_length)
    dist_sq = dot(vec_sub(o_prime, projection_vector), vec_sub(o_prime, projection_vector))
    delta = 4 * a * (Q - dist_sq)
    delta = max(0.0, delta) # Clip to non-negative [S2]

    sqrt_delta = math.sqrt(delta)

    # Step 4: Viete's Formula for t1
    dot_od = dot(o_prime, d_prime)
    sgn_dot = 1.0 if dot_od >= 0 else -1.0
    t_star = (-dot_od - sgn_dot * sqrt_delta) / (2 * a)

    if dot_od >= 0:
        t1 = t_star
    else:
        numerator = dot(o_prime, o_prime) - Q
        t1 = numerator / (a * t_star)

    return t1
```

## Subtopics

### [Gaussian Depth Calculation via Ellipsoid Intersection](9220-gaussian-depth-calculation-via-ellipsoid-intersection.md)
This method computes the depth of a 3D Gaussian along a ray by intersecting the ray with the ellipsoid defined by one standard deviation of the Gaussian distribution and selecting the midpoint of the resulting intersection interval. It avoids the numerical instability of cubic solvers by providing an explicit discriminant to verify intersection existence.

### [Ray-Gaussian Intersection via Confidence Ellipsoid](24176-ray-gaussian-intersection-via-confidence-ellipsoid.md)
This method computes the intersection between a ray and a 3D Gaussian by intersecting the ray with a confidence ellipsoid defined by a quantile $Q$ of the $\chi^2(3)$ distribution, rather than solving for the full Gaussian extent. It sets itself apart from [Quadratic Ray-Gaussian Intersection](7017-quadratic-ray-gaussian-intersection.md) by avoiding the numerical instability of cubic solvers.

### Cubic Ray-Gaussian Intersection Solver
Solves for the intersection of a ray with a Gaussian distribution by finding the roots of a cubic polynomial derived from the Gaussian's quadratic form [S2]. It provides the most accurate surface representation but suffers from numerical instability [S2]. The intersection is found by solving the cubic equation derived from the Gaussian density [S2]. The text provides the expansion for the term involving $m$ (mean), $v$ (ray direction), and $r$ (ray origin) in the context of the cubic solver's internal calculations: $- t [ (m^T m) (v^T r) + ( m^T r + r^T m) (v^T m) - r^T r ] + (m^T m) (v^T m) - r^T m$ [S2]. Note: The full cubic polynomial coefficients are not explicitly listed as $ax^3+bx^2+cx+d$, but this expression represents the residual or derivative components handled by the solver [S2]. In 32-bit floating point precision, the numerically stable cubic solver produces NaNs at a rate of approximately 1 in 1,000 pixels, which breaks backpropagation [S2]. Takes twice as long as the linear method for a forward pass [S2].

### Linear Ray-Gaussian Intersection
Approximates the Gaussian surface intersection using a linear method [S2]. It produces smooth surfaces and is the most numerically stable and fastest method, used for all evaluations outside the specific intersection comparison section [S2]. Is the fastest method for a forward pass [S2].

## Operating characteristics
- **Time Complexity:** Takes 50% longer than the linear method for a forward pass [S2].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** In 3D evaluation on objects, the quadratic method has the lowest errors in depth and mask compared to linear and cubic methods [S2].
- **Strengths:** Numerically stable compared to cubic methods; lower error rates than linear methods [S2].
- **Limitations:** Slower than linear methods [S2].
- **When to use:** When accuracy in depth and mask is prioritized over speed, and cubic methods are too unstable [S2].
- **When not to use:** When maximum speed is required (use Linear) [S2].

## Background
Developed for approximate differentiable rendering of Gaussian splats [S2]. The method approximates the cubic intersection by intersecting the Gaussian at the one standard deviation ellipsoid [S2]. It is used in approximate differentiable renderers to balance accuracy and stability [S2].

## Sources
[S1] RaySplats: Ray Tracing based Gaussian Splatting, https://arxiv.org/abs/2501.19196v1, fetched 2026-10-26
[S2] Approximate Differentiable Rendering with Algebraic Surfaces, https://doi.org/10.1007/978-3-031-19824-3_35, fetched 2026-10-26
