# Ray-Gaussian Intersection via Confidence Ellipsoid

Also called: Confidence Ellipsoid Intersection, RaySplats Ray-Gaussian Intersection, RaySplats intersection

## Overview
This method computes the intersection between a ray and a 3D Gaussian by intersecting the ray with a confidence ellipsoid defined by a quantile $Q$ of the $\chi^2(3)$ distribution, rather than solving for the full Gaussian extent [S1]. It sets itself apart from [Quadratic Ray-Gaussian Intersection](7017-quadratic-ray-gaussian-intersection.md) by avoiding the numerical instability of cubic solvers [S1].

## How it works
**Inputs:**
- Ray origin $\mathbf{o} \in \mathbb{R}^3$ and direction $\mathbf{d} \in \mathbb{R}^3$ [S1].
- Gaussian mean $\mathbf{m}_i \in \mathbb{R}^3$ [S1].
- Gaussian covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$, decomposed as $\Sigma_i = R_i S_i S_i^T R_i^T$, where $R_i$ is a rotation matrix and $S_i$ is a scaling matrix [S1].
- Configurable quantile parameter $Q$ (scalar) [S1].

**Outputs:**
- Intersection parameter $t_1$ (scalar). If no valid intersection exists, the ray misses the Gaussian [S1].

**Data Structures:**
- The Gaussian is represented by its mean $\mathbf{m}_i$ and the factors $R_i, S_i$ of its covariance [S1].
- $Q$ is a scalar derived from the chi-squared distribution [S1].

**Steps:**
1. **Transform Ray to Local Space:**
   Compute the transformed origin $\mathbf{o}'$ and direction $\mathbf{d}'$ in the Gaussian's local coordinate system:
   $$ \mathbf{o}' = S_i^{-1} R_i^T (\mathbf{o} - \mathbf{m}_i) $$
   $$ \mathbf{d}' = S_i^{-1} R_i^T \mathbf{d} $$
   [G] In practice, $S_i$ is diagonal, so inversion is element-wise reciprocal.

2. **Compute Intermediate Value $t_*$:**
   Calculate the projection of $\mathbf{o}'$ onto the normalized direction $\mathbf{d}'$:
   $$ \text{proj} = \frac{\mathbf{d}'}{\|\mathbf{d}'\|} \langle \mathbf{o}', \frac{\mathbf{d}'}{\|\mathbf{d}'\|} \rangle $$
   Compute the squared distance from $\mathbf{o}'$ to this projection:
   $$ \text{dist\_sq} = \left\| \mathbf{o}' - \text{proj} \right\|^2 $$
   Calculate $t_*$ using the sign of $\langle \mathbf{o}', \mathbf{d}' \rangle$:
   $$ t_* = -\frac{\langle \mathbf{o}', \mathbf{d}' \rangle}{\langle \mathbf{d}', \mathbf{d}' \rangle} - \frac{\text{sgn}(\langle \mathbf{o}', \mathbf{d}' \rangle) \sqrt{Q - \text{dist\_sq}}}{\langle \mathbf{d}', \mathbf{d}' \rangle} $$

3. **Determine First Intersection $t_1$:**
   Apply the piecewise formula based on the sign of the dot product $\langle \mathbf{o}', \mathbf{d}' \rangle$:
   $$ t_1 = \begin{cases} t_*, & \text{if } \langle \mathbf{o}', \mathbf{d}' \rangle \geq 0 \\ \frac{\langle \mathbf{o}', \mathbf{o}' \rangle - Q}{\langle \mathbf{d}', \mathbf{d}' \rangle t_*}, & \text{if } \langle \mathbf{o}', \mathbf{d}' \rangle < 0 \end{cases} $$

4. **Validation:**
   - **No Intersection:** If the ray misses the ellipsoid, the term under the square root in $t_*$ becomes negative [S1].
   - **Behind Camera:** If $t_1 < 0$, the intersection is not on the visible ray segment [S1].
   - Otherwise, $t_1$ is the parameter of the closest intersection point [S1].

**Parameters:**
- $Q$: The configurable quantile of order $\alpha$ of the $\chi^2(3)$ distribution. It replaces the confidence level $\alpha$ directly for flexibility [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def norm_sq(a):
    return dot(a, a)

def norm(a):
    return math.sqrt(norm_sq(a))

def sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def scale(a, s):
    return (a[0]*s, a[1]*s, a[2]*s)

def mat_vec_mul(M, v):
    return (
        M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2],
        M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2],
        M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2]
    )

def transpose(M):
    return (
        (M[0][0], M[1][0], M[2][0]),
        (M[0][1], M[1][1], M[2][1]),
        (M[0][2], M[1][2], M[2][2])
    )

def ray_gaussian_intersection_confidence_ellipsoid(o, d, m, R, S, Q):
    """
    Compute intersection of ray (o, d) with Gaussian confidence ellipsoid.
    
    Args:
        o: Ray origin (3,)
        d: Ray direction (3,)
        m: Gaussian mean (3,)
        R: Rotation matrix R_i (3, 3)
        S: Scaling matrix S_i (3, 3), diagonal
        Q: Quantile parameter (scalar)
        
    Returns:
        (t1, hit): Intersection parameter and boolean hit flag.
    """
    # Step 1: Transform to local space
    diff = sub(o, m)
    R_T = transpose(R)
    diff_local = mat_vec_mul(R_T, diff)
    o_prime = scale(diff_local, 1.0/S[0]) # S is diagonal [G]
    
    d_local = mat_vec_mul(R_T, d)
    d_prime = scale(d_local, 1.0/S[0])
    
    # Step 2: Compute t_*
    dot_od = dot(o_prime, d_prime)
    dot_dd = dot(d_prime, d_prime)
    
    norm_d_prime = norm(d_prime)
    if norm_d_prime == 0:
        return (None, False)
        
    unit_d_prime = scale(d_prime, 1.0/norm_d_prime)
    proj = scale(unit_d_prime, dot(o_prime, unit_d_prime))
    dist_sq = norm_sq(sub(o_prime, proj))
    
    discriminant = Q - dist_sq
    if discriminant < 0:
        return (None, False)
        
    sqrt_term = math.sqrt(discriminant)
    sign_od = 1.0 if dot_od >= 0 else -1.0
    
    t_star = -dot_od / dot_dd - (sign_od * sqrt_term) / dot_dd
    
    # Step 3: Determine t1
    if dot_od >= 0:
        t1 = t_star
    else:
        if t_star == 0:
            return (None, False)
        t1 = (dot(o_prime, o_prime) - Q) / (dot_dd * t_star)
        
    # Step 4: Validation
    if t1 < 0:
        return (None, False)
        
    return (t1, True)
```

## Subtopics

### [Gaussian Depth Calculation via Ellipsoid Intersection](9220-gaussian-depth-calculation-via-ellipsoid-intersection.md)
Computes the depth of the Gaussian along the ray using the ellipsoid intersection. Choose when depth estimation is required.

## Operating characteristics
- **Time Complexity:** $O(1)$ per Gaussian, involving matrix-vector multiplications and square roots [G].
- **Memory Complexity:** $O(1)$ auxiliary memory [G].
- **Strengths:** Numerically stable compared to cubic solvers [S1]. Efficient for ray tracing [S1].
- **When to Use:** When ray tracing Gaussian splats and numerical stability is a concern [S1].

## Background
Originated in RaySplats [S1], this method leverages the confidence ellipsoid to approximate Gaussian intersections. It builds on [Quadratic Ray-Gaussian Intersection](7017-quadratic-ray-gaussian-intersection.md) by using a simpler geometric primitive (ellipsoid) to avoid cubic solver instability [S1].

## Sources
[S1] RaySplats: Ray Tracing based Gaussian Splatting, https://arxiv.org/abs/2501.19196v1, fetched 2026-10-26
