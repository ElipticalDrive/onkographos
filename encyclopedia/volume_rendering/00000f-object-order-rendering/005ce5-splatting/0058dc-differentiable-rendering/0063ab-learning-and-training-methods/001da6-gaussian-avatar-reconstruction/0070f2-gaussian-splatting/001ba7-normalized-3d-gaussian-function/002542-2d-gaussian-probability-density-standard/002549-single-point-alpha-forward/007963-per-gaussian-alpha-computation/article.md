# Per-Gaussian Alpha Computation

Also called: Gaussian Maximum Response, Ray-Dependent Gaussian Alpha, RaySplats Alpha Computation, RaySplats opacity

## Overview
Per-Gaussian Alpha Computation determines the effective alpha $\alpha_i$ for a single 3D Gaussian along a specific viewing ray by combining the Gaussian's learned opacity $\hat{\alpha}_i$ with the peak value of its 3D probability density function (PDF) along that ray [S1]. Unlike [Single Point Alpha Forward](3478-single-point-alpha-forward.md), which evaluates the Gaussian density at a fixed pixel center, this method accounts for the ray's offset from the Gaussian's center, making it suitable for ray-tracing-based splatting where rays do not necessarily align with pixel centers [S1].

## How it works
**Inputs:**
- Ray origin $\mathbf{o} \in \mathbb{R}^3$ and direction $\mathbf{d} \in \mathbb{R}^3$ [S1].
- Gaussian mean $\mathbf{m}_i \in \mathbb{R}^3$ [S1].
- Gaussian covariance $\Sigma_i \in \mathbb{R}^{3 \times 3}$, decomposed as $\Sigma_i = R_i S_i S_i^T R_i^T$, where $R_i$ is a rotation matrix and $S_i$ is a scaling matrix [S1].
- Learned per-Gaussian opacity $\hat{\alpha}_i \in [0, 1]$ [S1].

**Outputs:**
- Effective alpha $\alpha_i \in [0, 1]$ [S1].

**Data Structures:**
- The Gaussian is defined by $(\mathbf{m}_i, \Sigma_i, \hat{\alpha}_i)$ [S1].
- $\Sigma_i^{-1}$ is precomputed or computed on the fly [G].

**Steps:**
1. **Transform Ray to Gaussian Local Space:** Compute the transformed ray origin $\mathbf{o}'$ and direction $\mathbf{d}'$ in the Gaussian's local coordinate system, where the Gaussian is isotropic (identity covariance) [S1]. This is done by applying the inverse scale and inverse rotation to the ray components relative to the Gaussian center:
   $$ \mathbf{o}' = S_i^{-1} R_i^T (\mathbf{o} - \mathbf{m}_i) $$
   $$ \mathbf{d}' = S_i^{-1} R_i^T \mathbf{d} $$
   Here, $R_i^T$ rotates the ray into the Gaussian's principal axis frame, and $S_i^{-1}$ scales it to normalize the covariance to identity [S1].
2. **Compute Minimum Squared Distance:** Calculate the squared Euclidean distance between the transformed ray line and the origin of the local coordinate system (which corresponds to the Gaussian center) [S1]. The minimum of the quadratic form $(\mathbf{r}(t) - \mathbf{m}_i)^T \Sigma_i^{-1}(\mathbf{r}(t) - \mathbf{m}_i)$ along the ray $t \geq 0$ is equivalent to the squared distance from the point $\mathbf{o}'$ to the line defined by $\mathbf{d}'$ [S1].
   Let $\hat{\mathbf{d}}' = \frac{\mathbf{d}'}{\|\mathbf{d}'\|}$ be the normalized transformed direction. The minimum squared distance $D^2$ is:
   $$ D^2 = \left\| \mathbf{o}' - \hat{\mathbf{d}}' \langle \hat{\mathbf{d}}', \mathbf{o}' \rangle \right\|^2 $$
   This formula represents the squared length of the component of $\mathbf{o}'$ orthogonal to $\mathbf{d}'$ [S1].
3. **Compute Effective Alpha:** The effective alpha is the product of the learned opacity and the exponential of the negative half of the minimum squared distance [S1]:
   $$ \alpha_i = \hat{\alpha}_i \cdot e^{-\frac{1}{2} D^2} $$
   Substituting $D^2$:
   $$ \alpha_i = \hat{\alpha}_i \cdot \exp\left( -\frac{1}{2} \left\| \mathbf{o}' - \frac{\mathbf{d}'}{\|\mathbf{d}'\|} \left\langle \frac{\mathbf{d}'}{\|\mathbf{d}'\|}, \mathbf{o}' \right\rangle \right\|^2 \right) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_per_gaussian_alpha(o, d, m, R, S, alpha_hat):
    """
    Computes the effective alpha for a Gaussian along a ray.
    
    Args:
        o: Ray origin, shape (3,)
        d: Ray direction, shape (3,), assumed normalized
        m: Gaussian mean, shape (3,)
        R: Gaussian rotation matrix, shape (3, 3)
        S: Gaussian scaling matrix (diagonal), shape (3, 3) or (3,)
        alpha_hat: Learned opacity scalar
    
    Returns:
        alpha: Effective alpha scalar
    """
    # 1. Transform ray to Gaussian local space
    # o' = S^-1 R^T (o - m)
    # d' = S^-1 R^T d
    
    # Compute R^T
    R_T = [[R[j][i] for j in range(3)] for i in range(3)]
    
    # Compute S^-1. If S is diagonal, inverse is element-wise reciprocal.
    if len(S) == 3:
        S_inv_diag = [1.0 / s if s != 0.0 else 0.0 for s in S]
    else:
        S_inv_diag = [1.0 / S[i][i] if S[i][i] != 0.0 else 0.0 for i in range(3)]
        
    # Transform origin: diff = o - m
    diff = [o[i] - m[i] for i in range(3)]
    # R_T @ diff
    rT_diff = [sum(R_T[i][j] * diff[j] for j in range(3)) for i in range(3)]
    # S_inv @ rT_diff
    o_prime = [S_inv_diag[i] * rT_diff[i] for i in range(3)]
    
    # Transform direction: d' = S_inv @ (R_T @ d)
    rT_d = [sum(R_T[i][j] * d[j] for j in range(3)) for i in range(3)]
    d_prime = [S_inv_diag[i] * rT_d[i] for i in range(3)]
    
    # 2. Compute minimum squared distance from o' to line defined by d'
    # Normalize d'
    d_prime_norm_sq = sum(x*x for x in d_prime)
    d_prime_norm = math.sqrt(d_prime_norm_sq)
    
    # Handle degenerate case where d' is zero
    if d_prime_norm < 1e-8:
        D_sq = sum(x*x for x in o_prime)
    else:
        d_hat = [x / d_prime_norm for x in d_prime]
        # Projection of o' onto d_hat: dot(d_hat, o')
        proj = sum(d_hat[i] * o_prime[i] for i in range(3))
        # Orthogonal component: o' - proj * d_hat
        orth = [o_prime[i] - proj * d_hat[i] for i in range(3)]
        D_sq = sum(x*x for x in orth)
        
    # 3. Compute alpha
    alpha = alpha_hat * math.exp(-0.5 * D_sq)
    
    return alpha
```

**Parameters:**
- $\hat{\alpha}_i$: Learned opacity, typically initialized to a small value or optimized during training [S1].
- $\varepsilon$: Numerical stability threshold for norm calculation (e.g., $10^{-8}$) [G].

**Edge Cases and Pitfalls:**
- **Degenerate Direction:** If $\mathbf{d}'$ is near zero, the normalization fails [G]. This implies the ray direction is orthogonal to the scaling axes in a way that collapses the transformed direction, which is physically unlikely for valid viewing rays but requires a guard [G].
- **$t \geq 0$ Constraint:** The source formula computes the distance to the infinite line using orthogonal projection [S1]. The minimization is formally over $t \geq 0$, but the cited derivation directly uses the line distance formula for the peak density along the ray [S1].
- **Precision:** The exponential decay can lead to underflow for large distances [G].

## Subtopics

### [2D Gaussian Alpha Computation (Batched)](4273-2d-gaussian-alpha-computation-batched.md)
Computes alpha for batched 2D Gaussians, optimizing for rasterization pipelines. Choose when using standard rasterization-based Gaussian Splatting.

### [3D Gaussian Point Spread Function Model](5086-3d-gaussian-point-spread-function-model.md)
Models the Gaussian as a 3D PSF for volume rendering. Choose when integrating into a volumetric renderer that samples along rays.

### [RoofGS Range-Aware Fast Exponential Evaluation](9821-roofgs-range-aware-fast-exponential-evaluation.md)
Optimizes the exponential evaluation for range-aware rendering. Choose when performance is critical and range information is available.

## Operating characteristics
- **Time Complexity:** $O(1)$ per Gaussian per ray, dominated by matrix-vector multiplications and a norm calculation [G].
- **Memory Complexity:** $O(1)$ auxiliary memory per Gaussian [G].
- **Performance:** Faster than full ray-Gaussian intersection solving (which requires solving quadratic equations) because it approximates the peak density using the geometric distance to the line [S1]. However, it is more expensive than [Single Point Alpha Forward](3478-single-point-alpha-forward.md) which avoids the ray-specific transformation [G].
- **Strengths:** Accurately captures the ray-dependent opacity variation, improving visual quality in ray-traced splatting [S1].
- **Limitations:** Assumes the peak density is well-approximated by the line distance; may be inaccurate if the ray origin is far from the Gaussian and the closest point on the line is behind the origin [S1].
- **When to Use:** Ray-tracing-based Gaussian Splatting (e.g., RaySplats) where rays are traced per-pixel [S1].
- **When Not to Use:** Standard rasterization-based Gaussian Splatting, where [Single Point Alpha Forward](3478-single-point-alpha-forward.md) is sufficient and faster [G].

## Background
The method originates from **RaySplats** (Moenne-Loccoz et al., 2024), which adapts Gaussian Splatting for ray tracing [S1]. It builds on the idea that the opacity of a Gaussian along a ray should depend on the ray's proximity to the Gaussian's center in 3D space, normalized by the Gaussian's covariance [S1]. The formulation is derived from the maximum of the 3D Gaussian PDF along the ray, leveraging the property that the exponent of the Gaussian is a quadratic form that simplifies to a squared distance in the transformed space [S1].

## Sources
[S1] RaySplats: Ray Tracing based Gaussian Splatting, https://arxiv.org/abs/2501.19196v1, fetched 2026-10-26
