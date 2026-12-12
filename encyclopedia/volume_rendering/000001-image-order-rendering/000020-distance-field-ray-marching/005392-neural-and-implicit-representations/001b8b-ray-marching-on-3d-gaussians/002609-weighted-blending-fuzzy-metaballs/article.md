# Weighted Blending (Fuzzy Metaballs)
Also called: Blending intersections, Fuzzy Metaballs rendering, Hidden-surface solution for Fuzzy Metaballs, Sort-free Gaussian rendering, Weighted Blending of Intersections

## Overview
Weighted Blending is a sort-free rendering technique for 3D Gaussians that resolves the hidden-surface problem by computing a weighted average of intersection depths, avoiding the computational cost of sorting Gaussians by depth [S1, unofficial][S2]. Unlike NeRF-style methods that sort intersections and use closer Gaussians to attenuate further ones, this method blends all intersections simultaneously, extending Order Independent Transparency (OIT) concepts to 3D opaque surfaces [S1, unofficial][S2].

## How it works
**Inputs:** Ray direction $\vec{v}$ (normalized) and a set of $N$ 3D Gaussians [S2]. Each Gaussian $i$ is defined by mean $\mu_i \in \mathbb{R}^3$, inverse covariance $\Sigma_i^{-1} \in \mathbb{R}^{3 \times 3}$, and weight $\lambda_i \ge 0$ (where $\sum_i \lambda_i = 1$ in the original GMM formulation) [S1, unofficial].
**Outputs:** Blended intersection depth $t_f$, opacity $\alpha$, and optionally normal $\vec{n}_f$ or color $\vec{c}_f$ [S1, unofficial].

**Data Structures:**
*   **Gaussian:** Struct containing $\mu$ (vec3), $\Sigma^{-1}$ (mat3x3), $\lambda$ (float) [G].
*   **Intersection:** Struct containing $t_i$ (float, depth), $d_i$ (float, unnormalized log distance), $w_i$ (float, weight) [G].

**Steps:**
1.  **Compute Intersection Depth ($t_i$):** For each Gaussian $i$, calculate the intersection distance $t_i$ using the linear approach (point of maximum likelihood) [S1, unofficial]:
    $$ t_i = \frac{\mu_i^T \Sigma_i^{-1} \vec{v}}{\vec{v}^T \Sigma_i^{-1} \vec{v}} $$
    [S1, unofficial]

2.  **Compute Unnormalized Log Distance ($d_i$):** Calculate the unnormalized log distance for each Gaussian [S1, unofficial]:
    $$ d_i = -\frac{1}{2} \left[ (t_i \vec{v} - \mu_i)^T \Sigma_i^{-1} (t_i \vec{v} - \mu_i) \right] + \log(\lambda_i) $$
    [S1, unofficial]
    The unnormalized Gaussian density is defined as $\delta_i = \exp(d_i)$ [S1, unofficial].

3.  **Compute Weights ($w_i$):** Calculate the weight for each intersection using 5 hyperparameters ($\beta_1, \beta_2, \beta_3, \beta_4, \beta_5$) and a shape scale factor $\eta$ [S1, unofficial][S2]:
    $$ w_i = \exp \left( \beta_1 d_i \sigma \left( \frac{\beta_3}{\eta} t_i \right) - \frac{\beta_2}{\eta} t_i \right) $$
    [S1, unofficial]
    Where:
    *   $\sigma(x) = \frac{1}{1 + e^{-x}}$ is the sigmoid function [S1, unofficial].
    *   $\beta_1, \beta_2$ balance high-quality hits (high $d_i$) versus hits closer to the camera (low $t_i$) [S2].
    *   $\beta_3$ controls the sigmoid decay for intersections behind the camera [S2].
    *   $\eta$ is the rough scale of the object, used to normalize $t_i$ for rendering invariance to object scale [S2].
    *   The term $\sigma \left( \frac{\beta_3}{\eta} t_i \right)$ acts as a visibility term $h(t_i)$ to down-weight intersections behind the camera [S2].

4.  **Compute Blended Depth ($t_f$):** Calculate the final intersection depth as a weighted average [S1, unofficial][S2]:
    $$ t_f = \frac{1}{\sum_i w_i} \sum_i w_i t_i $$
    [S1, unofficial]
    This same blending function can be reused for other properties like normal $\vec{n}_f$ or color $\vec{c}_f$ by replacing $t_i$ with the respective property value [S1, unofficial].

5.  **Compute Opacity ($\alpha$):** Calculate the final opacity using the sum of unnormalized densities [S1, unofficial]:
    $$ \alpha = \sigma \left( \beta_4 \sum_i \delta_i + \beta_5 \right) $$
    [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot3(a, b):
    """Compute dot product of two 3D vectors."""
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def mat_vec3(M, v):
    """Compute matrix-vector product of 3x3 matrix M and 3D vector v."""
    return [M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2],
            M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2],
            M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2]]

def weighted_blending_gaussians(ray_v, gaussians, beta1, beta2, beta3, beta4, beta5, eta):
    """
    ray_v: list of 3 floats, normalized ray direction
    gaussians: list of dicts, each with keys 'mu' (3,), 'Sigma_inv' (3x3), 'lambda' (float)
    beta1, beta2, beta3, beta4, beta5: float hyperparameters
    eta: float, rough scale of the object
    
    Returns: t_f (float), alpha (float)
    """
    total_w = 0.0
    weighted_t = 0.0
    sum_delta = 0.0

    for g in gaussians:
        mu = g['mu']
        Sigma_inv = g['Sigma_inv']
        lam = g['lambda']

        # Step 1: Compute intersection depth t_i
        num = dot3(mu, mat_vec3(Sigma_inv, ray_v))
        den = dot3(ray_v, mat_vec3(Sigma_inv, ray_v))
        if abs(den) < 1e-9:
            continue
        t_i = num / den

        # Step 2: Compute unnormalized log distance d_i
        diff = [t_i * ray_v[k] - mu[k] for k in range(3)]
        quad = dot3(diff, mat_vec3(Sigma_inv, diff))
        d_i = -0.5 * quad + math.log(lam)
        delta_i = math.exp(d_i)
        sum_delta += delta_i

        # Step 3: Compute weight w_i
        vis = 1.0 / (1.0 + math.exp(-(beta3 / eta) * t_i))
        exp_val = beta1 * d_i * vis - (beta2 / eta) * t_i
        w_i = math.exp(exp_val)

        # Step 4: Accumulate for weighted average
        total_w += w_i
        weighted_t += w_i * t_i

    if total_w == 0:
        return 0.0, 0.0

    t_f = weighted_t / total_w
    alpha = 1.0 / (1.0 + math.exp(-(beta4 * sum_delta + beta5)))
    # Normal and color blending reuse the same weighted average formula with t_i replaced by n_i or c_i [S1, unofficial].
    return t_f, alpha
```

## Subtopics

### [Fuzzy Metaballs](7316-fuzzy-metaballs.md)
Fuzzy Metaballs is an algebraic, implicit surface representation that defines geometry as the zero level set of a function composed of multidimensional Gaussians (ellipsoids) rather than isotropic ones. It serves as the foundational object representation for differentiable rendering pipelines, enabling robust optimization by relaxing hard thresholds to ensure smooth gradients during ray-tracing.

### Two Parameter Model
A simplified rendering model for shape reconstruction that reduces the original 5 hyperparameters to 2 ($\beta_1, \beta_2$) by removing the sigmoid term for behind-camera contributions and replacing the sigmoid alpha function with a decaying exponential [S1, unofficial].
*   **Weight Function:** $w_i = \exp \left( \beta_1 d_i - \frac{\beta_2}{\eta} t_i \right)$ [S1, unofficial].
*   **Alpha Function:** $\alpha = 1 - \exp \left( - \sum_i \delta_i \right)$ [S1, unofficial].
*   **Pitfall:** Losing the global normalization condition ($\sum \lambda_i = 1$) causes minor differences in pose estimation, but these are negligible for shape estimation [S1, unofficial].

### Zero Parameter Model
A hyperparameter-free rendering variant that requires sorting intersections and uses alpha compositing (transmission) to compute weights, enabling differentiable rendering without tunable parameters [S1, unofficial].
*   **Sorting:** Intersections are sorted by depth $t_i$ [S1, unofficial].
*   **Transmission:** $T_i = \exp \left( -\sum_j \delta_j 1[t_j < t_i] \right)$, where $1[\cdot]$ is the indicator function [S1, unofficial].
*   **Weight:** $w_i = T_i (1 - \exp(-\delta_i))$ [S1, unofficial].
*   **Comparison:** This approach is slower than the sort-free models but performs nearly identically in quality, while requiring no hyperparameters [S1, unofficial].

## Operating characteristics
*   **Complexity:** Requires $O(N)$ evaluations of Gaussians for each ray, where $N$ is the number of Gaussians [S2].
*   **Performance:** In benchmarks on a Quadro P2000 (CUDA) with 160x120 images, Fuzzy Metaballs took 3.0 ± 0.2 ms for forward rendering and 9.6 ± 0.5 ms for backward rendering [S2]. This is significantly faster than Point Cloud (12.1 ms forward) and SoftRas Mesh (17.0 ms forward) [S2].
*   **Strengths:** Sort-free, differentiable, invariant to object scale (via $\eta$), and avoids the computational overhead of sorting [S1, unofficial][S2].
*   **Limitations:** The original 5-parameter model requires tuning [S1, unofficial]. The Zero Parameter Model is slower due to sorting [S1, unofficial].

## Background
The method originates from the Fuzzy Metaballs paper [S1, unofficial][S2], which introduced a heuristic technique for blending intersections that does not require sorting. It is implemented in JAX and allows for reconstructions on both CPU and GPU [S1, unofficial]. The approach is related to Order Independent Transparency (OIT) but extended to 3D opaque surfaces [S2]. It is used in differentiable rendering pipelines for shape reconstruction from video, leveraging the mathematical relationship between Fuzzy Metaballs and Gaussian Mixture Models (GMMs) [S2].

## Sources
[S1] Flexible Techniques for Differentiable Rendering with 3D Gaussians, https://doi.org/10.48550/arxiv.2308.14737, fetched 2026-10-26 (unofficial)
[S2] Approximate Differentiable Rendering with Algebraic Surfaces, https://doi.org/10.1007/978-3-031-19824-3_35, fetched 2026-10-26
