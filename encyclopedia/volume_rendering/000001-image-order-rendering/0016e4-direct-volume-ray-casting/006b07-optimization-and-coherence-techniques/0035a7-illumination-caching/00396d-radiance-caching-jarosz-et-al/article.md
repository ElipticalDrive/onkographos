# Radiance Caching (Jarosz et al.)

Also called: Exponential interpolation, Jarosz Radiance Caching, Jarosz et al. Radiance Caching, Log-space Radiance Interpolation, Log-space extrapolation caching, Original radiance caching

## Overview
Radiance caching is an optimization technique for volume rendering that approximates the radiance at a query point by extrapolating cached radiance values and their log-space translational gradients from nearby cache points [S2]. It sets itself apart from its siblings by operating in the log-domain to handle the exponential nature of light attenuation in participating media, using first-order translational gradients to predict radiance changes, whereas [Irradiance Caching](21389-irradiance-caching.md) typically operates on surface irradiance and [Second-Order Occlusion-Aware Volumetric Radiance Caching](19428-second-order-occlusion-aware-volumetric-radiance-caching.md) extends this by using second-order Hessian metrics to handle occlusion changes [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{x}'$ in the volume, a set of cache points $C$ (each containing position $\mathbf{x}_k$, radiance $L_k$, and gradient $\nabla L_k$), and a global error tolerance $\varepsilon$ [S2].
*   **Output:** Approximated radiance $L(\mathbf{x}', \vec{\omega}_o)$ and, if no cache is valid, a new cache entry (radiance and gradient) inserted into the cache [S2].

**Data Structures:**
Each cache point $k$ stores [S2, S3]:
1.  Position $\mathbf{x}_k \in \mathbb{R}^3$ [S2, S3].
2.  Radiance $L_k \in \mathbb{R}^3$ (RGB) [S2, S3].
3.  Translational gradient $\nabla L_k \in \mathbb{R}^{3 \times 3}$ (3 spatial dimensions, 3 RGB components) [S2, S3].
4.  Valid radius $R_k \in \mathbb{R}$ [S2, S3].

**Algorithm Steps:**

1.  **Cache Query:** Identify the set $C$ of nearby cache points whose valid radii $R_k$ contain the query point $\mathbf{x}'$ [S2].
    *   Condition: $\|\mathbf{x}' - \mathbf{x}_k\| < R_k$.
    *   If $C$ is empty, compute radiance $L(\mathbf{x}', \vec{\omega}_o)$ and its gradient $\nabla L(\mathbf{x}')$ using Monte Carlo sampling, insert the new point into the cache, and return the result [S2].

2.  **Log-Space Interpolation:** Compute the interpolated radiance using the weighted average of log-radiance values and their gradients [S2, S3]:
    $$ L(\mathbf{x}', \vec{\omega}_o) \approx \exp \left[ \frac{\sum_{k \in C} (\ln L_k + \nabla \ln L_k \cdot \Delta_{\mathbf{x}'}) w(\mathbf{x}_k, \mathbf{x}')}{\sum_{k \in C} w(\mathbf{x}_k, \mathbf{x}')} \right] $$
    Where:
    *   $\Delta_{\mathbf{x}'} = \mathbf{x}' - \mathbf{x}_k$ [S2, S3].
    *   $\nabla \ln L_k = \nabla L_k / L_k$ is the element-wise division of the gradient by the radiance (log-space translational gradient) [S2, S3].
    *   $w(\mathbf{x}_k, \mathbf{x}')$ is a weighting function that diminishes the influence of a cache point to zero as $\mathbf{x}'$ approaches the cache point's valid radius [S2, S3].

3.  **Valid Radius Calculation:** When a new cache point is created, its valid radius $R$ is determined by the local variation of radiance [S2, S3]:
    $$ R = \varepsilon \frac{\sum_{j} L_j}{\sum_{j} \|\nabla L_j\|} $$
    Where:
    *   $\varepsilon$ is a global error tolerance parameter [S2].
    *   $L_j$ and $\nabla L_j$ are individual Monte Carlo samples of radiance and translational gradient collected during the computation of the cache point [S2, S3].
    *   The sums are over all Monte Carlo samples used to compute the cache point's radiance and gradient [S2, S3].

4.  **Gradient Computation (for new cache points):**
    The cache maintains separate caches for single-scattering and multiple-scattering contributions [S2, S3].
    *   **Single-Scattering Gradient:** Monte Carlo sample the first translational derivative of the single-scattering integral in surface-area form [S3].
        *   Trace rays in the sphere of directions around the cache point $\mathbf{x}$ to obtain surface hit points $y_s$ [S3].
        *   Calculate how the radiance $L_s$ from each hit point changes due to transmittance and geometry terms as $\mathbf{x}$ translates, assuming the surface hit points $y_s$ remain fixed (i.e., ignoring visibility changes) [S3].
    *   **Multiple-Scattering Gradient:** Monte Carlo sample the first derivative of the multiple-scattering integral [S3].
        *   Assume the whole set of sampled paths moves rigidly [S3].
        *   Account for translational derivatives at each scattering vertex along the path [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def radiance_caching_query(query_point, cache, epsilon):
    """
    Query radiance at query_point using the cache.
    Returns (radiance, is_cached).
    """
    valid_cache_points = []
    for point in cache:
        delta = [query_point[i] - point.position[i] for i in range(3)]
        dist_sq = sum(d*d for d in delta)
        if dist_sq < point.radius * point.radius:
            valid_cache_points.append(point)

    if not valid_cache_points:
        L, grad_L, sum_L, sum_grad_norm = sample_radiance_and_gradient(query_point)
        radius = epsilon * sum_L / sum_grad_norm
        new_point = CachePoint(query_point, L, grad_L, radius)
        cache.append(new_point)
        return L, True

    numerator = [0.0, 0.0, 0.0]
    denominator = 0.0
    
    for point in valid_cache_points:
        delta = [query_point[i] - point.position[i] for i in range(3)]
        dist = math.sqrt(sum(d*d for d in delta))
        
        # Log-space gradient: grad_L / L (element-wise per RGB channel)
        log_grad = [[point.grad_L[c][d] / (point.L[c] + 1e-8) for d in range(3)] for c in range(3)]
        
        # Linear extrapolation in log space: ln(L) + grad_ln(L) . delta
        log_radiance = [math.log(point.L[c] + 1e-8) for c in range(3)]
        
        # Dot product of gradient tensor and delta vector
        grad_contribution = [sum(log_grad[c][d] * delta[d] for d in range(3)) for c in range(3)]
        
        extrapolated_log_L = [log_radiance[c] + grad_contribution[c] for c in range(3)]
        
        # Weighting function: linear falloff to zero at radius [G]
        w = max(0.0, 1.0 - dist / point.radius)
        
        for c in range(3):
            numerator[c] += extrapolated_log_L[c] * w
        denominator += w

    if denominator == 0:
        L, _, _, _ = sample_radiance_and_gradient(query_point)
        return L, False
        
    interpolated_log_L = [numerator[c] / denominator for c in range(3)]
    radiance = [math.exp(v) for v in interpolated_log_L]
    
    return radiance, True

def sample_radiance_and_gradient(point):
    """
    Monte Carlo estimator for radiance and translational gradient.
    Returns L, grad_L, sum_L, sum_grad_norm.
    Sources do not provide the exact Monte Carlo sampling loop for radiance 
    and gradient estimation [G].
    """
    L = [0.0, 0.0, 0.0]
    grad_L = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    sum_L = 0.0
    sum_grad_norm = 0.0
    # Standard MC path-tracing loop for single/multi-scattering derivatives [G]
    return L, grad_L, sum_L, sum_grad_norm

class CachePoint:
    def __init__(self, position, L, grad_L, radius):
        self.position = position
        self.L = L
        self.grad_L = grad_L
        self.radius = radius
```

**Parameters:**
*   $\varepsilon$: Global error tolerance parameter. Value not given in sources [S2].

**Edge Cases and Pitfalls:**
*   **Occlusion Changes:** The method does not consider visibility changes during interpolation [S1]. If a query point is occluded while the cache point is not (or vice versa), the interpolation will be incorrect [S1].
*   **Ad-hoc Error Metric:** The valid radius formula is an ad-hoc approximation of the error in log-scale interpolation, which can lead to suboptimal cache distributions and difficulty in predicting error [S2, S3].
*   **Sparse Sampling:** Since cache points are sparse, the assumption that radiance changes linearly in log-space may break down in regions with high-frequency lighting or complex shadows [S1].

## Subtopics

### [Second-Order Occlusion-Aware Volumetric Radiance Caching](19428-second-order-occlusion-aware-volumetric-radiance-caching.md)
Second-Order Occlusion-Aware Volumetric Radiance Caching is a radiance caching algorithm for participating media that uses second-order gradient analysis (Hessian) of light transport to adaptively sample and interpolate radiance from sparse cache points, accounting for occlusion changes. It solves the problem of suboptimal cache distribution in scenes with complex shadows by deriving a Hessian-based error metric that predicts extrapolation error more accurately than first-order gradient methods. Unlike its parent [Radiance Caching (Jarosz et al.)](8493-radiance-caching-jarosz-et-al.md), which relies on spherical harmonics and first-order gradients, this method uses a proxy triangulation-based representation to compute occlusion-aware derivatives, preventing the concentration of cache points near reflecting geometry and enabling efficient capture of high-frequency shadow boundaries.

### Volume Sampling and Radiance Caching
This variant computes the incoming radiance distribution for each voxel by ray-marching through the volume and storing the result as spherical harmonic (SH) coefficients [S4, unofficial]. It differs from the original Jarosz method by storing full directional distributions (via SH) rather than just scalar radiance and gradients at sparse points [S4, unofficial]. It is chosen when a volumetric representation of lighting is needed for subsequent re-projection or global illumination passes [S4, unofficial]. The SH coefficients $\lambda_l^m$ are computed via Monte Carlo quadrature: $\lambda_l^m = \frac{4\pi}{N} \sum_{j=1}^{N} L_i(\theta_j, \phi_j) Y_{lm}(\theta_j, \phi_j)$, where $N$ is the number of stratified samples and $n=2$ (2nd order SH) is typically used to map to 4-component hardware buffers [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2, S3].
*   **Memory Complexity:** Not given in the sources [S1, S2, S3].
*   **Strengths:** Reduces the amount of calculation and provides a smoother result compared to pure Monte Carlo integration [S1].
*   **Limitations:** Struggles with high-frequency shadows and occlusion changes due to the lack of visibility-aware interpolation [S1]. The ad-hoc radius metric can lead to over- or under-sampling [S2].
*   **When to use:** Not given in the sources [S1, S2, S3].
*   **When not to use:** Not given in the sources [S1, S2, S3].

## Background
Radiance caching was introduced by Jarosz et al. in 2008 [S1, S2]. It was developed to reduce the computational cost of rendering participating media by approximating radiance through extrapolation rather than repeated Monte Carlo integration [S1]. The method builds on the idea of caching illumination data to exploit spatial coherence [S1]. It has been critiqued for its handling of occlusion, leading to subsequent developments like the second-order occlusion-aware variant by Marco et al. [S1].

## Sources
[S1] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S2] Second-Order Occlusion-Aware Volumetric Radiance Caching, https://doi.org/10.1145/3185225, fetched 2026-10-26
[S3] Second-Order Occlusion-Aware Volumetric Radiance Caching, https://graphics.unizar.es/papers/2018TOG_SecondOrderMediaCaching.pdf, fetched 2026-10-29
[S4] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2011/33186/, fetched 2026-10-29 (unofficial)
