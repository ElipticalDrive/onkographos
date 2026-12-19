# Differential path integral estimator with MIS and NEE

Also called: Differential NEE estimator, MIS-weighted differential path estimator

## Overview
This method computes the gradient of the rendered image with respect to scene parameters $\theta$ by integrating differential measurement contributions over path space [S1]. It solves the problem of high variance in gradient estimation for specular materials and complex lighting by combining standard BRDF sampling with Next Event Estimation (NEE) using Multiple Importance Sampling (MIS) [S1]. Unlike standard NEE which only connects paths to emitters at the final vertex, this method allows the differential vertex to be located at any intermediate vertex $i$ or at the emitter connection, combining BRDF and emitter sampling probabilities into a single mixture weight [S1]. It builds on [Reparameterization Estimators](11557-reparameterization.md) by applying the reparameterization principle to path-space integrals with explicit MIS weights for differential contributions [G].

## How it works
**Inputs:**
- Scene parameters $\theta$ (e.g., material roughness, light positions) [S1].
- Camera configuration and geometry.
- Number of samples per pixel $M$ [S1].
- Maximum path depth $N$.
- Switching probability $q$ for differential sampling (typically $0 < q \le 1$) [S1].

**Outputs:**
- Gradient estimate $\partial_\theta I$ for the pixel radiance [S1].

**Data Structures:**
- Path $x = (x_0, x_1, \dots, x_N)$, where $x_0$ is the camera position and $x_k$ are surface/medium vertices [S1].
- NEE path extension $x_j x_{e,j}$, where $x_j$ is a vertex on the main path and $x_{e,j}$ is the sampled emitter point [S1].
- Differential contribution $g(x, i; \theta)$ for vertex $i$ on path $x$ [S1].

**Steps:**
1. Initialize gradient accumulator $G = 0$.
2. For each sample $m = 1 \dots M$:
   a. Generate a standard path $x^m$ of depth $N$ using BRDF sampling [S1].
   b. Compute the mixture probability $p_{\text{mix}}(x^m)$ using Equation (41) [S1].
   c. Compute differential contributions $g(x^m, i; \theta)$ for all $i = 0 \dots N$ [S1].
   d. Accumulate $\sum_{i=0}^N \frac{g(x^m, i; \theta)}{p_{\text{mix}}(x^m)}$ into $G$ [S1].
   e. For each vertex $j = 1 \dots N-1$ on the path:
      i. Generate an NEE path extension $x^m_j x^m_{e,j}$ connected to an emitter [S1].
      ii. Compute the mixture probability $p_{\text{mix}}(x^m, x^m_j x^m_{e,j})$ using Equation (42) [S1].
      iii. Compute differential contributions $g(x^m, x^m_j x^m_{e,j}, i; \theta)$ for $i = 0 \dots j$ [S1].
      iv. Accumulate $\sum_{i=0}^j \frac{g(x^m, x^m_j x^m_{e,j}, i; \theta)}{p_{\text{mix}}(x^m, x^m_j x^m_{e,j})}$ into $G$ [S1].
3. Return $G / M$ [S1].

**Formulas:**
The rendering integral is defined as [S1]:
$$ I = \int_{S^2} W_e(x_0, \omega_{x_1,x_0}) G(x_0, x_1) L_i(x_0, \omega_{x_1,x_0}) d\omega_{x_1,x_0} $$
The gradient is decomposed into a sum of differential contributions [S1]:
$$ \partial_\theta I = \int_{S^2} \left[ \sum_{i=0}^N g(x, i; \theta) \right] dx $$
The differential contribution for a standard path $x$ with differential vertex $i$ follows the product rule for the path throughput, with the derivative applied at index $i$ [S1].

For NEE paths $x, x_j x_{e,j}$, the differential contribution is [S1]:
$$ g(x, x_j x_{e,j}, i; \theta) = \left[ \prod_{k=1}^{j-1} f_k(x) \right] G(x_j, x_{e,j}) \rho_s(x_{j-1}, x_j, x_{e,j}) \cdot \frac{\partial_\theta f_i(x)}{f_i(x)} \cdot L_e(x_{e,j}) $$
where $\rho_s$ is the scattering term adjusted for the NEE connection [S1].

The probability of generating an NEE path with differential vertex $i$ ($1 \le i < j$) is [S1]:
$$ p_{\text{nee}}(x, x_j x_{e,j}, i) = \frac{\prod_{k=0}^{j-1} p_f(x_k)}{p_f(x_i)} p_{\partial f}(x_i) (1-q)^{i-1} q $$
The probability of generating the NEE path structure itself is [S1]:
$$ p_{\text{nee}}(x, x_j x_{e,j}) = \left[ \prod_{k=0}^{j-1} p_f(x_k) \right] p_e(x_j x_{e,j}) (1-q)^{j-1} $$
The combined probability $p(x, x_j x_{e,j}, i)$ is [S1]:
$$ p(x, x_j x_{e,j}, i) = \begin{cases} p_{\text{nee}}(\dots) \frac{p_f(x_{j-1}x_j x_{e,j})}{p_e(x_j x_{e,j})} & \text{if } 1 \le i < j \\ p_{\text{nee}}(\dots) \frac{p_{\partial f}(x_{j-1}x_j x_{e,j})}{p_e(x_j x_{e,j})} & \text{if } i = j \end{cases} $$
The mixture probability for the standard path $x$ is [S1]:
$$ p_{\text{mix}}(x) = p(x) + \sum_{i=1}^{N-1} p(x, i) + p_{\text{nee}}(x, x_{N-1}x_N) $$
The mixture probability for the NEE path extension is [S1]:
$$ p_{\text{mix}}(x, x_j x_{e,j}) = p(x, x_j x_{e,j}) + \sum_{i=1}^j p(x, x_j x_{e,j}, i) + p_{\text{nee}}(x, x_j x_{e,j}) + \sum_{i=1}^{j-1} p_{\text{nee}}(x, x_j x_{e,j}, i) $$
The final estimator is [S1]:
$$ \partial_\theta I_{\text{NEE}} = \frac{1}{M} \sum_{m=1}^M \left[ \sum_{i=0}^{N^m} \frac{g(x^m, i; \theta)}{p_{\text{mix}}(x^m)} + \sum_{j=1}^{N^m-1} \sum_{i=0}^j \frac{g(x^m, x^m_j x^m_{e,j}, i; \theta)}{p_{\text{mix}}(x^m, x^m_j x^m_{e,j})} \right] $$

**Parameters:**
- $q$: Probability of switching to differential sampling at each vertex. Used in geometric series terms $(1-q)^{i-1}q$ and $(1-q)^{j-1}$ [S1].
- $M$: Number of independent samples drawn per pixel [S1].
- $N$: Maximum path depth [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient_estimator(scene, theta, M, N, q):
    """
    Computes the gradient of the rendered image with respect to theta
    using the Differential Path Integral Estimator with MIS and NEE.
    """
    gradient_sum = 0.0
    
    for m in range(M):
        # 1. Generate standard path x = [x0, x1, ..., xN]
        path = generate_standard_path(scene, theta, N)
        
        # 2. Compute mixture probability p_mix(x) [Eq 41]
        p_mix_std = compute_p_mix_standard(path, N, q, scene)
        
        # 3. Accumulate standard path contributions [Eq 44, first sum]
        for i in range(N + 1):
            g_val = compute_standard_differential_contribution(path, i, theta, scene)
            gradient_sum += g_val / p_mix_std
            
        # 4. Generate NEE extensions and accumulate [Eq 44, second sum]
        for j in range(1, N):
            # Connect path[j] to an emitter point x_e,j
            nee_point = sample_emitter(scene, path[j])
            
            # 5. Compute mixture probability p_mix(x, x_j x_e,j) [Eq 42]
            p_mix_nee = compute_p_mix_nee(path, j, nee_point, N, q, scene)
            
            # 6. Accumulate NEE path contributions
            for i in range(j + 1):
                g_val_nee = compute_nee_differential_contribution(path, j, nee_point, i, theta, scene)
                gradient_sum += g_val_nee / p_mix_nee
                
    return gradient_sum / M

def compute_p_mix_standard(path, N, q, scene):
    """Eq (41): p_mix(x) = p(x) + sum_{i=1}^{N-1} p(x, i) + p_nee(x, x_{N-1}x_N)"""
    p_standard = compute_path_probability(path, scene)
    sum_differential = 0.0
    for i in range(1, N):
        p_dif = compute_path_differential_probability(path, i, q, scene)
        sum_differential += p_dif
    p_nee_last = compute_nee_probability_last_vertex(path, scene)
    return p_standard + sum_differential + p_nee_last

def compute_p_mix_nee(path, j, nee_point, N, q, scene):
    """Eq (42): p_mix(x, x_j x_e,j) = p(x, x_j x_e,j) + sum_{i=1}^j p(x, x_j x_e,j, i) + p_nee(x, x_j x_e,j) + sum_{i=1}^{j-1} p_nee(x, x_j x_e,j, i)"""
    p_nee_base = compute_nee_base_probability(path, j, nee_point, scene)
    sum_dif = 0.0
    for i in range(1, j + 1):
        p_dif_nee = compute_nee_differential_probability(path, j, nee_point, i, q, scene)
        sum_dif += p_dif_nee
    p_nee_struct = compute_nee_structure_probability(path, j, nee_point, q, scene)
    sum_dif_prev = 0.0
    for i in range(1, j):
        p_dif_prev = compute_nee_differential_prev_probability(path, j, nee_point, i, q, scene)
        sum_dif_prev += p_dif_prev
    return p_nee_base + sum_dif + p_nee_struct + sum_dif_prev

def compute_standard_differential_contribution(path, i, theta, scene):
    """Computes g(x, i; theta) for standard path using product rule."""
    prod_before = 1.0
    for k in range(i):
        prod_before *= scene.bsdf(path[k], path[k+1], path[k-1] if k > 0 else None)
    f_i = scene.bsdf(path[i], path[i+1], path[i-1] if i > 0 else None)
    df_i = scene.derivative_bsdf(path[i], path[i+1], path[i-1] if i > 0 else None, theta)
    prod_after = 1.0
    for k in range(i+1, len(path)):
        prod_after *= scene.bsdf(path[k], path[k+1] if k < len(path)-1 else None, path[k-1])
    L_e = scene.emitter_radiance(path[-1])
    return prod_before * (df_i / f_i) * prod_after * L_e

def compute_nee_differential_contribution(path, j, nee_point, i, theta, scene):
    """Computes g(x, x_j x_e,j, i; theta) [Eq 43]."""
    prod_bsdf = 1.0
    for k in range(1, j):
        prod_bsdf *= scene.bsdf(path[k], path[k+1], path[k-1])
    G_term = scene.geometry_term(path[j], nee_point)
    rho_s = scene.scattering_term(path[j-1], path[j], nee_point)
    f_i = scene.bsdf(path[i], path[i+1] if i < j else None, path[i-1] if i > 0 else None)
    df_i = scene.derivative_bsdf(path[i], path[i+1] if i < j else None, path[i-1] if i > 0 else None, theta)
    L_e = scene.emitter_radiance(nee_point)
    return prod_bsdf * G_term * rho_s * (df_i / f_i) * L_e

def generate_standard_path(scene, theta, N):
    """Generates a path of depth N via BRDF sampling."""
    path = [scene.camera_position()]
    current_pos = path[0]
    for k in range(1, N + 1):
        next_pos = scene.sample_brdf_vertex(current_pos, path[k-2] if k > 1 else None)
        path.append(next_pos)
        current_pos = next_pos
    return path

def sample_emitter(scene, origin):
    """Samples a point on an emitter visible from origin."""
    return scene.sample_emitter_point(origin)

def compute_path_probability(path, scene):
    """Computes p(x), the probability of generating the path via BRDF sampling."""
    prob = 1.0
    for k in range(1, len(path)):
        prob *= scene.bsdf_pdf(path[k-1], path[k], path[k-2] if k > 1 else None)
    return prob

def compute_path_differential_probability(path, i, q, scene):
    """Computes p(x, i), probability of path with differential vertex i."""
    base = compute_path_probability(path, scene)
    switch_prob = (1 - q) ** (i - 1) * q if i > 0 else 1.0
    return base * switch_prob

def compute_nee_probability_last_vertex(path, scene):
    """Computes p_nee(x, x_{N-1}x_N), probability of connecting last vertex to emitter."""
    return compute_path_probability(path, scene) * scene.emitter_sampling_pdf(path[-1])

def compute_nee_base_probability(path, j, nee_point, scene):
    """Computes p(x, x_j x_e,j), probability of path prefix and NEE connection."""
    prefix_prob = 1.0
    for k in range(1, j + 1):
        prefix_prob *= scene.bsdf_pdf(path[k-1], path[k], path[k-2] if k > 1 else None)
    return prefix_prob * scene.emitter_sampling_pdf(nee_point)

def compute_nee_structure_probability(path, j, nee_point, q, scene):
    """Computes p_nee(x, x_j x_e,j) [Eq 38]."""
    prod_pf = 1.0
    for k in range(j):
        prod_pf *= scene.bsdf_pdf(path[k], path[k+1], path[k-1] if k > 0 else None)
    return prod_pf * scene.emitter_sampling_pdf(nee_point) * ((1 - q) ** (j - 1))

def compute_nee_differential_probability(path, j, nee_point, i, q, scene):
    """Computes p(x, x_j x_e,j, i) [Eq 39]."""
    base = compute_nee_structure_probability(path, j, nee_point, q, scene)
    if 1 <= i < j:
        ratio = scene.bsdf_pdf(path[i-1], path[i], path[i-2] if i > 1 else None) / scene.emitter_sampling_pdf(nee_point)
    else: # i == j
        ratio = scene.derivative_bsdf_pdf(path[j-1], path[j], nee_point, scene.theta) / scene.emitter_sampling_pdf(nee_point)
    return base * ratio

def compute_nee_differential_prev_probability(path, j, nee_point, i, q, scene):
    """Computes p_nee(x, x_j x_e,j, i) [Eq 37]."""
    prod_pf = 1.0
    for k in range(j):
        prod_pf *= scene.bsdf_pdf(path[k], path[k+1], path[k-1] if k > 0 else None)
    return (prod_pf / scene.bsdf_pdf(path[i-1], path[i], path[i-2] if i > 1 else None)) * scene.derivative_bsdf_pdf(path[i-1], path[i], path[i-2] if i > 1 else None, scene.theta) * ((1 - q) ** (i - 1)) * q
```

**Edge Cases and Pitfalls:**
- Division by zero if $f_i(x) = 0$. Guard against this by checking if the BSDF value is zero before dividing [S1].
- Degenerate paths where vertices coincide. Ensure geometry terms $G$ handle zero distance or grazing angles correctly [S1].
- Precision issues in computing products of many BSDFs. Use log-space accumulation if necessary [G].

## Subtopics

### [Differential Vertex Sampling with MIS](6338-differential-vertex-sampling-with-mis.md)
Differential Vertex Sampling with MIS is a method to estimate the gradient of a loss function with respect to scene parameters by importance sampling an intermediate path vertex as the differential vertex. It solves the problem of high variance in gradient estimation, particularly for specular materials, by combining differential vertex sampling with standard BRDF sampling using Multiple Importance Sampling (MIS). Unlike standard BRDF sampling, which treats all vertices identically, this method explicitly biases the sampling distribution to capture the boundary component of the gradient integral, significantly reducing variance for microfacet and mixture BRDFs. [Differential Vertex Sampling with MIS](6338-differential-vertex-sampling-with-mis.md)

### [Differential Edge Sampling](6708-differential-edge-sampling.md)
Differential Edge Sampling is a stochastic Monte Carlo method for computing the gradient of physically-based rendered images with respect to arbitrary scene parameters (camera pose, light positions, material properties, geometry). It solves the problem of discontinuities in the rendering integrand caused by object silhouettes and occlusions, where standard automatic differentiation fails. Unlike reparameterization-based alternatives that transform the integration domain to smooth out discontinuities, it explicitly decomposes the gradient into an interior integral (estimated via auto-diff) and a boundary integral (estimated by explicitly sampling visibility discontinuities at triangle edges). [Differential Edge Sampling](6708-differential-edge-sampling.md)

### [Cross-reduction of variance using pairs of paths](14985-cross-reduction-of-variance-using-pairs-of-paths.md)
This method reduces the variance of gradient estimates in differentiable volume rendering by sampling pairs of similar paths and applying a control variate technique known as the cross-weighting scheme. It allows the use of suitable parameter values from one path estimate to reduce the variance of the other without introducing bias, addressing the high variance inherent in estimating derivatives of discontinuous integrands. It builds on [Differential path integral estimator with MIS and NEE](6332-differential-path-integral-estimator-with-mis-and-nee.md) by providing a specific variance reduction strategy for the differential contributions computed therein [G]. [Cross-reduction of variance using pairs of paths](14985-cross-reduction-of-variance-using-pairs-of-paths.md)

### [SDF Prb Reparam Integrator](15437-sdf-prb-reparam-integrator.md)
A differentiable path tracer that computes gradients of radiance with respect to scene parameters (e.g., Signed Distance Function shape parameters) by warping random samples via reparameterization, supporting both forward and backward mode automatic differentiation. [SDF Prb Reparam Integrator](15437-sdf-prb-reparam-integrator.md)

### Vectorized Total Derivative Estimation
This approach effectively shares all paths traced by Algorithm 1 to calculate derivatives with respect to all scene parameters simultaneously [S2, unofficial]. Execute Algorithm 1 once in a vectorized fashion to estimate the total scene derivative $d_\pi L$ [S2, unofficial]. Replace all partial derivatives with their vector-valued total derivative counterparts and perform component-wise calculations between all total-derivative-related quantities [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The method has a theoretical convergence rate of $O(1/\sqrt{N})$ with $N$ being the number of (main) sample paths [S2, unofficial]. In practice, because of the additional side paths needed to be traced in each iteration for estimating $\Delta L$ and $L_{ins}$, the algorithm is significantly more expensive than conventional VPT by having a time complexity of $O(K^2)$, as opposed to $O(K)$, for each sample path of length $K$ [S2, unofficial].

**Measured Performance:**
The method reduces the variance of image gradients for scenes with varying roughnesses [S1]. Numbers are ratios of mean variance between this method and BRDF sampling, lower is better [S1].

**Strengths and Limitations:**
- **Strengths:** Reduces variance for specular materials and complex lighting by combining BRDF and emitter sampling [S1]. Allows the differential vertex to be located at any intermediate vertex or emitter connection [S1].
- **Limitations:** Higher computational cost due to NEE path generation and MIS weight computation [S2, unofficial].

**When to Use:**
Use for differentiable rendering, inverse rendering, and joint material/lighting estimation where high variance in gradients is a concern [S1].

## Background
The method originates from the work of T. Su and I. Gkioulekas, "Path Sampling Methods for Differentiable Rendering" [S1]. It builds on the differential theory of radiative transfer [S1]. The approach is used in differentiable rendering and inverse rendering applications [S1].

## Sources
[S1] Path Sampling Methods for Differentiable Rendering, https://doi.org/10.2312/sr.20241148, fetched 2026-10-29
[S2] PDF A Differential Theory of Radiative Transfer, https://cseweb.ucsd.edu/~ravir/diff_rendering.pdf, fetched 2026-10-29 (unofficial)
