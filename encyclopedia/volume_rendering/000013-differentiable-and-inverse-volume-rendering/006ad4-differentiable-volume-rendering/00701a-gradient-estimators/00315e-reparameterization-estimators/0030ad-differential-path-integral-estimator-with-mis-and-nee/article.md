# Differential path integral estimator with MIS and NEE

Also called: Differential NEE estimator, MIS-weighted differential path estimator

## Overview
This method computes the gradient of the rendered image with respect to scene parameters $\theta$ by integrating differential measurement contributions over path space [S1]. It solves the problem of high variance in gradient estimation, particularly for specular materials and complex lighting, by combining standard BRDF sampling with Next Event Estimation (NEE) using Multiple Importance Sampling (MIS) [S1]. Unlike standard NEE which only connects paths to emitters at the final vertex, this method allows the differential vertex to be located at any intermediate vertex $i$ or at the emitter connection, combining BRDF and emitter sampling probabilities into a single mixture weight [S1]. It builds on [Reparameterization Estimators](6499-reparameterization-estimators.md) by explicitly handling the boundary terms of the path integral derivative through stochastic sampling of discontinuities [S1].

## How it works
**Inputs:**
- Scene parameters $\theta$ (e.g., material properties, light positions) [S1].
- Camera configuration and geometry.
- Number of samples per pixel $M$ [S1].
- Maximum path depth $N$ [S1].
- Switching probability $q$ for differential sampling [S1].

**Outputs:**
- Gradient estimate $\hat{\partial_\theta I}$ of the radiance integral [S1].

**Data Structures:**
- Path $x = (x_0, x_1, \dots, x_N)$, where $x_0$ is the camera position and $x_k$ are surface/media vertices [S1].
- NEE path extension $x_j x_{e,j}$, where $x_j$ is a vertex on the main path and $x_{e,j}$ is a point on an emitter [S1].
- Differential contribution $g(x, i; \theta)$ for vertex $i$ [S1].

**Formulas:**
The rendering integral is $I = \int_{S^2} W_e(x_0, \omega_{x_1,x_0}) G(x_0, x_1) L_i(x_0, \omega_{x_1,x_0}) d\omega_{x_1,x_0}$ [S1].
The gradient is decomposed into a sum of differential contributions:
$$ \partial_\theta I = \int_{S^2} \left[ \sum_{i=0}^N g(x, i; \theta) \right] dx $$
where $g(x, i; \theta)$ represents the contribution of the $i$-th vertex to the gradient [S1].

For NEE paths $x, x_j x_{e,j}$, the differential contribution is:
$$ g(x, x_j x_{e,j}, i; \theta) = \left[ \prod_{k=1}^{j-1} f_k(x) \right] G(x_j, x_{e,j}) \rho_s(x_{j-1}, x_j, x_{e,j}) \cdot \frac{\partial_\theta f_i(x)}{f_i(x)} \cdot L_e(x_{e,j}) $$
where $f_k(x)$ is the BSDF at vertex $k$, $G$ is the geometry term, $\rho_s$ is the shadow term, and $L_e$ is the emitter radiance [S1].

The method uses MIS to combine probabilities from BRDF sampling and NEE sampling [S1].
The probability of generating a standard path $x$ with differential vertex $i$ ($1 \le i < N$) is:
$$ p(x, i) = p(x) \frac{p_{\partial f}(x_i)}{p_f(x_i)} (1-q)^{i-1} q $$
where $p(x)$ is the BRDF sampling probability, $p_f$ is the BRDF PDF, $p_{\partial f}$ is the differential sampling PDF, and $q$ is the switching probability [S1].

The probability of generating an NEE path $x, x_j x_{e,j}$ with differential vertex $i$ ($1 \le i < j$) is:
$$ p_{\text{nee}}(x, x_j x_{e,j}, i) = \frac{\prod_{k=0}^{j-1} p_f(x_k)}{p_f(x_i)} p_{\partial f}(x_i) (1-q)^{i-1} q $$
The probability of generating an NEE path $x, x_j x_{e,j}$ with differential vertex at the emitter connection ($i=j$) is:
$$ p_{\text{nee}}(x, x_j x_{e,j}) = \left[ \prod_{k=0}^{j-1} p_f(x_k) \right] p_e(x_j x_{e,j}) (1-q)^{j-1} $$
where $p_e$ is the emitter sampling PDF [S1].

The total mixture probability for a standard path $x$ is:
$$ p_{\text{mix}}(x) = p(x) + \sum_{i=1}^{N-1} p(x, i) + p_{\text{nee}}(x, x_{N-1}x_N) + \sum_{i=1}^{N-1} p_{\text{nee}}(x, x_{N-1}x_N, i) $$
The total mixture probability for an NEE path $x, x_j x_{e,j}$ is:
$$ p_{\text{mix}}(x, x_j x_{e,j}) = p(x, x_j x_{e,j}) + \sum_{i=1}^j p(x, x_j x_{e,j}, i) + p_{\text{nee}}(x, x_j x_{e,j}) + \sum_{i=1}^{j-1} p_{\text{nee}}(x, x_j x_{e,j}, i) $$
These mixture weights ensure that all valid differential vertex locations (BRDF-sampled or NEE-connected) are accounted for in the denominator [S1].

**Algorithm Steps:**
1. For each sample $m=1 \dots M$:
2. Generate a standard path $x$ of depth $N$ [S1].
3. Compute mixture probability $p_{\text{mix}}(x)$ via Eq (41) [S1].
4. Compute differential contributions $g(x, i; \theta)$ for all $i=0 \dots N$ and divide by $p_{\text{mix}}(x)$ [S1].
5. For each $j=1 \dots N-1$, generate an NEE path $x_j x_{e,j}$ connected to an emitter [S1].
6. Compute mixture probability $p_{\text{mix}}(x, x_j x_{e,j})$ via Eq (42) [S1].
7. Compute differential contributions $g(x, x_j x_{e,j}, i; \theta)$ for $i=0 \dots j$ and divide by $p_{\text{mix}}(x, x_j x_{e,j})$ [S1].
8. Accumulate all terms into the gradient estimator [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def differential_path_integral_estimator_with_mis_nee(scene, theta, M, N, q):
    gradient_accumulator = 0.0
    for _ in range(M):
        # 1. Generate standard path x of depth N
        x = generate_brdf_path(scene, theta, N)
        
        # 2. Compute mixture probability p_mix(x) via Eq (41)
        p_brdf = 1.0
        for k in range(1, N):
            p_brdf *= compute_brdf_pdf(x, k)
            
        sum_p_diff_brdf = 0.0
        for i in range(1, N):
            p_df_i = compute_diff_sampling_pdf(scene, x[i], theta)
            p_f_i = compute_brdf_pdf(x, i)
            sum_p_diff_brdf += p_brdf * (p_df_i / p_f_i) * ((1 - q) ** (i - 1)) * q
            
        # NEE connection to last vertex
        x_ee_last = sample_emitter(scene, x[N-1])
        p_e_last = compute_emitter_pdf(scene, x[N-1], x_ee_last)
        p_nee_last = p_brdf * p_e_last * ((1 - q) ** (N - 1))
        
        sum_p_diff_nee_last = 0.0
        for i in range(1, N):
            p_df_i = compute_diff_sampling_pdf(scene, x[i], theta)
            p_f_i = compute_brdf_pdf(x, i)
            sum_p_diff_nee_last += (p_brdf / p_f_i) * p_df_i * ((1 - q) ** (i - 1)) * q / p_e_last
            
        p_mix_standard = p_brdf + sum_p_diff_brdf + p_nee_last + sum_p_diff_nee_last
        
        # 3. Accumulate standard path contributions
        for i in range(N + 1):
            g = compute_differential_contribution_standard(x, i, theta)
            gradient_accumulator += g / p_mix_standard
            
        # 4. Generate NEE paths for intermediate vertices j=1..N-1
        for j in range(1, N):
            x_ee_j = sample_emitter(scene, x[j])
            p_e_j = compute_emitter_pdf(scene, x[j], x_ee_j)
            
            # 5. Compute mixture probability p_mix(x, x_j x_{e,j}) via Eq (42)
            p_base_nee = p_brdf * p_e_j * ((1 - q) ** (j - 1))
            
            sum_p_diff_brdf_nee = 0.0
            for i in range(1, j + 1):
                prod_p_f_seg = 1.0
                for k in range(1, j):
                    prod_p_f_seg *= compute_brdf_pdf(x, k)
                p_df_i = compute_diff_sampling_pdf(scene, x[i], theta)
                p_f_i = compute_brdf_pdf(x, i)
                sum_p_diff_brdf_nee += prod_p_f_seg * p_df_i * ((1 - q) ** (i - 1)) * q / p_e_j / p_f_i
                
            p_mix_nee = p_base_nee + sum_p_diff_brdf_nee
            
            # 6. Accumulate NEE path contributions
            for i in range(j + 1):
                g = compute_differential_contribution_nee(x, x_ee_j, j, i, theta)
                gradient_accumulator += g / p_mix_nee
                
    return gradient_accumulator / M

def generate_brdf_path(scene, theta, N):
    vertices = [scene.camera_position]
    for _ in range(N):
        prev = vertices[-1]
        next_v = sample_brdf_direction(scene, prev)
        vertices.append(next_v)
    return vertices

def compute_brdf_pdf(x, k):
    return scene.bsdf_pdf(x[k-1], x[k], x[k+1])

def compute_diff_sampling_pdf(scene, vertex, theta):
    return scene.differential_sampling_pdf(vertex, theta)

def compute_emitter_pdf(scene, vertex, emitter_point):
    return scene.emitter_pdf(vertex, emitter_point)

def compute_differential_contribution_standard(x, i, theta):
    if i == 0:
        return compute_camera_diff_contribution(x, theta)
    prod_bsdf = 1.0
    for k in range(1, i):
        prod_bsdf *= scene.bsdf_value(x[k-1], x[k], x[k+1])
    f_i = scene.bsdf_value(x[i-1], x[i], x[i+1])
    df_i = scene.bsdf_derivative(x[i], theta)
    prod_bsdf_after = 1.0
    for k in range(i + 1, len(x) - 1):
        prod_bsdf_after *= scene.bsdf_value(x[k-1], x[k], x[k+1])
    L_e = scene.emitter_radiance(x[-1])
    return prod_bsdf * df_i * prod_bsdf_after * L_e

def compute_differential_contribution_nee(x, x_ee, j, i, theta):
    if i < j:
        prod_bsdf = 1.0
        for k in range(1, i):
            prod_bsdf *= scene.bsdf_value(x[k-1], x[k], x[k+1])
        f_i = scene.bsdf_value(x[i-1], x[i], x[i+1])
        df_i = scene.bsdf_derivative(x[i], theta)
        prod_bsdf_after = 1.0
        for k in range(i + 1, j):
            prod_bsdf_after *= scene.bsdf_value(x[k-1], x[k], x[k+1])
        G = compute_geometry_term(x[j], x_ee)
        rho_s = compute_shadow_term(x[j-1], x[j], x_ee)
        L_e = scene.emitter_radiance(x_ee)
        return prod_bsdf * prod_bsdf_after * G * rho_s * (df_i / f_i) * L_e
    else:
        return 0.0

def compute_camera_diff_contribution(x, theta):
    return 0.0

def compute_geometry_term(v1, v2):
    return 1.0

def compute_shadow_term(v1, v2, v3):
    return 1.0

def sample_brdf_direction(scene, vertex):
    return vertex

def sample_emitter(scene, vertex):
    return vertex
```

**Parameters:**
- $q$: Probability of switching to differential sampling at each vertex. Typical values are not given in the sources, but it controls the balance between BRDF and differential sampling [S1].
- $M$: Number of independent samples drawn per pixel. Typical values depend on desired noise level [S1].

**Edge Cases and Pitfalls:**
- Division by zero if $p_{\text{mix}}(x)$ or $p_{\text{mix}}(x, x_j x_{e,j})$ is zero. Guard against this by ensuring all sampling strategies have non-zero probability for the generated path [G].
- Precision issues when computing products of many small probabilities. Use log-probabilities if necessary [G].
- Degenerate input: If the path depth $N$ is 0 or 1, the summation ranges may be empty. Handle these cases explicitly [G].

## Subtopics

### [Differential Vertex Sampling with MIS](6338-differential-vertex-sampling-with-mis.md)
Differential Vertex Sampling with MIS is a method to estimate the gradient of a loss function with respect to scene parameters by importance sampling an intermediate path vertex as the differential vertex. It solves the problem of high variance in gradient estimation, particularly for specular materials, by combining differential vertex sampling with standard BRDF sampling using Multiple Importance Sampling (MIS). Unlike standard BRDF sampling, which treats all vertices identically, this method explicitly biases the sampling distribution to capture the boundary component of the gradient integral, significantly reducing variance for microfacet and mixture BRDFs. See [Differential Vertex Sampling with MIS](6338-differential-vertex-sampling-with-mis.md).

### [Differential Edge Sampling](6708-differential-edge-sampling.md)
Differential Edge Sampling is a stochastic Monte Carlo method for computing the gradient of physically-based rendered images with respect to arbitrary scene parameters (camera pose, light positions, material properties, geometry). It solves the problem of discontinuities in the rendering integrand caused by object silhouettes and occlusions, where standard automatic differentiation fails. Unlike reparameterization-based alternatives that transform the integration domain to smooth out discontinuities, it explicitly decomposes the gradient into an interior integral (estimated via auto-diff) and a boundary integral (estimated by explicitly sampling visibility discontinuities at triangle edges). See [Differential Edge Sampling](6708-differential-edge-sampling.md).

### [Cross-reduction of variance using pairs of paths](14985-cross-reduction-of-variance-using-pairs-of-paths.md)
This method reduces the variance of gradient estimates in differentiable volume rendering by sampling pairs of similar paths and applying a control variate technique known as the cross-weighting scheme. It allows the use of suitable parameter values from one path estimate to reduce the variance of the other without introducing bias, addressing the high variance inherent in estimating derivatives of discontinuous integrands. It builds on [Differential path integral estimator with MIS and NEE](6332-differential-path-integral-estimator-with-mis-and-nee.md) by providing a specific variance reduction strategy for the differential contributions computed therein [G]. See [Cross-reduction of variance using pairs of paths](14985-cross-reduction-of-variance-using-pairs-of-paths.md).

### [SDF Prb Reparam Integrator](15437-sdf-prb-reparam-integrator.md)
A differentiable path tracer that computes gradients of radiance with respect to scene parameters (e.g., Signed Distance Function shape parameters) by warping random samples via reparameterization, supporting both forward and backward mode automatic differentiation. See [SDF Prb Reparam Integrator](15437-sdf-prb-reparam-integrator.md).

### Vectorized Total Derivative Estimation
This approach effectively shares all paths traced by Algorithm 1 to calculate derivatives with respect to all scene parameters simultaneously [S2, unofficial]. It executes Algorithm 1 once in a vectorized fashion to estimate the total scene derivative $d_\pi L$ [S2, unofficial]. It replaces all partial derivatives with their vector-valued total derivative counterparts and performs component-wise calculations between all total-derivative-related quantities [S2, unofficial].

## Operating characteristics
- **Time Complexity:** The method has a time complexity of $O(K^2)$ for each sample path of length $K$ due to the additional side paths needed for NEE and MIS weighting, compared to $O(K)$ for conventional Volume Path Tracing (VPT) [S2, unofficial].
- **Memory Complexity:** Not given in the sources [S2, unofficial].
- **Measured Performance:** The method reduces the variance of image gradients for scenes with varying roughnesses compared to standard BRDF sampling [S1].
- **Strengths:** Reduces variance for specular materials and complex lighting by combining BRDF and emitter sampling [S1]. Allows differential vertex at any intermediate vertex or emitter connection [S1].
- **Limitations:** Higher computational cost than standard VPT due to NEE and MIS calculations [S2, unofficial].
- **When to use:** Differentiable rendering, inverse rendering, and joint material/lighting estimation [S1].
- **When not to use:** When computational resources are limited and high variance is acceptable, or for scenes with no specular materials where standard BRDF sampling may suffice [G].

## Background
The method originates from the work of T. Su and I. Gkioulekas, "Path Sampling Methods for Differentiable Rendering," published in the Computer Graphics Forum (Eurographics) in 2024 [S1]. It builds on earlier work in differentiable rendering, including "Differentiable Monte Carlo ray tracing through edge sampling" by Li et al. (2018) [S1] and "A differential theory of radiative transfer" by Zhang et al. (2019) [S1].

## Sources
[S1] Path Sampling Methods for Differentiable Rendering, https://doi.org/10.2312/sr.20241148, fetched 2026-10-29
[S2] A Differential Theory of Radiative Transfer, https://cseweb.ucsd.edu/~ravir/diff_rendering.pdf, fetched 2026-10-29 (unofficial)
