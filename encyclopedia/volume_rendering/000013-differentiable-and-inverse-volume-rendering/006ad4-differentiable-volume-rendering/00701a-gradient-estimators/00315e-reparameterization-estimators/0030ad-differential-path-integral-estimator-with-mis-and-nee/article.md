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

The probability of generating an NEE path with differential vertex $i$ ($1 \le i < j$) is given by [S1]:
$$ p_{\text{nee}}(x, x_j x_{e,j}, i) = \frac{\prod_{k=0}^{j-1} p_f(x_k)}{p_f(x_i)} p_{\partial f}(x_i) (1-q)^{i-1} q $$
The probability of generating the NEE path structure itself is given by [S1]:
$$ p_{\text{nee}}(x, x_j x_{e,j}) = \left[ \prod_{k=0}^{j-1} p_f(x_k) \right] p_e(x_j x_{e,j}) (1-q)^{j-1} $$
The combined probability $p(x, x_j x_{e,j}, i)$ is given by [S1]:
$$ p(x, x_j x_{e,j}, i) = \begin{cases} p_{\text{nee}}(\dots) \frac{p_f(x_{j-1}x_j x_{e,j})}{p_e(x_j x_{e,j})} & \text{if } 1 \le i < j \\ p_{\text{nee}}(\dots) \frac{p_{\partial f}(x_{j-1}x_j x_{e,j})}{p_e(x_j x_{e,j})} & \text{if } i = j \end{cases} $$
The mixture probability for the standard path $x$ is given by [S1]:
$$ p_{\text{mix}}(x) = p(x) + \sum_{i=1}^{N-1} p(x, i) + p_{\text{nee}}(x, x_{N-1}x_N) $$
The mixture probability for the NEE path extension is given by [S1]:
$$ p_{\text{mix}}(x, x_j x_{e,j}) = p(x, x_j x_{e,j}) + \sum_{i=1}^j p(x, x_j x_{e,j}, i) + p_{\text{nee}}(x, x_j x_{e,j}) + \sum_{i=1}^{j-1} p_{\text{nee}}(x, x_j x_{e,j}, i) $$
The final estimator is given by [S1]:
$$ \partial_\theta I_{\text{NEE}} = \frac{1}{M} \sum_{m=1}^M \left[ \sum_{i=0}^{N^m} \frac{g(x^m, i; \theta)}{p_{\text{mix}}(x^m)} + \sum_{j=1}^{N^m-1} \sum_{i=0}^j \frac{g(x^m, x^m_j x^m_{e,j}, i; \theta)}{p_{\text{mix}}(x^m, x^m_j x^m_{e,j})} \right] $$

**Parameters:**
- $q$: Probability of switching to differential sampling at each vertex. Used in geometric series terms $(1-q)^{i-1}q$ and $(1-q)^{j-1}$ [S1].
- $M$: Number of independent samples drawn per pixel [S1].
- $N$: Maximum path depth [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient_estimator(M, N, q, generate_path, bsdf_pdf, bsdf_val, derivative_bsdf_pdf, derivative_bsdf_val, emitter_pdf, geometry_term, scattering_term, emitter_radiance):
    """
    Computes the gradient of the rendered image with respect to theta
    using the Differential Path Integral Estimator with MIS and NEE.
    """
    gradient_sum = 0.0
    
    for m in range(M):
        path = generate_path(N)
        
        # Compute p(x)
        p_x = 1.0
        for k in range(1, len(path)):
            p_x *= bsdf_pdf(path[k-1], path[k], path[k-2] if k > 1 else None)
        
        # Compute p(x, i) for i=1..N-1
        sum_p_x_i = 0.0
        for i in range(1, N):
            p_x_i = p_x * ((1 - q) ** (i - 1)) * q
            sum_p_x_i += p_x_i
        
        # Compute p_nee(x, x_{N-1}x_N)
        p_nee_last = p_x * emitter_pdf(path[-1])
        
        p_mix_std = p_x + sum_p_x_i + p_nee_last
        
        # Accumulate standard path contributions
        for i in range(N + 1):
            prod_before = 1.0
            for k in range(i):
                prod_before *= bsdf_val(path[k], path[k+1], path[k-1] if k > 0 else None)
            f_i = bsdf_val(path[i], path[i+1], path[i-1] if i > 0 else None)
            df_i = derivative_bsdf_val(path[i], path[i+1], path[i-1] if i > 0 else None)
            prod_after = 1.0
            for k in range(i+1, len(path)):
                prod_after *= bsdf_val(path[k], path[k+1] if k < len(path)-1 else None, path[k-1])
            L_e = emitter_radiance(path[-1])
            g_val = prod_before * (df_i / f_i) * prod_after * L_e
            gradient_sum += g_val / p_mix_std
            
        # NEE extensions
        for j in range(1, N):
            nee_point = sample_emitter(path[j])
            
            # Compute p(x, x_j x_e,j)
            p_x_nee = 1.0
            for k in range(1, j + 1):
                p_x_nee *= bsdf_pdf(path[k-1], path[k], path[k-2] if k > 1 else None)
            p_x_nee *= emitter_pdf(nee_point)
            
            # Compute p(x, x_j x_e,j, i) for i=1..j
            sum_p_x_nee_i = 0.0
            for i in range(1, j + 1):
                base = p_x_nee
                if 1 <= i < j:
                    ratio = bsdf_pdf(path[j-1], path[j], nee_point) / emitter_pdf(nee_point)
                else:
                    ratio = derivative_bsdf_pdf(path[j-1], path[j], nee_point) / emitter_pdf(nee_point)
                sum_p_x_nee_i += base * ratio
            
            # Compute p_nee(x, x_j x_e,j)
            prod_pf = 1.0
            for k in range(j):
                prod_pf *= bsdf_pdf(path[k], path[k+1], path[k-1] if k > 0 else None)
            p_nee_struct = prod_pf * emitter_pdf(nee_point) * ((1 - q) ** (j - 1))
            
            # Compute p_nee(x, x_j x_e,j, i) for i=1..j-1
            sum_p_nee_prev = 0.0
            for i in range(1, j):
                prod_pf_prev = 1.0
                for k in range(j):
                    prod_pf_prev *= bsdf_pdf(path[k], path[k+1], path[k-1] if k > 0 else None)
                p_nee_prev = (prod_pf_prev / bsdf_pdf(path[i-1], path[i], path[i-2] if i > 1 else None)) * derivative_bsdf_pdf(path[i-1], path[i], path[i-2] if i > 1 else None) * ((1 - q) ** (i - 1)) * q
                sum_p_nee_prev += p_nee_prev
                
            p_mix_nee = p_x_nee + sum_p_x_nee_i + p_nee_struct + sum_p_nee_prev
            
            # Accumulate NEE contributions
            for i in range(j + 1):
                prod_bsdf = 1.0
                for k in range(1, j):
                    prod_bsdf *= bsdf_val(path[k], path[k+1], path[k-1])
                G_term = geometry_term(path[j], nee_point)
                rho_s = scattering_term(path[j-1], path[j], nee_point)
                f_i = bsdf_val(path[i], path[i+1] if i < j else None, path[i-1] if i > 0 else None)
                df_i = derivative_bsdf_val(path[i], path[i+1] if i < j else None, path[i-1] if i > 0 else None)
                L_e = emitter_radiance(nee_point)
                g_val_nee = prod_bsdf * G_term * rho_s * (df_i / f_i) * L_e
                gradient_sum += g_val_nee / p_mix_nee
                
    return gradient_sum / M

def sample_emitter(origin):
    """Samples a point on an emitter visible from origin."""
    # Implementation depends on scene geometry; returns a 3D point.
    pass
```

**Edge Cases and Pitfalls:**
- Division by zero if $f_i(x) = 0$. Guard against this by checking if the BSDF value is zero before dividing [S1].
- Precision issues in computing products of many BSDFs. Use log-space accumulation if necessary [G].

## Subtopics

### [Differential Vertex Sampling with MIS](6338-differential-vertex-sampling-with-mis.md)
Differential Vertex Sampling with MIS is a method to estimate the gradient of a loss function with respect to scene parameters by importance sampling an intermediate path vertex as the differential vertex. It solves the problem of high variance in gradient estimation, particularly for specular materials, by combining differential vertex sampling with standard BRDF sampling using Multiple Importance Sampling (MIS). Unlike standard BRDF sampling, which treats all vertices identically, this method explicitly biases the sampling distribution to capture the boundary component of the gradient integral, significantly reducing variance for microfacet and mixture BRDFs.

### [Differential Edge Sampling](6708-differential-edge-sampling.md)
Differential Edge Sampling is a stochastic Monte Carlo method for computing the gradient of physically-based rendered images with respect to arbitrary scene parameters (camera pose, light positions, material properties, geometry). It solves the problem of discontinuities in the rendering integrand caused by object silhouettes and occlusions, where standard automatic differentiation fails. Unlike reparameterization-based alternatives that transform the integration domain to smooth out discontinuities, it explicitly decomposes the gradient into an interior integral (estimated via auto-diff) and a boundary integral (estimated by explicitly sampling visibility discontinuities at triangle edges).

### [Cross-reduction of variance using pairs of paths](14985-cross-reduction-of-variance-using-pairs-of-paths.md)
This method reduces the variance of gradient estimates in differentiable volume rendering by sampling pairs of similar paths and applying a control variate technique known as the cross-weighting scheme. It allows the use of suitable parameter values from one path estimate to reduce the variance of the other without introducing bias, addressing the high variance inherent in estimating derivatives of discontinuous integrands. It builds on [Differential path integral estimator with MIS and NEE](6332-differential-path-integral-estimator-with-mis-and-nee.md) by providing a specific variance reduction strategy for the differential contributions computed therein [G].

### [SDF Prb Reparam Integrator](15437-sdf-prb-reparam-integrator.md)
A differentiable path tracer that computes gradients of radiance with respect to scene parameters (e.g., Signed Distance Function shape parameters) by warping random samples via reparameterization, supporting both forward and backward mode automatic differentiation.

### Vectorized Total Derivative Estimation
This approach effectively shares all paths traced by Algorithm 1 to calculate derivatives with respect to all scene parameters simultaneously [S2, unofficial]. Execute Algorithm 1 once in a vectorized fashion to estimate the total scene derivative $d_\pi L$ [S2, unofficial]. Replace all partial derivatives with their vector-valued total derivative counterparts and perform component-wise calculations between all total-derivative-related quantities [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The method has a theoretical convergence rate of $O(1/\sqrt{N})$ with $N$ being the number of (main) sample paths [S2, unofficial]. In practice, because of the additional side paths needed to be traced in each iteration for estimating $\Delta L$ and $L_{ins}$, the algorithm is significantly more expensive than conventional VPT by having a time complexity of $O(K^2)$, as opposed to $O(K)$, for each sample path of length $K$ [S2, unofficial].

**Measured Performance:**
The method reduces the variance of image gradients for scenes with varying roughnesses [S1]. Numbers are ratios of mean variance between this method and BRDF sampling, lower is better [S1].

**Strengths and Limitations:**
- **Strengths:** Reduces variance for specular materials and complex lighting by combining BRDF and emitter sampling [S1]. Allows the differential vertex to be located at any intermediate vertex or emitter connection [S1].
- **Limitations:** Higher computational cost due to NEE path generation [S2, unofficial].

**When to Use:**
Use for differentiable rendering, inverse rendering, and joint material/lighting estimation where high variance in gradients is a concern [S1].

## Background
The method originates from the work of T. Su and I. Gkioulekas, "Path Sampling Methods for Differentiable Rendering" [S1]. It builds on the differential theory of radiative transfer [S1]. The approach is used in differentiable rendering and inverse rendering applications [S1].

## Sources
[S1] Path Sampling Methods for Differentiable Rendering, https://doi.org/10.2312/sr.20241148, fetched 2026-10-29
[S2] PDF A Differential Theory of Radiative Transfer, https://cseweb.ucsd.edu/~ravir/diff_rendering.pdf, fetched 2026-10-29 (unofficial)
