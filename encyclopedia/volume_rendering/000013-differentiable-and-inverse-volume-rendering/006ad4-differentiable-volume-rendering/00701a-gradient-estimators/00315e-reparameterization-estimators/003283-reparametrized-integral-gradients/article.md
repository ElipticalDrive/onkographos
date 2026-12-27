# Reparametrized Integral Gradients

Also called: Loubet et al. method, Reparameterization Methods, Reparameterization for Discontinuous Integrands, Reparameterized Integral Gradients

## Overview
Reparametrized Integral Gradients is a technique for differentiating path-traced images with respect to scene parameters that affect visibility, such as camera position, light source position, and triangle mesh vertices [S3]. It solves the problem of non-differentiable visibility terms in illumination integrands by applying changes of variables that remove or strongly reduce the dependence of discontinuity positions on the differentiable scene parameters [S3]. Unlike explicit edge sampling methods [Li et al. 2018], this method avoids sampling silhouette edges entirely [S3]. It builds on the [Reparameterization Estimators](6499-reparameterization-estimators.md) framework by constructing a transformation $T$ that makes discontinuities static relative to Monte Carlo samples [S3].

## How it works
The method computes gradients of rendering integrals with respect to scene parameters $\theta$ by reparameterizing the integration domain so that geometric discontinuities (e.g., silhouettes) become stationary with respect to the random samples [S3]. This allows standard automatic differentiation (AD) to be applied to the Monte Carlo estimator [S3].

### Inputs and Outputs
*   **Inputs:**
    *   Scene parameters $\theta$ (e.g., camera pose, light position, mesh vertices) [S3].
    *   Evaluation point $\theta_0$ (the specific parameter value for which gradients are computed) [S3].
    *   Base samples $y_i$ drawn from a probability density function $p(y)$ that does not depend on $\theta$ [S3].
    *   Rendering integrand $f(x, \theta)$, where $x$ is the integration variable [S3].
*   **Outputs:**
    *   Gradient estimate $\frac{\partial I}{\partial \theta}$ computed via reverse-mode AD [S3].

### Data Structures
The method relies on the standard Monte Carlo estimator structure extended with a transformation function $T$ and its Jacobian determinant.
*   **Transformation $T(y, \theta)$:** A deterministic mapping from the parameter-independent domain $\mathcal{Y}$ to the original domain $\mathcal{X}$ [S3].
*   **Jacobian Determinant $|\det J_T(y, \theta)|$:** The absolute value of the determinant of the Jacobian matrix $J_T = \frac{\partial T}{\partial y}$ [S3].

### Steps
1.  **Identify Discontinuities:** Identify integrals where the integrand $f(x, \theta)$ has discontinuities whose positions depend on the scene parameter $\theta$ [S3].
2.  **Define Transformation $T$:** Construct a change of variables $T: \mathcal{Y} \rightarrow \mathcal{X}$ such that the discontinuities in the reparameterized integrand $f(T(y, \theta), \theta)$ do not move when $\theta$ changes [S3]. The transformation must satisfy the identity condition: $T(y, \theta_0) = y$ at the evaluation point $\theta_0$ [S3].
    *   For 1D examples, this is often a translation: $T(y, \theta) = y + \theta - \theta_0$ [S3].
    *   For spherical domains, the transformation is approximated by a spherical rotation [S3][S4].
3.  **Draw Samples:** Draw $N$ samples $y_i$ from a density $p(y)$ that is independent of $\theta$ [S3]. If $p$ depends on $\theta$, discontinuities are reintroduced, invalidating the estimator [S3].
4.  **Evaluate Estimator:** Compute the Monte Carlo estimator for the integral $I(\theta)$:
    $$ \hat{I}(\theta) = \frac{1}{N} \sum_{i=1}^N \frac{f(T(y_i, \theta), \theta) |\det J_T(y_i, \theta)|}{p(y_i)} $$
    [S3]
5.  **Compute Gradient:** Apply reverse-mode automatic differentiation to $\hat{I}(\theta)$ with respect to $\theta$ [S3].

### Formulas
The core reparameterized integral is:
$$ I(\theta) = \int_{\mathcal{X}} f(x, \theta) dx = \int_{\mathcal{Y}} f(T(y, \theta), \theta) |\det J_T(y, \theta)| dy \quad (9) $$
[S3]

For the 1D example with visibility indicator $1_{x>\theta}$ and kernel $k(x)$:
$$ f(x) = 1_{x>\theta} k(x) $$
$$ I = \int_{\mathcal{X}} f(x) dx = \int_{\mathcal{Y}} 1_{y>0} k(y + \theta) dy \quad (11) $$
[S3]

The gradient estimator for this 1D case is:
$$ \frac{\partial I}{\partial \theta} \approx \frac{1}{N} \sum_{i=1}^N \frac{\partial}{\partial \theta} \frac{1_{y_i>0} k(y_i + \theta)}{p(y_i)} $$
[S3]

### Parameters
*   **Sample Count ($N$):** The method produces high-quality gradients at low sample counts, specifically demonstrated at 64 samples per pixel (spp) [S3].
*   **Evaluation Point ($\theta_0$):** The specific value of $\theta$ for which gradients are evaluated. The transformation $T$ must be the identity map at this value [S3].

### Edge Cases and Pitfalls
*   **Large Angular Support:** The method assumes integrands have small angular support (e.g., narrow BSDFs or small lights) where discontinuities consist of the silhouette of a single object [S3]. For large supports, the integrand is convolved with a kernel, and spherical rotations are used to approximate discontinuity movement within the kernel's support [S4]. This approximation introduces bias [S4].
*   **Specular Materials:** The method does not support perfectly specular materials [S2, unofficial].
*   **Dirac Delta Sources:** It does not support degenerate light sources containing Dirac delta functions [S2, unofficial].
*   **Multiple Discontinuities:** It struggles with multiple discontinuities within the support of the integrand [S2, unofficial].
*   **Bias:** The final Monte Carlo estimator in the original Loubet et al. scheme is biased due to the approximations used (e.g., spherical rotation approximation for large supports) [S4].
*   **Computational Overhead:** Explicitly subdividing the integral domain for each ray segment results in huge computational overhead if many rays of arbitrary lengths are traced [S4]. Existing methods propose schemes without knowing exact subdomain boundaries to mitigate this [S4].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def draw_samples(p, N):
    # [G] Generate N independent samples from a parameter-independent distribution p
    samples = []
    for _ in range(N):
        samples.append(p.sample())
    return samples

def reverse_mode_ad(value, params):
    # [G] Standard reverse-mode automatic differentiation (backpropagation)
    # Computes gradients of value with respect to params
    return backward_pass(value, params)

def backward_pass(value, params):
    # [G] Traverse computational graph backwards to accumulate gradients
    return compute_gradients(value, params)

def compute_gradients(value, params):
    # [G] Framework-specific gradient computation
    return params.grad

def reparameterized_integral_gradient(f, T, det_J_T, p, theta, theta_0, N):
    """
    Computes the gradient of the integral I(theta) using reparameterization.
    
    Args:
        f: The integrand function f(x, theta).
        T: The transformation function T(y, theta) mapping base samples to integration domain.
        det_J_T: The function computing |det J_T(y, theta)|.
        p: The probability density function p(y) for base samples (independent of theta).
        theta: The scene parameter vector.
        theta_0: The evaluation point where T(y, theta_0) = y.
        N: Number of Monte Carlo samples.
        
    Returns:
        The gradient of the integral with respect to theta.
    """
    # Step 1: Draw base samples from a distribution independent of theta
    y_samples = draw_samples(p, N)
    
    # Step 2: Evaluate the reparameterized integrand and Jacobian
    estimator_values = []
    for i in range(N):
        y_i = y_samples[i]
        x_i = T(y_i, theta)
        jacobian_det = det_J_T(y_i, theta)
        f_val = f(x_i, theta)
        weight = jacobian_det / p(y_i)
        estimator_values.append(f_val * weight)
        
    # Step 3: Compute the Monte Carlo estimator
    estimator = sum(estimator_values) / N
    
    # Step 4: Apply automatic differentiation to the estimator
    gradient = reverse_mode_ad(estimator, theta)
    
    return gradient
```

## Subtopics

### [Warped-Area Sampling](8835-warped-area-sampling.md)
Warped-Area Sampling (WAS) is an unbiased reparameterization method for physics-based differentiable rendering that estimates the derivative of the rendering integral by computing a 'warp field' representing the movement of geometric discontinuities, avoiding bias from Monte Carlo approximations. It sets itself apart from its siblings, such as Spherical Rotation Reparameterization, by using the divergence theorem to convert boundary integrals into interior integrals via a continuous warp field, thereby eliminating the bias inherent in approximating boundary motion with single auxiliary rays.

### [Spherical Rotation Reparameterization](8848-spherical-rotation-reparameterization.md)
Spherical Rotation Reparameterization is a technique for differentiable volume rendering that eliminates discontinuities in gradient estimates by applying a spherical rotation to the integration domain. It solves the problem of non-differentiable integrals caused by scene parameters $\theta$ shifting discontinuity points (e.g., object silhouettes) across the sphere. Unlike [Warped-Area Sampling](8835-warped-area-sampling.md), which explicitly samples and integrates over discontinuity boundaries, this method makes the discontinuity point parameter-independent through a change of variables, thereby removing the need for explicit boundary sampling.

## Operating characteristics
*   **Time and Memory Complexity:** The method avoids the overhead of explicit edge sampling, which is a bottleneck in previous work [S3]. However, for large angular supports, convolution and auxiliary ray tracing add computational cost [S4].
*   **Measured Performance:** Produces high-quality gradients at low sample counts (64 spp) for direct and indirect visibility changes, including glossy reflections and shadows [S3].
*   **Scaling:** Outperforms previous work in scenes with very high geometric complexity [S3].
*   **Strengths:** Does not require sampling silhouette edges or converting BSDFs to Linearly Transformed Cosine representation, allowing arbitrary BSDF models [S3]. Removes the discrepancy between naïve derivatives and ground truth [S5].
*   **Limitations:** Biased estimator in the original formulation due to approximations [S4]. Does not support perfectly specular materials or Dirac delta light sources [S2, unofficial].
*   **When to Use:** When differentiating with respect to visibility-affecting parameters in scenes with complex geometry where explicit edge sampling is too expensive or high-variance [S3].
*   **When Not to Use:** Scenes requiring perfectly specular materials, degenerate light sources containing Dirac delta functions, or multiple discontinuities within the integrand support, as the method does not support these [S2, unofficial].

## Background
Reparametrized Integral Gradients was introduced by Loubet et al. in "Reparameterizing Discontinuous Integrands for Differentiable Rendering" at SIGGRAPH Asia 2019 [S6, unofficial]. It was the first work in the series of reparameterization studies for differentiable rendering [S4]. The method was implemented as part of version 2 of the Mitsuba renderer [S3]. It addresses the limitations of explicit edge sampling methods like Li et al. [2018] by using changes of variables to fix discontinuity positions relative to Monte Carlo samples [S3].

## Sources
[S1] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S2] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S3] Reparameterizing discontinuous integrands for differentiable rendering, https://doi.org/10.1145/3355089.3356510, fetched 2026-10-26
[S4] A Brief Review on Differentiable Rendering: Recent Advances and Challenges, https://doi.org/10.3390/electronics13173546, fetched 2026-10-26
[S5] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
[S6] Differentiable ray tracing — from paths to gradients | Bai Liping, https://bailiping.com/differentiable-ray-tracing/, fetched 2026-10-28 (unofficial)
