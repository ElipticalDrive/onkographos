# Reparametrized Integral Gradients

Also called: Loubet et al. method, Reparameterization Methods, Reparameterization for Discontinuous Integrands

## Overview
Reparametrized Integral Gradients is a technique for differentiating path-traced images with respect to scene parameters (e.g., camera position, light position, mesh vertices) that affect visibility [S3]. It solves the problem of non-differentiable visibility terms in illumination integrands by applying changes of variables that remove or strongly reduce the dependence of discontinuity positions on the differentiable scene parameters [S3]. Unlike explicit edge sampling methods [S3], it avoids sampling silhouette edges entirely, allowing arbitrary BSDF models without conversion to specific representations [S3]. It sets itself apart from its siblings by approximating the movement of geometric discontinuities (typically silhouettes) using simple transformations like spherical rotations, rather than explicitly sampling boundaries or using complex warp fields [S2, unofficial][S4].

## How it works
The method reparameterizes the rendering integral so that discontinuities become static with respect to the Monte Carlo samples, enabling the use of standard automatic differentiation [S3].

**Inputs and Outputs:**
*   **Input:** Scene parameters $\theta$ (e.g., camera pose, light position), primal samples $y_i$ drawn from a fixed distribution $p(y)$ independent of $\theta$ [S3].
*   **Output:** Gradient of the pixel intensity $I$ with respect to $\theta$, computed via automatic differentiation of the reparameterized estimator [S3].

**Data Structures:**
*   **Transformation $T$:** A mapping $T: \mathcal{Y} \to \mathcal{X}$ that transforms samples from the reference domain $\mathcal{Y}$ to the original domain $\mathcal{X}$ [S3]. For spherical domains, this is often a rotation matrix or a translation vector [S3][S4].
*   **Jacobian Determinant:** The scalar value $|\det J_T(y, \theta)|$ associated with the transformation [S3].

**Steps:**
1.  **Identify Integral:** Identify the illumination integral $I(\theta) = \int_{\mathcal{X}} f(x, \theta) dx$ where the integrand $f$ has discontinuities dependent on $\theta$ [S3].
2.  **Define Transformation:** Define a transformation $T(y, \theta)$ such that the discontinuities in the transformed integrand $f(T(y, \theta), \theta)$ are static with respect to $y$ [S3]. The transformation must satisfy the identity condition: $T(y, \theta_0) = y$ at the evaluation point $\theta_0$ [S3].
3.  **Sample:** Draw samples $y_i$ from a probability density function $p(y)$ that does **not** depend on $\theta$ [S3]. If $p$ depends on $\theta$, discontinuities are reintroduced [S3].
4.  **Evaluate Estimator:** Compute the Monte Carlo estimator for the reparameterized integral:
    $$ \hat{I}(\theta) = \frac{1}{N} \sum_{i=1}^N \frac{f(T(y_i, \theta), \theta) \left| \det J_T(y_i, \theta) \right|}{p(y_i)} $$
    [S3]
5.  **Differentiate:** Apply automatic differentiation (reverse-mode AD) to the estimator $\hat{I}(\theta)$ with respect to $\theta$ to obtain the gradient [S3].

**Formulas:**
*   **Reparameterized Integral:**
    $$ I(\theta) = \int_{\mathcal{Y}} f(T(y, \theta), \theta) \left| \det \frac{\partial T}{\partial y}(y, \theta) \right| dy $$
    [S3]
*   **1D Example:** For a visibility function $1_{x>\theta}$ and kernel $k(x)$, the transformation $y = x - \theta$ yields:
    $$ I = \int_{\mathcal{Y}} 1_{y>0} k(y + \theta) dy $$
    [S3]
*   **Gradient Estimator:**
    $$ \frac{\partial I}{\partial \theta} \approx \frac{1}{N} \sum_{i=1}^N \frac{\partial}{\partial \theta} \left( \frac{1_{y_i>0} k(y_i + \theta)}{p(y_i)} \right) $$
    [S3]

**Parameters:**
*   **Sample Count:** The method produces high-quality gradients at low sample counts, specifically demonstrated at 64 samples per pixel (spp) [S3].
*   **$\theta_0$:** The specific value of the scene parameter for which gradients are evaluated. The transformation must be identity at this value [S3].

**Edge Cases and Pitfalls:**
*   **Small Angular Support:** The method assumes integrands have small angular support (e.g., due to narrow BSDFs or small lights), where discontinuities consist of the silhouette of a single object [S3].
*   **Large Support:** For scene functions with large supports, Loubet et al. convolve the function with a convolution kernel and use spherical rotations to approximate discontinuity movement within the small support of the kernel [S4]. This introduces bias [S4].
*   **Specular/Delta Functions:** Does not support perfectly specular materials or degenerate light sources containing Dirac delta functions [S2, unofficial].
*   **Multiple Discontinuities:** Does not support multiple discontinuities within the support of the integrand [S2, unofficial].
*   **Jacobian Assumption:** The absolute value of the Jacobian determinant is assumed to be 1 when evaluated at $\theta_0$ [S4].
*   **Bias:** The final Monte Carlo estimator in Loubet et al.'s method is biased due to the approximations used (e.g., spherical rotation approximation, convolution) [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_reparameterized_estimator(theta, theta_0, samples, transform_fn, jacobian_fn, integrand_fn, pdf_fn):
    """
    Computes the Monte Carlo estimator for the reparameterized integral.
    Automatic differentiation is applied to the returned value with respect to theta.
    The transformation T must satisfy T(y, theta_0) = y.
    The PDF p(y) must be independent of theta.
    """
    N = len(samples)
    integral_estimate = 0.0
    for y_i in samples:
        x_i = transform_fn(y_i, theta)
        f_val = integrand_fn(x_i, theta)
        jac = jacobian_fn(y_i, theta)
        p_val = pdf_fn(y_i)
        integral_estimate += (f_val * jac) / p_val
    return integral_estimate / N
```

## Subtopics

### [Warped-Area Sampling](8835-warped-area-sampling.md)
Warped-Area Sampling (WAS) is an unbiased reparameterization method for physics-based differentiable rendering that estimates the derivative of the rendering integral by computing a 'warp field' representing the movement of geometric discontinuities, avoiding bias from Monte Carlo approximations. It sets itself apart from its siblings, such as Spherical Rotation Reparameterization, by using the divergence theorem to convert boundary integrals into interior integrals via a continuous warp field, thereby eliminating the bias inherent in approximating boundary motion with single auxiliary rays.

### [Spherical Rotation Reparameterization](8848-spherical-rotation-reparameterization.md)
Spherical Rotation Reparameterization is a technique for differentiable volume rendering that eliminates discontinuities in gradient estimates by applying a spherical rotation to the integration domain. It solves the problem of non-differentiable integrals caused by scene parameters $\theta$ shifting discontinuity points (e.g., object silhouettes) across the sphere. Unlike [Warped-Area Sampling](8835-warped-area-sampling.md), which explicitly samples and integrates over discontinuity boundaries, this method makes the discontinuity point parameter-independent through a change of variables, thereby removing the need for explicit boundary sampling.

## Operating characteristics
*   **Time Complexity:** The method requires tracing auxiliary rays to determine suitable changes of variables for convolved scene functions [S4]. This adds overhead compared to standard path tracing, but avoids the high cost of explicit edge sampling [S2, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The method produces high-quality gradients at low sample counts, specifically demonstrated at 64 samples per pixel (spp) [S3]. It outperforms previous work in complex scenes with high geometric complexity [S3].
*   **Scaling:** The method scales well with geometric complexity because it does not rely on sampling visible silhouette edges, which becomes a bottleneck in complex scenes [S3].
*   **Strengths:** The method avoids explicit edge sampling, supports arbitrary BSDF models, produces low variance in complex scenes, and works for direct and indirect visibility such as shadows and glossy reflections [S3].
*   **Limitations:** The final Monte Carlo estimator is biased due to approximations like spherical rotation and convolution [S4]. It does not support perfectly specular materials or degenerate light sources containing Dirac delta functions [S2, unofficial]. It assumes integrands have small angular support [S3].
*   **When to use:** Use the method when scene parameters affect visibility and explicit edge sampling is too costly or complex, or when arbitrary BSDFs are required [S3].
*   **When not to use:** Do not use the method when perfectly specular materials or delta lights are present, or when high accuracy (unbiased gradients) is critical and the bias from approximation is unacceptable [S2, unofficial][S4].

## Background
*   **Origin:** The method was introduced by Loubet et al. in 'Reparameterizing Discontinuous Integrands for Differentiable Rendering' at SIGGRAPH Asia 2019 [S6, unofficial].
*   **History:** It was the first work in the series of reparameterization studies [S4]. Bangaru et al. later proposed the first unbiased reparameterization method for PBDR [S4].
*   **Usage:** The method is implemented as part of version 2 of the Mitsuba renderer [S3].

## Sources
[S1] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S2] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
[S3] Reparameterizing discontinuous integrands for differentiable rendering, https://doi.org/10.1145/3355089.3356510, fetched 2026-10-26
[S4] A Brief Review on Differentiable Rendering: Recent Advances and Challenges, https://doi.org/10.3390/electronics13173546, fetched 2026-10-26
[S5] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
[S6] Differentiable ray tracing — from paths to gradients | Bai Liping, https://bailiping.com/differentiable-ray-tracing/, fetched 2026-10-28 (unofficial)
