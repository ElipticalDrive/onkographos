# Reparameterization Estimators


## Overview
Reparameterization estimators compute gradients of rendering integrals by transforming the integration domain from a parameter-dependent space to a fixed reference space, allowing gradients to flow through the sampling locations via the chain rule [G]. This family differs from score-function estimators by avoiding the high-variance derivative of the probability density function, instead relying on the differentiability of the transformation mapping reference samples to scene coordinates [G]. It sets itself apart from smoothing-based methods by providing unbiased gradient estimates without convolving the objective function, provided the transformation correctly freezes discontinuities [G].

## Shared principles
The core mechanism is the **reparameterization trick**: expressing a random variable $X_\theta$ dependent on parameters $\theta$ as a deterministic function $T(Y, \theta)$ of a parameter-independent random variable $Y$ [G].

The rendering integral is:
$$ I(\theta) = \int_{\mathcal{X}} f(x, \theta) dx $$
where $f(x, \theta)$ is the integrand (radiance contribution) and $\mathcal{X}$ is the domain (e.g., path space, ray distance) [G]. Discontinuities in $f$ (e.g., visibility silhouettes) move with $\theta$, violating standard differentiation assumptions [G].

The method introduces a reference domain $\mathcal{Y}$ and a transformation $T: \mathcal{Y} \to \mathcal{X}$ such that:
$$ I(\theta) = \int_{\mathcal{Y}} f(T(y, \theta), \theta) \left| \det \frac{\partial T}{\partial y}(y, \theta) \right| dy $$
Samples $y_i$ are drawn from a fixed distribution $p(y)$ independent of $\theta$ [G]. The Monte Carlo estimator is:
$$ \hat{I}(\theta) = \frac{1}{N} \sum_{i=1}^N \frac{f(T(y_i, \theta), \theta) \left| \det J_T(y_i, \theta) \right|}{p(y_i)} $$
Gradients are computed via automatic differentiation of $\hat{I}(\theta)$ with respect to $\theta$ [G].

Key constraints:
1. **Static Discontinuities:** The transformation must map discontinuities in $f(T(y, \theta), \theta)$ to fixed positions in $y$ [G].
2. **Identity Condition:** At the evaluation point $\theta_0$, $T(y, \theta_0) = y$ is often required to ensure unbiasedness or stability [G].
3. **Jacobian:** The determinant of the Jacobian $\left| \det \frac{\partial T}{\partial y} \right|$ must be computed and included in the estimator [G].

## Subtopics

### [Reparameterized Volume Sampling](3309-reparameterized-volume-sampling.md)
Reparameterized Volume Sampling is a differentiable volume rendering technique that computes color estimates by sampling points on a ray using the inverse of the cumulative density function (CDF), allowing gradients to back-propagate through the sampling locations with respect to the density field. It differs from NeRF's hierarchical sampling, which relies on an auxiliary coarse model trained separately, by learning sampling points end-to-end without auxiliary networks. Compared to standard importance sampling with a uniform distribution, this stratified reparameterized sampling exhibits lower variance.

### [Reparameterized Monte Carlo Volume Rendering](4798-reparameterized-monte-carlo-volume-rendering.md)
Reparameterized Monte Carlo Volume Rendering (R/MC) is a differentiable volume rendering method that estimates expected radiance by sampling from the density-induced probability distribution using the reparameterization trick, allowing end-to-end gradient-based optimization without auxiliary models. It sets itself apart from standard volumetric integration by transforming the integration domain from ray distance $t$ to cumulative opacity $y$, enabling unbiased gradient estimation through the inverse opacity function.

### [Differential path integral estimator with MIS and NEE](6332-differential-path-integral-estimator-with-mis-and-nee.md)
This method computes the gradient of the rendered image with respect to scene parameters $\theta$ by integrating differential measurement contributions over path space. It solves the problem of high variance in gradient estimation for specular materials and complex lighting by combining standard BRDF sampling with Next Event Estimation (NEE) using Multiple Importance Sampling (MIS). Unlike standard NEE which only connects paths to emitters at the final vertex, this method allows the differential vertex (the location where the derivative is taken) to be located at any intermediate vertex $i$ or at the emitter connection, combining BRDF and emitter sampling probabilities into a single mixture weight. It builds on [Reparameterization Estimators](6499-reparameterization-estimators.md) by applying the reparameterization principle to path-space integrals with explicit MIS weights for discontinuous contributions.

### [Reparametrized Integral Gradients](6785-reparametrized-integral-gradients.md)
Reparametrized Integral Gradients is a technique for differentiable volume rendering and path tracing that computes gradients of the rendering integral with respect to scene parameters (e.g., camera position, light position, geometry vertices) by applying a change of variables to the integration domain. It solves the problem of non-differentiable visibility terms caused by moving geometric discontinuities (silhouettes, shadows) by transforming the integral such that discontinuities become static relative to the Monte Carlo samples. Unlike explicit edge sampling methods, which require sampling silhouette edges and converting BSDFs to Linearly Transformed Cosine representations, this method avoids explicit edge sampling entirely, allowing arbitrary BSDF models and reducing gradient variance in complex scenes. It builds on the general principles of [Reparameterization Estimators](6499-reparameterization-estimators.md) [G].

### [Plateau-Reduced Differentiable Path Tracing](8826-plateau-reduced-differentiable-path-tracing.md)
Plateau-Reduced Differentiable Path Tracing (PR-DPT) is an inverse rendering technique that alleviates optimization plateaus (regions of zero gradient) by convolving the rendering equation with a smoothing kernel over the parameter space. Unlike standard differentiable path tracers that suffer from discontinuous gradients due to visibility changes, PR-DPT ensures that scene parameters continuously influence the objective function in expectation, allowing gradient-based optimizers to converge on problems with intricate light transport like caustics. It sets itself apart from siblings like [Reparameterization Estimators](6499-reparameterization-estimators.md) by avoiding the need for a gradient tape, adjoint formulation, or special integrators for visibility discontinuities; instead, it relies on stochastic sampling of a blurred parameter space.

### [Reparameterization](11557-reparameterization.md)
Reparameterization is a technique in differentiable rendering that counteracts parameter-dependent silhouette motion and the resulting bias in differentiated rendering. It solves the problem where changes in scene parameters cause discontinuities in the rendering integral to move across the sampling domain, violating standard differentiation assumptions. By applying a change of variables to freeze these discontinuities within spherical integrals, it enables unbiased gradient estimation.

### [Control Variates for Gradient Variance Reduction](14988-control-variates-for-gradient-variance-reduction.md)
Control variates is a variance reduction technique for gradient estimators that leverages the statistical property that the expected gradient of the weight term is zero. It addresses the high variance in gradient estimates caused by the derivatives of the change-of-variables weights, particularly when the integrand is smooth.

#### PGRIS Estimator
- **Definition:** A gradient estimator that uses positivization to handle both positive and negative integrands, achieving theoretical zero-variance convergence of resampled derivative estimates [S1].
- **Comparison:** PGRIS uses the integrand as is (with positivization), whereas GRIS without positivization uses the absolute value of the integrand as the target function, leading to higher variance [S1].

#### Bidirectional Estimator for Implicit Surfaces
- **Definition:** A Monte Carlo estimator for differentiable rendering of implicit surfaces that performs better than unidirectional estimators in scenes with hard-to-sample lights and specular materials [S2].
- **Pitfall:** Unidirectional estimators struggle with hard-to-sample lights and specular materials, leading to noisier gradients and less accurate reconstructions [S2].
- **Comparison:** Performs better than unidirectional estimators in scenes with hard-to-sample lights and specular materials, producing cleaner derivative images and smoother optimized shapes [S2].

#### Combined Estimator
- **Formula:** The combined estimator is derived by plugging the Monte Carlo-based estimator (Equation 5) into the volume rendering estimator (Equation 3). Equation 5 is: $\hat {L}_\mathrm {o}(\xposof {t}, \dirout ) = \frac {1}{\mcount } \sum _{j=1}^{\mcount } f\lft (\xposof {t}, \superj {\dirin }, \dirout \rgt ) L_\mathrm {i}\lft (\xposof {t}, \superj {\dirin }\rgt ) \lft (\mathbf {n} \cdot \superj {\dirin } \rgt ) \lft / p\lft (\superj {\dirin }\rgt ) \rgt .$ [S3].
- **Parameter:** mcount: The number of samples used in the Monte Carlo summation for the estimator [S3].
- **Pitfall:** Equation 6 requires recursive evaluation of both the volume rendering integral and the rendering equation, which can lead to a rapid increase in computational cost if not handled carefully [S3].

#### Reparameterization Wrapper
- **Definition:** A wrapper class to link the reparameterization CustomOp to differentiable scene parameters, ensuring decorrelated random samples using a seeded RNG [S4, unofficial].
- **Step:** In `__init__`: Initialize RNG using `mi.sample_tea_32` with a seed derived from the provided seed and wavefront index. In `__call__`: Call the reparam function with ray, rng, depth, and active flags [S4, unofficial].
- **Layout:** `DRJIT_STRUCT`: Dictionary containing 'rng' of type `mi.PCG32` [S4, unofficial].

#### Reparameterized Differential Path Integrals
- **Definition:** An extension of the unbiased reparameterization method to advanced primary Monte Carlo rendering techniques like bidirectional path tracing, using a new formulation for reparameterized differential path integrals and a new distance function to reduce gradient estimator variance [S5].
- **Comparison:** Xu et al. exhibits lower variance than Bangaru et al. under equal-sample configurations due to the new formulation and distance function [S5].

## Background
The reparameterization trick originated in probabilistic machine learning as a method to train variational autoencoders by differentiating through stochastic nodes [G]. In computer graphics, it was adapted to differentiable rendering to handle visibility discontinuities [G]. Bangaru et al. [10] and Loubet et al. [15] are foundational works in this area [S5]. Xu et al. [16] extended these methods to bidirectional path tracing [S5]. The family has been applied to implicit surface rendering [S2].

## Sources
[S1] Parameter-space ReSTIR for Differentiable and Inverse Rendering, https://doi.org/10.1145/3588432.3591512, fetched 2026-10-27
[S2] Path-Space Differentiable Rendering of Implicit Surfaces, https://doi.org/10.1145/3641519.3657473, fetched 2026-10-30
[S3] Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering, https://doi.org/10.1007/978-3-031-73390-1_2, fetched 2026-10-27
[S4] Differentiable Signed Distance Function Rendering, https://github.com/rgl-epfl/differentiable-sdf-rendering, fetched 2026-10-26 (unofficial)
[S5] A Brief Review on Differentiable Rendering: Recent Advances and Challenges, https://doi.org/10.3390/electronics13173546, fetched 2026-10-26
