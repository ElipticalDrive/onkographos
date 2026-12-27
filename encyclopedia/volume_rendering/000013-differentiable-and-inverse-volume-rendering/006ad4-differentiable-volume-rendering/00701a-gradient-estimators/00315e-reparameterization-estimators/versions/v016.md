# Reparameterization Estimators


## Overview
Reparameterization estimators are a family of gradient estimation techniques in differentiable rendering that transform parameter-dependent integrals into parameter-independent forms to enable gradient computation via automatic differentiation [G]. This family encompasses methods for volume sampling, path integrals, and geometric transformations, addressing high-variance gradients and parameter-dependent sampling distributions [S1, S3, S5]. It sets itself apart from [Likelihood-Ratio Gradient Estimator](23160-likelihood-ratio-gradient-estimator.md) by shifting parameter dependence from the sampling distribution to the integrand's transformation, and from [Gradient Estimation and Smoothing](7152-gradient-estimation-and-smoothing.md) and [Recursive Control Variates for Inverse Rendering](11549-recursive-control-variates-for-inverse-rendering.md) by relying on deterministic changes of variables rather than smoothing or auxiliary variance reduction.

## Shared principles
The shared mechanism across the family is a change of variables that maps a parameter-independent random variable $y \sim p(y)$ to the original integration domain via a deterministic transformation $x = T(y, \theta)$ [S3]. The rendering integral $I(\theta) = \int_{\mathcal{X}} f(x, \theta) dx$ is rewritten as $I(\theta) = \int_{\mathcal{Y}} f(T(y, \theta), \theta) |\det J_T(y, \theta)| dy$, where $J_T(y, \theta) = \frac{\partial T}{\partial y}$ is the Jacobian matrix of the transformation [S3]. The Monte Carlo estimator becomes $\hat{I}(\theta) = \frac{1}{N} \sum_{i=1}^N \frac{f(T(y_i, \theta), \theta) |\det J_T(y_i, \theta)|}{p(y_i)}$ [S3]. Gradients are computed by applying reverse-mode automatic differentiation to $\hat{I}(\theta)$ with respect to $\theta$ [G]. Key shared constraints include drawing base samples $y_i$ from a distribution $p(y)$ that does not depend on $\theta$ [S3], and constructing $T(y, \theta)$ such that $T(y, \theta_0) = y$ at the evaluation point $\theta_0$ to ensure continuity [S3].

## Subtopics

### [Reparameterized Volume Sampling](3309-reparameterized-volume-sampling.md)
Reparameterized Volume Sampling computes color estimates by sampling points on a ray using the inverse of the cumulative density function (CDF) of the density field, allowing gradients to back-propagate through the sampling locations with respect to the density field. It solves the problem of high-variance or non-differentiable sampling in volume rendering by transforming the integral into a form where the random variable is independent of the scene parameters, enabling the use of the reparameterization trick. Unlike NeRF's hierarchical sampling which uses an auxiliary coarse model trained separately, this method learns sampling points end-to-end without auxiliary networks. Compared to standard importance sampling with uniform distribution, this stratified reparameterized sampling exhibits lower variance.

### [Reparameterized Monte Carlo Volume Rendering](4798-reparameterized-monte-carlo-volume-rendering.md)
Reparameterized Monte Carlo (R/MC) Volume Rendering is a differentiable rendering method that estimates expected radiance by sampling from the density-induced probability distribution using the reparameterization trick. It solves the problem of computing gradients for volume rendering integrals with respect to scene parameters (e.g., neural radiance field weights) without auxiliary models or finite-difference approximations. Unlike standard Monte Carlo volume rendering where the sampling distribution depends on the parameters, R/MC maps parameter-independent uniform samples to the ray domain via the inverse opacity function, allowing the gradient to flow through the deterministic transformation. It builds on [Reparameterization Estimators](6499-reparameterization-estimators.md).

### [Differential path integral estimator with MIS and NEE](6332-differential-path-integral-estimator-with-mis-and-nee.md)
This method computes the gradient of the rendered image with respect to scene parameters $\theta$ by integrating differential measurement contributions over path space. It solves the problem of high variance in gradient estimation for scenes with varying material properties (e.g., roughness) by combining standard BRDF sampling with Next Event Estimation (NEE) using Multiple Importance Sampling (MIS). Unlike standard NEE, which only connects paths to emitters at the final vertex, this method allows the differential vertex (the point where the parameter derivative is applied) to be located at any intermediate vertex $i$ or at the emitter connection, combining BRDF and emitter sampling probabilities into a single mixture weight. It builds on [Reparameterization Estimators](6499-reparameterization-estimators.md) [G].

### [Reparametrized Integral Gradients](6785-reparametrized-integral-gradients.md)
Reparametrized Integral Gradients is a technique for differentiating path-traced images with respect to scene parameters that affect visibility, such as camera position, light source position, and triangle mesh vertices. It solves the problem of non-differentiable visibility terms in illumination integrands by applying changes of variables that remove or strongly reduce the dependence of discontinuity positions on the differentiable scene parameters. Unlike explicit edge sampling methods (e.g., [Li et al. 2018]), which require sampling visible silhouette edges and converting BSDFs to Linearly Transformed Cosine representations, this method avoids edge sampling entirely, allowing arbitrary BSDF models and producing high-quality gradients in scenes with high geometric complexity. It builds on the principles of [Reparameterization Estimators](6499-reparameterization-estimators.md) by fixing discontinuities in the transformed domain.

### [Plateau-Reduced Differentiable Path Tracing](8826-plateau-reduced-differentiable-path-tracing.md)
Plateau-Reduced Differentiable Path Tracing (PR-DPT) is an inverse rendering method that alleviates optimization plateaus (regions of zero gradient) by convolving the rendering equation with a smoothing kernel over the parameter space. Unlike standard differentiable path tracers that suffer from discontinuous gradients due to visibility changes, PR-DPT ensures that scene parameters continuously influence the objective function in expectation, allowing gradient-based optimizers to converge on problems with intricate light transport such as caustics or global illumination. It sets itself apart from its siblings by requiring only a forward path integrator and skipping the computation of the renderer's internal gradient tape or adjoint scattering, relying instead on stochastic sampling of parameter offsets weighted by the derivative of the blur kernel.

### [Reparameterization](11557-reparameterization.md)
Reparameterization is a gradient estimation technique used in differentiable rendering to counteract parameter-dependent silhouette motion and the resulting bias in differentiated rendering. It solves the problem where scene geometry parameters (e.g., vertex positions) cause discontinuities in the rendering integral that do not vanish upon differentiation, leading to incorrect gradients. It sets itself apart from its siblings by explicitly constructing a warp field via auxiliary rays to freeze discontinuities in the spherical integral domain.

### [Control Variates for Gradient Variance Reduction](14988-control-variates-for-gradient-variance-reduction.md)
Control variates for gradient variance reduction is a technique that reduces the variance of gradient estimators in differentiable rendering by leveraging the statistical property that the expected gradient of the weight term in a reparameterized estimator is zero. It sets itself apart from sibling methods like [Reparameterized Volume Sampling](3309-reparameterized-volume-sampling.md) by explicitly constructing a correlated auxiliary estimator (the gradient of the weights) to subtract noise from the primary gradient estimate, rather than relying solely on importance sampling or path correlation.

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
The reparameterization trick originated in the context of variational autoencoders and stochastic gradient descent for latent variable models [G]. In differentiable rendering, it was adapted to handle the non-differentiable nature of visibility and sampling distributions [G]. The method builds on earlier differentiable path tracing work [S5]. Loubet et al. extended it to integral gradients using spherical rotations to handle silhouette motion [S3]. Recent developments integrate ReSTIR (Resampled Importance Sampling) into differentiable rendering via parameter-space reformulation, enabling sample reuse across optimization iterations [S1]. It is applied in inverse rendering and neural radiance fields [S3].

## Sources
[S1] Parameter-space ReSTIR for Differentiable and Inverse Rendering, https://doi.org/10.1145/3588432.3591512, fetched 2026-10-27
[S2] Path-Space Differentiable Rendering of Implicit Surfaces, https://doi.org/10.1145/3641519.3657473, fetched 2026-10-30
[S3] Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering, https://doi.org/10.1007/978-3-031-73390-1_2, fetched 2026-10-27
[S4] Differentiable Signed Distance Function Rendering, https://github.com/rgl-epfl/differentiable-sdf-rendering, fetched 2026-10-26 (unofficial)
[S5] A Brief Review on Differentiable Rendering: Recent Advances and Challenges, https://doi.org/10.3390/electronics13173546, fetched 2026-10-26
