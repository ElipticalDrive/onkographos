# Smooth Gradient Estimation via Convolution

Also called: Combined gradient-smoothing operator, Convolutional Smoothing for Gradients, Gradient Smoothing via Convolution, Leibniz Rule Gradient Estimation via Convolution, Smooth Differentiation via Convolution, Smooth Gradient

## Overview
This method enables the differentiation of the rendering equation by smoothing the integrand via convolution with a kernel, allowing the differential operator to move inside the integral [S1]. It solves the problem where naive automatic differentiation (AD) computes zero gradients almost everywhere because the integrand is discontinuous with respect to scene parameters $\theta$ [S1]. Unlike its siblings, it explicitly enforces smoothness via a linear convolution operator $S$ before differentiation, ensuring the gradient points in the correct direction even far from the optimum, though it may result in larger steps [S1].

## How it works
**Inputs and Outputs:**
- Input: Scene parameters $\theta$, rendering integrand $R(\omega_i ; \theta)$, smoothing kernel $\kappa$ [S1].
- Output: Smooth gradient of the rendered radiance $\nabla_\theta \bar{L}(x, \omega_o ; \theta)$ [S1].

**Data Structures:**
- Smoothing Kernel $\kappa$: A Gaussian distribution defined over the parameter space $\Theta$ [S1].
- Parameter Space $\Theta$: The domain of scene parameters (e.g., position, scale) [S1].
- Light Path Space $\Omega$: The domain of incoming light directions [S1].

**Steps:**
1. **Define the Smoothed Rendering Equation:**
   Apply a linear smoothing operator $S$ to the integrand $R$ [S1]. The smoothed rendering equation is defined as [S1]:
   $$
   \bar{L}(x, \omega_o ; \theta) = \int_{\Omega} S R(\omega_i ; \theta) d\omega_i
   $$
   where $S$ is a smoothing linear operator [S1].

2. **Represent Smoothing as Convolution:**
   Smoothing is achieved by convolution [S1]. For any function $f$ in any dimension, the smoothed function is defined as [S1]:
   $$
   S f (\theta) = \int_{\Theta} \kappa(\tau )f (\theta - \tau )d\tau
   $$
   where $\kappa$ is a smoothing kernel, specifically a Gaussian distribution in this work [S1].

3. **Apply Leibniz' Rule:**
   Because the convolved integrand is smooth, the differential operator $D$ (gradient) can be moved inside the integral via Leibniz' rule [S1]:
   $$
   D \bar{L}(x, \omega_o ; \theta) = \int_{\Omega} D S R(\omega_i ; \theta)d\omega_i
   $$
   Note that naive AD computes $\int_{\Omega} D R(\omega_i ; \theta) d\omega_i$, which is incorrect because the integrand is discontinuous in $\theta$, preventing the exchange of integral and derivative operations [S1].

4. **Expand and Rearrange:**
   Substitute the convolution definition into the derivative and rearrange the integrals to form a product space integral [S1]:
   $$
   D \bar{L}(x, \omega_o ; \theta) = \int_{\Omega} \int_{\Theta} D \kappa(\tau )R(\omega_i ; \theta - \tau )d\tau d\omega_i
   $$
   Here, $D \kappa(\tau)$ is the derivative of the smoothing kernel with respect to its argument [S1].

5. **Approximate via Monte Carlo (MC):**
   Approximate the double integral by taking random samples from the product space of light paths $\Omega$ and scene parameters $\Theta$ [S1]. The estimator is [S1]:
   $$
   \widehat{\nabla_\theta \bar{L}} = \frac{1}{N} \sum_{j=1}^{N} D \kappa(\tau_j) R(\omega_{i,j} ; \theta - \tau_j)
   $$
   where $(\omega_{i,j}, \tau_j)$ are samples from $\Omega \times \Theta$ [S1].

6. **Importance Sampling:**
   The method works best if importance sampling is used for the integrand [S1]. The integrand is a product of four terms: incoming radiance, BRDF, the differential operator applied to the smoothing kernel, and the scene geometry/material response [S1]. Strategies for sampling radiance and BRDF are adopted from existing rendering literature [S1]. The essence of the problem is sampling the term $D \kappa(\tau)$ [S1].

**Parameters:**
- Smoothing Kernel $\kappa$: A Gaussian distribution is used [S1]. The standard deviation (width) of the Gaussian controls the degree of smoothing [G].

**Pitfalls:**
- **Naive AD Failure:** Naive automatic differentiation computes $\int_{\Omega} D R(\omega_i ; \theta) d\omega_i$, which yields zero gradients almost everywhere (plateaus) except where overlaps occur, causing non-convergence [S1].
- **Step Size:** Smooth gradients point in the right direction but may make large steps far from the optimum [S1]. This may require second-order information (Hessians) for stable convergence [S1].
- **Sampling Complexity:** The method requires sampling from the product space of light paths and scene parameters, which can be computationally expensive if not importance sampled effectively [S1].

## Subtopics

### [Hessian Estimation via Convolution](6469-hessian-estimation-via-convolution.md)
Computes second-order spatial derivatives by convolving the field with a kernel combining Gaussian smoothing and the Hessian differential operator. It maps a scalar function in $n$ dimensions to an $n \times n$ Hessian field. Choose when curvature information is needed for stable optimization.

### [Smooth Gradient Marginalization](6472-smooth-gradient-marginalization.md)
Samples an $n$-dimensional Gaussian gradient by marginalizing the PDF over all dimensions except the one being differentiated. It blurs all dimensions, which is more consistent with higher-order differentials than methods that only blur in the direction of differentiation. Choose when dimension-wise sampling is required.

### [Gradient Estimation (Our Grad.)](6476-gradient-estimation-our-grad.md)
Computes the first-order gradient by combining Gaussian smoothing with differentiation, enabling stochastic sampling for differentiable volume rendering. It provides an unbiased estimator for the gradient of the smoothed integrand. Choose as the primary first-order gradient estimator.

## Operating characteristics
- **Time Complexity:** Depends on the number of Monte Carlo samples $N$ required to approximate the product space integral $\int_{\Omega} \int_{\Theta} D \kappa(\tau )R(\omega_i ; \theta - \tau )d\tau d\omega_i$ [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Performance:** Classic gradients are zero almost everywhere (plateaus) except where overlaps occur, causing non-convergence [S1]. Smooth gradients point in the right direction but make large steps far from the optimum [S1].
- **Strengths:** Enables differentiation of discontinuous integrands by enforcing smoothness via convolution [S1]. Allows the differential operator to commute with the integral via Leibniz' rule [S1].
- **Limitations:** May result in large steps far from the optimum, potentially requiring Hessian information for convergence [S1]. Requires sampling from the product space of light paths and scene parameters [S1].
- **When to use:** When naive AD fails due to discontinuities in the integrand with respect to scene parameters [S1].

## Background
The method originates from the work on stochastic gradient estimation for higher-order differentiable rendering [S1]. It addresses the fundamental issue that the rendering integrand is often discontinuous with respect to scene parameters, making naive automatic differentiation ineffective [S1]. The approach leverages Leibniz' rule by introducing a smoothing operator via convolution [S1].

## Sources
[S1] Stochastic Gradient Estimation for Higher-Order Differentiable Rendering, https://doi.org/10.1109/iccv51701.2025.02618, fetched 2026-10-29
