# Gradient Theorem Violation Metric

Also called: Integral Consistency Error, L1 Difference Metric

## Overview
The Gradient Theorem Violation Metric is a quantitative error metric used to evaluate the accuracy of gradient approximations in differentiable volume rendering by measuring the extent to which the gradient theorem is violated [S1]. It distinguishes itself from standard $L_1$ or $L_2$ norm comparisons against reference gradients, which are sensitive to distribution shape limits and finite difference errors, by instead comparing the line integral of the estimated gradient field against the difference of the function values at the endpoints of a parameter curve [S1].

## How it works
The method evaluates the consistency of a gradient estimator $\nabla_\theta f(\theta)$ by verifying the gradient theorem over a differentiable curve $\Theta$ in the parameter space [S1]. Because the gradient theorem requires a continuously differentiable function, the discontinuous program $f$ must be pre-filtered before applying the metric [S1].

**Inputs and Outputs:**
*   **Input:** A differentiable curve $\Theta$ in parameter space moving from $\theta_0$ to $\theta_1$ [S1]. An estimated gradient function $\nabla_\theta f(\theta)$ [S1]. A pre-filtering kernel $K$ [S1].
*   **Output:** A scalar error value representing the $L_1$ difference between the left-hand side (LHS) and right-hand side (RHS) of the pre-filtered gradient theorem [S1].

**Data Structures:**
*   **Combined Space:** The metric operates in an $(n+2)$-dimensional space combining 2D image coordinates and $n$ program parameter dimensions [S1].

**Formulas:**
The core identity is the gradient theorem [S1]:
$$ \int_{\Theta} \nabla_{\theta} f(\theta) d\theta = f(\theta_1) - f(\theta_0) $$
To handle discontinuities, the function $f$ is pre-filtered with a kernel $K^*$ such that $f^* = K^* * f$ [S1]. The metric evaluates the following equality [S1]:
$$ \int_{\Theta} \nabla (f^*(\theta)) d\theta = f^*(\theta_1) - f^*(\theta_0) $$
The final error metric $E$ is the $L_1$ difference between the LHS and RHS [S1]:
$$ E = \left| \int_{\Theta} \nabla f^*(\theta) d\theta - (f^*(\theta_1) - f^*(\theta_0)) \right| $$

**Parameters:**
*   **Filter Kernel $K^*$:** An $(n+2)$-dimensional box filter defined as $K^* = K_{[-1,1]^2} \times K_{[-\tau,\tau]^n}$ [S1].
    *   $K_{[-1,1]^2}$: A 2D box filter in image space smoothing a $3 \times 3$ region centered at the current pixel [S1].
    *   $K_{[-\tau,\tau]^n}$: An $n$-dimensional box filter in parameter space [S1].
*   **Filter Size $\tau$:** Chosen such that the diagonal length of the $n$-dimensional box kernel is $1/10$ that of the line integral length [S1]. This keeps the filter size small to mitigate the curse of dimensionality [S1].

**Numbered Steps:**
1.  **Pre-filtering Setup:** Define the target $(n+2)$-dimensional box filter $K^*$ [S1]. Different gradient estimation methods have internal pre-filtering assumptions [S1]. The kernel $K$ used in the LHS integrand must be adapted for each method so that the combination of the method's internal prefilter and the evaluation kernel results in the same target $K^*$ [S1].
2.  **Estimate RHS:** Compute $(K^* * f)(\theta_1) - (K^* * f)(\theta_0)$ by sampling the $(n+2)$-dimensional box filter $K^*$ around the endpoints $\theta_0$ and $\theta_1$ [S1].
3.  **Estimate LHS:** Compute $\int_{\Theta} \nabla (K^* * f)(\theta) d\theta$ using numerical quadrature, specifically the midpoint rule [S1].
4.  **Compute Error:** Calculate the absolute difference between the estimated LHS and RHS values [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def box_filter_average(f, pixel, theta, tau, n_param, samples_per_dim=10):
    # Uniform sampling over the (n+2)-dimensional box filter K*
    # Image bounds: pixel +/- 1
    # Parameter bounds: theta +/- tau
    total = 0.0
    samples_per_dim_sq = samples_per_dim ** (n_param + 2)
    for _ in range(samples_per_dim_sq):
        img_sample = [pixel[0] + (2.0 * (random.random() - 0.5)),
                      pixel[1] + (2.0 * (random.random() - 0.5))]
        param_sample = [theta[i] + (2.0 * tau * (random.random() - 0.5)) for i in range(n_param)]
        total += f(img_sample, param_sample)
    return total / samples_per_dim_sq

def gradient_theorem_violation_metric(curve_theta, grad_estimator, f_program, image_pixel, n_param, tau):
    # 1. Estimate RHS: (K* * f)(theta_1) - (K* * f)(theta_0)
    rhs_0 = box_filter_average(f_program, image_pixel, curve_theta[0], tau, n_param)
    rhs_1 = box_filter_average(f_program, image_pixel, curve_theta[-1], tau, n_param)
    rhs = rhs_1 - rhs_0
    
    # 2. Estimate LHS: Integral of gradient along curve using midpoint rule
    lhs = 0.0
    for i in range(len(curve_theta) - 1):
        theta_mid = [(curve_theta[i][j] + curve_theta[i+1][j]) / 2.0 for j in range(len(curve_theta[i]))]
        grad = grad_estimator(image_pixel, theta_mid)
        segment = [curve_theta[i+1][j] - curve_theta[i][j] for j in range(len(curve_theta[i]))]
        lhs += sum(g * s for g, s in zip(grad, segment))
        
    # 3. Compute L1 Error
    error = abs(lhs - rhs)
    return error
```
*Note: The `grad_estimator` must already be adapted per the method's internal prefiltering assumptions so that the combined prefiltering matches the target $K^*$ [S1]. The exact adaptation formula is provided in Appendix E of the source [S1].*

**Edge Cases and Pitfalls:**
*   **Curse of Dimensionality:** The metric is always evaluated without random variables (i.e., deterministic parameters) due to computational constraints [S1]. Evaluating the integrals with random variables would require an additional pre-filtering integral along all dimensions of the parameter space, requiring a very large number of samples for accuracy [S1].
*   **Filter Size Selection:** The filter size $\tau$ must be small enough to avoid excessive sampling requirements but large enough to smooth discontinuities [S1]. The guideline is to set the diagonal length of the parameter box kernel to $1/10$ of the line integral length [S1].

## Operating characteristics
*   **Complexity:** Not given in the sources. The metric requires sampling the $(n+2)$-dimensional filter for the RHS and quadrature for the LHS [S1]. The RHS estimation suffers from the curse of dimensionality as $n$ increases [S1].
*   **Performance:** The metric provides a robust measure of gradient accuracy that is less sensitive to the shape of the error distribution than $L_1/L_2$ norms against reference gradients [S1].
*   **Strengths:** Avoids the need to compute a reference gradient analytically, which can be infeasible for complex programs [S1]. It directly tests the fundamental property that gradients should integrate to the function difference [S1].
*   **Limitations:** Computationally expensive for high-dimensional parameter spaces due to the need to sample the $(n+2)$-dimensional filter for the RHS [S1]. Cannot easily incorporate random variables without significant sampling overhead [S1].

## Background
The Gradient Theorem Violation Metric was introduced in the paper "A $\delta$" [S1]. It was developed as an alternative to comparing gradient estimates against analytically derived reference gradients, which requires substantial human effort and may not be feasible for complex shader programs [S1]. The method is used in the evaluation of differentiable volume rendering techniques, specifically to compare against baselines like TEG [Bangaru et al. 2021] and finite difference methods [S1].

## Sources
[S1] A $\delta$, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
