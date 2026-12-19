# Gradient Estimation (Our Grad.)
Also called: Fischer and Ritschel method

## Overview
Gradient Estimation (Our Grad.) computes the first-order gradient of a scalar function by combining Gaussian smoothing with differentiation, enabling the use of stochastic sampling for differentiable volume rendering [S1]. It sets itself apart from naive finite-difference methods by providing an unbiased estimator for the gradient of the smoothed integrand, allowing the differential operator to commute with the integral via convolution [S1].

## How it works
**Inputs and Outputs:**
*   Input: A scalar function $f: \mathbb{R}^n \to \mathbb{R}$, a smoothing kernel $\kappa$ (Gaussian with standard deviation $\sigma$), and a random number generator [G].
*   Output: An estimate of the gradient vector $\nabla f$ at a specific point [S1].

**Data Structures:**
*   The method relies on the Cumulative Distribution Function (CDF) $P_G$ of the positivized and normalized gradient kernel [S1]. No complex data structures are required beyond standard floating-point variables for sampling [G].

**Steps:**
1.  **Define the Operator:** The gradient operator $D_G$ is defined as $\nabla = \partial/\partial\tau_i$ [S1]. The smoothed gradient operator applied to the kernel $\kappa$ is given by:
    $$ D_G \kappa(\tau) = \nabla_i \mathcal{N}(\tau, \sigma) = -\frac{\tau_i}{\sigma^2} \cdot \mathcal{N}(\tau, \sigma) $$
    where $\mathcal{N}(\tau, \sigma)$ is the Gaussian kernel [S1].

2.  **Positivization and Normalization:** To enable inverse transform sampling, the signed derivative of the kernel must be converted into a valid Probability Density Function (PDF) [S1]. This involves positivizing the function and normalizing it to integrate to 1, resulting in the CDF $P_G$ [S1].

3.  **Sampling Strategy:**
    *   **Differentiated Dimension:** For the dimension $\tau_i$ being differentiated, sample using inverse transform sampling via the Smirnov transform on $P_G$ [S1].
    *   **Other Dimensions:** Due to the separability of multi-dimensional Gaussians, sample the remaining dimensions independently from a Gaussian distribution [S1].

4.  **Inverse CDF Calculation:** The inverse CDF $P_G^{-1}(\xi)$ for the gradient sampler is computed as follows, where $\xi$ is a uniform random number in $[0, 1]$ and $\sigma$ is the standard deviation:
    $$
    P_G^{-1}(\xi) =
    \begin{cases}
    -\sqrt{2\sigma^2 \log(2\xi)} & \text{if } \xi \le 0.5 \\
    \sqrt{2\sigma^2 \log(1 - \xi)} & \text{else}
    \end{cases}
    $$
    [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_gradient_dimension(xi, sigma):
    """Samples the dimension being differentiated using inverse transform sampling on the positivized, normalized CDF of the Gaussian gradient kernel [S1]."""
    if xi <= 0.5:
        return -math.sqrt(2 * sigma**2 * math.log(2 * xi))
    else:
        return math.sqrt(2 * sigma**2 * math.log(1 - xi))

def sample_other_dimensions(rng, num_dims, sigma):
    """Samples the remaining dimensions independently from a Gaussian distribution due to separability [S1]."""
    samples = []
    for _ in range(num_dims):
        u1 = rng.uniform(0, 1)
        u2 = rng.uniform(0, 1)
        # Box-Muller transform [G]
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        samples.append(z * sigma)
    return samples

def estimate_gradient(f, point, sigma, rng):
    """Estimates the gradient of f at point using the Fischer and Ritschel method [S1]."""
    n = len(point)
    gradient = [0.0] * n
    for i in range(n):
        xi = rng.uniform(0, 1)
        tau_i = sample_gradient_dimension(xi, sigma)
        other_dims = sample_other_dimensions(rng, n - 1, sigma)
        sample_point = list(point)
        sample_point[i] = point[i] + tau_i
        other_idx = 0
        for j in range(n):
            if j != i:
                sample_point[j] = point[j] + other_dims[other_idx]
                other_idx += 1
        # The gradient estimate aggregates f(sample_point) weighted by the kernel derivative D_G k(tau) = -tau_i / sigma^2 * N(tau, sigma) [S1]
        # The exact unbiased estimator form is not fully detailed in the sources.
        gradient[i] = f(sample_point) * (-tau_i / (sigma**2))
    return gradient
```

**Parameters:**
*   $\sigma$: Standard deviation of the Gaussian kernel. Typical values depend on the scene scale and desired smoothness [G].

**Edge Cases and Pitfalls:**
*   **Precision:** The logarithm in the inverse CDF requires $\xi > 0$ and $\xi < 1$ [G]. Guard against $\xi = 0$ or $\xi = 1$ to avoid `log(0)` [G].
*   **Boundaries:** The method assumes the domain is unbounded or that boundary effects are negligible [G]. If the function $f$ is defined on a bounded domain, sampling near boundaries may require clamping or reflection [G].

## Subtopics

### [Dual-Buffer Gradient Estimator](13586-dual-buffer-gradient-estimator.md)
Computes unbiased gradients by averaging two independent radiance estimates, leveraging uncorrelated samples to cancel bias terms. Choose when unbiasedness is critical and computational cost allows for double the samples.

### [First-Order Correctness Gradient Approximation](20430-first-order-correctness-gradient-approximation.md)
Guarantees absolute first-order correctness for continuous functions and relative correctness for discontinuous functions by averaging the derivative over a local interval. Choose when handling discontinuities or ensuring strict correctness bounds is required.

## Operating characteristics
*   **Time Complexity:** $O(n)$ function evaluations without importance sampling (IS), $O(n)$ with IS, and $O(1)$ with Aggregate IS [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides an unbiased estimator for the gradient of the smoothed integrand [S1].
*   **Limitations:** Requires careful handling of the positivization and normalization steps [S1].
*   **When to use:** When differentiable volume rendering requires accurate gradient estimates for optimization [G].
*   **When not to use:** When computational resources are extremely limited and Aggregate IS is not applicable, or when the function is not smooth enough for the Gaussian smoothing to be effective [G].

## Background
The method originates from the work of Fischer and Ritschel [7], as cited in [S1]. It is part of the broader field of stochastic gradient estimation for differentiable rendering, enabling the use of gradient-based optimization in volume rendering pipelines [S1]. The technique is detailed in "Stochastic Gradient Estimation for Higher-Order Differentiable Rendering" [S1].

## Sources
[S1] Stochastic Gradient Estimation for Higher-Order Differentiable Rendering, https://doi.org/10.1109/iccv51701.2025.02618, fetched 2026-10-29
