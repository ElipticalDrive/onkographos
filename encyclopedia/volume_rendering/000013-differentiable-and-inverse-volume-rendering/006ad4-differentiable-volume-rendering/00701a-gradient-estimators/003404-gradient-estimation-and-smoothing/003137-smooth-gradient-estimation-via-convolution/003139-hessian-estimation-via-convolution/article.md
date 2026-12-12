# Hessian Estimation via Convolution

Also called: Hessian Estimation (Our Hess.), Second-order derivative estimation using the Hessian operator

## Overview
Hessian Estimation via Convolution computes the second-order spatial derivatives of a scalar volume field by convolving the field with a kernel that combines Gaussian smoothing and the Hessian differential operator [S1]. It maps a scalar function in $n$ dimensions to an $n \times n$ Hessian field [S1].

## How it works
**Inputs:**
- Scalar volume function $f(\tau)$ with $\tau \in \mathbb{R}^n$ [S1].
- Smoothing parameter $\sigma$ [S1].
- Dimension $n$ [S1].

**Outputs:**
- Hessian field $H(\tau)$, an $n \times n$ symmetric matrix where $H_{ij} = \frac{\partial^2 f}{\partial \tau_i \partial \tau_j}$ [S1].

**Data Structures:**
- **Pre-sorted Inverse Indices:** For diagonal elements, a lookup table mapping quantized CDF values to sample positions $\tau_i$ in the range $[-10\sigma, 10\sigma]$ for $O(1)$ retrieval [S1].
- **Symmetry Cache:** Since $H_{ij} = H_{ji}$, only the upper triangular part (including diagonal) needs to be computed or stored [S1].

**Method Steps:**

1.  **Define the Hessian Kernel:**
    The combined smoothing and differentiation kernel $D^H \kappa_{i,j}(\tau)$ is defined as [S1]:
    $$
    D^H \kappa_{i,j}(\tau) =
    \begin{cases}
    \left( -\frac{\tau_i^2}{\sigma^2} + \frac{1}{\sigma^2} \right) \cdot \mathcal{N}(\tau, \sigma) & \text{if } i = j \\
    \frac{\tau_i \tau_j}{\sigma^4} \cdot \mathcal{N}(\tau, \sigma) & \text{if } i \neq j
    \end{cases}
    $$
    where $\mathcal{N}(\tau, \sigma)$ is the multivariate Gaussian PDF [S1].

2.  **Diagonal Element Estimation ($i=j$):**
    The diagonal elements $H_{ii}$ correspond to the second partial derivative $\frac{\partial^2 f}{\partial \tau_i^2}$ [S1].
    - Construct the Cumulative Distribution Function (CDF) $P^H_{ii}(u)$ for the 1D marginal of the diagonal kernel [S1]:
      $$
      P^H_{ii}(u) =
      \begin{cases}
      \frac{1}{4\sigma} u \exp\left(-\frac{u^2}{2\sigma^2}\right) & \text{if } u < -\sigma \\
      0.5 + \frac{1}{4\sigma} u \exp\left(-\frac{u^2}{2\sigma^2}\right) & \text{if } u \in [-\sigma, \sigma] \\
      1 - \frac{1}{4\sigma} u \exp\left(-\frac{u^2}{2\sigma^2}\right) & \text{if } u > \sigma
      \end{cases}
      $$
    - This equation is transcendental and has no closed-form inverse [S1].
    - **Implementation:** Tabulate $P^H_{ii}$ values on a grid over $[-10\sigma, 10\sigma]$. Store pre-sorted inverse indices to allow $O(1)$ lookup of the sample position $\tau_i$ given a uniform random number [S1].
    - Sample $\tau_i$ using the inverse CDF method [S1]. Sample all other dimensions $\tau_{k \neq i}$ from the standard Gaussian $\mathcal{N}(0, \sigma)$ [S1].
    - Evaluate the kernel weight $w = D^H \kappa_{i,i}(\tau)$ and the function value $f(\tau)$ [S1].
    - Accumulate the estimate: $H_{ii} \approx \frac{1}{N} \sum \frac{f(\tau) \cdot w}{p(\tau)}$, where $p(\tau)$ is the sampling probability density [S1].

3.  **Off-Diagonal Element Estimation ($i \neq j$):**
    The off-diagonal elements $H_{ij}$ correspond to the mixed partial derivative $\frac{\partial^2 f}{\partial \tau_i \partial \tau_j}$ [S1].
    - The kernel factorizes into the product of two first-order gradient kernels [S1].
    - Sample $\tau_i$ and $\tau_j$ independently using the gradient sampling method [S1].
    - Sample all other dimensions $\tau_{k \neq i,j}$ from $\mathcal{N}(0, \sigma)$ [S1].
    - Evaluate the kernel weight as the product of the individual gradient kernel components [S1].
    - Accumulate the estimate similarly to the diagonal case [S1].

4.  **Symmetry Exploitation:**
    - Since the Hessian is symmetric ($H_{ij} = H_{ji}$), compute only for $i \le j$ [S1]. When estimating $H_{ji}$, reuse the sample and weight from $H_{ij}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_hessian(evaluate_volume, sigma, n, num_samples):
    hessian = np.zeros((n, n))
    # Precompute CDF table for diagonal sampling
    u_range = np.linspace(-10 * sigma, 10 * sigma, 1000)
    cdf_values = np.where(u_range < -sigma,
                          (1 / (4 * sigma)) * u_range * np.exp(-u_range**2 / (2 * sigma**2)),
                          np.where(u_range <= sigma,
                                   0.5 + (1 / (4 * sigma)) * u_range * np.exp(-u_range**2 / (2 * sigma**2)),
                                   1 - (1 / (4 * sigma)) * u_range * np.exp(-u_range**2 / (2 * sigma**2))))
    inverse_indices = u_range  # Pre-sorted for O(1) lookup

    for i in range(n):
        for j in range(i, n):
            if i == j:
                est = 0.0
                for _ in range(num_samples):
                    u_rand = np.random.uniform()
                    idx = np.searchsorted(cdf_values, u_rand, side='left')
                    idx = np.clip(idx, 0, len(inverse_indices) - 1)
                    tau_i = inverse_indices[idx]
                    # Sample other dimensions from standard Gaussian
                    tau_other = np.random.normal(0, sigma, size=n - 1)
                    tau = np.zeros(n)
                    tau[i] = tau_i
                    other_dims = [k for k in range(n) if k != i]
                    for k, dim in enumerate(other_dims):
                        tau[dim] = tau_other[k]
                    # Kernel weight
                    norm_factor = (1.0 / (np.sqrt(2 * np.pi) * sigma)) ** n
                    gaussian_pdf = norm_factor * np.exp(-0.5 * np.sum(tau**2) / sigma**2)
                    kernel_weight = (-tau_i**2 / sigma**2 + 1.0 / sigma**2) * gaussian_pdf
                    f_val = evaluate_volume(tau)
                    # Sampling PDF for tau_i is the derivative of the CDF
                    p_tau_i = np.abs(-tau_i**2 / sigma**2 + 1.0 / sigma**2) * (1.0 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-tau_i**2 / (2 * sigma**2))
                    p_tau_other = (1.0 / (np.sqrt(2 * np.pi) * sigma)) ** (n - 1) * np.exp(-0.5 * np.sum(tau_other**2) / sigma**2)
                    p_tau = p_tau_i * p_tau_other
                    est += f_val * kernel_weight / p_tau
                hessian[i, j] = est / num_samples
            else:
                est = 0.0
                for _ in range(num_samples):
                    # Sample tau_i and tau_j from gradient distribution
                    # Gradient PDF: p(t) = |t|/sigma^2 * N(t, sigma) / Z_grad
                    # Z_grad = sqrt(2/pi) [G]
                    def sample_grad():
                        while True:
                            t = np.random.normal(0, sigma)
                            u = np.random.uniform()
                            # Rejection sampling for |t|*exp(-t^2/2)
                            if u <= np.abs(t) / (sigma * np.sqrt(2 * np.pi)):
                                return t
                    tau_i = sample_grad()
                    tau_j = sample_grad()
                    tau_other = np.random.normal(0, sigma, size=n - 2)
                    tau = np.zeros(n)
                    tau[i] = tau_i
                    tau[j] = tau_j
                    other_dims = [k for k in range(n) if k != i and k != j]
                    for k, dim in enumerate(other_dims):
                        tau[dim] = tau_other[k]
                    # Kernel weight
                    norm_factor = (1.0 / (np.sqrt(2 * np.pi) * sigma)) ** n
                    gaussian_pdf = norm_factor * np.exp(-0.5 * np.sum(tau**2) / sigma**2)
                    kernel_weight = (tau_i * tau_j / sigma**4) * gaussian_pdf
                    f_val = evaluate_volume(tau)
                    # Sampling PDF for gradient dimensions
                    p_grad = np.abs(tau_i) / (sigma**2 * np.sqrt(2 / np.pi)) * (1.0 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-tau_i**2 / (2 * sigma**2))
                    p_tau_other = (1.0 / (np.sqrt(2 * np.pi) * sigma)) ** (n - 2) * np.exp(-0.5 * np.sum(tau_other**2) / sigma**2)
                    p_tau = p_grad * p_grad * p_tau_other
                    est += f_val * kernel_weight / p_tau
                hessian[i, j] = est / num_samples
            hessian[j, i] = hessian[i, j]
    return hessian
```

**Parameters:**
- $\sigma$: Smoothing bandwidth. Typical values depend on the scale of features in the volume [G].
- `num_samples`: Number of Monte Carlo samples per element [G].

**Edge Cases and Pitfalls:**
- **Transcendental CDF:** The inverse CDF for diagonal elements cannot be solved analytically. Numerical tabulation is required [S1].
- **Precision:** Not given in the sources.
- **Boundary Conditions:** Not given in the sources.

## Subtopics

### [Aggregate Importance Sampling](6471-aggregate-importance-sampling.md)
A sampling strategy to reduce function evaluations by importance-sampling the average of the convolution kernels across all dimensions or elements, rather than each individually. It addresses the high computational cost of non-aggregate importance sampling, which requires $O(n)$ or $O(n^2)$ evaluations for an $n$-dimensional output, by sampling from a mixture distribution representing the average of all convolution kernels. Unlike non-aggregate methods that optimize each dimension individually, AIS performs a single function evaluation per iteration, trading a slight increase in variance for a linear reduction in computational complexity.

### [Second Directional Derivative](11718-second-directional-derivative.md)
The second directional derivative is a scalar attribute used in volume rendering to distinguish sharp edges from overlapping volumetric regions where gradient magnitude alone is insufficient. It measures the curvature of the intensity function along the gradient direction, providing more precise edge characterization than the Laplacian approximation.

### [Edge location estimation via second-order derivative](15889-edge-location-estimation-via-second-order-derivative.md)
This method estimates the location of a step edge in continuous unsampled data by locating the zero-crossing of the second-order derivative of the signal. It relies on the principle that the first derivative of a step response equals the point-spread function of the acquisition apparatus, whose maximum corresponds to the edge location. Unlike value-based midpoint methods, it requires a reconstruction filter with a continuous second-order derivative, making it unreliable for standard low-order interpolation schemes applied to sampled data.

### [Separable Hessian and Gradient Computation](16357-separable-hessian-and-gradient-computation.md)
This method computes the gradient vector and Hessian matrix of a scalar volume by decomposing the 3D Gaussian derivative convolution into a sequence of three 1D convolutions, exploiting the separability of the Gaussian kernel. It sets itself apart from direct 3D convolution by reducing computational complexity from $O(k^3)$ to $O(3k)$ per voxel, and further optimizes performance by caching intermediate convolution results to minimize the total number of 1D passes required.

## Operating characteristics
- **Time Complexity:** $O(n^2)$ function evaluations without Importance Sampling (IS), $O(n^2)$ with IS, and $O(1)$ with Aggregate IS [S1].
- **Memory Complexity:** $O(n^2)$ to store the Hessian matrix. The CDF table requires $O(k)$ space where $k$ is the number of tabulation points [S1].
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
The method originates from the work of Fischer and Ritschel, who introduced smooth differentiation by convolution for gradient estimation [S1]. The Hessian extension was detailed in "Stochastic Gradient Estimation for Higher-Order Differentiable Rendering" [S1]. It builds on the principle that differentiation and convolution commute under certain conditions, allowing the differential operator to be moved inside the integral [S1].

## Sources
[S1] Stochastic Gradient Estimation for Higher-Order Differentiable Rendering, https://doi.org/10.1109/iccv51701.2025.02618, fetched 2026-10-29
