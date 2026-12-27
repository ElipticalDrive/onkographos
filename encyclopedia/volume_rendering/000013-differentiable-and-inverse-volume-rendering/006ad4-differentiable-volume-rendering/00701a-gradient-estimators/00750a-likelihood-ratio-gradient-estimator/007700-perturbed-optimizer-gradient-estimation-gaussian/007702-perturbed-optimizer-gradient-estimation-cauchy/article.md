# Perturbed Optimizer Gradient Estimation (Cauchy)

Also called: Jacobian of perturbed renderers with Cauchy noise

## Overview
This method estimates the gradient of a perturbed optimizer's output with respect to its parameters $\theta$ by drawing noise from a Cauchy distribution [S1, unofficial]. It builds on [Perturbed Optimizer Gradient Estimation (Gaussian)](23617-perturbed-optimizer-gradient-estimation-gaussian.md) and differs from the [Perturbed Differentiable Renderer](23624-perturbed-differentiable-renderer.md) by using a heavy-tailed Cauchy prior to derive closed-form Jacobian expectations [S1, unofficial].

## How it works
**Inputs:**
*   $\theta$: The optimization parameters [S1, unofficial].
*   $\epsilon$: The smoothing parameter (scalar) [S1, unofficial].
*   $y^*(\cdot)$: The unperturbed function mapping parameters to an output [S1, unofficial].
*   $Z$: A random noise vector drawn from a standard Cauchy distribution [S1, unofficial].

**Outputs:**
*   An unbiased Monte Carlo estimate of the Jacobian $J_\theta y_\epsilon^*(\theta)$ [S1, unofficial].

**Data Structures:**
*   $Z$: A vector of independent samples from a 1D Cauchy distribution. In implementation, these are typically generated via $Z_i = \tan(\pi(U_i - 0.5))$ where $U_i \sim \text{Uniform}(0, 1)$ [G].

**Steps:**
1.  Sample $N$ independent noise vectors $Z^{(1)}, \dots, Z^{(N)}$ from the Cauchy distribution [S1, unofficial].
2.  For each sample $k$:
    a. Evaluate the unperturbed function at the perturbed parameters: $y_{\text{pert}} = y^*(\theta + \epsilon Z^{(k)})$ [S1, unofficial].
    b. Evaluate the baseline: $y_{\text{base}} = y^*(\theta)$ [S1, unofficial].
    c. Compute the potential function gradient: $\nabla \nu(Z^{(k)}) = \frac{2Z^{(k)}}{1 + \|Z^{(k)}\|^2}$ [S1, unofficial].
    d. Compute the gradient contribution: $g_k = (y_{\text{pert}} - y_{\text{base}}) \left( \nabla \nu(Z^{(k)})^\top \frac{1}{\epsilon} \right)$ [S1, unofficial].
3.  Average the contributions to estimate the expectation: $\hat{J}_\theta y_\epsilon^*(\theta) = \frac{1}{N} \sum_{k=1}^N g_k$ [G].

**Formulas:**
The gradient of the expected output with respect to parameters $\theta$ is estimated as [S1, unofficial]:
$$ J_\theta y_\epsilon^*(\theta) = \mathbb{E}_Z \left[ (y^*(\theta + \epsilon Z) - y^*(\theta)) \nabla \nu(Z)^\top \frac{1}{\epsilon} \right] $$
where $Z$ follows a Cauchy distribution and the potential function is $\nu(Z) = \ln(1 + \|Z\|^2)$ [S1, unofficial].

**Parameters:**
*   $\epsilon$: Smoothing parameter. Not given in the sources.
*   $N$: Number of Monte Carlo samples. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Baseline Zero:** The term $\mathbb{E}_Z [y^*(\theta) \nabla \nu(Z)^\top]$ is exactly zero due to the symmetry of the Cauchy distribution and the odd nature of the gradient term $\frac{2Z}{1+\|Z\|^2}$ [S1, unofficial]. This allows the simplified form $(y^*(\theta + \epsilon Z) - y^*(\theta))$ instead of $y^*(\theta + \epsilon Z)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def cauchy_sample(n_samples, dim):
    u = np.random.uniform(0, 1, size=(n_samples, dim))
    z = np.tan(np.pi * (u - 0.5))
    return z

def compute_cauchy_gradient_estimate(y_star, theta, epsilon, n_samples):
    Z = cauchy_sample(n_samples, len(theta))
    y_base = y_star(theta)
    grad_accum = 0.0
    for k in range(n_samples):
        z_k = Z[k]
        theta_perturbed = theta + epsilon * z_k
        y_perturbed = y_star(theta_perturbed)
        diff = y_perturbed - y_base
        z_norm_sq = np.dot(z_k, z_k)
        grad_nu = 2.0 * z_k / (1.0 + z_norm_sq)
        contribution = diff * np.dot(grad_nu) / epsilon
        grad_accum += contribution
    grad_estimate = grad_accum / n_samples
    return grad_estimate
```

## Subtopics

### Perturbed Optimizer Sensitivity Estimation w.r.t Smoothing Parameter (Cauchy)
This variant estimates the sensitivity of the perturbed optimizer's output with respect to the smoothing parameter $\epsilon$ itself, rather than the model parameters $\theta$ [S1, unofficial]. It uses the same Cauchy noise distribution [S1, unofficial]. The formula is [S1, unofficial]:
$$ J_\epsilon y_\epsilon^*(\theta) = \mathbb{E}_Z \left[ (y^*(\theta + \epsilon Z) - y^*(\theta)) \frac{\nabla \nu(Z)^\top Z - 1}{\epsilon} \right] $$
where $\nabla \nu(Z)^\top Z = \frac{2\|Z\|^2}{1+\|Z\|^2}$ [S1, unofficial]. The baseline term $\mathbb{E}_Z [y^*(\theta) \frac{\nabla \nu(Z)^\top Z - 1}{\epsilon}]$ is zero, proven via integration by parts [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot T_{\text{eval}})$, where $N$ is the number of samples and $T_{\text{eval}}$ is the cost of one function evaluation [G].
*   **Memory Complexity:** $O(N \cdot D)$ for storing noise samples, where $D$ is the dimension of $\theta$. $O(1)$ additional memory if samples are processed sequentially [G].
*   **Variance:** The source discusses using control variates to reduce the variance of Monte-Carlo estimators for sensitivity calculations [S1, unofficial].
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
This method is derived from the theory of perturbed optimizers [S1, unofficial]. It is presented in the context of adaptive smoothing and variance reduction for differentiable renderers [S1, unofficial]. The specific formulation for Cauchy noise is detailed in Proposition 6 and Proposition 7 of the source [S1, unofficial].

## Sources
[S1] Differentiable Rendering with Perturbed Optimizers, https://core.ac.uk/works/403056225, fetched 2026-10-29 (unofficial)
