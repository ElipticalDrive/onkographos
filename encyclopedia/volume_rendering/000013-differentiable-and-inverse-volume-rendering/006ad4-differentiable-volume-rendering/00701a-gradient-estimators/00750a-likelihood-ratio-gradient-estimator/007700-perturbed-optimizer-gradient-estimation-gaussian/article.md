# Perturbed Optimizer Gradient Estimation (Gaussian)

Also called: Jacobian of perturbed optimizer w.r.t epsilon (Gaussian), Jacobian of perturbed renderers with Gaussian noise, Perturbed Optimizer Sensitivity Estimation w.r.t Smoothing Parameter (Gaussian), Score Function Estimator with Gaussian Perturbation

## Overview
This method estimates the gradient of a perturbed optimizer's output with respect to its parameters $\theta$ and the smoothing parameter $\epsilon$ by applying the likelihood-ratio identity with Gaussian noise [S1, unofficial]. It builds on [Likelihood-Ratio Gradient Estimator](23160-likelihood-ratio-gradient-estimator.md) [S1, unofficial]. It sets itself apart from sibling methods by using a Gaussian smoothing prior to derive closed-form Jacobian expectations for non-smooth optimization steps [S1, unofficial].

## How it works
**Inputs:**
- Parameters $\theta \in \mathbb{R}^d$ [S1, unofficial].
- Smoothing parameter $\epsilon > 0$ [S1, unofficial].
- Optimizer function $y^*(\cdot)$ mapping parameters to an output [S1, unofficial].
- Standard Gaussian noise distribution $\mathcal{N}(0, I_d)$ [S1, unofficial].

**Outputs:**
- Gradient estimate $J_\theta y_\epsilon^*(\theta)$ [S1, unofficial].
- Sensitivity estimate $J_\epsilon y_\epsilon^*(\theta)$ [S1, unofficial].

**Data Structures:**
- $Z \in \mathbb{R}^d$: Sample from $\mathcal{N}(0, I_d)$ [S1, unofficial].
- $\nu(Z)$: Potential function, defined as $\frac{\|Z\|^2}{2}$ for Gaussian noise [S1, unofficial].
- $\nabla \nu(Z)$: Gradient of the potential function, equal to $Z$ [S1, unofficial].

**Steps:**
1. Sample $Z \sim \mathcal{N}(0, I_d)$ [S1, unofficial].
2. Compute perturbed parameter $\theta' = \theta + \epsilon Z$ [S1, unofficial].
3. Evaluate optimizer at perturbed and original parameters: $y_{pert} = y^*(\theta')$ and $y_{orig} = y^*(\theta)$ [S1, unofficial].
4. Compute difference $\Delta y = y_{pert} - y_{orig}$ [S1, unofficial].
5. Estimate gradient w.r.t. $\theta$ using $\Delta y$ and $Z$ [S1, unofficial].
6. Estimate sensitivity w.r.t. $\epsilon$ using $\Delta y$ and $\|Z\|^2$ [S1, unofficial].

**Formulas:**
The gradient of the expected output with respect to parameters $\theta$ is:
$$ J_\theta y_\epsilon^*(\theta) = \mathbb{E}_Z \left[ (y^*(\theta + \epsilon Z) - y^*(\theta)) \nabla \nu(Z)^\top \frac{1}{\epsilon} \right] $$
For standard Gaussian noise, $\nu(Z) = \frac{\|Z\|^2}{2}$, so $\nabla \nu(Z) = Z$ [S1, unofficial]. The baseline term $\mathbb{E}_Z [y^*(\theta) \nabla \nu(Z)^\top]$ vanishes because $Z$ is centered ($\mathbb{E}[Z]=0$) [S1, unofficial].

The sensitivity of the perturbed optimizer with respect to the smoothing parameter $\epsilon$ is:
$$ J_\epsilon y_\epsilon^*(\theta) = \mathbb{E}_Z \left[ (y^*(\theta + \epsilon Z) - y^*(\theta)) \frac{\nabla \nu(Z)^\top Z - 1}{\epsilon} \right] $$
For Gaussian noise, $\nabla \nu(Z)^\top Z = \|Z\|^2$ [S1, unofficial]. The baseline term $\mathbb{E}_Z \left[ y^*(\theta) \frac{\|Z\|^2 - 1}{\epsilon} \right]$ vanishes because $\mathbb{E}[\|Z\|^2 - 1] = 0$ for standard Gaussian noise [S1, unofficial].

**Parameters:**
- $\epsilon$: Smoothing parameter. Typical values not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- If $\epsilon$ is too small, the difference $y^*(\theta + \epsilon Z) - y^*(\theta)$ may be dominated by numerical noise [G].
- If $\epsilon$ is too large, the finite-difference approximation becomes biased [G].
- The derivation assumes the validity of the change of variable and differentiation under the integral sign [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def perturbed_optimizer_gradient_gaussian(y_star, theta, epsilon, num_samples=1):
    """
    Estimates gradient w.r.t. theta and sensitivity w.r.t. epsilon using Gaussian perturbation.
    
    Args:
        y_star: Function mapping theta to scalar or vector output.
        theta: Parameters, shape (d,).
        epsilon: Smoothing parameter, scalar > 0.
        num_samples: Number of Monte Carlo samples.
        
    Returns:
        grad_theta: Gradient w.r.t. theta.
        grad_epsilon: Sensitivity w.r.t. epsilon.
    """
    d = theta.shape[0]
    y_base = y_star(theta)
    is_scalar = y_base.ndim == 0 if hasattr(y_base, 'ndim') else np.isscalar(y_base)
    
    if is_scalar:
        grad_theta = np.zeros(d)
        grad_epsilon = 0.0
    else:
        grad_theta = np.zeros((y_base.shape[0], d))
        grad_epsilon = np.zeros_like(y_base)
        
    for _ in range(num_samples):
        Z = np.random.normal(size=d)
        theta_pert = theta + epsilon * Z
        y_pert = y_star(theta_pert)
        diff = y_pert - y_base
        
        # J_theta = (1/epsilon) * diff * Z^T
        grad_theta += np.outer(diff, Z) / epsilon
        
        # J_epsilon = (1/epsilon) * diff * (||Z||^2 - 1)
        grad_epsilon += diff * (np.dot(Z, Z) - 1) / epsilon
        
    return grad_theta / num_samples, grad_epsilon / num_samples
```

## Subtopics

### [Perturbed Optimizer Gradient Estimation (Cauchy)](23621-perturbed-optimizer-gradient-estimation-cauchy.md)
Estimates the gradient w.r.t. $\theta$ by drawing noise from a Cauchy distribution. Differs from the Gaussian variant by using a heavy-tailed prior to derive closed-form Jacobian expectations. Choose when heavy-tailed noise better captures optimizer landscape irregularities [G]. Link: [Perturbed Optimizer Gradient Estimation (Cauchy)](23621-perturbed-optimizer-gradient-estimation-cauchy.md).

### [Perturbed Differentiable Renderer](23624-perturbed-differentiable-renderer.md)
Formulates non-smooth rasterization and aggregation steps as optimization problems and applies random perturbations to input arguments to smooth selection functions. Differs from the Gaussian variant by smoothing rendering primitives directly rather than perturbing optimizer parameters. Choose when differentiating non-smooth rendering operations directly [G]. Link: [Perturbed Differentiable Renderer](23624-perturbed-differentiable-renderer.md).

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Measured Performance:** Not given in the sources [G].
- **Strengths:** Provides an unbiased gradient estimate under the likelihood-ratio identity [S1, unofficial]. Handles non-differentiable optimizers [G].
- **Limitations:** Variance depends heavily on $\epsilon$ selection [G]. Requires multiple samples for stable estimates [G].
- **When to use:** When $y^*$ is non-differentiable or analytical gradients are unavailable [G].
- **When not to use:** When $y^*$ is differentiable and efficient analytical gradients exist [G].

## Background
The method is derived in "Differentiable Rendering with Perturbed Optimizers" [S1, unofficial]. It applies the likelihood-ratio gradient estimator to perturbed optimizers using Gaussian noise for smoothing [S1, unofficial]. The derivation proceeds via change of variables, differentiation under the integral sign, and exploitation of Gaussian moment properties [S1, unofficial].

## Sources
[S1] Differentiable Rendering with Perturbed Optimizers, https://core.ac.uk/works/403056225, fetched 2026-10-29 (unofficial)
