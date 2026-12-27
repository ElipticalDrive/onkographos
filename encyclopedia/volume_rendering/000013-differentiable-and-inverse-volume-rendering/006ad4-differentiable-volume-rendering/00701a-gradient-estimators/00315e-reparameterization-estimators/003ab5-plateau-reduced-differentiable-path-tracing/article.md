# Plateau-Reduced Differentiable Path Tracing

Also called: PR-DPT, Differentiable Path Tracing with Derivative-Kernel (Our∂κP), Convolutional Gradient Estimation, Our∂κP

## Overview
Plateau-Reduced Differentiable Path Tracing (PR-DPT) is an inverse rendering technique that alleviates optimization plateaus—regions of zero gradient caused by visibility discontinuities—by convolving the rendering equation with a smoothing kernel over the parameter space [S1]. Unlike standard differentiable path tracers that require complex gradient tapes or special integrators for visibility, PR-DPT estimates gradients by sampling the non-differentiable renderer at perturbed parameters and weighting the results by the derivative of the kernel [S1]. This approach allows gradient-based optimizers to converge on problems with intricate light transport, such as caustics, where traditional methods fail [S1].

## How it works
The method operates by estimating the gradient of a smoothed objective function $Q(\theta)$, which is the convolution of the original rendering equation $P(\theta)$ with a kernel $\kappa$ [S1].

### Inputs and Outputs
- **Inputs**:
  - $\theta$: Current scene parameters (normalized to $[0, 1]$ where possible) [S1].
  - $P(\cdot)$: A forward path tracing renderer (black-box or differentiable) [S1].
  - $\sigma$: Current bandwidth of the smoothing kernel [S1].
  - $N$: Number of perturbation samples. The loop runs for $N/2$ iterations to generate $N$ samples via antithetic pairs [S1].
- **Outputs**:
  - $\nabla_\theta Q$: Estimated gradient of the smoothed objective with respect to $\theta$ [S1].

### Data Structures
- **Parameter Offset $\tau$**: A scalar or vector representing the perturbation from $\theta$, sampled proportional to $|\frac{\partial \kappa}{\partial \theta}|$ [S1].
- **Random Number $\xi$**: Uniformly distributed in $(0, 1)$ used for inverse CDF sampling [S1].

### Formulas
The plateau-reduced rendering equation is defined as [S1]:
$$ Q(\theta) = \int_{\Theta} \int_{\Omega} \kappa(\tau) f(x, \theta - \tau) \, dx \, d\tau $$
where $f(x, \theta)$ is the scene function, $x \in \Omega$ are light paths, $\theta \in \Theta$ are scene parameters, and $\tau$ is a parameter offset [S1].

The Monte Carlo estimator for $Q(\theta)$ is [S1]:
$$ \hat{Q} \approx \frac{1}{N} \sum_{i=1}^{N} \kappa(\tau_i) f(x_i, \theta - \tau_i) $$

For the gradient, two cases exist. If the renderer is differentiable, the gradient is [S1]:
$$ \frac{\partial Q}{\partial \theta} = \frac{1}{N} \sum_{i=1}^{N} \kappa(\tau_i) \frac{\partial P}{\partial \theta}(\theta - \tau_i) $$

If the renderer is **not** differentiable (the primary use case for efficiency), the gradient is estimated using the derivative of the kernel [S1]:
$$ \frac{\partial Q}{\partial \theta} \approx \frac{1}{N} \sum_{i=1}^{N} \frac{\partial \kappa}{\partial \theta}(\tau_i) P(\theta - \tau_i) $$

The Gaussian kernel $\kappa(\tau)$ and its derivative are [S1]:
$$ \kappa(\tau) = \frac{1}{\sigma \sqrt{2\pi}} \exp\left(\frac{-\tau^2}{2\sigma^2}\right) $$
$$ \frac{\partial \kappa}{\partial \theta}(\tau) = \sqrt{\frac{2}{\sigma^2 \pi}} \frac{-\tau}{\sigma^2} \exp\left(\frac{-\tau^2}{2\sigma^2}\right) $$

### Parameters
- **$\kappa(\tau)$**: Symmetric monotonous decreasing function. A Gaussian is used by default [S1].
- **$\sigma$**: Standard deviation of the blur kernel.
  - **$\sigma_0$**: Initial spread. Typical default: $0.5$ (roughly 50% of the domain) [S1].
  - **$\sigma_m$**: Minimum value to avoid numerical instability. Set to $0.01$ [S1].
- **$N$**: Number of perturbations. Typical values: $2, 4, 8, 16, 32$. $N=2$ is often sufficient [S1].
- **spp**: Samples per pixel for the underlying path tracer. Set so rendering noise is less than the optimization signal [S1]. Kept constant across methods [S1].
- **LR**: Optimizer learning rate (e.g., Adam). Values vary by task ($0.125$ to $0.800$) [S1].

### Algorithm Steps
1. **Initialize** $\sigma = \sigma_0$ [S1].
2. **Loop** for optimization iterations $t$:
   a. **Anneal $\sigma$**: Warm-start the $\sigma$ annealing schedule after approximately 50% of the total optimization iterations have completed [S1]. Decay $\sigma$ linearly from $\sigma_0$ to $\sigma_m$:
      $$ \sigma_{t+1} = \sigma_0 - t(\sigma_0 - \sigma_m) $$
      [S1]
   b. **Initialize Gradient Accumulator**: $G \leftarrow 0$ [S1].
   c. **Sample Loop**: Iterate $i$ from $1$ to $N/2$:
      i. Generate $\xi \sim U(0, 1)$ [S1].
      ii. Compute magnitude of offset: $\tau_{\text{mag}} = \sqrt{-2\sigma^2 \log(\xi)}$ [S1].
      iii. Set $\tau = \tau_{\text{mag}}$. Antithetic sampling generates the pair $\tau$ and $-\tau$ to achieve zero-variance estimation for the point-symmetric function [S1].
      iv. **Evaluate**: For the non-differentiable case, evaluate $P(\theta + \tau)$ and $P(\theta - \tau)$ using the forward path tracer [S1]. (For the differentiable case, evaluate $\frac{\partial P}{\partial \theta}(\theta - \tau)$ and weight by $\kappa(\tau)$) [S1].
      v. **Accumulate**: $G \leftarrow G + P(\theta + \tau) - P(\theta - \tau)$ [S1].
   d. **Finalize Gradient**: $\nabla_\theta Q \leftarrow \frac{1}{N} \sum_{i=1}^{N/2} (P(\theta + \tau_i) - P(\theta - \tau_i))$ [S1].
   e. **Update Parameters**: Use $\nabla_\theta Q$ to update $\theta$ via an optimizer (e.g., Adam) [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def estimate_gradient(P, theta, sigma, N):
    """
    Estimates the gradient of the plateau-reduced objective using the derivative-kernel method.
    P: Forward renderer function P(theta)
    theta: Current parameters
    sigma: Current bandwidth
    N: Total number of samples (must be even)
    """
    G = 0.0
    # Loop N/2 times to generate N samples via antithetic pairs
    for _ in range(N // 2):
        # Sample from distribution proportional to |dK/dtheta| using inverse CDF
        xi = random.uniform(0, 1)
        tau_mag = math.sqrt(-2 * sigma**2 * math.log(xi))
        
        # Antithetic sampling: generate tau and -tau
        tau = tau_mag 
        
        # Evaluate renderer at perturbed parameters
        val_plus = P(theta + tau)
        val_minus = P(theta - tau)
        
        # Accumulate difference (equivalent to summing dK/dtheta * P due to symmetry and normalization)
        G = G + (val_plus - val_minus)
        
    return G / N
```

### Edge Cases and Pitfalls
- **$\sigma_0$ too small**: If $\sigma_0 < 0.2$, optimization fails to converge [S1]. As $\sigma_0 \to 0$, the method approaches rigid optimization, and the loss landscape is not smoothed, causing stagnation [S1].
- **$\sigma_0$ too large**: If $\sigma_0 \to 1$, perturbations may fall outside the view frustum [S1]. With small $N$ (e.g., $N=2$), this produces noisy gradients leading to divergence [S1]. Alleviated by enlarging the camera FOV (e.g., from $40^\circ$ to $60^\circ$) [S1].
- **High Dimensions**: Variance increases with parameter dimensionality [S1]. Mitigated by increasing $N$ [S1].
- **Normalization**: Parameter spaces should be normalized to $[0, 1]$ where possible (e.g., rotation parameters) before applying perturbations [S1].

## Subtopics

### Reparameterized Volume Sampling
Uses change of variables to map parameter-independent random variables to the integration domain [G]. Chooses this when differentiability through visibility is required via Jacobian determinants [3309-reparameterized-volume-sampling.md].

### Reparameterized Monte Carlo Volume Rendering
Similar to above but specific to volume rendering integrals [G]. Chooses this for volumetric media where path lengths are reparameterized [4798-reparameterized-monte-carlo-volume-rendering.md].

### Differential path integral estimator with MIS and NEE
Combines reparameterization with Multiple Importance Sampling and Next Event Estimation [G]. Chooses this when variance reduction via MIS is critical [6332-differential-path-integral-estimator-with-mis-and-nee.md].

### Reparametrized Integral Gradients
Uses integral gradients as a baseline for attribution [G]. Chooses this for interpretability rather than optimization speed [6785-reparametrized-integral-gradients.md].

### Reparameterization
The general family of methods using change of variables [G]. Chooses this as the foundational theory for differentiable rendering [11557-reparameterization.md].

### Control Variates for Gradient Variance Reduction
Uses auxiliary variables to reduce variance [G]. Chooses this when a good control variate is available to stabilize high-variance gradients [14988-control-variates-for-gradient-variance-reduction.md].

## Operating characteristics
- **Time Complexity**: Runtime scales linearly with $N$ [S1]. The bulk of time is spent evaluating $f$ (rendering) [S1]. Sampling and gradient computation overhead is negligible [S1].
- **Memory Complexity**: Low. Unlike adjoint path formulation or path replay backpropagation, it does not require creating a gradient tape or compute graph [S1].
- **Measured Performance**: On average 8x faster than differentiable rendering with Mitsuba (Our∂κP) [S1]. At $N \approx 16$, runtime equals Mitsuba's constant baseline (which uses re-parametrization/adjoint methods for 1 sample) [S1].
- **Scaling**: Convergence improves with $N$ up to $\sim 10$, then stagnates. Final parameter MSE decreases slightly ($9.5 \times 10^{-5}$ for $N=2$ vs $4.7 \times 10^{-6}$ for $N=16$), but no visible rendering improvement occurs due to the small error scale [S1].
- **Strengths**:
  - Resolves optimization plateaus in non-smooth loss landscapes [S1].
  - Compatible with black-box renderers (no internal gradients needed) [S1].
  - Works with intricate light transport (caustics, global illumination) where other differentiable renderers fail [S1].
  - Compatible with alternative differentiable path tracers like Redner, though it outperforms them in speed [S1].
- **Limitations**:
  - Variance increases with higher dimensions [S1].
  - Requires careful tuning of $\sigma_0$ and FOV to avoid divergence [S1].
  - Not suitable for rigid optimization where $\sigma \to 0$ [S1].
- **When to use**: Inverse rendering tasks with discontinuous visibility (shadows, occlusions, caustics) where standard differentiable renderers diverge or are too slow [S1].
- **When not to use**: Not given in the sources.

## Background
Plateau-Reduced Differentiable Path Tracing was introduced by M. Fischer et al. in 2023 [S1]. The method addresses the issue of optimization plateaus in inverse rendering, where standard differentiable renderers suffer from zero gradients due to visibility changes [S1]. It builds on the principles of reparameterization estimators but introduces a convolutional smoothing kernel over the parameter space to ensure continuous influence of parameters on the pixel integral in expectation [S1]. The method is implemented in the open-source repository `github.com/mfischerucl/prdpt` [S1].

## Sources
[S1] Plateau-Reduced Differentiable Path Tracing, https://doi.org/10.1109/cvpr52729.2023.00417, fetched 2026-10-26
