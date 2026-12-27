# Closed-form Tracking

Also called: Analytical Free-Path Sampling, Inverse Transform Sampling for Free Paths

## Overview
Closed-form Tracking is a method for sampling free paths in simple volumes (constant, polynomial, or exponentially varying extinction) using inverse transform sampling [S1]. It provides an analytical or semi-analytical solution for the distance to the next collision by directly inverting the transmittance-based cumulative distribution function [S1].

## How it works
**Inputs:** Ray parameterization $t$ (distance along ray), extinction coefficient function $\mu_t(\mathbf{x}(t))$, and uniform random number $\zeta \in [0, 1]$ [S1].

**Outputs:** Sampled free-path distance $t_0$ [S1].

**Data Structures:** Standard scalar variables for $t$, $\tau(t)$, and $\zeta$ [G].

**Steps:**
1. Define the transmittance function $T(t)$ along the ray:
   $$ T(t) = \exp\left(-\int_0^t \mu_t(\mathbf{x}(\tau)) d\tau\right) $$
2. Define the probability density function (PDF) by normalizing the transmittance, yielding the cumulative distribution function (CDF) $F(t) = 1 - T(t)$ [S1].
3. Sample $t_0$ by solving $F(t_0) = \zeta$ for $t_0$ [S1].
   - **Case A: Analytically Invertible CDF.** If the integral $\int_0^t \mu_t(\mathbf{x}(\tau)) d\tau$ has a closed-form inverse, compute $t_0$ directly [S1].
   - **Case B: Non-invertible CDF but Analytic Optical Thickness.** If the optical thickness $\tau(t) = \int_0^t \mu_t(\mathbf{x}(\tau)) d\tau$ is known analytically but not invertible, solve for $t_0$ iteratively using Newton's method [S1].

**Formulas:**
- **Homogeneous Volume:** For constant extinction $\mu_t$, the optical thickness is $\tau(t) = \mu_t t$ [S1]. The CDF is $F(t) = 1 - e^{-\mu_t t}$. Solving $1 - e^{-\mu_t t_0} = \zeta$ yields:
  $$ t_0 = -\frac{\log(1 - \zeta)}{\mu_t} $$
  Since $\zeta$ is uniform in $[0,1]$, $1-\zeta$ is also uniform, so this is often simplified to $t_0 = -\frac{\log(\zeta)}{\mu_t}$ [G].

- **Newton's Method Iteration:** For Case B, solve $F(t) - \zeta = 0$ [S1]. Let $g(t) = 1 - \exp(-\tau(t)) - \zeta$. The derivative is $g'(t) = \mu_t(\mathbf{x}(t)) \exp(-\tau(t))$ [G]. The update step is:
  $$ t_{n+1} = t_n - \frac{1 - \exp(-\tau(t_n)) - \zeta}{\mu_t(\mathbf{x}(t_n)) \exp(-\tau(t_n))} $$

**Parameters:**
- $\zeta$: Uniform random number [S1].
- $\mu_t$: Extinction coefficient [S1].

**Edge Cases and Pitfalls:**
- **Precision:** For very small $\mu_t$ or large $t$, numerical stability of the exponential function should be considered [G].
- **Boundary Conditions:** The method assumes the ray segment is within the volume where the extinction function is valid. Boundary crossings must be handled separately if the volume is bounded [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def closed_form_tracking(mu_t_func, tau_func, tau_deriv_func, zeta, t_max):
    """
    Samples free-path distance t0 using closed-form tracking.
    
    Args:
        mu_t_func: Function returning extinction coefficient at distance t.
        tau_func: Function returning optical thickness integral from 0 to t.
        tau_deriv_func: Function returning derivative of optical thickness (extinction) at t.
        zeta: Uniform random number in [0, 1].
        t_max: Maximum distance to sample (e.g., volume boundary).
        
    Returns:
        t0: Sampled distance.
    """
    # Sources do not specify how to detect invertibility; implementation follows the two cases.
    
    # Case A: Analytically Invertible CDF (e.g., homogeneous volume)
    mu_t = mu_t_func(0)
    # Check for constant extinction as a proxy for Case A
    if abs(mu_t_func(1) - mu_t) < 1e-9:
        t0 = -math.log(1 - zeta) / mu_t
        return min(t0, t_max)

    # Case B: Non-invertible CDF but analytic optical thickness exists
    t = 0.0
    for _ in range(10):
        tau = tau_func(t)
        mu_t = tau_deriv_func(t)
        g = 1.0 - math.exp(-tau) - zeta
        g_prime = mu_t * math.exp(-tau)
        if g_prime == 0:
            break
        t_new = t - g / g_prime
        if t_new < 0 or t_new > t_max:
            t_new = min(max(t_new, 0), t_max)
        if abs(t_new - t) < 1e-6:
            t = t_new
            break
        t = t_new
    return min(t, t_max)
```

## Subtopics

### [Regular Tracking](9227-regular-tracking.md)
Regular Tracking is a semi-analytic method for sampling free paths in piecewise-simple (e.g., piecewise-constant) media by replacing integration with summation over a structured grid. It differs from analytic closed-form tracking by handling discontinuous extinction coefficients and from ray marching by exactly resolving boundary crossings rather than approximating them with fixed steps. Choose it when the medium is piecewise homogeneous and boundaries are known; use closed-form tracking for continuous extinction profiles.

## Operating characteristics
- **Time Complexity:** $O(1)$ for homogeneous volumes. $O(k)$ for Newton's method, where $k$ is the number of iterations (typically small, e.g., < 10) [G].
- **Memory Complexity:** $O(1)$ [G].
- **Strengths:** Unbiased, low variance for simple media, no need for rejection sampling bounds [G].
- **Limitations:** Requires analytic forms for optical thickness or its inverse [S1].
- **When to use:** When the extinction coefficient is constant, polynomial, or exponential [S1].
- **When not to use:** Not given in the sources. [G]

## Background
Closed-form tracking applies inverse transform sampling, first applied to Monte Carlo integration by Ulam [S1]. Newton's method for non-invertible CDFs was proposed by Brown and Martin [S1].

## Sources
[S1] PDF Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes, https://media.disneyanimation.com/uploads/production/publication_asset/158/asset/SpectralAndDecompositionTracking.pdf, fetched 2026-10-30
