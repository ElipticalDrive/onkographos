# Inverse Transform Sampling with Piecewise Linear Density

Also called: RVS Inverse CDF Sampling, RVS Sampling

## Overview
Inverse Transform Sampling with Piecewise Linear Density is a differentiable method for generating continuous samples from a ray distribution in volume rendering by deriving a closed-form inverse for the Cumulative Distribution Function (CDF) under a piecewise linear density assumption [S1, unofficial]. It ensures samples follow the Beer-Lambert law within each bin by interpolating the density field directly, unlike NeRF which interpolates exponentiated densities [S1, unofficial].

## How it works
**Inputs:**
- Uniform random samples $u \in [0, 1]$ [S1, unofficial].
- Density values $\sigma_{\mathbf{r}}(t_i)$ at grid knots $t_i$ [S1, unofficial].
- Grid knot positions $t_i$ for $i=0 \dots N$ [S1, unofficial].
- Total ray integral $\int_{t_n}^{t_f} \sigma_r(s) ds$ [S1, unofficial].

**Outputs:**
- Sample positions $t$ along the ray [S1, unofficial].

**Data Structures:**
- `ts`: Array of grid knots $t_i$ [S1, unofficial].
- `sigmas`: Array of density values $\sigma_{\mathbf{r}}(t_i)$ [S1, unofficial].
- `prefix_integrals`: Cumulative sum of bin integrals, prepended with $0$ [S1, unofficial].

**Steps:**

1. **Compute Bin Integrals:** Calculate the integral of density over each interval $[t_i, t_{i+1}]$ using the trapezoidal rule:
   $$ I_i = \frac{\sigma_{\mathbf{r}}(t_{i+1}) + \sigma_{\mathbf{r}}(t_i)}{2} (t_{i+1} - t_i) $$
   [S1, unofficial]

2. **Compute Prefix Integrals:**
   $$ P_i = \sum_{j=0}^{i-1} I_j $$
   with $P_0 = 0$ [S1, unofficial].

3. **Compute Inverse Opacity Input $y$:**
   The target cumulative density value $y$ combines the uniform sample $u$ and the ray opacity $y_f = 1 - \exp(-\int_{t_n}^{t_f} \sigma_r(s) ds)$ [S1, unofficial]. To ensure numerical stability, the logsumexp operator is used:
   $$ y = -\log \left( \exp(\log(1-u)) + \exp\left(\log u - \int_{t_n}^{t_f} \sigma_r(s) ds\right) \right) $$
   [S1, unofficial]
   For opaque rays where $\int_{t_n}^{t_f} \sigma_r(s) ds \approx 0$, the logsumexp implementation becomes unstable; in this case, use the first-order approximation $y \approx u \cdot \int_{t_n}^{t_f} \sigma_r(s) ds$ [S1, unofficial].

4. **Find the Bin:** Identify the interval $[t_i, t_{i+1}]$ such that $P_i \le y < P_{i+1}$ [S1, unofficial].

5. **Solve for $\Delta t$:**
   Let $\Delta t = t - t_i$ [S1, unofficial]. The integral from $t_i$ to $t$ under piecewise linear density is a quadratic function of $\Delta t$ [S1, unofficial]. The equation to solve is:
   $$ 0 = a\Delta t^2 + b\Delta t + c $$
   where:
   $$ a = \frac{\sigma_{\mathbf{r}}(t_{i+1}) - \sigma_{\mathbf{r}}(t_i)}{2} $$
   $$ b = \sigma_{\mathbf{r}}(t_i) \times (t_{i+1} - t_i) $$
   $$ c = (P_i - y) \times (t_{i+1} - t_i) $$
   [S1, unofficial]
   The root $\Delta t$ is computed using the stable quadratic formula to avoid cancellation errors when $a \approx 0$:
   $$ \Delta t = \frac{2c}{b + \sqrt{b^2 - 4ac}} $$
   [S1, unofficial]

6. **Compute Sample Position:**
   $$ t = t_i + \Delta t $$
   [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def inverse_transform_piecewise_linear(u, sigmas, ts, total_integral):
    """
    Generate samples using inverse transform sampling with piecewise linear density.
    
    Args:
        u: Uniform random samples [0, 1].
        sigmas: Density values at grid knots.
        ts: Grid knot positions.
        total_integral: Total integral of density along the ray.
        
    Returns:
        t: Sample positions.
    """
    # Step 1: Compute bin integrals using trapezoidal rule
    dt = np.diff(ts)
    avg_sigmas = (sigmas[:-1] + sigmas[1:]) / 2.0
    bin_integrals = avg_sigmas * dt
    
    # Step 2: Compute prefix integrals
    prefix_integrals = np.concatenate(([0.0], np.cumsum(bin_integrals)))
    
    # Step 3: Compute inverse opacity input y
    if total_integral < 1e-6:
        y = u * total_integral
    else:
        log_term1 = np.log(1.0 - u)
        log_term2 = np.log(u) - total_integral
        max_val = np.maximum(log_term1, log_term2)
        log_sum_exp = max_val + np.log(np.exp(log_term1 - max_val) + np.exp(log_term2 - max_val))
        y = -log_sum_exp
    
    # Step 4: Find bin index i such that prefix_integrals[i] <= y < prefix_integrals[i+1]
    indices = np.searchsorted(prefix_integrals, y, side='right') - 1
    indices = np.clip(indices, 0, len(ts) - 2)
    
    t_i = ts[indices]
    t_i_plus_1 = ts[indices + 1]
    sigma_i = sigmas[indices]
    sigma_i_plus_1 = sigmas[indices + 1]
    
    # Step 5: Solve quadratic 0 = a*Delta_t^2 + b*Delta_t + c
    a = (sigma_i_plus_1 - sigma_i) / 2.0
    b = sigma_i * (t_i_plus_1 - t_i)
    c = (prefix_integrals[indices] - y) * (t_i_plus_1 - t_i)
    
    discriminant = b**2 - 4 * a * c
    discriminant = np.maximum(discriminant, 0.0)
    delta_t = (2 * c) / (b + np.sqrt(discriminant))
    
    # Step 6: Compute sample position
    t = t_i + delta_t
    return t
```

## Subtopics

### [Precision Importance Sampling](23190-precision-importance-sampling.md)
A variant that explicitly leverages the continuity of the CDF induced by linear opacity to allow direct inversion, solving the discontinuity issues of piecewise constant models.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Provides exact continuous samples following the Beer-Lambert law within bins [S1, unofficial]. Differentiable, suitable for end-to-end optimization [S1, unofficial]. More numerically stable than interpolating exponentiated densities [S1, unofficial].
- **Limitations:** Requires handling numerical instability when $a \approx 0$ and when ray opacity approaches 1 [S1, unofficial].
- **When to use:** When continuous sampling is required and differentiability is needed for optimization (e.g., neural volume rendering) [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
Developed as part of the Reparameterized Volume Sampling (RVS) framework [S1, unofficial]. It addresses numerical instability in NeRF's hierarchical sampling, which interpolates exponentiated densities and hinders end-to-end optimization [S1, unofficial].

## Sources
[S1] Differentiable Rendering with Reparameterized Volume Sampling, https://doi.org/10.48550/arxiv.2302.10970, fetched 2026-10-26 (unofficial)
