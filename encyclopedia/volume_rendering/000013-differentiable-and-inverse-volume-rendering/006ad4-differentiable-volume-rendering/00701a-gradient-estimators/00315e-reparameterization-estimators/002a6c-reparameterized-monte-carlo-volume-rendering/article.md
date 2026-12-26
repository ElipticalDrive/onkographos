# Reparameterized Monte Carlo Volume Rendering

Also called: R/MC, R/MC estimate, R/SMC estimate, Reparameterized Stratified Monte Carlo (R/SMC) Volume Rendering

## Overview
Reparameterized Monte Carlo Volume Rendering is a differentiable volume rendering method that estimates expected radiance by sampling from the density-induced probability distribution using the reparameterization trick [S1, unofficial]. It allows end-to-end gradient-based optimization of neural radiance fields without auxiliary models, alleviating the costs associated with the color component of the neural radiance field at the additional cost of the density sampling algorithm [S1, unofficial]. It sets itself apart from standard Monte Carlo volume rendering by transforming the integration domain to opacity space, ensuring that the random samples are independent of the scene parameters $\theta$, which enables unbiased gradient estimation via reverse-mode automatic differentiation [S1, unofficial]. It builds on [Reparameterization Estimators](6499-reparameterization-estimators.md).

## How it works
**Inputs and Outputs:**
- **Input:** Ray $r = o + td$ defined by origin $o$ and direction $d$, near bound $t_n$, far bound $t_f$, density field $\sigma_r(t)$, radiance field $c_r(t)$, and number of samples $k$ [S1, unofficial].
- **Output:** Estimated radiance $\hat{C}$ for the ray [S1, unofficial].

**Data Structures:**
- **Density Field $\sigma_r(t)$:** A function or data structure allowing query of density at any point $t$ along the ray [S1, unofficial]. Not given in the sources.
- **Radiance Field $c_r(t)$:** A function or data structure allowing query of emitted radiance at any point $t$ along the ray [S1, unofficial]. Not given in the sources.

**Steps:**
1. **Define Ray Bounds:** Establish the integration interval $[t_n, t_f]$ for the ray $r$ [S1, unofficial].
2. **Compute Total Opacity:** Calculate the total opacity $y_f$ accumulated over the ray segment:
   $$ y_f = F_r(t_f) = 1 - \exp\left(-\int_{t_n}^{t_f} \sigma_r(s) ds\right) $$
   where $F_r(t)$ is the opacity function [S1, unofficial].
3. **Generate Base Samples:**
   - For **R/MC**: Generate $k$ independent and identically distributed (i.i.d.) samples $u_i \sim U[0, 1]$ [S1, unofficial].
   - For **R/SMC**: Generate $k$ stratified samples $v_i$ from regular grid bins:
     $$ v_i \sim U\left[\frac{i-1}{k+1}, \frac{i}{k+1}\right], \quad i = 1, \dots, k $$
4. **Map to Opacity Space:** Transform the base samples to the opacity domain $[0, y_f]$:
   $$ y_i = y_f \cdot u_i \quad (\text{for R/MC}) $$
   $$ y_i = y_f \cdot v_i \quad (\text{for R/SMC}) $$
5. **Inverse Opacity (Sample Placement):** Solve for the ray distance $t_i$ such that the cumulative opacity at $t_i$ equals $y_i$:
   $$ F_r(t_i) = y_i \implies t_i = F_r^{-1}(y_i) $$
   This step requires an approximation of $F_r^{-1}$ because $F_r$ cannot be computed analytically in practice [S1, unofficial].
6. **Query Radiance:** Evaluate the radiance at the sampled positions: $c_r(t_i)$ [S1, unofficial].
7. **Compute Estimate:** Calculate the final radiance estimate:
   $$ \hat{C} = \frac{y_f}{k} \sum_{i=1}^k c_r(t_i) $$

**Formulas:**
The R/MC estimate is given by [S1, unofficial]:
$$ \hat{C}_{MC}^R(r) := \frac{y_f}{k} \sum_{i=1}^k c_r(F_r^{-1}(y_f u_i)) $$

The R/SMC estimate is given by [S1, unofficial]:
$$ \hat{C}_{SMC}^R(r) := \frac{y_f}{k} \sum_{i=1}^k c_r(F_r^{-1}(y_f v_i)) $$

**Approximations:**
Since $F_r(t)$ and $F_r^{-1}(y)$ cannot be computed analytically when $\sigma_r$ is queried at discrete points, approximations are required [S1, unofficial]. Common approaches include piecewise constant (PWC) or piecewise linear (PWL) approximations of the density field $\sigma_r$ along the ray to allow closed-form integration for $F_r$ and inversion for $F_r^{-1}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def reparameterized_volume_rendering(ray_o, ray_d, t_near, t_far, density_field, radiance_field, k, stratified=False, num_steps=100):
    # Ensure valid bounds [G]
    t_start = min(t_near, t_far)
    t_end = max(t_near, t_far)
    dt = (t_end - t_start) / num_steps
    eps = 1e-8
    
    # Discretize ray for piecewise constant density approximation [G]
    sigmas = [density_field(ray_o, ray_d, t_start + (i + 0.5) * dt) for i in range(num_steps)]
    
    # Compute cumulative optical depth tau and total opacity y_f [S1, unofficial]
    tau_cum = [0.0]
    for s in sigmas:
        tau_cum.append(tau_cum[-1] + s * dt)
    y_f = 1.0 - math.exp(-tau_cum[-1])
    
    # Guard for fully transparent ray [G]
    if y_f < eps:
        return 0.0
        
    # Generate base samples [S1, unofficial]
    samples = []
    if stratified:
        for i in range(1, k + 1):
            lower = (i - 1) / (k + 1)
            upper = i / (k + 1)
            samples.append(random.uniform(lower, upper))
    else:
        samples = [random.uniform(0.0, 1.0) for _ in range(k)]
        
    # Invert opacity and query radiance [S1, unofficial]
    total_radiance = 0.0
    for u in samples:
        y_target = y_f * u
        # Convert target opacity to target optical depth: tau = -ln(1 - y) [G]
        tau_target = -math.log(max(1.0 - y_target, eps))
        
        # Find segment where cumulative optical depth crosses tau_target [G]
        seg_idx = 0
        for j in range(num_steps):
            if tau_cum[j + 1] >= tau_target:
                seg_idx = j
                break
                
        # Linear interpolation within segment for PWC inverse [G]
        tau_prev = tau_cum[seg_idx]
        sigma_seg = sigmas[seg_idx]
        if sigma_seg > eps:
            t_i = t_start + seg_idx * dt + (tau_target - tau_prev) / sigma_seg
        else:
            t_i = t_start + (seg_idx + 1) * dt
            
        # Clamp to ray bounds to prevent out-of-bounds queries [G]
        t_i = max(t_start, min(t_end, t_i))
        
        c_i = radiance_field(ray_o, ray_d, t_i)
        total_radiance += c_i
        
    return (y_f / k) * total_radiance
```

**Parameters:**
- $k$: Number of samples [S1, unofficial].
- Stratification: R/SMC uses stratified sampling to reduce variance compared to R/MC [S1, unofficial].
- `num_steps`: Discretization resolution for the PWC approximation [G]. Typical values range from 64 to 256 depending on scene complexity.

**Edge Cases and Pitfalls:**
- **Analytical Inversion:** The method cannot compute $F_r$ and $F_r^{-1}$ analytically in practice because $\sigma_r$ is only queried at discrete points [S1, unofficial].
- **Transparent Ray:** If $y_f = 0$ (fully transparent ray), the estimate is $0$ [S1, unofficial].
- **Precision:** Numerical stability in computing $y_f$ and the inverse opacity function is critical, especially when $y_f$ is close to $0$ or $1$ [G]. Clamping $1 - y$ before the logarithm prevents $-\infty$ outputs.
- **Boundary Conditions:** Sampled positions $t_i$ must be clamped to $[t_n, t_f]$ to avoid querying outside the valid ray segment [G].

## Operating characteristics
- **Measured Performance:** The method alleviates costs associated with the color component of the neural radiance field by requiring only a few radiance field evaluations per ray [S1, unofficial].
- **Strengths:** Unbiased gradient estimation, end-to-end differentiability, low sample count per ray [S1, unofficial].
- **Limitations:** Requires approximation of opacity and its inverse, which can introduce bias if not implemented carefully [S1, unofficial]. R/SMC uses stratified sampling to reduce variance compared to R/MC's uniform sampling [S1, unofficial].
- **When to Use:** When optimizing neural radiance fields with limited computational budget per ray and unbiased gradients are required [S1, unofficial].

## Background
The method was introduced in the paper "Differentiable Rendering With Reparameterized Volume Sampling" [S1, unofficial]. It is part of the broader field of differentiable rendering, which aims to enable gradient-based optimization of scene parameters from image data [S1, unofficial].

## Sources
[S1] Differentiable Rendering With Reparameterized Volume Sampling, https://openreview.net/pdf?id=zHSaBQtj-l, fetched 2026-10-29 (unofficial)
