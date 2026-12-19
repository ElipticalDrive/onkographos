# Reparameterized Monte Carlo Volume Rendering

Also called: R/MC, R/MC estimate, R/SMC estimate, Reparameterized Stratified Monte Carlo (R/SMC) Volume Rendering

## Overview
Reparameterized Monte Carlo Volume Rendering is a differentiable volume rendering method that estimates expected radiance by sampling from the density-induced probability distribution using the reparameterization trick [S1, unofficial]. It allows end-to-end gradient-based optimization of neural radiance fields without auxiliary models, alleviating the costs associated with the color component of the neural radiance field at the additional cost of the density sampling algorithm [S1, unofficial]. It sets itself apart from standard Monte Carlo volume rendering by transforming the integration domain to opacity space, ensuring that the random samples are independent of the scene parameters $\theta$, which enables unbiased gradient estimation via reverse-mode automatic differentiation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Ray $r = o + td$ defined by origin $o$ and direction $d$, near bound $t_n$, far bound $t_f$, density field $\sigma_r(t)$, radiance field $c_r(t)$, and number of samples $k$ [S1, unofficial].
- **Output:** Estimated radiance $\hat{C}$ for the ray [S1, unofficial].

**Data Structures:**
- **Density Field $\sigma_r(t)$:** A function or data structure allowing query of density at any point $t$ along the ray [S1, unofficial]. In practice, this is often a neural network or a voxel grid [S1, unofficial].
- **Radiance Field $c_r(t)$:** A function or data structure allowing query of emitted radiance at any point $t$ along the ray [S1, unofficial].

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

def reparameterized_volume_rendering(ray_o, ray_d, t_near, t_far, density_field, radiance_field, k, stratified=False):
    # Discretize ray for piecewise constant density approximation [S1, unofficial]
    num_steps = 100  # [G] Standard discretization for numerical integration
    dt = (t_far - t_near) / num_steps
    t_grid = [t_near + i * dt for i in range(num_steps + 1)]
    
    # Query density at segment centers for PWC approximation [S1, unofficial]
    sigmas = [density_field(ray_o, ray_d, t_grid[i] + dt / 2) for i in range(num_steps)]
    
    # Compute cumulative optical depth and opacity [S1, unofficial]
    tau_cum = 0.0
    y_cum = [0.0]
    for s in sigmas:
        tau_cum += s * dt
        y_cum.append(1.0 - math.exp(-tau_cum))
        
    y_f = y_cum[-1]
    if y_f == 0.0:
        return 0.0  # Transparent ray [S1, unofficial]
        
    # Generate base samples [S1, unofficial]
    samples = []
    if stratified:
        for i in range(1, k + 1):
            lower = (i - 1) / (k + 1)
            upper = i / (k + 1)
            samples.append(random.uniform(lower, upper))
    else:
        samples = [random.uniform(0, 1) for _ in range(k)]
        
    # Invert opacity and query radiance [S1, unofficial]
    total_radiance = 0.0
    for u in samples:
        y_target = y_f * u
        # Find segment where cumulative opacity crosses y_target
        seg_idx = 0
        for j in range(num_steps):
            if y_cum[j + 1] >= y_target:
                seg_idx = j
                break
                
        # Interpolate t within segment using PWC inverse [S1, unofficial]
        y_prev = y_cum[seg_idx]
        sigma_seg = sigmas[seg_idx]
        t_start = t_grid[seg_idx]
        
        if sigma_seg == 0.0:
            t_i = t_start + dt
        else:
            # y_target = 1 - exp(-(tau_prev + sigma_seg * (t_i - t_start)))
            # => -ln(1 - y_target) = tau_prev + sigma_seg * (t_i - t_start)
            target_tau = -math.log(1.0 - y_target)
            tau_prev = -math.log(1.0 - y_prev)
            t_i = t_start + (target_tau - tau_prev) / sigma_seg
            
        c_i = radiance_field(ray_o, ray_d, t_i)
        total_radiance += c_i
        
    return (y_f / k) * total_radiance
```

**Parameters:**
- $k$: Number of samples [S1, unofficial].
- Stratification: R/SMC uses stratified sampling to reduce variance compared to R/MC [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Analytical Inversion:** The method cannot compute $F_r$ and $F_r^{-1}$ analytically in practice because $\sigma_r$ is only queried at discrete points [S1, unofficial].
- **Precision:** Numerical stability in computing $y_f$ and the inverse opacity function is critical, especially when $y_f$ is close to 0 or 1 [S1, unofficial].
- **Degenerate Input:** If $y_f = 0$ (transparent ray), the estimate is 0 [S1, unofficial]. If $y_f = 1$ (fully opaque), the integral is over $[0, 1]$ in opacity space [S1, unofficial].

## Operating characteristics
- **Measured Performance:** The method alleviates costs associated with the color component of the neural radiance field by requiring only a few radiance field evaluations per ray [S1, unofficial].
- **Strengths:** Unbiased gradient estimation, end-to-end differentiability, low sample count per ray [S1, unofficial].
- **Limitations:** Requires approximation of opacity and its inverse, which can introduce bias if not implemented carefully [S1, unofficial]. Variance can be higher than R/SMC if uniform sampling is used [S1, unofficial].
- **When to Use:** When optimizing neural radiance fields with limited computational budget per ray and unbiased gradients are required [S1, unofficial].
- **When Not to Use:** When high accuracy with very few samples is not critical and simpler methods suffice, or when the density field is not differentiable [S1, unofficial].

## Background
The method was introduced in the paper "Differentiable Rendering With Reparameterized Volume Sampling" [S1, unofficial]. It is part of the broader field of differentiable rendering, which aims to enable gradient-based optimization of scene parameters from image data [S1, unofficial]. The reparameterization trick is a general technique for computing gradients of expectations with respect to distribution parameters [S1, unofficial].

## Sources
[S1] Differentiable Rendering With Reparameterized Volume Sampling, https://openreview.net/pdf?id=zHSaBQtj-l, fetched 2026-10-29 (unofficial)
