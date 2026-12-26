# Inverse Opacity Calculation

Also called: inverse opacity sampling

## Overview
Inverse Opacity Calculation is a method for generating importance samples along a ray in volume rendering by inverting the cumulative distribution function (CDF) of the rendering contribution, which is mathematically equivalent to the transmittance function [S2]. It solves the problem of efficiently placing sample points in regions of high density without redundant radiance queries, enabling differentiable end-to-end optimization of neural radiance fields [S1, unofficial]. Unlike standard hierarchical sampling which samples from a piecewise constant probability density defined by coarse weights, this method uses inverse transform sampling on a piecewise approximated density field (constant or linear), allowing gradients to back-propagate through the sampling process to the density parameters [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- Near and far clipping planes $t_n, t_f$ [G].
- A set of coarse sample positions $t_1, \dots, t_m$ (where $t_1=t_n, t_m=t_f$) [G].
- A neural network or function evaluating density $\sigma_{\mathbf{r}}(t)$ at any point along the ray [G].
- A target cumulative density value $y \in [0, y_f]$, where $y_f = 1 - \exp(-\int_{t_n}^{t_f} \sigma_{\mathbf{r}}(s) ds)$ is the total ray opacity [S1, unofficial].

**Outputs:**
- A sample position $t$ along the ray such that the cumulative opacity $F_r(t)$ equals the target value $y = y_f u$ [S1, unofficial].

**Data Structures:**
- **Grid Points:** Array $t$ of size $m+1$, sorted $t_1 < t_2 < \dots < t_{m+1}$ [G].
- **Density Values:** Array $\sigma$ of size $m+1$, where $\sigma_i = \sigma_{\mathbf{r}}(t_i)$ [G]. For piecewise constant approximation, an additional sample point $\hat{t}_i$ per bin $[t_i, t_{i+1}]$ is used to evaluate density $\sigma_{\mathbf{r}}(\hat{t}_i)$ [S1, unofficial].

**Steps:**

1. **Compute Total Opacity ($y_f$):**
   Calculate the integral of density along the entire ray to determine the total opacity [S1, unofficial].
   $$ y_f = 1 - \exp\left(-\int_{t_n}^{t_f} \sigma_{\mathbf{r}}(s) ds\right) $$
   In practice, this integral is approximated using piecewise constant or linear approximations of $\sigma_{\mathbf{r}}$ over the grid intervals [S1, unofficial].

2. **Generate Target Cumulative Values ($y$):**
   Generate $k$ independent uniform random samples $u_i \sim \mathcal{U}[0, 1]$ [S1, unofficial].
   Compute the target cumulative density for each sample:
   $$ y_{target, i} = y_f \cdot u_i $$
   For stratified sampling, use $u_i \sim \mathcal{U}[\frac{i-1}{k+1}, \frac{i}{k+1}]$ [S1, unofficial].

3. **Numerical Stability for $y$ (Optional but Recommended):**
   To avoid numerical instability when computing $y = -\log(1 - y_f u)$ for opaque rays, use the logsumexp formulation [S4, unofficial]:
   $$ y = -\log \left( \exp(\log(1-u)) + \exp(\log u - \int_{t_n}^{t_f} \sigma_r(s) ds) \right) $$
   If the ray is opaque ($\int_{t_n}^{t_f} \sigma_r(s) ds \approx 0$), replace $y$ with $u$ [S4, unofficial].

4. **Identify the Bin:**
   Find the index $i$ such that the cumulative integral up to $t_i$ is less than or equal to $y$, and the cumulative integral up to $t_{i+1}$ is greater than $y$ [S1, unofficial].
   Let $I(t)$ be the approximate integral of density from $t_n$ to $t$ [S1, unofficial].
   Find $i$ where $I(t_i) \le y < I(t_{i+1})$ [S1, unofficial].

5. **Solve for $t$ within the Bin:**
   Depending on the approximation used for density within the bin $[t_i, t_{i+1}]$, solve for $t$ [S1, unofficial].

   **Case A: Piecewise Constant Approximation** [S1, unofficial]
   Assume $\sigma_{\mathbf{r}}(t) = \sigma_{\mathbf{r}}(\hat{t}_i)$ is constant within the bin [S1, unofficial]. The integral approximation is:
   $$ I_0(t) = \sum_{j=1}^i \sigma_{\mathbf{r}}(\hat{t}_j)(t_j - t_{j-1}) + \sigma_{\mathbf{r}}(\hat{t}_i)(t - t_i) $$
   Set $I_0(t) = y$ and solve for $t$:
   $$ t = t_i + \frac{y - \sum_{j=1}^i \sigma_{\mathbf{r}}(\hat{t}_j)(t_j - t_{j-1})}{\sigma_{\mathbf{r}}(\hat{t}_i)} $$
   Add a small epsilon $\epsilon$ to the denominator if $\sigma_{\mathbf{r}}(\hat{t}_i) \approx 0$ to prevent division by zero [S1, unofficial].

   **Case B: Piecewise Linear Approximation** [S1, unofficial]
   Assume $\sigma_{\mathbf{r}}(t)$ varies linearly between $t_i$ and $t_{i+1}$ [S1, unofficial]. The integral approximation $I_1(t)$ is piecewise quadratic [S1, unofficial]. Let $\Delta t = t - t_i$. Solve the quadratic equation $0 = a\Delta t^2 + b\Delta t + c$ for $\Delta t$:
   $$ a = \frac{\sigma_{\mathbf{r}}(t_{i+1}) - \sigma_{\mathbf{r}}(t_i)}{2} $$
   $$ b = \sigma_{\mathbf{r}}(t_i) \times (t_{i+1} - t_i) $$
   $$ c = \left( \sum_{j=1}^i \frac{\sigma_{\mathbf{r}}(t_j) + \sigma_{\mathbf{r}}(t_{j-1})}{2} (t_j - t_{j-1}) - y \right) \times (t_{i+1} - t_i) $$
   The valid root is:
   $$ \Delta t = \frac{-b + \sqrt{b^2 - 4ac}}{2a} $$
   For computational stability, add a small $\epsilon$ to denominators and the square root. Replace the root with $\Delta t = \sqrt{-c/a}$ when $b \approx 0$ and $\Delta t = -c/b$ when $a \approx 0$ [S4, unofficial].
   Then $t = t_i + \Delta t$.

6. **Evaluate Radiance:**
   Evaluate the color/radiance $c_{\mathbf{r}}(t)$ at the computed sample position $t$ [S1, unofficial].

7. **Compute Final Estimate:**
   The expected radiance is estimated as:
   $$ \hat{C}_{MC}^R(\mathbf{r}) = \frac{y_f}{k} \sum_{i=1}^k c_{\mathbf{r}}(t_i) $$
   This estimate is unbiased and differentiable with respect to the density field parameters [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def inverse_opacity_calculation(t_grid, sigma_grid, y_target, approx_type='piecewise_constant'):
    """
    Computes the ray parameter t for a given target cumulative density y_target.
    
    Args:
        t_grid: Tensor of shape (m+1,), sorted grid points t_1 ... t_{m+1}.
        sigma_grid: Tensor of shape (m+1,) for piecewise_linear (density at grid points),
                    or shape (m,) for piecewise_constant (density at sample points \hat{t}_i per bin).
        y_target: Scalar or Tensor, target cumulative density value.
        approx_type: 'piecewise_constant' or 'piecewise_linear'.
        
    Returns:
        t: Tensor of same shape as y_target, the computed ray parameter.
    """
    # Step 1: Identify the bin i such that cumulative_integral[i] <= y_target < cumulative_integral[i+1]
    # Compute cumulative integrals up to each grid point
    dt = t_grid[1:] - t_grid[:-1]
    
    if approx_type == 'piecewise_constant':
        # For piecewise constant, density is constant per bin evaluated at sample points \hat{t}_i [S1, unofficial]
        bin_sigma = sigma_grid
        # Cumulative integral at each grid point
        cum_integral = torch.cat([torch.zeros_like(t_grid[:1]), torch.cumsum(bin_sigma * dt, dim=0)])
    else:
        # Piecewise linear: trapezoidal rule
        bin_sigma_avg = (sigma_grid[:-1] + sigma_grid[1:]) / 2.0
        cum_integral = torch.cat([torch.zeros_like(t_grid[:1]), torch.cumsum(bin_sigma_avg * dt, dim=0)])
        
    # Find bin index i where cum_integral[i] <= y_target < cum_integral[i+1]
    # Use searchsorted to find the right bin
    i = torch.searchsorted(cum_integral, y_target, side='right') - 1
    i = torch.clamp(i, 0, len(t_grid) - 2)
    
    # Get values for the identified bin
    t_i = t_grid[i]
    t_ip1 = t_grid[i+1]
    y_prev = cum_integral[i]
    
    if approx_type == 'piecewise_constant':
        sigma_i = sigma_grid[i]
        # Solve linear equation: y = y_prev + sigma_i * (t - t_i)
        # t = t_i + (y - y_prev) / sigma_i
        denom = sigma_i + 1e-6  # Add epsilon for stability [S1, unofficial]
        t = t_i + (y_target - y_prev) / denom
    else:
        # Piecewise linear: solve quadratic 0 = a*delta_t^2 + b*delta_t + c
        sigma_i = sigma_grid[i]
        sigma_ip1 = sigma_grid[i+1]
        a = (sigma_ip1 - sigma_i) / 2.0
        b = sigma_i * (t_ip1 - t_i)
        c = (y_prev - y_target) * (t_ip1 - t_i)
        
        # Handle degenerate cases for numerical stability [S4, unofficial]
        if torch.abs(a) < 1e-6:
            # Linear case: b*delta_t + c = 0
            delta_t = -c / (b + 1e-6)
        else:
            # Quadratic formula: delta_t = (-b + sqrt(b^2 - 4ac)) / 2a
            # We take the positive root since integral is monotonic increasing
            delta_t = (-b + torch.sqrt(torch.clamp(b**2 - 4*a*c, min=0.0))) / (2*a)
            
        t = t_i + delta_t
        
    return t
```

## Subtopics

### [Inverse Transform Sampling with Piecewise Linear Density](1120-inverse-transform-sampling-with-piecewise-linear-density.md)
Inverse Transform Sampling with Piecewise Linear Density is a differentiable method for generating samples along a ray according to a distribution induced by linearly interpolating the volume density $\sigma_{\mathbf{r}}$. It solves the problem of finding the ray parameter $t$ corresponding to a target cumulative density value $y$, ensuring that samples strictly follow the Beer-Lambert law within each bin. Unlike NeRF's hierarchical sampling, which interpolates exponentiated densities (probabilities), this method interpolates the density field directly, offering better numerical stability for end-to-end optimization.

### [Piecewise Linear Approximation Inverse](2649-piecewise-linear-approximation-inverse.md)
Piecewise Linear Approximation Inverse is a technique for solving the inverse opacity integral to determine the ray parameter $t$ for a given cumulative density value $y$ during hierarchical volume sampling. It assumes that the density $\sigma_r(t)$ varies linearly within each sampling interval, resulting in a piecewise quadratic cumulative density function. This approach is a specific interpolation strategy within the L0-Sampler framework, designed to approximate the L0 property for more precise geometric detail capture compared to standard hierarchical volume sampling. It is simpler than piecewise exponential or inverse variants but focuses sampling less intensely at interval endpoints.

### [Piecewise Constant Approximation Inverse](2735-piecewise-constant-approximation-inverse.md)
Piecewise Constant Approximation Inverse computes the inverse of the density integral along a ray to determine sample positions in inverse opacity sampling. It assumes the density $\sigma_{\mathbf{r}}$ is constant within each discrete sample interval $[t_{j-1}, t_j]$. This approach differs from its sibling, [Piecewise Linear Approximation Inverse](2649-piecewise-linear-approximation-inverse.md), by treating density as a step function rather than a linearly varying one, resulting in a linear equation for the ray parameter $t$ instead of a quadratic one. It builds on [Inverse Opacity Calculation](1099-inverse-opacity-calculation.md) by providing an explicit closed-form solution for the ray parameter given a target cumulative density value.

## Operating characteristics
Time complexity is $O(m)$ for computing cumulative integrals and $O(\log m)$ or $O(1)$ for bin search depending on implementation, with $O(1)$ for the final quadratic/linear solve [G]. Memory complexity is $O(m)$ to store grid points and densities [G]. Measured performance on the Lego scene (Blender dataset) with $(N_p=16, N_f=32)$ achieves PSNR 29.18 vs NeRF 27.09, SSIM 0.928 vs 0.913, and LPIPS 0.112 vs 0.121, with relative training time 0.37 vs 0.39 [S1, unofficial]. On the Lego scene with $(N_p=64, N_f=192)$, it achieves PSNR 33.03 vs NeRF 32.69, SSIM 0.964 vs 0.962, and LPIPS 0.047 vs 0.048, with relative training time 0.98 vs 1.0 [S1, unofficial]. On the Blender dataset average with $(N_p=32, N_f=64)$, it achieves PSNR 30.26 vs NeRF 29.49, SSIM 0.939 vs 0.934, and LPIPS 0.082 vs 0.085 [S1, unofficial]. On the LLFF dataset average with $(N_p=32, N_f=64)$, it achieves PSNR 26.01 vs NeRF 26.01 (tie), SSIM 0.796 vs 0.796 (tie), and LPIPS 0.273 vs 0.273 (tie) [S1, unofficial]. Strengths include end-to-end differentiability without auxiliary losses and reduced redundant radiance queries [S1, unofficial]. Limitations include numerical instability for near-zero densities or opaque rays, requiring epsilon additions or logsumexp reparameterization [S1, unofficial][S4, unofficial]. It is best used when training neural radiance fields end-to-end and when avoiding auxiliary proposal networks is desired [S1, unofficial].

## Background
Originated in the "Differentiable Rendering with Reparameterized Volume Sampling" paper (2023) by authors from AIRI [S1, unofficial]. It was developed to improve upon the hierarchical sampling scheme in the original NeRF work by replacing sampling from piecewise constant PDF with inverse CDF sampling using piecewise linear density approximation, and by removing the auxiliary reconstruction loss on the coarse network [S1, unofficial]. The method allows training NeRF end-to-end without auxiliary tasks by back-propagating gradients through the sampler [S1, unofficial]. It is used in modern neural rendering pipelines for novel view synthesis [S1, unofficial].

## Sources
[S1] Differentiable Rendering with Reparameterized Volume Sampling, https://doi.org/10.48550/arxiv.2302.10970, fetched 2026-10-26 (unofficial)
[S2] NerfAcc: Efficient Sampling Accelerates NeRFs, https://doi.org/10.1109/iccv51070.2023.01699, fetched 2026-10-26
[S3] GreatDrake/reparameterized-volume-sampling, https://github.com/GreatDrake/reparameterized-volume-sampling, fetched 2026-10-26 (unofficial)
[S4] Differentiable Rendering With Reparameterized Volume Sampling, https://openreview.net/pdf?id=zHSaBQtj-l, fetched 2026-10-29 (unofficial)
