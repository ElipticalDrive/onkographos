# Piecewise Density Approximation for Reparameterized Sampling

Also called: PWC approximation, PWL approximation, Piecewise Constant Approximation

## Overview
Piecewise Density Approximation for Reparameterized Sampling generates volume samples along a ray by approximating the density field $\sigma_r(t)$ as either piecewise constant or piecewise linear on a predefined grid [S1, unofficial][S2, unofficial]. This approximation allows the cumulative opacity integral to be computed analytically, enabling the inversion of the opacity function to determine sample locations corresponding to uniform random numbers [S1, unofficial][S2, unofficial]. The method builds on [Piecewise Linear Mapping and Integration](9000-piecewise-linear-mapping-and-integration.md) and relates to siblings [Piecewise Linear Opacity Mapping with Gradient Scaling](1335-piecewise-linear-opacity-mapping-with-gradient-scaling.md) and [Linear Opacity Interpolation](7016-linear-opacity-interpolation.md) [G].

## How it works
**Inputs:**
- Ray segment endpoints $t_n$ and $t_f$ [S1, unofficial][S2, unofficial].
- A grid of points $t_0, t_1, \dots, t_m$ such that $t_n = t_0 < t_1 < \dots < t_m = t_f$ [S1, unofficial][S2, unofficial].
- A scalar density field $\sigma_r(t)$ defined along the ray [S1, unofficial][S2, unofficial].
- A target uniform random sample $u \in [0, 1]$ [S1, unofficial][S2, unofficial].
- The final opacity $y_f = F_r(t_f)$ [S1, unofficial][S2, unofficial].

**Outputs:**
- A sample location $t$ on the ray such that the cumulative opacity up to $t$ corresponds to $u$ [S1, unofficial][S2, unofficial].

**Data Structures:**
- Grid array: A sorted list of floats $[t_0, t_1, \dots, t_m]$ [S1, unofficial][S2, unofficial].
- Density values: For Piecewise Constant (PWC), a value $\sigma_r(\hat{t}_j)$ for each bin $j$ [S2, unofficial]. For Piecewise Linear (PWL), values $\sigma_r(t_j)$ at each grid point [S1, unofficial][S2, unofficial].

**Steps:**

1. **Construct Approximation:** Choose between Piecewise Constant (PWC) or Piecewise Linear (PWL) approximation [S1, unofficial][S2, unofficial].
    - **PWC:** For each bin $j \in [0, m-1]$, select a point $\hat{t}_j \in [t_j, t_{j+1}]$ and evaluate $\sigma_r(\hat{t}_j)$ [S1, unofficial][S2, unofficial].
    - **PWL:** Evaluate $\sigma_r(t_j)$ at each grid point $t_j$ [S1, unofficial][S2, unofficial].

2. **Compute Cumulative Integral Approximation:** Calculate the integral approximation $I(t) = \int_{t_n}^t \sigma_r(s) ds$ for a given $t \in [t_i, t_{i+1})$ [S1, unofficial][S2, unofficial].
    - **PWC Integral $I_0(t)$:**
      $$I_0(t) = \sum_{j=1}^i \sigma_r(\hat{t}_j)(t_j - t_{j-1}) + \sigma_r(\hat{t}_i)(t - t_i)$$
      where $\hat{t}_j$ is the representative point in bin $j$ [S1, unofficial][S2, unofficial].
    - **PWL Integral $I_1(t)$:**
      $$I_1(t) = \sum_{j=1}^{i-1} \frac{\sigma_r(t_j) + \sigma_r(t_{j-1})}{2} (t_j - t_{j-1}) + \frac{\sigma_r(t_i) + \bar{\sigma}_r(t)}{2} (t - t_i)$$
      where $\bar{\sigma}_r(t)$ is the linearly interpolated density at $t$:
      $$\bar{\sigma}_r(t) = \sigma_r(t_i) \frac{t_{i+1}-t}{t_{i+1}-t_i} + \sigma_r(t_{i+1}) \frac{t-t_i}{t_{i+1}-t_i}$$
      [S2, unofficial].

3. **Formulate Inversion Equation:** The goal is to find $t$ such that the cumulative opacity $F_r(t)$ matches the target value derived from $u$ [S1, unofficial][S2, unofficial]. The relationship is:
   $$y_f u = 1 - \exp\left(-\int_{t_n}^t \sigma_r(s) ds\right)$$
   Rearranging for the integral:
   $$-\log(1 - y_f u) = \int_{t_n}^t \sigma_r(s) ds \approx I(t)$$
   Let $Y = -\log(1 - y_f u)$ [S1, unofficial][S2, unofficial].

4. **Solve for $t$:** Find the bin $i$ containing the solution and solve for $t$ within that bin [S1, unofficial][S2, unofficial].
    - **For PWC:** $I_0(t)$ is piecewise linear [S1, unofficial]. Find $i$ such that $I_0(t_i) \le Y < I_0(t_{i+1})$ [S1, unofficial]. Then solve:
      $$Y = I_0(t_i) + \sigma_r(\hat{t}_i)(t - t_i)$$
      $$t = t_i + \frac{Y - I_0(t_i)}{\sigma_r(\hat{t}_i)}$$
      [S1, unofficial].
    - **For PWL:** $I_1(t)$ is piecewise quadratic [S1, unofficial]. Find $i$ such that $I_1(t_i) \le Y < I_1(t_{i+1})$ [S1, unofficial]. Substitute $\bar{\sigma}_r(t)$ into $I_1(t)$ to form a quadratic equation in $t$:
      $$Y = C_i + \sigma_r(t_i)(t - t_i) + \frac{\sigma_r(t_{i+1}) - \sigma_r(t_i)}{2(t_{i+1}-t_i)} (t - t_i)^2$$
      where $C_i = \sum_{j=1}^{i-1} \frac{\sigma_r(t_j) + \sigma_r(t_{j-1})}{2} (t_j - t_{j-1})$ is the cumulative integral up to $t_i$ [S2, unofficial]. Solve the quadratic equation for $t \in [t_i, t_{i+1})$ [S1, unofficial][S2, unofficial].

**Parameters:**
- Grid resolution $m$: Not given in the sources. [G]
- Bin selection strategy for PWC: Random point within each bin [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Monotonicity:** The integral approximations $I_0(t)$ and $I_1(t)$ are monotonic if the density field is non-negative [S1, unofficial][S2, unofficial].
- **Zero Density:** If $\sigma_r(\hat{t}_i) = 0$ in PWC, the bin contributes zero to the integral; the inversion should skip to the next bin or return $t_{i+1}$ [G].
- **Degenerate Quadratic:** If $\sigma_r(t_i) = \sigma_r(t_{i+1})$ in PWL, the quadratic coefficient $B$ becomes zero, reducing the equation to linear form [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def piecewise_density_approximation_inverse(t_grid, density_values, u, y_f, mode='pwc'):
    """
    Compute sample location t given uniform random u using piecewise density approximation.
    
    Args:
        t_grid: List of grid points [t_0, ..., t_m].
        density_values: 
            For PWC: List of density values [sigma_r(t_hat_0), ..., sigma_r(t_hat_{m-1})] for each bin.
            For PWL: List of density values [sigma_r(t_0), ..., sigma_r(t_m)] at grid points.
        u: Uniform random sample in [0, 1].
        y_f: Final opacity F_r(t_f).
        mode: 'pwc' or 'pwl'.
        
    Returns:
        t: Sample location on the ray.
    """
    m = len(t_grid) - 1
    target_integral = -math.log(1 - y_f * u)
    
    # Precompute cumulative integrals to find the correct bin
    cum_integral = [0.0] * (m + 1)
    
    if mode == 'pwc':
        for j in range(1, m + 1):
            bin_width = t_grid[j] - t_grid[j-1]
            cum_integral[j] = cum_integral[j-1] + density_values[j-1] * bin_width
            
        # Find bin i such that cum_integral[i] <= target_integral < cum_integral[i+1]
        i = m - 1
        for j in range(1, m + 1):
            if target_integral < cum_integral[j]:
                i = j - 1
                break
                
        # Solve for t in bin i
        sigma_hat = density_values[i]
        if sigma_hat == 0:
            t = t_grid[i+1]  # Skip zero-density bins [G]
        else:
            t = t_grid[i] + (target_integral - cum_integral[i]) / sigma_hat
        
    elif mode == 'pwl':
        # Precompute cumulative integrals and coefficients for quadratic solution
        # I_1(t) in bin i is: C_i + A_i * dt + B_i * dt^2
        # where dt = t - t_i
        # A_i = sigma(t_i)
        # B_i = (sigma(t_{i+1}) - sigma(t_i)) / (2 * (t_{i+1} - t_i))
        
        coeffs = [] # List of (C_i, A_i, B_i) for each bin
        
        current_cum = 0.0
        for j in range(m):
            t_i = t_grid[j]
            t_next = t_grid[j+1]
            sigma_i = density_values[j]
            sigma_next = density_values[j+1]
            
            width = t_next - t_i
            A = sigma_i
            B = (sigma_next - sigma_i) / (2.0 * width) if width > 0 else 0.0
            
            coeffs.append((current_cum, A, B))
            
            # Cumulative integral at t_{j+1} (dt = width)
            current_cum += A * width + B * width * width
            
        # Find bin i
        i = m - 1
        for j in range(m):
            C, A, B = coeffs[j]
            width = t_grid[j+1] - t_grid[j]
            integral_at_end = C + A * width + B * width * width
            if target_integral < integral_at_end:
                i = j
                break
                
        C, A, B = coeffs[i]
        t_i = t_grid[i]
        t_next = t_grid[i+1]
        width = t_next - t_i
        
        # Solve B * dt^2 + A * dt + (C - target_integral) = 0 for dt = t - t_i
        if abs(B) < 1e-9:
            # Linear case [G]
            if abs(A) < 1e-9:
                dt = 0.0
            else:
                dt = (target_integral - C) / A
        else:
            discriminant = A*A - 4*B*(C - target_integral)
            if discriminant < 0:
                discriminant = 0
            sqrt_disc = math.sqrt(discriminant)
            
            # Choose the root that lies in [0, width]
            dt1 = (-A + sqrt_disc) / (2 * B)
            dt2 = (-A - sqrt_disc) / (2 * B)
            
            if 0 <= dt1 <= width:
                dt = dt1
            elif 0 <= dt2 <= width:
                dt = dt2
            else:
                dt = 0.0
            
        t = t_i + dt
        
    else:
        raise ValueError("Mode must be 'pwc' or 'pwl'")
        
    return t
```

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** Not given in the sources. [G]
- **Scaling:** Not given in the sources. [G]
- **Strengths:** Analytical integration allows for differentiable rendering and efficient sample generation [S1, unofficial]. Non-negative density fields ensure monotonic integrals [S1, unofficial][S2, unofficial].
- **Limitations:** Accuracy depends on grid resolution [S1, unofficial][S2, unofficial].
- **When to use:** When differentiable volume sampling is required and the density field can be approximated by piecewise functions [S1, unofficial][S2, unofficial].
- **When not to use:** Not given in the sources. [G]

## Background
The method was introduced in "Differentiable Rendering with Reparameterized Volume Sampling" [S1, unofficial][S2, unofficial] in 2023. It builds on the idea of approximating the density field to enable analytical computation of the cumulative opacity integral, which is then inverted to generate samples [S1, unofficial][S2, unofficial]. This approach is particularly useful in differentiable rendering pipelines where gradients with respect to the density field are needed [S1, unofficial].

## Sources
[S1] Differentiable Rendering with Reparameterized Volume Sampling, https://doi.org/10.48550/arxiv.2302.10970, fetched 2026-10-26 (unofficial)
[S2] Differentiable Rendering With Reparameterized Volume Sampling, https://openreview.net/pdf?id=zHSaBQtj-l, fetched 2026-10-29 (unofficial)
