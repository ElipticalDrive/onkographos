# Piecewise Density Approximation for Reparameterized Sampling

Also called: PWC approximation, PWL approximation, Piecewise Constant Approximation

## Overview
This method approximates the density field $\sigma_r(t)$ along a ray as either piecewise constant or piecewise linear on a predefined grid to enable the analytical computation of the cumulative opacity integral [S2, unofficial]. By inverting this integral, it allows for the generation of volume samples via inverse opacity sampling, which is crucial for differentiable rendering pipelines [S1, unofficial]. It distinguishes itself from sibling methods by approximating the *density* function itself rather than the opacity or color functions directly, allowing for closed-form integration of the transmittance term [S1, S2, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Ray segment endpoints $t_n$ (near) and $t_f$ (far) [G].
*   A grid of points $t_0, t_1, \dots, t_m$ such that $t_n = t_0 < t_1 < \dots < t_m = t_f$ [S1, unofficial].
*   A density query function $\sigma_r(t)$ that returns the scalar density at position $t$ along the ray [S2, unofficial].
*   A target opacity value $y_f$ (typically the opacity at the far end, $F_r(t_f)$) [S1, unofficial].
*   A uniform random sample $u \sim U[0, 1]$ [S1, unofficial].

**Outputs:**
*   For **Piecewise Constant (PWC)**: The cumulative integral approximation $I_0(t)$ and the sample location $t$ corresponding to $u$ [S2, unofficial].
*   For **Piecewise Linear (PWL)**: The cumulative integral approximation $I_1(t)$ and the sample location $t$ corresponding to $u$ [S2, unofficial].

### Data Structures
*   **Grid**: An array of $m+1$ floating-point values $[t_0, t_1, \dots, t_m]$ [S1, unofficial].
*   **Density Values**:
    *   For PWC: An array of $m$ values $[\sigma_r(\hat{t}_1), \dots, \sigma_r(\hat{t}_m)]$, where $\hat{t}_j$ is a representative point in bin $j$ [S2, unofficial].
    *   For PWL: An array of $m+1$ values $[\sigma_r(t_0), \dots, \sigma_r(t_m)]$ [S2, unofficial].

### Steps

#### 1. Construct the Density Approximation
Define the grid $t_0, \dots, t_m$ [S1, unofficial].

**For Piecewise Constant (PWC):**
1.  For each bin $j \in \{1, \dots, m\}$, select a point $\hat{t}_j$ within the interval $[t_{j-1}, t_j]$ [S2, unofficial].
2.  Query the density at this point: $\sigma_j = \sigma_r(\hat{t}_j)$ [S2, unofficial].

**For Piecewise Linear (PWL):**
1.  Query the density at all grid points: $\sigma_j = \sigma_r(t_j)$ for $j \in \{0, \dots, m\}$ [S2, unofficial].

#### 2. Compute the Cumulative Integral Approximation
Let $I(t)$ be the approximation of $\int_{t_n}^t \sigma_r(s) ds$ [S1, unofficial].

**PWC Integral $I_0(t)$:**
For a target time $t \in [t_i, t_{i+1})$, the integral is the sum of rectangular areas:
$$ I_0(t) = \sum_{j=1}^{i} \sigma_r(\hat{t}_j)(t_j - t_{j-1}) + \sigma_r(\hat{t}_i)(t - t_i) $$
where $\hat{t}_j$ is the representative point for bin $j$ [S1, S2, unofficial].

**PWL Integral $I_1(t)$:**
For a target time $t \in [t_i, t_{i+1})$, the integral is the sum of trapezoidal areas [S1, unofficial]. First, compute the interpolated density $\bar{\sigma}_r(t)$ at $t$:
$$ \bar{\sigma}_r(t) = \sigma_r(t_i) \frac{t_{i+1}-t}{t_{i+1}-t_i} + \sigma_r(t_{i+1}) \frac{t-t_i}{t_{i+1}-t_i} $$
Then, the cumulative integral is:
$$ I_1(t) = \sum_{j=1}^{i-1} \frac{\sigma_r(t_j) + \sigma_r(t_{j-1})}{2} (t_j - t_{j-1}) + \frac{\sigma_r(t_i) + \bar{\sigma}_r(t)}{2} (t - t_i) $$
Note: If $i=1$, the summation is empty [G].

#### 3. Inverse Opacity Sampling
To find the sample location $t$ corresponding to a uniform random sample $u \in [0, 1]$, solve for $t$ in the equation:
$$ y_f u = 1 - \exp(-I(t)) $$
Rearranging gives:
$$ I(t) = -\log(1 - y_f u) $$
Let $Y = -\log(1 - y_f u)$. We must find $t$ such that $I(t) = Y$ [S1, unofficial]. Since $I(t)$ is monotonic, we can find the bin containing the solution and solve the local equation [S1, unofficial].

**Finding the Bin:**
Iterate through bins $k=1, \dots, m$ to find the smallest $k$ such that $I(t_k) \ge Y$ [G]. Let this bin be $[t_{k-1}, t_k]$ [G].

**Solving for $t$:**

*   **PWC Case (Linear Equation):**
    Inside bin $k$, $I_0(t)$ is linear:
    $$ I_0(t) = I_0(t_{k-1}) + \sigma_r(\hat{t}_k)(t - t_{k-1}) $$
    Set $I_0(t) = Y$ and solve for $t$:
    $$ t = t_{k-1} + \frac{Y - I_0(t_{k-1})}{\sigma_r(\hat{t}_k)} $$
    If $\sigma_r(\hat{t}_k) = 0$, the density is zero in this bin; return $t_k$ as a degenerate case [G].

*   **PWL Case (Quadratic Equation):**
    Inside bin $k$, $I_1(t)$ is quadratic in $t$ [S1, unofficial]. Let $\delta_k = t_k - t_{k-1}$ [G]. The interpolated density is $\bar{\sigma}_r(t) = \sigma_r(t_{k-1}) + \frac{\sigma_r(t_k) - \sigma_r(t_{k-1})}{\delta_k}(t - t_{k-1})$ [S2, unofficial]. The integral over the partial bin is:
    $$ \text{Partial} = \frac{\sigma_r(t_{k-1}) + \bar{\sigma}_r(t)}{2} (t - t_{k-1}) $$
    Let $A = \sigma_r(t_{k-1})$ and $B = \sigma_r(t_k)$ [G]. Then $\bar{\sigma}_r(t) = A + \frac{B-A}{\delta_k}(t - t_{k-1})$ [G].
    $$ \text{Partial} = A(t - t_{k-1}) + \frac{B-A}{2\delta_k}(t - t_{k-1})^2 $$
    Let $t' = t - t_{k-1}$ [G]. We solve:
    $$ \frac{B-A}{2\delta_k} (t')^2 + A t' + I_1(t_{k-1}) - Y = 0 $$
    This is a quadratic equation $a(t')^2 + b t' + c = 0$ with:
    $$ a = \frac{B-A}{2\delta_k}, \quad b = A, \quad c = I_1(t_{k-1}) - Y $$
    Solve for $t'$ using the quadratic formula. Since $I_1(t)$ is monotonic increasing, select the root that lies in $[0, \delta_k]$ [G]. Then $t = t_{k-1} + t'$ [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def piecewise_density_approximation(ray_near, ray_far, grid, density_func, y_f, u, mode='pwc'):
    """
    Computes the sample location t on a ray using piecewise density approximation.
    
    Args:
        ray_near: float, t_n
        ray_far: float, t_f
        grid: list of floats, [t_0, ..., t_m] where t_0 = ray_near, t_m = ray_far
        density_func: callable, returns density sigma_r(t)
        y_f: float, target opacity at far end (F_r(t_f))
        u: float, uniform random sample in [0, 1]
        mode: str, 'pwc' or 'pwl'
        
    Returns:
        float, sample location t
    """
    m = len(grid) - 1
    t_n = grid[0]
    t_f = grid[m]
    
    # Precompute target integral value Y
    # I(t) = -log(1 - y_f * u)
    # Guard against log(0) if y_f*u == 1
    val = 1.0 - y_f * u
    if val <= 0:
        return t_f # Degenerate case: sample at far end [G]
    Y = -math.log(val)
    
    if mode == 'pwc':
        # PWC: Pick representative points
        # Using midpoint as a deterministic choice [G]
        sigmas = []
        for j in range(m):
            t_mid = (grid[j] + grid[j+1]) / 2.0
            sigmas.append(density_func(t_mid))
            
        # Compute cumulative integrals at grid points
        I_vals = [0.0] * (m + 1)
        current_I = 0.0
        for j in range(m):
            delta = grid[j+1] - grid[j]
            current_I += sigmas[j] * delta
            I_vals[j+1] = current_I
            
        # Find bin k such that I_vals[k-1] <= Y < I_vals[k]
        k = 0
        for j in range(1, m + 1):
            if I_vals[j] >= Y:
                k = j
                break
        else:
            # Y is beyond the last grid point
            return t_f
            
        # Solve linear equation in bin k
        # I(t) = I_vals[k-1] + sigmas[k-1] * (t - grid[k-1])
        sigma_k = sigmas[k-1]
        if sigma_k == 0:
            return grid[k] # Zero density, return end of bin [G]
        t = grid[k-1] + (Y - I_vals[k-1]) / sigma_k
        
    elif mode == 'pwl':
        # PWL: Compute densities at grid points
        sigmas = [density_func(t) for t in grid]
        
        # Compute cumulative integrals at grid points
        I_vals = [0.0] * (m + 1)
        current_I = 0.0
        for j in range(1, m + 1):
            # Trapezoidal rule for full bin j-1 to j
            delta = grid[j] - grid[j-1]
            area = (sigmas[j-1] + sigmas[j]) / 2.0 * delta
            current_I += area
            I_vals[j] = current_I
            
        # Find bin k such that I_vals[k-1] <= Y < I_vals[k]
        k = 0
        for j in range(1, m + 1):
            if I_vals[j] >= Y:
                k = j
                break
        else:
            return t_f
            
        # Solve quadratic equation in bin k
        # Let t' = t - grid[k-1]
        # a * t'^2 + b * t' + c = 0
        t_prev = grid[k-1]
        t_curr = grid[k]
        sigma_prev = sigmas[k-1]
        sigma_curr = sigmas[k]
        delta = t_curr - t_prev
        
        a = (sigma_curr - sigma_prev) / (2.0 * delta)
        b = sigma_prev
        c = I_vals[k-1] - Y
        
        # Solve quadratic
        if abs(a) < 1e-9:
            # Linear case (constant density)
            if abs(b) < 1e-9:
                return t_curr # Zero density [G]
            t_prime = -c / b
        else:
            discriminant = b*b - 4*a*c
            if discriminant < 0:
                return t_curr # Should not happen if monotonic [G]
            sqrt_disc = math.sqrt(discriminant)
            # Two roots, pick the one in [0, delta]
            t_prime1 = (-b + sqrt_disc) / (2*a)
            t_prime2 = (-b - sqrt_disc) / (2*a)
            
            if 0 <= t_prime1 <= delta:
                t_prime = t_prime1
            elif 0 <= t_prime2 <= delta:
                t_prime = t_prime2
            else:
                # Fallback, should not happen for valid inputs
                t_prime = 0
                
        t = t_prev + t_prime
        
    else:
        raise ValueError("Mode must be 'pwc' or 'pwl'")
        
    return t
```

### Parameters and Edge Cases
*   **Grid Resolution**: The accuracy of the approximation depends on the number of grid points $m$ [G].
*   **Non-negativity**: For non-negative density fields, the approximations remain non-negative [S1, S2, unofficial].
*   **Zero Density**: If $\sigma_r(\hat{t}_k) = 0$ in PWC, division by zero occurs; return the end of the bin or handle as a transparent region [G].
*   **Degenerate Quadratic**: If $a \approx 0$ in PWL, the density is effectively constant in the bin, reducing to a linear equation [G].
*   **Boundary Conditions**: If $Y$ exceeds the total integral $I(t_f)$, return $t_f$ [G].

## Operating characteristics

### Time and Memory Complexity
*   **Time**: $O(m)$ to compute the cumulative integrals and find the bin, where $m$ is the number of grid bins [G]. Solving for $t$ is $O(1)$ (linear or quadratic formula) [G].
*   **Memory**: $O(m)$ to store the grid, density values, and cumulative integrals [G].

### Strengths and Limitations
*   **Strengths**:
    *   Enables analytical integration of the transmittance term, avoiding numerical quadrature errors [S1, S2, unofficial].
    *   Fully differentiable with respect to the density field, allowing gradient-based optimization in differentiable rendering [S2, unofficial].
*   **Limitations**:
    *   Approximation error depends on grid resolution [G].
    *   Requires querying the density function at grid points or representative points, which can be costly if the density function is complex [G].
    *   The PWL case involves solving a quadratic equation, which is slightly more complex than the PWC linear case [S1, S2, unofficial].

### When to Use
*   Use when differentiable rendering is required and the density field is smooth enough to be well-approximated by piecewise constant or linear functions [G].
*   Use when variance reduction via importance sampling (inverse opacity) is desired [G].
*   Avoid if the density field has very high-frequency details that require a very fine grid, leading to excessive memory and compute costs [G].

## Background

### Origin and History
The method is described in the paper "Differentiable Rendering with Reparameterized Volume Sampling" [S1, S2, unofficial]. It builds on the idea of approximating the density field to enable analytical integration, a technique previously used in NeRF literature for volume rendering [S2, unofficial]. The specific application to reparameterized sampling (inverse opacity sampling) allows for differentiable sample generation [S1, unofficial].

### Usage
This method is used in differentiable volume rendering pipelines, particularly in neural radiance fields (NeRF) and other implicit representation-based rendering techniques, where gradients with respect to the underlying field are needed for optimization [S2, unofficial].

## Sources

[S1] Differentiable Rendering with Reparameterized Volume Sampling, https://doi.org/10.48550/arxiv.2302.10970, fetched 2026-10-26 (unofficial)
[S2] Differentiable Rendering With Reparameterized Volume Sampling, https://openreview.net/pdf?id=zHSaBQtj-l, fetched 2026-10-29 (unofficial)
