# Piecewise Density Approximation for Reparameterized Sampling

Also called: PWC approximation, PWL approximation, Piecewise Constant Approximation

## Overview
Piecewise Density Approximation for Reparameterized Sampling analytically inverts the cumulative opacity function $F_r(t)$ by approximating the density field $\sigma_r(t)$ along a ray as piecewise constant or piecewise linear on a fixed grid [S1, unofficial][S2, unofficial]. This enables closed-form computation of the integral $\int \sigma_r(s) ds$, allowing volume sample generation via inverse transform sampling without iterative root-finding [S1, unofficial][S2, unofficial]. It differs from sibling methods like [Piecewise Linear Opacity Mapping with Gradient Scaling](1335-piecewise-linear-opacity-mapping-with-gradient-scaling.md) and [Piecewise Linear Opacity Approximation](23186-piecewise-linear-opacity-approximation.md) by approximating the density field directly to construct the integral, rather than approximating the opacity function $F_r(t)$ or its inverse directly [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- Grid points $t_0, t_1, \dots, t_m$ such that $t_0 = t_n$ (near plane) and $t_m = t_f$ (far plane), with $t_i < t_{i+1}$ [S1, unofficial][S2, unofficial].
- A density query function $\sigma_r(t)$ [S1, unofficial][S2, unofficial].
- A random sample $u \sim U[0, 1]$ [S1, unofficial][S2, unofficial].
- Target opacity factor $y_f$ [S1, unofficial][S2, unofficial].

**Outputs:**
- Sample location $t$ on the ray such that the cumulative opacity from $t_n$ to $t$ matches the target derived from $u$ [S1, unofficial][S2, unofficial].

**Data Structures:**
- Grid: An array of $m+1$ floating-point values $[t_0, t_1, \dots, t_m]$ [S1, unofficial][S2, unofficial].
- Precomputed densities: For Piecewise Constant (PWC), an array of $m$ values $\sigma_r(\hat{t}_j)$ where $\hat{t}_j$ is a sample point in bin $j$ [S1, unofficial][S2, unofficial]. For Piecewise Linear (PWL), an array of $m+1$ values $\sigma_r(t_j)$ at grid points [S1, unofficial][S2, unofficial].

**Steps:**

1. **Grid Construction:** Define the grid points $t_0, \dots, t_m$ [S1, unofficial][S2, unofficial].
2. **Density Sampling:**
   - **For PWC:** For each bin $j \in \{1, \dots, m\}$, pick a point $\hat{t}_j \in [t_{j-1}, t_j]$ (e.g., randomly or at the center) and compute $\sigma_j = \sigma_r(\hat{t}_j)$ [S1, unofficial][S2, unofficial].
   - **For PWL:** Compute $\sigma_j = \sigma_r(t_j)$ for all $j \in \{0, \dots, m\}$ [S1, unofficial][S2, unofficial].
3. **Integral Approximation:** Compute the cumulative integral approximation $I(t) = \int_{t_n}^t \sigma_r(s) ds$ for a given $t \in [t_i, t_{i+1})$ [S1, unofficial][S2, unofficial].
   - **PWC ($I_0$):**
     $$ I_0(t) = \sum_{j=1}^{i} \sigma_j (t_j - t_{j-1}) + \sigma_i (t - t_i) $$
     where $\sigma_j = \sigma_r(\hat{t}_j)$ [S1, unofficial][S2, unofficial].
   - **PWL ($I_1$):**
     $$ I_1(t) = \sum_{j=1}^{i-1} \frac{\sigma_j + \sigma_{j-1}}{2} (t_j - t_{j-1}) + \frac{\sigma_i + \bar{\sigma}_r(t)}{2} (t - t_i) $$
     where $\bar{\sigma}_r(t)$ is the linearly interpolated density at $t$:
     $$ \bar{\sigma}_r(t) = \sigma_i \frac{t_{i+1}-t}{t_{i+1}-t_i} + \sigma_{i+1} \frac{t-t_i}{t_{i+1}-t_i} $$
     [S2, unofficial].
4. **Inverse Opacity Calculation:** The cumulative opacity is $F_r(t) = 1 - \exp(-I(t))$ [S1, unofficial][S2, unofficial]. To find $t$ for a given $u$, solve for $t$ in:
   $$ y_f u = 1 - \exp(-I(t)) $$
   Rearranging gives:
   $$ -\log(1 - y_f u) = I(t) $$
   Let $Y = -\log(1 - y_f u)$ [S1, unofficial][S2, unofficial].
5. **Solving for $t$:**
   - Find the bin index $i$ such that $I(t_{i-1}) \le Y < I(t_i)$ [S1, unofficial][S2, unofficial].
   - **For PWC:** $I_0(t)$ is piecewise linear [S1, unofficial][S2, unofficial]. Solve $Y = I_0(t_{i-1}) + \sigma_i (t - t_{i-1})$ for $t$:
     $$ t = t_{i-1} + \frac{Y - I_0(t_{i-1})}{\sigma_i} $$
     [S1, unofficial][S2, unofficial].
   - **For PWL:** $I_1(t)$ is piecewise quadratic [S1, unofficial][S2, unofficial]. Solve the quadratic equation derived from $I_1(t) = Y$ within bin $i$ [S1, unofficial][S2, unofficial]. The equation is of the form $A t^2 + B t + C = 0$ [G]. Since $I_1(t)$ is monotonic for non-negative density, there is a unique solution in the bin [S1, unofficial][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def piecewise_density_approximation_inverse(t_grid, sigma_query, u, y_f, mode='pwc'):
    """
    Compute sample location t for reparameterized volume sampling.
    
    Args:
        t_grid: List of grid points [t_0, ..., t_m].
        sigma_query: Function sigma_r(t) returning density.
        u: Random sample in [0, 1].
        y_f: Target opacity factor.
        mode: 'pwc' for piecewise constant, 'pwl' for piecewise linear.
        
    Returns:
        t: Sample location on the ray.
    """
    m = len(t_grid) - 1
    t_n = t_grid[0]
    t_f = t_grid[m]
    
    # Calculate target integral value Y
    val = 1.0 - y_f * u
    if val <= 0:
        return t_f
    Y = -math.log(val)
    
    if mode == 'pwc':
        # Precompute densities for PWC
        sigma_pwc = []
        for j in range(m):
            t_mid = (t_grid[j] + t_grid[j+1]) / 2.0
            sigma_pwc.append(sigma_query(t_mid))
            
        # Compute cumulative integrals at grid points
        I_grid = [0.0] * (m + 1)
        current_I = 0.0
        for j in range(m):
            delta = t_grid[j+1] - t_grid[j]
            current_I += sigma_pwc[j] * delta
            I_grid[j+1] = current_I
            
        # Find bin i such that I_grid[i-1] <= Y < I_grid[i]
        i = 1
        while i < m and I_grid[i] < Y:
            i += 1
        if i == m and Y >= I_grid[m]:
            return t_f
            
        # Solve for t in bin i-1
        sigma_i = sigma_pwc[i-1]
        if sigma_i == 0:
            return t_grid[i-1]
            
        t = t_grid[i-1] + (Y - I_grid[i-1]) / sigma_i
        return t
        
    elif mode == 'pwl':
        # Precompute densities at grid points for PWL
        sigma_pwl = [sigma_query(t) for t in t_grid]
        
        # Compute cumulative integrals at grid points
        I_grid = [0.0] * (m + 1)
        current_I = 0.0
        for j in range(m):
            delta = t_grid[j+1] - t_grid[j]
            area = (sigma_pwl[j] + sigma_pwl[j+1]) / 2.0 * delta
            current_I += area
            I_grid[j+1] = current_I
            
        # Find bin i such that I_grid[i-1] <= Y < I_grid[i]
        i = 1
        while i < m and I_grid[i] < Y:
            i += 1
        if i == m and Y >= I_grid[m]:
            return t_f
            
        # Solve for t in bin i-1
        a = t_grid[i-1]
        b = t_grid[i]
        delta = b - a
        sigma_i = sigma_pwl[i-1]
        sigma_ip1 = sigma_pwl[i]
        S_diff = sigma_ip1 - sigma_i
        
        # Equation: Y = I_grid[i-1] + sigma_i * (t-a) + (S_diff / (2*delta)) * (t-a)^2
        # Let x = t - a
        # (S_diff / (2*delta)) * x^2 + sigma_i * x + (I_grid[i-1] - Y) = 0
        A = S_diff / (2.0 * delta)
        B = sigma_i
        C = I_grid[i-1] - Y
        
        if abs(A) < 1e-9:
            if abs(B) < 1e-9:
                return a
            x = -C / B
        else:
            discriminant = B*B - 4*A*C
            if discriminant < 0:
                return a
            sqrt_disc = math.sqrt(discriminant)
            x1 = (-B + sqrt_disc) / (2*A)
            x2 = (-B - sqrt_disc) / (2*A)
            
            if 0 <= x1 <= delta:
                x = x1
            elif 0 <= x2 <= delta:
                x = x2
            else:
                x = x1 if x1 < x2 else x2
                
        t = a + x
        return t
    else:
        raise ValueError("Mode must be 'pwc' or 'pwl'")
```

**Parameters:**
- Grid resolution $m$: Not given in the sources. [G]
- $y_f$: Target opacity factor used in the inverse transform sampling equation [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Density:** If $\sigma_r(t) = 0$ in a bin, the integral does not increase. In PWC, division by zero occurs if $\sigma_i = 0$. Handle by checking for zero density and returning the start of the bin [G].
- **Boundary Conditions:** Ensure $t$ is clamped to $[t_n, t_f]$ [S1, unofficial][S2, unofficial].
- **Precision:** The logarithm in $Y = -\log(1 - y_f u)$ can suffer from precision loss if $y_f u$ is close to 1. Use `log1p` if available [G].
- **Monotonicity:** The integral approximations $I_0(t)$ and $I_1(t)$ are monotonic if $\sigma_r(t) \ge 0$. If $\sigma_r(t)$ can be negative, the method may fail to find a unique solution [S1, unofficial][S2, unofficial].

## Subtopics

### [Piecewise Linear Opacity Mapping with Gradient Scaling](1335-piecewise-linear-opacity-mapping-with-gradient-scaling.md)
Approximates opacity directly with gradient scaling. Choose when gradient stability is critical.

### [Linear Opacity Interpolation](7016-linear-opacity-interpolation.md)
Simple linear interpolation of opacity. Choose for simplicity and speed.

### [Piecewise Linear Opacity Approximation](23186-piecewise-linear-opacity-approximation.md)
Approximates opacity with piecewise linear functions. Choose for better accuracy than linear interpolation.

### [Piecewise Quadratic Volume Rendering](23189-piecewise-quadratic-volume-rendering.md)
Uses quadratic density approximation. Choose for higher accuracy in smooth density fields.

### [Inline Uncertainty Rendering via 1D Transfer Functions](24314-inline-uncertainty-rendering-via-1d-transfer-functions.md)
Incorporates uncertainty into transfer functions. Choose when uncertainty visualization is needed.

## Operating characteristics
- **Time Complexity:** $O(m)$ to precompute densities and integrals, $O(\log m)$ or $O(1)$ to find the bin and solve for $t$ if precomputed lookup tables are used [G].
- **Memory Complexity:** $O(m)$ to store grid points and precomputed densities/integrals [S1, unofficial][S2, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales linearly with grid resolution $m$ [S1, unofficial][S2, unofficial].
- **Strengths:** Analytical solution avoids iterative root-finding; differentiable with respect to density field [S1, unofficial][S2, unofficial].
- **Limitations:** Approximation error depends on grid resolution and density variation; PWC may introduce aliasing; PWL requires solving quadratic equations [S1, unofficial][S2, unofficial].
- **When to Use:** When differentiable volume sampling is required and analytical inversion is preferred [S1, unofficial][S2, unofficial].
- **When Not to Use:** When high accuracy is needed with very low grid resolution; when density field is highly oscillatory [S1, unofficial][S2, unofficial].

## Background
The method was proposed in "Differentiable Rendering with Reparameterized Volume Sampling" [S1, unofficial][S2, unofficial]. It builds on the idea of approximating the density field to enable analytical integration and inversion of the opacity function [S1, unofficial][S2, unofficial]. The piecewise constant approximation is predominant in NeRF literature [S2, unofficial].

## Sources
[S1] Differentiable Rendering with Reparameterized Volume Sampling, https://doi.org/10.48550/arxiv.2302.10970, fetched 2026-10-26 (unofficial)
[S2] Differentiable Rendering With Reparameterized Volume Sampling, https://openreview.net/pdf?id=zHSaBQtj-l, fetched 2026-10-29 (unofficial)
