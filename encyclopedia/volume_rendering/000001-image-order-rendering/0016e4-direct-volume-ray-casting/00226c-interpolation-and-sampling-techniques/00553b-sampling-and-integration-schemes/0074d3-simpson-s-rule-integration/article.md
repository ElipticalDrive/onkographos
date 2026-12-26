# Simpson's Rule Integration

Also called: Simpson's Rule Integration for Extinction Sampling, Simpson's Rule Integration of scattering, Simpson's Rule for Extinction Sampling

## Overview
Simpson's Rule Integration is a deterministic numerical quadrature method used to approximate the volume rendering integral, specifically for sampling the extinction function $\sigma_t(\mathbf{x})$ along a ray [S1, unofficial]. It addresses aliasing artifacts and firefly errors that arise when using lower-order approximations like Taylor series or insufficient sampling for large, sparse particles [S1, unofficial]. It is distinguished from sibling methods by applying quadratic interpolation within sub-intervals to achieve higher accuracy at a comparable cost, and it is preferred over large kernel PCF for softening volumetric shadows due to better quality-per-cost [S1, unofficial].

## How it works
**Inputs:**
*   Ray segment bounds $[t_{near}, t_{far}]$ (or $[z_{min}, z_{max}]$ in local particle coordinates) [S1, unofficial].
*   Number of integration steps $n$ (integer, $1 \le n \le 10$) [S1, unofficial].
*   Extinction function $\sigma_t(\mathbf{x})$ and transmittance/visibility terms $T_L(z)$, $T_V(z_{min}, z)$, and $Vis(z)$ sampled from a shadow map [S1, unofficial].

**Outputs:**
*   Approximated integral value for scattering/extinction contribution [S1, unofficial].

**Data Structures:**
*   No complex data structures required; relies on scalar arithmetic and function evaluations [S1, unofficial].

**Parameters:**
*   $n$: Number of Simpson's rule steps. Default is 1. Range is 1 to 10 [S1, unofficial].
*   Increasing $n$ from 1 to 2 causes a dramatic visual improvement; further increases offer marginal improvements, primarily visible in volumetric shadows [S1, unofficial].

**Algorithm:**
1.  Divide the integration interval $[a, b]$ into $n$ equal sub-intervals [S1, unofficial].
2.  For each sub-interval $[x_i, x_{i+1}]$, compute the midpoint $x_{mid} = \frac{x_i + x_{i+1}}{2}$ [G].
3.  Evaluate the integrand $f(x)$ at $x_i$, $x_{mid}$, and $x_{i+1}$, combining $\sigma_t(z)$, $T_L(z)$, $T_V(z_{min}, z)$, and $Vis(z)$ as defined in the parent context [S1, unofficial].
4.  Apply Simpson's rule to the sub-interval:
    $$I_i \approx \frac{h}{6} \left( f(x_i) + 4f(x_{mid}) + f(x_{i+1}) \right)$$
    where $h = \frac{b-a}{n}$ is the sub-interval width [S1, unofficial].
5.  Sum the results of all sub-intervals:
    $$I \approx \sum_{i=0}^{n-1} I_i$$
    [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simpsons_rule_integration(a, b, n, integrand_func):
    """
    Approximates the integral of integrand_func from a to b using Simpson's rule.
    Divides [a, b] into n sub-intervals and applies the basic 3-point rule to each.
    
    Args:
        a (float): Start of interval.
        b (float): End of interval.
        n (int): Number of sub-intervals (1 to 10).
        integrand_func (callable): Function f(x) returning the integrand value.
        
    Returns:
        float: Approximated integral value.
    """
    if n < 1:
        return 0.0
    
    h = (b - a) / n
    total = 0.0
    
    for i in range(n):
        x0 = a + i * h
        x1 = x0 + h
        x_mid = (x0 + x1) / 2.0
        
        f0 = integrand_func(x0)
        f_mid = integrand_func(x_mid)
        f1 = integrand_func(x1)
        
        total += (h / 6.0) * (f0 + 4.0 * f_mid + f1)
        
    return total
```

**Edge Cases and Pitfalls:**
*   **Under-sampling:** Low step counts ($n=1$) result in visible tetrahedron edges and aliasing artifacts when particles are large and few [S1, unofficial].
*   **Firefly Artifacts:** Lower-order methods like Taylor series integration produce firefly artifacts; Simpson's rule avoids these [S1, unofficial].
*   **Hole-like Shadows:** When viewing volumetric shadows head-on, they may appear as holes in the medium if extinction is not sampled correctly [S1, unofficial].
*   **Performance:** Frame time increases linearly with $n$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(n)$ per ray, where $n$ is the number of integration steps [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray [S1, unofficial].
*   **Measured Performance:** Frame time scales with screen resolution (e.g., 3.80 ms at 1920x1080) and increases linearly with $n$ [S1, unofficial].
*   **Strengths:** Eliminates firefly artifacts associated with Taylor series; provides better shadow softening than large kernel PCF at lower computational cost [S1, unofficial].
*   **Limitations:** Performance degrades linearly with step count; hole-like shadow artifacts may occur if not tuned [S1, unofficial].
*   **When to use:** When rendering large, sparse particles where aliasing is visible with low-order integration, and when shadow softening is required without the cost of large kernel PCF [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Simpson's Rule Integration was explored as an alternative to Taylor series integration in the context of volumetric rendering of particles [S1, unofficial]. The Taylor series method was found to be inaccurate, producing firefly artifacts [S1, unofficial]. Simpson's rule was chosen for its superior accuracy over Taylor series for computing scattering contributions $C_{scat}$ [S1, unofficial]. The method was implemented in a research artifact and dissertation by Sandilya Jandhyala [S1, unofficial].

## Sources
[S1] PDF Volumetric Rendering of Particle, https://jysandy.github.io/Sandilya-Jandhyala-Dissertation.pdf, fetched 2026-10-29 (unofficial)
