# Gradient-Aware Color Table Filtering

Also called: Gradient-Based Color Table Filtering (Hart et al.)

## Overview
Gradient-Aware Color Table Filtering is a refinement of color table filtering that uses the local noise gradient to improve accuracy [S2]. It estimates the range of noise values over a filter footprint to sample the color table [S1]. It differs from its sibling [Variance-Based Color Table Filtering](16457-variance-based-color-table-filtering.md) by relying on local gradient estimation rather than analytical variance loss [S2].

## How it works
**Inputs:** Noise function $N(u)$, color table $C(u)$, and filter size [S1, S2].
**Outputs:** Filtered color value [S2].
**Data Structures:** The color table $C$ is implemented as a 1D texture to enable MIP-mapping [S2].
**Steps:**
1. Evaluate the noise value $N(u)$ and its local gradient $\nabla N(u)$ at the sample point [S1].
2. Compute the interval size $\delta$ from the filter size and the maximum gradient of $C$ with respect to $u$, refined by the local noise gradient [S2].
3. Define the noise value interval as $[N(u) - \delta, N(u) + \delta]$ [S2].
4. Evaluate the color over this interval using MIP-mapping on the 1D color table [S2].
**Formulas:** The sampling interval is $[N(u) - \delta, N(u) + \delta]$ [S2]. The size $\delta$ depends on the filter size and the maximum gradient of $C$ with respect to $u$, refined by the local noise gradient [S2].
**Parameters:** Filter size determines the sampling footprint [S2]. Gradient computation uses finite differencing or analytical derivatives [S1].
**Edge Cases and Pitfalls:** A source of error is that the noise value and gradient are evaluated on the unfiltered noise [S1, S2].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gradient_aware_color_table_filtering(noise_func, color_table, u, filter_size):
    # Evaluate noise value and local gradient at sample point [S1]
    n_val = noise_func(u)
    # Gradient computed via finite differencing or analytically [S1]
    eps = 1e-6
    n_grad = (noise_func(u + eps) - noise_func(u - eps)) / (2 * eps)
    
    # Compute delta from filter size and max gradient of C w.r.t u, refined by local noise gradient [S2]
    # Exact formula for delta is not given in the sources [S1, S2]
    delta = 0.0  # Formula not provided in sources
    
    # Define noise value interval [S2]
    min_val = n_val - delta
    max_val = n_val + delta
    
    # Evaluate color over interval using MIP-mapping on 1D color table [S2]
    # Standard MIP-map lookup approximated by linear interpolation over interval bounds
    color = (color_table[min_val] + color_table[max_val]) / 2.0
    
    return color
```

## Operating characteristics
- **Strengths:** Improves accuracy over basic color table filtering by incorporating local noise behavior [S2].
- **Limitations:** Error arises from evaluating noise and gradient on unfiltered noise [S1, S2].

## Background
Originated from Hart et al. [HCK99] as a refinement of color table filtering [S2]. It builds on the idea of evaluating color over a small interval using MIP-mapping, incorporating local noise gradient information [S1, S2].

## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
