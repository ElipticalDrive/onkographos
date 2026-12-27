# Isolation and Iterative Root Finding

Also called: Isolation method, New intersection algorithm

## Overview
Isolation and Iterative Root Finding is a ray-voxel intersection algorithm for isosurfaces that combines root isolation via derivative analysis with iterative refinement [S1, unofficial]. It solves the problem of finding the first intersection of a viewing ray with a trivariate polynomial isosurface within a voxel, aiming to be as fast as Neubauer's method but as correct as Schwarze's Analytic Inversion [S1, unofficial]. It distinguishes itself by guaranteeing exactly one root in the final search interval through extrema isolation, ensuring numerical stability and correctness without the complexity of full analytic root solving [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Ray segment parameter range $[t_{in}, t_{out}]$, polynomial coefficients $A, B, C, D$ for $f(t) = At^3 + Bt^2 + Ct + D$, and isovalue offset $f_{target}$ [S1, unofficial].
- Output: Intersection parameter $t_{hit}$ or NO HIT [S1, unofficial].

**Data Structures:**
- Floating-point variables $t_0, t_1, f_0, f_1$ for the current search interval endpoints and function values [S1, unofficial].
- Floating-point variables $e_0, e_1$ for the extrema [S1, unofficial].

**Steps:**
1. Initialize the search interval to the full ray segment: $t_0 = t_{in}$, $t_1 = t_{out}$, $f_0 = f(t_0)$, $f_1 = f(t_1)$ [S1, unofficial].
2. Find extrema by solving $f'(t) = 3At^2 + 2Bt + C = 0$ [S1, unofficial].
3. If real extrema exist, step through the segments they define to isolate the root interval [S1, unofficial].
4. If the final interval endpoints have the same sign, return NO HIT [S1, unofficial].
5. Refine the root using repeated linear interpolation for a fixed number of iterations [S1, unofficial].
6. Return the final estimate [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def f(t, A, B, C, D):
    return A * t**3 + B * t**2 + C * t + D

def isolation_iterative_root_finding(t_in, t_out, A, B, C, D, N=3):
    t0, t1 = t_in, t_out
    f0, f1 = f(t0, A, B, C, D), f(t1, A, B, C, D)
    
    # Solve f'(t) = 3At^2 + 2Bt + C = 0
    disc = 4 * B**2 - 12 * A * C
    if disc >= 0:
        sqrt_disc = math.sqrt(disc)
        e0 = (-2 * B - sqrt_disc) / (6 * A)
        e1 = (-2 * B + sqrt_disc) / (6 * A)
        if e0 > e1:
            e0, e1 = e1, e0
        if e0 >= t0 and e0 <= t1:
            f_e0 = f(e0, A, B, C, D)
            if math.copysign(1, f_e0) == math.copysign(1, f0):
                t0, f0 = e0, f_e0
            else:
                t1, f1 = f_e0, f_e0
        if e1 >= t0 and e1 <= t1:
            f_e1 = f(e1, A, B, C, D)
            if math.copysign(1, f_e1) == math.copysign(1, f0):
                t0, f0 = e1, f_e1
            else:
                t1, f1 = f_e1, f_e1
    if math.copysign(1, f0) == math.copysign(1, f1):
        return "NO HIT"
        
    # Repeated linear interpolation
    for _ in range(N):
        denom = f1 - f0
        if denom == 0:
            break
        t = t0 + (t1 - t0) * (-f0) / denom
        f_t = f(t, A, B, C, D)
        if math.copysign(1, f_t) == math.copysign(1, f0):
            t0, f0 = t, f_t
        else:
            t1, f1 = t, f_t
    return t0 + (t1 - t0) * (-f0) / (f1 - f0)
```

**Formulas:**
- Polynomial: $f(t) = At^3 + Bt^2 + Ct + D$ [S1, unofficial].
- Derivative: $f'(t) = 3At^2 + 2Bt + C$ [S1, unofficial].
- Discriminant: $\Delta = 4B^2 - 12AC$ [G].
- Extrema: $e_{0,1} = \frac{-2B \mp \sqrt{\Delta}}{6A}$ [G].
- Linear interpolation: $t = t_0 + (t_1 - t_0) \frac{-f_0}{f_1 - f_0}$ [S1, unofficial].

**Parameters:**
- $N$: Number of interpolation iterations. Typical values are 2 or 3 [S1, unofficial]. A fixed number is usually faster than an adaptive termination criterion [S1, unofficial].

**Edge Cases and Pitfalls:**
- If $A=0$, the polynomial is quadratic or lower; the derivative is linear, yielding at most one extremum [G].
- Precision issues may arise if $f_1 \approx f_0$, leading to division by zero in the interpolation step [G].
- The algorithm guarantees correctness by isolating the root interval via extrema, ensuring exactly one root lies within the final search bounds [S1, unofficial].

## Subtopics

### [de Casteljau-based root finding](1596-de-casteljau-based-root-finding.md)
A root finding algorithm for polynomials in Bernstein form that isolates roots by recursively subdividing the control polygon using the de Casteljau algorithm at the intersection with the zero axis. It solves the problem of efficiently computing the first intersection of a viewing ray with an isosurface defined by trivariate polynomials. It distinguishes itself from sibling methods like [Neubauer Iterative Root Finder](2422-neubauer-iterative-root-finder.md) and Sturm Series approaches by offering quadratic convergence with constant memory usage and no index operations, making it highly suitable for GPU architectures where diverging branches and memory growth are detrimental.

### [Neubauer Iterative Root Finder](2422-neubauer-iterative-root-finder.md)
The Neubauer Iterative Root Finder is a numerical method for finding the intersection of a ray with a voxel boundary defined by a polynomial. It solves the problem of determining the entry and exit points of a ray through a volume cell by iteratively refining the search interval until a sign change in the polynomial is detected. It is distinguished from analytical solvers like Schwarze's cubic solver by being slightly faster in practice and yielding numerically stable results in single-precision arithmetic.

### Sturm Series root finding
A root finding approach based on Sturm Series working in power form [S2]. It uses the Sturm Series to count multiplicities of roots in a given interval and employs binary subdivision of the search interval [S2]. The algorithm computes the Sturm Series at the beginning, evaluates it once per iteration, and subdivides the interval [S2]. Pitfalls include numerical problems natural for power form implementations becoming more severe with more iterations [S2]. Complexity features exponential convergence with constant memory consumption during iteration, but high overall memory consumption as the whole Sturm Series must be kept in memory [S2]. For degree 9 (tri-cubic), execution time is 0.077 (relative), MSE 0.003, max err 1.0 [S2].

## Operating characteristics
- **Time Complexity:** Roughly a factor of three faster than Schwarze's Analytic Inversion [S1, unofficial]. The approach requires computing polynomial coefficients and extrema, which adds overhead compared to Neubauer's method if the polynomial is not already available [S1, unofficial].
- **Memory Complexity:** Constant memory usage, requiring only a few floating-point variables for the interval and extrema [S1, unofficial].
- **Measured Performance:** Provides the same guarantees on correctness as Schwarze's method but with better numerical stability [S1, unofficial]. It is well-suited for SIMD implementation due to simple control flow compared to Schwarze's method [S1, unofficial].
- **Strengths:** Correctness guarantees (isolates exactly one root), numerical stability, speed, SIMD friendliness [S1, unofficial].
- **Limitations:** Requires computing polynomial coefficients and extrema, which adds overhead compared to Neubauer's method if the polynomial is not already available [S1, unofficial].
- **When to use:** When correctness and stability are critical, and performance is important, especially on SIMD hardware [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
The method is described as a "new intersection algorithm" derived to address the trade-off between speed and correctness in ray-voxel intersection for isosurface rendering [S1, unofficial]. It builds on the observation that repeated linear interpolation is reliable if the start interval contains exactly one root, and that roots can be isolated by computing the extrema of the polynomial [S1, unofficial]. The approach was designed to be SIMD-friendly and to provide the correctness guarantees of analytic solvers like Schwarze's method while being roughly a factor of three faster [S1, unofficial].

## Sources
[S1] Fast and Accurate Ray-Voxel Intersection Techniques for Iso-Surface Ray ..., https://www.sci.utah.edu/~wald/Publications/2004/iso/IsoIsec_VMV2004.pdf, fetched 2026-10-29 (unofficial)
[S2] Wavelet-based Multiresolution Isosurface Rendering, https://doi.org/10.2312/vg/vg10/013-020, fetched 2026-10-26
