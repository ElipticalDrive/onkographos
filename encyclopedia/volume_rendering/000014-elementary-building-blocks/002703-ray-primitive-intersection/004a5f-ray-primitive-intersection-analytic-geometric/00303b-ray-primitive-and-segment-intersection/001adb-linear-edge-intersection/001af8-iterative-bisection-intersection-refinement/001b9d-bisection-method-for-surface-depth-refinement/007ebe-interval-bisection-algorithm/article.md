# Interval Bisection Algorithm

Also called: K-bisection, t-bisection

## Overview
The Interval Bisection Algorithm refines the intersection depth of a ray with an implicit surface by iteratively halving a search interval [S1]. It is distinguished from its sibling [Bracketed Newton Bisection](3349-bracketed-newton-bisection.md) by relying solely on interval width reduction without derivative information, and from its parent [Bisection Method for Surface Depth Refinement](1033-bisection-method-for-surface-depth-refinement.md) by its explicit handling of global precision constraints and SIMD coherence strategies [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An implicit function $F(t)$, an initial ray interval $[t_{min}, t_{max}]$ known to contain a root, a global user-specified ray-length precision $\epsilon$, and an optional range tolerance $\delta$ [S1].
*   **Output:** A refined interval or a single point estimate for the intersection depth [S1].

**Data Structures:**
The algorithm maintains a current search interval $[t_L, t_R]$ and corresponding function evaluations $F_L, F_R$ [G].

**Numbered Steps:**
1.  **Initialization:** Set $t_L = t_{min}$, $t_R = t_{max}$, and evaluate $F_L = F(t_L)$, $F_R = F(t_R)$ [G].
2.  **Depth Determination:** Determine the per-ray maximum bisection depth $d_{max}$ based on the global precision $\epsilon$ [S1].
3.  **Iteration:** For $i$ from $0$ to $d_{max} - 1$:
    a. **Convergence Check:** If the range interval width $\|F\|$ falls below $\delta$, terminate and return the midpoint [S1].
    b. **Bisection:** Compute the midpoint $t_{mid} = (t_L + t_R) / 2$ and evaluate $F_{mid} = F(t_{mid})$ [G].
    c. **Interval Update:** If $F_L \cdot F_{mid} < 0$, set $t_R = t_{mid}$ and $F_R = F_{mid}$; otherwise, set $t_L = t_{mid}$ and $F_L = F_{mid}$ [G].
4.  **Termination:** Return $(t_L + t_R) / 2$ as the refined intersection depth [G].

**Formulas:**
*   **Error Bound:** If a candidate ray interval $t$ contains a zero, the actual error is bounded by the interval width [S1]. The relationship between the maximum bisection depth and global precision is:
    $$ \epsilon_{actual} \leq \|\bar{t}\| = 2^{-d_{max}} \leq \epsilon \quad (17) $$
    This specifies an upper bound on the absolute error in ray space $t$ [S1].
*   **World Space Normalization:** To bound the relative error in world space, the ray-space error is normalized by scaling with the magnitude of the ray segment over the domain $\Omega$:
    $$ \text{World Error} \propto \|\bar{t}\| \cdot \|p_{exit} - p_{enter}\| $$
    where $p_{enter}$ and $p_{exit}$ are the entry and exit points of the ray segment [S1].

**Parameters:**
*   **$\epsilon$ (epsilon):** Global user-specified ray-length precision that determines $d_{max}$ [S1]. Typical default value is $2^{-11}$ for topologically correct rendering, while values like $2^{-22}$ are used for higher precision [S1].
*   **$\delta$ (delta):** User-specified tolerance that halts bisection only when the width of the interval $\|F\| < \delta$ [S1]. This is an adaptive convergence criterion based on range interval width [S1].

**Edge Cases and Pitfalls:**
*   **Gauging $\delta$:** Using $\delta$ for convergence is difficult for users to gauge because range interval width varies widely by function, unlike domain-space $\epsilon$ [S1].
*   **Precision Sensitivity:** For implicit functions with high bound overestimation (e.g., Mitchell and Barth Decic surfaces), low precision $\epsilon$ can lead to topological errors [S1]. Refining $\epsilon$ improves accuracy but may impact frame rate if convergence is not already effective [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def interval_bisection(F, t_min, t_max, epsilon, delta):
    t_L, t_R = t_min, t_max
    F_L, F_R = F(t_L), F(t_R)
    
    # Determine maximum bisection depth from global precision epsilon [G]
    d_max = math.ceil(math.log2(1.0 / epsilon))
    
    for _ in range(d_max):
        # Adaptive convergence criterion based on range interval width [S1]
        if abs(F_R - F_L) < delta:
            break
            
        t_mid = (t_L + t_R) / 2.0
        F_mid = F(t_mid)
        
        if F_mid == 0.0:
            return t_mid
            
        if F_L * F_mid < 0:
            t_R, F_R = t_mid, F_mid
        else:
            t_L, F_L = t_mid, F_mid
            
    return (t_L + t_R) / 2.0
```

## Operating characteristics
*   **Coherence and Performance:** Performance depends heavily on SIMD coherence [S1]. On CPUs, explicit spatial coherence benefits SSE algorithms [S1]. On GPUs, instruction-level coherence is critical; marching along the major K-axis (K-marching) yields noticeable performance decreases compared to t-marching due to register usage and coherence requirements [S1].
*   **Convergence Behavior:** Range analysis algorithms (RAA) generally converge far more quickly than interval analysis (IA) given lesser bound overestimation at low $\epsilon$ [S1]. Refining $\epsilon$ has lesser impact on frame rate once RAA has effectively converged [S1].
*   **Strengths:** Robust convergence; guaranteed to find a root if a sign change exists; simple implementation [G].
*   **Limitations:** Slow convergence compared to derivative-based methods; sensitive to the choice of $\epsilon$ for complex implicit surfaces; potential loss of SIMD coherence in parallel implementations if not managed carefully [S1].

## Background
The Interval Bisection Algorithm is discussed in the context of fast ray tracing of arbitrary implicit surfaces [S1]. It is presented as a method to balance rendering quality and performance, particularly for surfaces with high bound overestimation [S1]. The algorithm's parameters and performance characteristics are evaluated on Mitchell and Barth Decic functions [S1]. Increasing $\epsilon$ generates progressively tighter convex hulls around the ideal surface at $\epsilon = 0$ [S1].

## Sources
[S1] Fast Ray Tracing of Arbitrary Implicit Surfaces with Interval and Range Analysis, https://www.sci.utah.edu/~knolla/cgrtia.pdf, fetched 2026-11-05
