# Neubauer Iterative Root Finder

Also called: Neubauer's method

## Overview
The Neubauer Iterative Root Finder is a numerical method for finding the intersection of a ray with a voxel boundary defined by a polynomial [S1][S2, unofficial]. It solves the problem of determining the entry and exit points of a ray through a volume cell by iteratively refining the search interval until a sign change in the polynomial is detected [S1][S2, unofficial]. It is distinguished from analytical solvers like Schwarze's cubic solver by being slightly faster in practice and yielding numerically stable results in single-precision arithmetic [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray segment parameterized by $t \in [t_{start}, t_{end}]$ within the cell, and a polynomial $P(t)$ representing the implicit surface function evaluated along the ray [S1][S2, unofficial].
*   **Output:** The parameter $t$ corresponding to the intersection point within the cell's valid parameter domain [S1][S2, unofficial].

**Data Structures:**
*   **Ray Segment:** Defined by start parameter $t_{start}$ and end parameter $t_{end}$ [G].
*   **Polynomial:** $P(t) = c_3 t^3 + c_2 t^2 + c_1 t + c_0$, where coefficients $c_i$ are precomputed for the specific cell [S1][S2, unofficial].
*   **Interval State:** Tracks $(t_{start}, t_{end}, P_{start})$ during refinement [G].

**Steps:**
1.  **Initialization:** Evaluate the polynomial at the interval boundaries: $P_{start} = P(t_{start})$ and $P_{end} = P(t_{end})$ [G]. Verify that $P_{start} \cdot P_{end} \le 0$ to ensure the root is bracketed [G].
2.  **Iteration:** While the interval width $t_{end} - t_{start}$ exceeds a tolerance $\epsilon$:
    a. Calculate the midpoint $t_{mid} = \frac{t_{start} + t_{end}}{2}$ [G].
    b. Evaluate the polynomial at the midpoint: $P_{mid} = P(t_{mid})$ [G].
    c. Check for sign change: If $P_{start} \cdot P_{mid} < 0$, the root lies in $[t_{start}, t_{mid}]$ [G]. Update $t_{end} = t_{mid}$ [G].
    d. Else, the root lies in $[t_{mid}, t_{end}]$ [G]. Update $t_{start} = t_{mid}$ and $P_{start} = P_{mid}$ [G].
3.  **Termination:** Return $t_{mid}$ (or $t_{start}$) as the intersection parameter [G].

**Formulas:**
*   Polynomial evaluation: $P(t) = c_3 t^3 + c_2 t^2 + c_1 t + c_0$ [S1][S2, unofficial].
*   Midpoint: $t_{mid} = 0.5 \times (t_{start} + t_{end})$ [G].
*   Sign check: $P(t_{start}) \times P(t_{mid}) < 0$ [G].

**Parameters:**
*   **Tolerance ($\epsilon$):** Not given in the sources [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The method is noted for being numerically stable in single-precision, avoiding the instability of analytical cubic solvers [S1][S2, unofficial].
*   **Unbracketed Roots:** If the initial interval endpoints yield polynomial values with the same sign ($P_{start} \cdot P_{end} > 0$), the bisection loop will converge to the wrong endpoint [G]. The caller must ensure the interval brackets the root or implement an interval expansion strategy [G].
*   **Degeneracies:** If the Jacobian is singular at the entry point, the method may fail [S3]. This is handled by shifting the entry point (see Subtopics) [S3].
*   **Boundary Intersection:** If the ray intersects the boundary of the volume block, the approximation might miss intersections [S3]. This is handled by clamping or stepping along the boundary (see Subtopics) [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def neubauer_root_finder(t_start, t_end, polynomial_coeffs, tolerance=1e-6):
    """
    Finds the root of the polynomial P(t) within [t_start, t_end] using bisection.
    Assumes the interval brackets the root (P(t_start) and P(t_end) have opposite signs).
    """
    def eval_poly(t, coeffs):
        c3, c2, c1, c0 = coeffs
        return ((c3 * t + c2) * t + c1) * t + c0

    p_start = eval_poly(t_start, polynomial_coeffs)
    p_end = eval_poly(t_end, polynomial_coeffs)

    # Guard against unbracketed roots (fixes convergence to wrong endpoint)
    if p_start * p_end > 0:
        return None

    while t_end - t_start > tolerance:
        t_mid = 0.5 * (t_start + t_end)
        p_mid = eval_poly(t_mid, polynomial_coeffs)

        if p_start * p_mid < 0:
            t_end = t_mid
        else:
            t_start = t_mid
            p_start = p_mid

    return 0.5 * (t_start + t_end)
```

## Subtopics

### [Newton–Raphson Voxel Intersection](9670-newton-raphson-voxel-intersection.md)
The Newton–Raphson Voxel Intersection method solves for the intersection of a ray with a voxel by finding the roots of the cubic equation defining the voxel's boundary surface. It builds on the polynomial split from Marmitt et al. [2004] but replaces the repeated linear interpolation used in the Marmitt method with Newton–Raphson iteration. This approach offers a balance between the speed of analytic solvers and the flexibility of iterative refinement, specifically designed to handle the precision requirements of ray-traced signed distance function (SDF) grids.

### Boundary Intersection Handling
Handling the case where the line between entry point $g_{In}$ and exit point $g_{Out}$ intersects the boundary of the volume block, which can cause surface approximation to miss intersections in tessellation [S3]. For Explicit Runge-Kutta methods, clamp the approximated solution values to remain in parameter domain $P$ [S3]. For Implicit Euler and Root Finding methods, the Newton-Raphson method fails to converge and repeatedly tries to exit the parameter domain $P$ [S3]. Solution: Detect this behavior and step along the boundary of the parameter domain until the view-ray is within the domain again [S3].

### Degeneracy Handling
Handling spline degeneracies where the Jacobian $J_\phi$ is singular at the entry point $g_{In}$, causing linear systems in root finding and ODE methods to have singular matrices [S3]. Find the new entry point $\tilde{g}_{In}$ in parameter domain $P$ using the root finding method with a different starting point for Newton-Raphson iterations: $x_0 = p_{In} + \epsilon \frac{p_{Out} - p_{In}}{\|p_{Out} - p_{In}\|_{L2}}$, with an appropriately chosen $\epsilon$ [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Compared to the analytical Schwarze cubic solver, this method is slightly faster and yields single-precision, numerically stable results [S1][S2, unofficial].
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The Neubauer Iterative Root Finder was proposed by Marmitt et al. [13], based on the Neubauer iterative root finder [S1].

## Sources
[S1] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.sci.utah.edu/~wald/Publications/2006/OctIso/octiso.pdf, fetched 2026-10-27
[S2] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S3] Interactive Isogeometric Volume Visualization with Pixel-Accurate Geometry, https://doi.org/10.1109/tvcg.2015.2430337, fetched 2026-10-28
