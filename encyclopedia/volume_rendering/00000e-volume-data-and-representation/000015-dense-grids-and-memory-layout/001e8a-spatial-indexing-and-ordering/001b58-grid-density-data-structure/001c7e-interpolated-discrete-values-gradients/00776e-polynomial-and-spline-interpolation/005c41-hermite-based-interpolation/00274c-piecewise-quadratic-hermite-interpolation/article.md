# Piecewise Quadratic Hermite Interpolation

Also called: Piecewise Quadratic Bézier Hermite Interpolation, Quadratic Polynomial Interpolation for SCALIS

## Overview
Piecewise Quadratic Hermite Interpolation is a method for interpolating a normalized scalar field within a 1D interval using two connected quadratic Bézier curves [S1]. It solves the incompatibility of single quadratic interpolation with four constraints (two values, two derivatives) by splitting the interval [S1]. The method offers higher numerical stability and efficiency than cubic interpolation while avoiding the missed-isosurface risks of standard polynomial approximations [S1]. It sets itself apart from [Hermite Interpolation of Scalar Fields](9450-hermite-interpolation-of-scalar-fields.md) by using a piecewise quadratic Bézier construction rather than a single cubic polynomial [S1]. It differs from [Tricubic Interpolation](14963-tricubic-interpolation.md) by operating on normalized fields with lower computational cost per interval [S1].

## How it works
**Inputs:**
*   Interval endpoints $t_{begin}, t_{end}$ with associated Hermite data $(h_1, h'_1)$ and $(h_2, h'_2)$, where $h$ is the normalized field value and $h'$ is the derivative with respect to the normalized parameter [S1].
*   Interval length $L = t_{end} - t_{begin}$ [S1].

**Outputs:**
*   Interpolated value $u(t)$ for any $t \in [t_{begin}, t_{end}]$ [S1].
*   Interpolated derivative $u'(t)$ [G].

**Data Structures:**
The method defines a 1D Bézier curve on each of two equal sub-intervals [S1]. Each quadratic Bézier curve is defined by three control points $Q_i = (x_i, y_i)$ [S1]. The abscissae $x_i$ are equally spaced [S1]. The ordinates $y_i$ are determined by Hermite constraints and continuity/smoothness conditions [S1]. Control points are indexed $Q_0$ to $Q_5$, where $Q_0, Q_1, Q_2$ define the first sub-interval and $Q_3, Q_4, Q_5$ define the second [S1].

**Steps:**
1.  **Subdivision:** Cut the initial interval $[t_{begin}, t_{end}]$ into two equal sub-parts [S1]. The midpoint is $t_{mid} = \frac{t_{begin} + t_{end}}{2}$ [G].
2.  **Endpoint Constraints:** Set the ordinates of the outer control points to satisfy the Hermite data at the interval boundaries [S1]. Specifically, $y_0 = h_1$ and $y_5 = h_2$ [S1]. The derivatives $h'_1$ and $h'_2$ constrain the slopes of the Bézier curves at the endpoints [S1]. For a quadratic Bézier curve with equally spaced abscissae, the derivative at the start is proportional to $y_1 - y_0$ and at the end to $y_2 - y_1$ [G]. Specifically, for the first curve (points $Q_0, Q_1, Q_2$) over half the interval length $L/2$, the derivative constraint implies a relationship between $y_1$ and $y_0$ [G].
3.  **Continuity and Smoothness:** Enforce $Q_2 = Q_3$ (continuity of value at $t_{mid}$) and require $Q_2$ (and thus $Q_3$) to lie on the line segment joining $Q_1$ and $Q_4$ (smoothness/derivative continuity) [S1].
4.  **Calculate Shared Control Point Ordinate:** Compute the ordinate $y_2 = y_3$ using the formula derived from the Hermite data and interval length [S1]:
    $$ y_2 = y_3 = \frac{1}{2}(h_1 + h_2) + \frac{L}{8}(h'_1 - h'_2) $$
    This value is also equal to the value returned by cubic polynomial interpolation at the middle of the range [S1].
5.  **Calculate Inner Control Points:** The ordinates $y_1$ and $y_4$ are determined by the derivative constraints at the endpoints and the geometry of the quadratic Bézier curves [S1]. For a quadratic Bézier curve with control points $P_0, P_1, P_2$ and parameter $t \in [0,1]$, the derivative at $t=0$ is $2(P_1 - P_0)$ [G]. Mapping this to the physical interval requires scaling by the interval length [G]. Let the local parameter for the first sub-interval be $s \in [0,1]$ [G]. The physical derivative is $\frac{dy}{dt} = \frac{dy}{ds} \frac{ds}{dt}$ [G]. Since the sub-interval length is $L/2$, $\frac{ds}{dt} = \frac{2}{L}$ [G].
    *   For the first curve: $h'_1 = \frac{2}{L} \cdot 2(y_1 - y_0) \implies y_1 = y_0 + \frac{L}{4}h'_1$ [G].
    *   For the second curve: $h'_2 = \frac{2}{L} \cdot 2(y_5 - y_4) \implies y_4 = y_5 - \frac{L}{4}h'_2$ [G].
6.  **Evaluation:** For a query point $t$:
    *   If $t \in [t_{begin}, t_{mid}]$, use the first Bézier curve defined by $Q_0, Q_1, Q_2$ [S1].
    *   If $t \in [t_{mid}, t_{end}]$, use the second Bézier curve defined by $Q_3, Q_4, Q_5$ [S1].
    *   The value is computed using standard quadratic Bézier basis functions [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def piecewise_quadratic_hermite_interpolate(t, t_begin, t_end, h1, h1_prime, h2, h2_prime):
    """
    Interpolate value at t using piecewise quadratic Hermite interpolation.
    
    Args:
        t: Query point in [t_begin, t_end]
        t_begin, t_end: Interval endpoints
        h1, h1_prime: Value and derivative at t_begin
        h2, h2_prime: Value and derivative at t_end
        
    Returns:
        Interpolated value u(t)
    """
    L = t_end - t_begin
    if L == 0:
        return h1  # Guard for degenerate interval [G]
    t_mid = (t_begin + t_end) / 2.0
    
    # Calculate control point ordinates
    y0 = h1
    y5 = h2
    
    # Shared control point ordinate (Q2 = Q3) [S1]
    y2 = 0.5 * (h1 + h2) + (L / 8.0) * (h1_prime - h2_prime)
    
    # Inner control point ordinates derived from derivative constraints [G]
    # For quadratic Bezier, derivative at start is 2*(P1-P0)/interval_length_local
    # Local interval length is L/2. Derivative dy/dt = dy/ds * ds/dt = 2*(y1-y0) * (2/L)
    # So h1_prime = 4/L * (y1 - y0) => y1 = y0 + L/4 * h1_prime [G]
    y1 = y0 + (L / 4.0) * h1_prime
    
    # Derivative at end is 2*(P2-P1)/interval_length_local [G]
    # h2_prime = 4/L * (y5 - y4) => y4 = y5 - L/4 * h2_prime [G]
    y4 = y5 - (L / 4.0) * h2_prime
    
    # Determine which sub-interval
    if t <= t_mid:
        # First curve: Q0, Q1, Q2 [S1]
        # Local parameter s in [0, 1]
        s = (t - t_begin) / (t_mid - t_begin)
        # Quadratic Bezier basis [G]
        u = 1.0 - s
        u2 = u * u
        s2 = s * s
        value = u2 * y0 + 2 * u * s * y1 + s2 * y2
    else:
        # Second curve: Q3, Q4, Q5 (Q3=Q2) [S1]
        # Local parameter s in [0, 1]
        s = (t - t_mid) / (t_end - t_mid)
        u = 1.0 - s
        u2 = u * u
        s2 = s * s
        value = u2 * y2 + 2 * u * s * y4 + s2 * y5
        
    return value
```

**Edge Cases and Pitfalls:**
*   **Incompatible Hermite Data:** A single quadratic polynomial cannot satisfy four independent constraints (value and derivative at two points) [S1]. This method avoids this by using two pieces [S1].
*   **Missed Isovalues:** Standard polynomial interpolation may underestimate field variations, leading to missed isosurface crossings [S1]. This is addressed by the Rational Bézier Oracle variant [S1].
*   **Precision:** The method operates on normalized fields, which improves numerical stability compared to cubic interpolation on original fields [S1].

## Subtopics

### Rational Bézier Oracle for Root Isolation
A heuristic used when polynomial interpolation might overestimate normalized field values (e.g., due to large radius variations), potentially missing the isosurface [S1]. It uses rational Bézier curves to ensure the interpolation is arbitrarily closer to the control polygon, increasing the chance of detecting an isovalue crossing until a root is isolated [S1].
*   **Definition:** Replaces polynomial interpolation with rational Bézier curves during the root isolation phase [S1].
*   **Steps:**
    1.  Use rational Bézier curves for interpolation instead of polynomial curves [S1].
    2.  Set the weight of the middle control point to 3 [S1].
    3.  Compute roots using the same method as for polynomials (since poles are not in the range of interest) [S1].
    4.  Continue using rational curves until a sign change exists between interval endpoints (root isolated) [S1].
*   **Pitfall:** Polynomial interpolation can present smaller variations than the actual field function, resulting in possible missed isovalue crossings [S1]. Rational Bézier curves address this by being closer to the control polygon [S1].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per interval evaluation [G]. The calculation involves a constant number of arithmetic operations [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per interval [G]. Only the control points (6 values) need to be stored or computed on the fly [G].
*   **Performance:** More efficient and numerically stable than cubic interpolation on the original field [S1]. For Cauchy kernels, it yields much better interpolations for small numbers of subdivisions compared to cubic interpolation on the original field [S1].
*   **Strengths:** Exact interpolation in specific cases due to field normalization [S1]. Simpler root computation [S1]. Avoids incompatibility of single quadratic interpolation with Hermite data [S1].
*   **Limitations:** Requires subdivision of intervals [S1]. May still miss isosurfaces without the rational Bézier oracle heuristic [S1].
*   **When to use:** When high numerical stability and efficiency are required, and the field can be normalized [S1].
*   **When not to use:** When the field cannot be normalized or when higher-order smoothness is strictly required without piecewise construction [G].

## Background
The method originates from the SCALIS (Scale-Invariant Integral Surfaces) framework, specifically detailed in the paper "Fast Ray Tracing of Scale-Invariant Integral Surfaces" [S1]. It was developed to address the limitations of cubic interpolation in the context of scale-invariant surface rendering, where field normalization plays a crucial role [S1]. The approach leverages the properties of quadratic Bézier curves to provide a stable and efficient interpolation scheme that respects Hermite data constraints [S1].

## Sources
[S1] Fast Ray Tracing of Scale‐Invariant Integral Surfaces, https://doi.org/10.1111/cgf.14208, fetched 2026-10-26
