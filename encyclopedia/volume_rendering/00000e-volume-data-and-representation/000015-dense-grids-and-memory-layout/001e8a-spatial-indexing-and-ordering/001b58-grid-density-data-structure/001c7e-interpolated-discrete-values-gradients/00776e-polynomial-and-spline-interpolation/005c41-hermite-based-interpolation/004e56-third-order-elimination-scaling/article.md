# Third Order Elimination (Scaling)


## Overview
Third Order Elimination (Scaling) is a quadratic interpolation method derived from cubic Hermite interpolation by eliminating the third-order coefficient ($a_3$) through derivative scaling [S1]. It solves the problem of maintaining $C^1$ continuity while reducing the polynomial degree to quadratic, which can improve stability or performance in specific implicit function contexts [S1]. It differs from standard cubic Hermite by discarding the cubic term and from Least-Squares Derivatives by using a multiplicative scaling factor rather than an additive offset [S1].

## How it works
**Inputs:**
*   Function values at interval endpoints: $v_0 = f(0)$, $v_1 = f(1)$ [S1].
*   Derivatives at interval endpoints: $d_0 = f'(0)$, $d_1 = f'(1)$ [S1].

**Outputs:**
*   Quadratic polynomial coefficients $a_0, a_1, a_2$ for $p(t) = a_0 + a_1 t + a_2 t^2$ [S1].

**Data Structures:**
*   Scalars $v_0, v_1, d_0, d_1$.

**Steps:**
1.  Compute the scaling factor $s$ using the formula:
    $$ s = \frac{2v_1 - 2v_0}{d_0 + d_1} $$
2.  Scale the original derivatives to obtain effective derivatives $D_0$ and $D_1$:
    $$ D_0 = s \cdot d_0 $$
    $$ D_1 = s \cdot d_1 $$
3.  Compute the quadratic coefficients based on the value and scaled derivative constraints:
    *   $a_0 = v_0$
    *   $a_1 = D_0$
    *   $a_2 = (D_1 - D_0)/2$ (Derived from $p'(1) = a_1 + 2a_2 = D_1$)

**Pitfalls:**
*   **Division by Zero:** The solution becomes unstable if $d_0 + d_1 \approx 0$ [S1]. This occurs when the derivatives at the endpoints cancel each other out [S1]. The method assumes the implicit function does not have partial derivatives with opposite signs in the vicinity, such as in the indicator function used in the PSR code [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def third_order_elimination_scaling(v0, v1, d0, d1):
    """
    Computes quadratic coefficients for third order elimination via scaling.
    
    Args:
        v0: Value at t=0
        v1: Value at t=1
        d0: Derivative at t=0
        d1: Derivative at t=1
        
    Returns:
        (a0, a1, a2): Quadratic polynomial coefficients
    """
    denominator = d0 + d1
    
    if abs(denominator) < 1e-9:
        # [G] Standard practice is to revert to linear interpolation if derivative sum is zero
        a0 = v0
        a1 = v1 - v0
        a2 = 0.0
    else:
        s = (2.0 * v1 - 2.0 * v0) / denominator
        
        # Scale derivatives
        D0 = s * d0
        D1 = s * d1
        
        # Compute quadratic coefficients
        # p(t) = a0 + a1*t + a2*t^2
        # p(0) = a0 = v0
        # p'(0) = a1 = D0
        # p'(1) = a1 + 2*a2 = D1  =>  a2 = (D1 - a1) / 2
        a0 = v0
        a1 = D0
        a2 = (D1 - a1) / 2.0
        
    return a0, a1, a2
```

## Subtopics

### Third Order Elimination (Offset)
A quadratic method obtained by adding an offset $o$ to derivatives to eliminate the third order coefficient $a_3$ [S1]. It solves $2v_0 - 2v_1 + (d_0 + o) + (d_1 + o) = 0$, yielding $o = \frac{2v_1 - 2v_0 - d_0 - d_1}{2}$ [S1]. This solution is equivalent to the Least-Squares Derivatives method (equation 11 in [S1]) [S1].

## Operating characteristics
*   **Complexity:** $O(1)$ arithmetic operations [S1].
*   **Strengths:** Reduces the polynomial order from cubic to quadratic, potentially simplifying higher-order derivative calculations or memory layout in specific grid structures [S1].
*   **Limitations:** Numerical instability when $d_0 + d_1 \approx 0$ [S1].
*   **Usage:** Implemented in the PSR code for interpolating the indicator function, where steep gradients near the isosurface make opposite-sign derivatives unlikely [S1].

## Background
The method is described in the context of accurate isosurface interpolation with Hermite data [S1]. It is presented as an alternative to cubic Hermite and least-squares derivative methods, specifically for cases where a quadratic approximation is sufficient or preferred [S1].

## Sources
[S1] Accurate Isosurface Interpolation with Hermite Data, https://ieeexplore.ieee.org/document/7335492/, fetched 2026-11-05
