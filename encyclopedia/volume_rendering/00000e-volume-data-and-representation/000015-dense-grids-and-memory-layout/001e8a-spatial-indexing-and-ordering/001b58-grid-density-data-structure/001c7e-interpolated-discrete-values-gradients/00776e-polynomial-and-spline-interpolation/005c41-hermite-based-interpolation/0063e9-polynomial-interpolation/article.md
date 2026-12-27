# Polynomial Interpolation

Also called: Quintic Hermite Interpolation, Smooth Interpolation

## Overview
Polynomial interpolation constructs a continuous field by blending discrete data points using polynomial blending functions, ensuring continuous derivatives superior to linear interpolation [S1, unofficial]. It solves the problem of $C^0$ discontinuities in gradients inherent in linear methods, and is distinguished from its siblings by its specific use of Hermite polynomials (cubic or quintic) to define the blending function $f(t)$ [S1, unofficial]. It builds on the coordinate mapping, support selection, and basis evaluation principles of [Polynomial and Spline Interpolation](11104-polynomial-and-spline-interpolation.md) [G].

## How it works
**Inputs and Outputs:**
*   Input: Two scalar values $a$ and $b$ at grid points, and a float parameter $t$ (or $x$) where $0 \le t \le 1$ representing the relative position between the points [S1, unofficial].
*   Output: The interpolated scalar value $u(t)$ [S1, unofficial].

**Data Structures:**
Not given in the sources [S1, unofficial][S2, unofficial].

**Steps:**
1.  Select the polynomial blending function $f(t)$ based on the desired smoothness [S1, unofficial].
2.  Compute the blending factor $f(t)$ using the selected equation [S1, unofficial].
3.  Perform the linear blend using the computed factor: $u(t) = a \cdot (1 - f(t)) + b \cdot f(t)$ [S1, unofficial].

**Formulas:**
The Cubic Hermite blending function [S1, unofficial]:
$$ f(t) = 3t^2 - 2t^3 $$

The Quintic Hermite blending function [S1, unofficial]:
$$ f(t) = 6t^5 - 15t^4 + 10t^3 $$

The final interpolation [S1, unofficial]:
$$ u(t) = a(1 - f(t)) + b f(t) $$

**Parameters:**
*   $t$: The normalized distance along the axis, typically derived from the fractional part of the query coordinate [S1, unofficial].

**Edge Cases and Pitfalls:**
*   If $t$ is outside $[0, 1]$, the result extrapolates [S1, unofficial].
*   In multi-dimensional tensor products, boundary conditions must be handled to prevent accessing out-of-bounds memory [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cubic_hermite(t: float) -> float:
    """Computes the cubic Hermite blending function f(t) = 3t^2 - 2t^3 [S1, unofficial]."""
    t2 = t * t
    t3 = t2 * t
    return 3.0 * t2 - 2.0 * t3

def quintic_hermite(t: float) -> float:
    """Computes the quintic Hermite blending function f(t) = 6t^5 - 15t^4 + 10t^3 [S1, unofficial]."""
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    return 6.0 * t5 - 15.0 * t4 + 10.0 * t3

def polynomial_interpolation(a: float, b: float, t: float, method: str = "cubic") -> float:
    """
    Interpolates between values a and b using a polynomial blending function [S1, unofficial].
    Equivalent to: return a*(1-f(x)) + b*f(x)
    """
    if method == "quintic":
        f = quintic_hermite(t)
    else:
        f = cubic_hermite(t)
    return a * (1.0 - f) + b * f
```

## Subtopics

### Tri-Weighted Quadratic Interpolation
A variant using a 4x4x4 stencil designed for continuous first derivatives, handling periodic and clamped boundaries [S2, unofficial]. For each axis $i$, it computes $t = r[i]/d[i]$ and returns NaN if out of bounds [S2, unofficial]. It sets $iR[i] = \lfloor t \rfloor$, updates $t \leftarrow t - iR[i]$, and computes $f = t^2$ [S2, unofficial]. It computes weights $w[i][j]$ based on boundary conditions: for the lower boundary ($iR[i] == 0$), $w[i][0] = 0.5f - 1.5t + 1.0$, $w[i][1] = 2.0t - f$, $w[i][2] = 0.5(f - t)$, $w[i][3] = 0.0$ [S2, unofficial]. For the upper boundary ($iR[i] + 2 > N[i]$), it adjusts $iR[i]$ and sets $w[i][3] = 0.5(f + t)$, $w[i][2] = 1.0 - f$, $w[i][1] = f - w[i][3]$, $w[i][0] = 0.0$ [S2, unofficial]. For interior cells, it decrements $iR[i]$ and computes $w[i][0] = 0.5(f(2.0 - t) - t)$, $w[i][1] = f(1.5t - 2.5) + 1.0$, $w[i][2] = f(2.0 - 1.5t) + 0.5t$, $w[i][3] = 0.5f(t - 1.0)$ [S2, unofficial]. The final result accumulates over the 4x4x4 stencil with index wrapping: $result \leftarrow \sum_{i,j,k} w[0][i] w[1][j] w[2][k] F[z][y][x]$ [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Strengths and Limitations:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **When to use / When not:** Not given in the sources [S1, unofficial][S2, unofficial].

## Background
Polynomial interpolation, specifically Hermite interpolation, has been used in computer graphics for noise generation since the work of Ken Perlin [S1, unofficial]. Perlin introduced the cubic and quintic Hermite equations as improvements over linear interpolation to avoid derivative discontinuities [S1, unofficial].

## Sources
[S1] Real-Time Volumetric Rendering of Fire in a Production System, https://clas.iusb.edu/math-compsci/_prior-thesis/YVanzine_thesis.pdf, fetched 2026-10-27 (unofficial)
[S2] dvega68/MC33_cpp_library, https://github.com/dvega68/MC33_cpp_library, fetched 2026-11-04 (unofficial)
