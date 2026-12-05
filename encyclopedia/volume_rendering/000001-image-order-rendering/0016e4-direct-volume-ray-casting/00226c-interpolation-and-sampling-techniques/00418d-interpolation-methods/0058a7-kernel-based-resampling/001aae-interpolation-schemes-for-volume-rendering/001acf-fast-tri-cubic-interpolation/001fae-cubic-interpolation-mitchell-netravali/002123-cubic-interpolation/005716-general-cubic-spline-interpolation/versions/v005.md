# General Cubic Spline Interpolation

Also called: B-C Spline Family, General cubic-spline family, Mitchell-Netravali Spline Family

## Overview
The general cubic spline interpolation family defines a class of symmetric, piecewise third-order polynomial reconstruction filters parameterized by $B$ and $C$ [S1, unofficial]. It solves the trade-off between interpolation accuracy and smoothing in volume rendering by allowing continuous adjustment of the frequency response [S1, unofficial]. It is distinct from its parent [Cubic Interpolation](2438-cubic-interpolation.md) by explicitly exposing the $B$ and $C$ parameters that control the transition from interpolating (passing through samples) to approximating (smoothing) behavior, and from its sibling [Catmull-Rom Interpolation](13562-catmull-rom-interpolation.md) by generalizing the specific Catmull-Rom case ($B=0, C=0$) to a broader set of filters including the Mitchell-Netravali notch filter.

## Shared principles
The family defines a symmetric, piecewise third-order reconstruction filter $h(x)$ with support $[-2, 2]$ [S1, unofficial]. The function satisfies $h(x) = h(-x)$ for $x < 0$ [S1, unofficial]. For the positive half of the domain, the filter is composed of two cubic polynomials defined by free parameters $B$ and $C$ [S1, unofficial]:

$$
h(x) = 
\begin{cases} 
h(-x) & x < 0 \\
\left(\frac{2}{3} - \frac{B}{2} - C\right)x^3 + (-3 + 2B + C)x^2 + \left(1 - \frac{B}{2}\right) & 0 \le x < 1 \\
\left(\frac{B}{2} - C\right)x^3 + (B + 5C)x^2 + \left(\frac{4B}{3} - 2B - 8C\right)x + \left(\frac{4B}{3} + 4C\right) & 1 \le x < 2 \\
0 & \text{otherwise}
\end{cases}
$$

The function is continuous and has a continuous first derivative for all values of $B$ and $C$ [S1, unofficial]. It reconstructs constant values correctly regardless of $B$ and $C$ [S1, unofficial]. However, it does not guarantee interpolation (passing through sample points) or linear reconstruction unless specific constraints are met [S1, unofficial].

Specific constraints on $B$ and $C$ yield notable properties:
1.  **Interpolation:** The function is an interpolating function only when $B = 0$ [S1, unofficial].
2.  **Linear Reconstruction:** To accurately reconstruct a straight line (satisfying condition 6), $B$ must equal $-2C + 1$ [S1, unofficial]. When this condition is met, the derivative at $x=1$ is automatically fixed to $-1/2$ [S1, unofficial].

## Subtopics

### [Four-parameter polynomial family](15871-four-parameter-polynomial-family.md)
A fourth-order polynomial family that generalizes Catmull-Rom interpolation. It is distinct from the general cubic spline by utilizing fourth-order polynomials to allow for the continuity of the second derivative under a specific parameter choice, a property not achievable with cubic splines. Choose this when $C^2$ continuity is required.

### [Mitchell-Netravali Notch Filter via Quadratic B-Spline Decomposition](24235-mitchell-netravali-notch-filter-via-quadratic-b-spline-decom.md)
An efficient evaluation method for the Mitchell-Netravali notch filter (corresponding to $B=3/2, C=-1/4$). It solves the problem of expensive cubic interpolation by decomposing the kernel into a discrete pre-filtering step followed by a quadratic B-spline convolution. Choose this for high-performance volume rendering where antialiasing at the Nyquist frequency is critical.

## Background
The general cubic spline family was introduced by Mitchell and Netravali in 1988 [S1, unofficial]. It is widely used in image processing and volume rendering to balance sharpness and smoothness. The family includes the cubic B-spline ($B=1, C=0$) as an approximating filter and the Catmull-Rom spline ($B=0, C=0$) as an interpolating filter [S1, unofficial].

## Sources
[S1] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
