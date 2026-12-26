# G1 Continuous Union Operator

Also called: Ellipse Arc Union, Modified Line Union

## Overview
The G1 Continuous Union Operator is a smooth Boolean union operator for implicit free-form curve modeling that replaces the sharp junction of two line segments with a continuous elliptical arc, ensuring $G^1$ continuity (tangent continuity) at the transition [S1]. It solves the problem of non-smooth profiles where standard R-function unions or min/max operators produce visible corners [S1]. It is distinguished from standard R-function unions by its specific elliptical blending region defined by angular parameters, and from Barthe et al.'s smooth transition operator by its specific algebraic formulation involving cotangent and tangent terms [S1].

## How it works
The operator $\widehat{G}_U(X, Y)$ computes the union of two scalar fields $X$ and $Y$ at a point $P(X, Y)$ [S1]. It is defined piecewise based on the polar angle $\theta = \text{angle}([OX], [OP])$ relative to the origin [S1]. The domain is partitioned into four angular regions $A_1, A_2, A_3, A_4$ determined by two transition angles $\theta_1$ and $\theta_2$ [S1].

**Inputs:**
- $X, Y$: Scalar field values (floats) [S1].
- $\theta_1, \theta_2$: Transition angles defining the blending region [S1].

**Outputs:**
- $C$: The blended scalar value [S1].

**Data Structures:**
- The computation is performed point-by-point [S1]. Pre-computation of trigonometric terms is recommended for optimization [S1].

**Parameters:**
- $\theta_1 \in ]0, \pi/4[$. Recommended: $\pi/8$ [S1].
- $\theta_2 \in ]\pi/4, \pi/2[$. Recommended: $3\pi/8$ [S1].
- The operator is not symmetric ($\widehat{G}_U(X, Y) \neq \widehat{G}_U(Y, X)$) if $\theta_2 \neq \pi/2 - \theta_1$ [S1].

**Steps:**
1. Calculate the polar angle $\theta$ of the point $(X, Y)$ using `atan2(Y, X)` to obtain $\theta \in [-\pi, \pi]$ [G].
2. Determine the region $A_i$ containing $\theta$ based on the boundaries defined by $\theta_1$ and $\theta_2$ [S1]:
   - $A_1$: $\theta \in [\theta_2 - \pi, \theta_1]$
   - $A_2$: $\theta \in [\theta_2, \theta_1 + \pi]$
   - $A_3$: $\theta \in ]\theta_1, \theta_2[$
   - $A_4$: $\theta \in ]\theta_1 + \pi, \theta_2 + \pi[$
3. Compute the output $C$ based on the region [S1]:
   - If $X = 0$ and $Y = 0$, return $0$.
   - If $P \in A_1$, return $Y$.
   - If $P \in A_2$, return $X$.
   - If $P \in A_3$, solve for $C$ in the following equation:
     $$ \frac{(C \cdot \cot(\theta_1) - X)^2}{(C \cdot \cot(\theta_1) - C)^2} + \frac{(C \cdot \tan(\theta_2) - Y)^2}{(C \cdot \tan(\theta_2) - C)^2} = 1 $$
   - If $P \in A_4$, solve for $C$ in the following equation:
     $$ \frac{(X - C \cdot \cot(\theta_2))^2}{(C - C \cdot \cot(\theta_2))^2} + \frac{(Y - C \cdot \tan(\theta_1))^2}{(C - C \cdot \tan(\theta_1))^2} = 1 $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def g1_union(X, Y, theta1, theta2):
    """
    Computes the G1 continuous union of two scalar fields X and Y.
    
    Args:
        X (float): First field value.
        Y (float): Second field value.
        theta1 (float): Lower transition angle (recommended pi/8).
        theta2 (float): Upper transition angle (recommended 3*pi/8).
        
    Returns:
        float: The blended field value C.
    """
    # Handle origin case
    if X == 0.0 and Y == 0.0:
        return 0.0

    # Calculate polar angle theta in [-pi, pi]
    theta = math.atan2(Y, X)
    
    # Pre-compute trigonometric constants for the specific angles
    cot_theta1 = 1.0 / math.tan(theta1)
    tan_theta2 = math.tan(theta2)
    cot_theta2 = 1.0 / math.tan(theta2)
    tan_theta1 = math.tan(theta1)
    
    # Determine region using direct interval checks on [-pi, pi]
    is_A1 = (theta2 - math.pi) <= theta <= theta1
    is_A2 = theta2 <= theta <= (theta1 + math.pi)
    is_A3 = theta1 < theta < theta2
    is_A4 = (theta1 + math.pi) < theta < (theta2 + math.pi)
    
    # Solve for C in A3 and A4
    def solve_C_for_region(X, Y, A, B):
        """
        Solves for C in:
        ((A*C - X)/(A*C - C))^2 + ((B*C - Y)/(B*C - C))^2 = 1
        """
        # Closed-form solution for C is provided in Appendix B of [S1] but not reproduced here;
        # using standard Newton-Raphson solver [G].
        def f(C):
            denom1 = A * C - C
            denom2 = B * C - C
            if abs(denom1) < 1e-12 or abs(denom2) < 1e-12:
                return 1e9
            term1 = (A * C - X) / denom1
            term2 = (B * C - Y) / denom2
            return term1**2 + term2**2 - 1

        C = max(X, Y)
        for _ in range(50):
            h = 1e-7
            df = (f(C + h) - f(C - h)) / (2 * h)
            if abs(df) < 1e-12:
                break
            C_new = C - f(C) / df
            if abs(C_new - C) < 1e-9:
                C = C_new
                break
            C = C_new
        return C

    if is_A1:
        return Y
    elif is_A2:
        return X
    elif is_A3:
        return solve_C_for_region(X, Y, cot_theta1, tan_theta2)
    elif is_A4:
        return solve_C_for_region(X, Y, cot_theta2, tan_theta1)
    else:
        # Fallback for boundary/precision edge cases
        return max(X, Y)
```

**Edge Cases and Pitfalls:**
- **Symmetry:** The operator is not symmetric if $\theta_2 \neq \pi/2 - \theta_1$ [S1].
- **Precision:** The denominator terms $(C \cdot \cot(\theta) - C)$ can approach zero if $C$ is small and $\cot(\theta)$ is large, requiring guard checks in numerical solvers [G].
- **Angles:** $\theta_1$ and $\theta_2$ must strictly satisfy $0 < \theta_1 < \pi/4$ and $\pi/4 < \theta_2 < \pi/2$ [S1]. If they are too close, the transition becomes sharp; if $\theta_1 \to 0$ and $\theta_2 \to \pi/2$, the field becomes highly smoothed [S1].

## Subtopics

### Smooth Transition for Free-Form Curves
A method to create smooth implicit free-form curves by replacing sharp transitions between line segments with smooth transitions automatically joining the middle of each segment [S1]. It uses operators derived from functions of $\mathbb{R} \rightarrow \mathbb{R}$ to ensure regular and smooth field variations [S1]. For open curves, the beginning half-line is composed from the first control point, and the last point is composed to the last point [S1]. The middle point is used for smoothness control, but it is recommended to fix it at a constant value to generate a smooth transition automatically without additional parameters [S1].

## Operating characteristics
- **Time Complexity:** The operator requires trigonometric evaluations and, in the transition regions, a numerical solution to a non-linear equation [G]. This makes it significantly more expensive than standard min/max or simple R-function unions [G].
- **Measured Performance:** On a 512x512 pixel grid (262,144 evaluations):
  - Open curve (6 segments): 457 ms [S1].
  - Closed curve (10 segments): 802 ms [S1].
  - Comparison: The "Smooth Transition" variant is faster: 135 ms for open curves and 227 ms for closed curves on the same hardware/resolution [S1].
- **Strengths:** Provides $G^1$ continuity (tangent continuity) at the junction of line segments, resulting in visually smooth implicit curves without sharp corners [S1].
- **Limitations:** Computationally expensive due to the elliptical blending calculation [G]. Asymmetric if angles are not complementary [S1].
- **When to use:** When visual smoothness of implicit free-form curves is critical and performance allows for the extra computation [S1].
- **When not to use:** When real-time performance is required and sharp corners are acceptable, or when symmetry is required without careful angle selection [G].

## Background
The G1 Continuous Union Operator was introduced in the context of implicit free-form curve modeling using two-dimensional potential fields [S1]. It is part of a family of operators ($\widehat{G}_U, \widehat{G}_\cap, \widehat{G}_\setminus$) designed to improve upon standard R-function Boolean operations which can produce sharp transitions [S1]. The operator uses an elliptical arc to blend between the fields $X$ and $Y$ in a region bounded by angles $\theta_1$ and $\theta_2$ [S1]. It is cited in the paper "Two-dimensional Potential Fields for Advanced Implicit Modeling Operators" [S1].

## Sources
[S1] Two-dimensional Potential Fields for Advanced Implicit Modeling Operators, https://doi.org/10.1111/1467-8659.t01-1-00643, fetched 2026-10-26
