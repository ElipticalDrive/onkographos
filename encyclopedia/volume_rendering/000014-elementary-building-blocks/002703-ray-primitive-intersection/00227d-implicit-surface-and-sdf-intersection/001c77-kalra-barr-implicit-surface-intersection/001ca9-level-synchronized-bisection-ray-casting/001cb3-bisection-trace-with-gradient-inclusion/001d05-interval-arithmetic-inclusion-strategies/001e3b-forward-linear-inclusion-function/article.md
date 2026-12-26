# Forward Linear Inclusion Function
Also called: Linear Bounding Function, Linear Inclusion Function

## Overview
The Forward Linear Inclusion Function computes guaranteed interval bounds for a scalar field $f$ along a ray, enabling safe step size calculation in sphere tracing [S1]. It sets itself apart from sibling strategies by using linear bounding lines anchored at the current sample point, providing a computationally efficient, first-order approximation that is exact at the query point [S1].

## How it works
**Inputs:**
- $t_0$: The current sample location on the ray (scalar) [S1].
- $f(t_0)$: The value of the implicit function at $t_0$ (scalar) [S1].
- $\lambda$: The Lipschitz constant of $f$ along the ray segment (scalar, $\lambda \geq 0$) [S1].

**Outputs:**
- $[f]_-(t)$: Lower bound interval for $t > t_0$ [S1].
- $[f]_+(t)$: Upper bound interval for $t > t_0$ [S1].
- $step$: The maximum safe step size to the zero-level set [S1].

**Data Structures:**
Not given in the sources.

**Steps:**
1.  **Define the Forward Linear Inclusion Function:**
    Construct a pair of bounding lines that are exact at $t_0$ [G]. For any $t > t_0$, the function $[f](t)$ is defined as:
    $$ [f]_-(t) = f(t_0) - \lambda(t - t_0) $$
    $$ [f]_+(t) = f(t_0) + \lambda(t - t_0) $$
    This forms a "bounding cone" starting at $f(t_0)$ [S1].

2.  **Verify Inclusion Property:**
    Ensure that for all $t > t_0$, the true function value lies within the bounds:
    $$ [f]_-(t) \leq f(t) \leq [f]_+(t) $$
    This property holds if $\lambda$ is a valid Lipschitz constant for $f$ in the neighborhood of $t_0$ [S1].

3.  **Calculate Step Size:**
    To find the intersection with the zero-level set (threshold $v=0$), solve for $t$ where the upper bound $[f]_+(t)$ intersects zero [S1]. Assuming $f(t_0) > 0$ for forward stepping, the standard sphere tracing step size is derived from the magnitude:
    $$ step = \frac{|f(t_0)|}{\lambda} $$
    If $f(t_0) < 0$, the forward inclusion function does not bound the zero crossing; sphere tracing typically handles negative values by stepping backward or using a separate backward inclusion function [G].

4.  **Pruning Check:**
    If the computed interval $[ [f]_-(t_{end}), [f]_+(t_{end}) ]$ for a candidate box or ray segment does not contain zero, the region can be pruned [S1].

**Parameters:**
- $\lambda$: The Lipschitz constant. Typical values depend on the specific scalar field [G].

**Edge Cases and Pitfalls:**
- **Zero Lipschitz Constant:** If $\lambda = 0$ and $f(t_0) \neq 0$, division by zero occurs [G].
- **Lipschitz Constant Accuracy:** If $\lambda$ is underestimated, the bounds may not contain the true function value, leading to missed intersections (false negatives) [G]. If overestimated, the bounds are valid but loose, leading to smaller steps (performance loss) [G].
- **Sign Handling:** The forward inclusion function is strictly defined for $t > t_0$ and $f(t_0) > 0$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_linear_inclusion_step(f_t0, lambda_val):
    """
    Computes the safe forward step size using the Forward Linear Inclusion Function.
    
    Args:
        f_t0 (float): The value of the scalar field at the current ray position t0.
        lambda_val (float): The Lipschitz constant of the scalar field.
        
    Returns:
        float: The maximum safe forward step size.
    """
    if lambda_val <= 0.0:
        # If the Lipschitz constant is zero or negative, the function is locally constant.
        # No safe forward step can be computed. [G]
        return 0.0
    
    if f_t0 <= 0.0:
        # Forward inclusion function is only valid for f(t0) > 0.
        # Sphere tracing typically handles negative values by stepping backward. [G]
        return 0.0
    
    # Step size is the distance to the zero crossing of the upper bound [S1]
    step = abs(f_t0) / lambda_val
    
    # Clamp to a minimum step to prevent stalling in flat regions [G]
    return max(step, 1e-6)
```

## Subtopics

### [Improved Quadratic Taylor Inclusion Function](1902-improved-quadratic-taylor-inclusion-function.md)
Uses second-order Taylor expansion to provide tighter bounds by accounting for curvature [G]. Choose this when the scalar field has significant curvature and $\lambda$ is large, to avoid the overly conservative steps of the linear method [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per evaluation [G].
- **Memory Complexity:** $O(1)$ [G].
- **Strengths:** Simple to implement, computationally inexpensive, does not require gradient information [G].
- **Limitations:** Looser bounds compared to quadratic methods, potentially leading to smaller step sizes and more samples [G].
- **When to use:** When computational resources are limited, or when the scalar field is relatively linear/smooth [G].
- **When not to use:** When high precision is required in regions of high curvature, or when performance is critical and tighter bounds can significantly reduce sample counts [G].

## Background
The Forward Linear Inclusion Function formalizes the step size calculation in sphere tracing by interpreting the Lipschitz condition as a linear bounding cone [S1]. The approach is attributed to the general framework of forward inclusion functions in interval analysis, specifically applied to procedural volumetric noise rendering [S1].

## Sources
[S1] Fast sphere tracing of procedural volumetric noise for very large and detailed scenes, https://doi.org/10.1111/cgf.70072, fetched 2026-10-26
