# Forward Linear Inclusion Function

Also called: Linear Bounding Function, Linear Inclusion Function

## Overview
The Forward Linear Inclusion Function is a method for computing valid, linear bounds on a scalar field function $f(t)$ along a ray, used to determine safe step sizes in sphere tracing [S1]. It solves the problem of finding the maximum distance to the next surface intersection by constructing a bounding cone that is guaranteed to contain the true function values [S1]. It sets itself apart from its siblings by relying solely on the function value and a global Lipschitz constant, offering black-box compatibility at the cost of potentially looser bounds compared to gradient-based or higher-order methods [S1, 1410-interval-arithmetic-inclusion-strategies.md].

## How it works
**Inputs and outputs:**
- Input: The scalar field function $f: \mathbb{R} \rightarrow \mathbb{R}$ evaluated at the current ray position $t_0$, denoted $f(t_0)$; the global Lipschitz constant $\lambda$ for the field; the current ray parameter $t_0$ [S1].
- Output: A step size $\Delta t$ representing the maximum safe distance to the next zero-crossing, and the inclusion bounds $[f_-(t), f_+(t)]$ for $t > t_0$ [S1].

**Data structures:**
- The method operates on scalar values, requiring no auxiliary data structures [G].

**Numbered steps:**
1. Evaluate the scalar field at the current ray position $t_0$ to obtain $f(t_0)$ [S1].
2. Define the forward linear inclusion function $[f](t)$ for $t > t_0$ as a pair of linear bounding lines starting at $(t_0, f(t_0))$ [S1].
3. Compute the lower bound $f_-(t)$ and upper bound $f_+(t)$ using the Lipschitz constant $\lambda$ [S1].
4. Solve for the intersection of the bounding lines with the zero threshold ($v=0$) to determine the maximum safe step [S1].
5. Return the step size $\Delta t$ and the bounding functions for the next iteration [S1].

**Formulas:**
- Inclusion bounds: $[f](t) = f(t_0) \pm \lambda(t - t_0)$ [S1].
- Step size: $\Delta t = \frac{|f(t_0)|}{\lambda}$ [S1].

**Parameters:**
- $\lambda$: The global Lipschitz constant of the scalar field, satisfying $|f(t) - f(t_0)| \leq \lambda |t - t_0|$ for all $t$ [S1]. This must be known or estimated beforehand [G].

**Edge cases and pitfalls:**
- If $f(t_0) = 0$, the step size is $0$, indicating the ray is exactly on the surface [S1].
- If $\lambda = 0$, the function is constant; no intersection can be found unless $f(t_0) = 0$ [G].
- The bound is only valid if $\lambda$ is a true global Lipschitz constant for the field; underestimating $\lambda$ produces invalid bounds and missed intersections [S1].
- The linear bound may be loose for functions with high curvature, leading to smaller step sizes than necessary [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_linear_inclusion_step(f, t0, lambda_val):
    """
    Calculate the step size for sphere tracing using the Forward Linear Inclusion Function.
    
    Args:
        f (callable): The scalar field function f(t).
        t0 (float): The current ray parameter.
        lambda_val (float): The global Lipschitz constant of the field.
        
    Returns:
        float: The step size to advance the ray.
    """
    # Evaluate the function at the current position
    f_t0 = f(t0)
    
    # Handle the case where we are exactly on the surface
    if abs(f_t0) < 1e-6:
        return 0.0
    
    # Calculate step size using the linear inclusion bound intersection with zero
    # The bound is f(t0) +/- lambda * (t - t0).
    # Intersection with 0: 0 = f(t0) + lambda * (t - t0) => t - t0 = -f(t0)/lambda
    # We take the absolute value for the step size
    step = abs(f_t0) / lambda_val
    
    return step
```

## Subtopics

### [Improved Quadratic Taylor Inclusion Function](1902-improved-quadratic-taylor-inclusion-function.md)
The Improved Quadratic Taylor Inclusion Function is a method for computing tighter, valid bounds on a scalar field function $f(t)$ along a ray, used to determine safe step sizes in sphere tracing. It sets itself apart from linear inclusion by enforcing both first-order ($\lambda$) and second-order ($\gamma$) Lipschitz constraints simultaneously, switching to a linear bound when the quadratic derivative exceeds the first-order limit. Choose it when the function exhibits significant curvature and tighter bounds are needed to avoid excessive step reductions.

## Operating characteristics
- **Time complexity:** $O(1)$ per step, requiring only one function evaluation and basic arithmetic [G].
- **Memory complexity:** $O(1)$, storing only the current ray parameter and function value [G].
- **Measured performance:** Performance depends on the tightness of the bounds; closer bounds yield larger safe step sizes, maximizing sphere tracing performance [S1].
- **Scaling:** Scales linearly with the number of steps required to reach the surface [G].
- **Strengths:** Requires only point evaluations and a Lipschitz constant, enabling black-box compatibility [S1, 1410-interval-arithmetic-inclusion-strategies.md].
- **Limitations:** Linear bounds may be loose for functions with significant curvature, reducing step size efficiency compared to higher-order methods [S1].
- **When to use:** When gradient information is unavailable or too expensive to compute, and the Lipschitz constant is known [S1].
- **When not to use:** When the function exhibits high curvature and tighter bounds are required to avoid excessive step reductions [S1].

## Background
The Forward Linear Inclusion Function is based on the principles of interval arithmetic and Lipschitz continuity applied to ray tracing [S1]. It formalizes the step size calculation in sphere tracing by finding intersections of bounding functions with the threshold [S1]. The method is described in the context of fast sphere tracing of procedural volumetric noise [S1].

## Sources
[S1] Fast sphere tracing of procedural volumetric noise for very large and detailed scenes, https://doi.org/10.1111/cgf.70072, fetched 2026-10-26
