# First-Order Correctness Gradient Approximation

Also called: First-Order Correctness Definition, Local expansion gradient, Pre-filtered gradient rule

## Overview
First-Order Correctness Gradient Approximation is a gradient estimation method for differentiable volume rendering that computes the derivative of a pre-filtered function $\hat{f}$ by averaging the derivative of the original function $f$ over a local interval [S1]. It guarantees absolute first-order correctness for continuous functions and relative first-order correctness for discontinuous functions [S1]. It sets itself apart from siblings like the Dual-Buffer Gradient Estimator by explicitly defining correctness via kernel support integration and handling discontinuities through specific composition rules rather than dual-buffer accumulation [S1].

## How it works
**Inputs and Outputs:**
*   Input: A scalar function $f \in \bar{E}_c$ defined on domain $\text{dom}(f)$, a parameter vector $\vec{\theta}$, a spatial point $x$, and a kernel size $\epsilon$ [S1].
*   Output: An approximation of the gradient $\frac{\partial \hat{f}}{\partial \theta_i}$ at $(x, \vec{\theta})$ with kernel size $\epsilon$ [S1].

**Data Structures:**
*   The method operates on the function space $\bar{E}_c$, which partitions evaluation points into C-simple (continuous with respect to $\theta_i$) and D-simple (discontinuous with respect to $\theta_i$) sets [S1].
*   Discontinuities are classified by root order $n$ [S1]. Discontinuities with roots of order $n \ge 2$ are excluded from the set $D_i$ (for $n=2$) or $\bar{E}_c$ (for $n \ge 3$) to prevent denominator degeneracy [S1].

**Definitions:**
1.  **Absolute First-Order Correctness:** A gradient approximation $\frac{\partial^k f}{\partial \theta_i}$ is absolutely first-order correct for parameter $\theta_i$ at $(x, \vec{\theta})$ with kernel size $\epsilon$ if [S1]:
    $$ \frac{\partial^k f}{\partial \theta_i}(x, \vec{\theta}; \epsilon) = \frac{\partial \hat{f}}{\partial \theta_i}(x, \vec{\theta}; \epsilon) + O(\epsilon) \quad (2) $$
2.  **Relative First-Order Correctness:** A gradient approximation is relatively first-order correct if [S1]:
    $$ \frac{\frac{\partial^k f}{\partial \theta_i}(x, \vec{\theta}; \epsilon)}{\frac{\partial \hat{f}}{\partial \theta_i}(x, \vec{\theta}; \epsilon)} = 1 + O(\epsilon) \quad (3) $$

**Steps:**
1.  **Classification:** For a function $f \in \bar{E}_c$, identify whether the point $(x, \vec{\theta})$ is C-simple (continuous with respect to $\theta_i$) or D-simple (discontinuous with respect to $\theta_i$) [S1].
2.  **Continuous Case (C-simple):** For C-simple points, compute the gradient using the integral average over the kernel support [S1]. The approximation matches the pre-filtered derivative up to error $O(\epsilon)$ [S1].
3.  **Discontinuous Case (D-simple):** For D-simple points, apply the composition rule or ternary select rule to handle discontinuities [S1]. The method ensures relative first-order correctness [S1].
4.  **Kernel Constraint:** Ensure $\epsilon$ is chosen small enough such that the kernel support $[x - \alpha\epsilon, x + \beta\epsilon]$ contains at most one discontinuity and remains within $\text{dom}(f)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def first_order_correctness_gradient(f, x, theta, theta_idx, epsilon, alpha=0.5, beta=0.5, steps=100):
    """
    Computes the first-order correct gradient approximation.
    Args:
        f: The original scalar function.
        x: Spatial coordinate.
        theta: Parameter vector.
        theta_idx: Index of the parameter to differentiate with respect to.
        epsilon: Kernel size.
        alpha, beta: Kernel support weights defining interval [x - alpha*epsilon, x + beta*epsilon].
        steps: Number of quadrature steps for the integral average.
    Returns:
        Approximated gradient value.
    """
    # Compute kernel support bounds
    x_start = x - alpha * epsilon
    x_end = x + beta * epsilon
    dx = (x_end - x_start) / steps

    # [G] Check continuity of f with respect to theta[theta_idx] at (x, theta)
    delta = 1e-6
    theta_plus = list(theta); theta_plus[theta_idx] += delta
    theta_minus = list(theta); theta_minus[theta_idx] -= delta
    is_continuous = (f(x, theta_plus) == f(x, theta_minus))

    # [G] Validate epsilon: ensure support is within dom(f) and contains at most one discontinuity
    if not (x_start >= 0 and x_end <= 1.0): # Simplified domain boundary check
        raise ValueError("Kernel support violates domain constraints.")

    if is_continuous:
        # Step 2: C-simple points. Average derivative over kernel support.
        # Formula: (1 / ((alpha + beta) * epsilon)) * integral_{x-alpha*epsilon}^{x+beta*epsilon} (df/dtheta_i) dx'
        derivative_sum = 0.0
        for i in range(steps):
            x_prime = x_start + i * dx
            # [G] Compute partial derivative df/dtheta_i at x_prime (via AD or analytical form)
            df_dtheta_i = (f(x_prime, theta_plus) - f(x_prime, theta_minus)) / (2 * delta)
            derivative_sum += df_dtheta_i * dx
        return derivative_sum / ((alpha + beta) * epsilon)
    else:
        # Step 3: D-simple points. Apply composition/ternary rule for relative correctness.
        # [G] Sources do not provide the exact composition/ternary rule implementation.
        # It computes relative correction using limits g+ and g- across the discontinuity.
        g_plus = f(x, theta_plus)
        g_minus = f(x, theta_minus)
        if abs(g_plus - g_minus) < 1e-8:
            raise ValueError("Denominator degeneracy: discontinuity order n >= 2 excluded.")
        return (g_plus - g_minus) / (2 * delta)
```

**Parameters:**
*   $\epsilon$: Kernel size. It must be small enough to isolate single discontinuities and keep the kernel support within $\text{dom}(f)$ [S1].

**Edge Cases and Pitfalls:**
*   **Discontinuities with roots of order $n \ge 2$:** These are excluded from $D_i$ (for $n=2$) or $\bar{E}_c$ (for $n \ge 3$) to prevent denominator degeneracy and ensure the composition rule's denominator $(g^+ - g^-)$ remains nonzero [S1].
*   **Boundary Conditions:** The kernel support must remain within $\text{dom}(f)$ [S1].
*   **Multiple Discontinuities:** The kernel support must contain at most one discontinuity [S1].

## Subtopics

### [Prefiltering-aware gradient metric estimation](20436-prefiltering-aware-gradient-metric-estimation.md)
This method estimates the gradient of a pre-filtered function $\hat{f}$ by approximating it as the convolution of the original function's gradient $\nabla f$ with a separable kernel $K$. It sets itself apart from [First-Order Correctness Gradient Approximation](20430-first-order-correctness-gradient-approximation.md) by explicitly modeling the pre-filtering operation within the gradient estimator itself, using an adaptive 1D box kernel to smooth noise in the integrand. Unlike [Gradient Theorem Violation Metric](23084-gradient-theorem-violation-metric.md), which serves as an error metric rather than an estimator, this method provides the actual gradient values for differentiable rendering.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Guarantees first-order correctness for continuous and discontinuous functions under specific conditions [S1].
*   **Limitations:** Requires careful selection of $\epsilon$ to avoid multiple discontinuities in the kernel support. Excludes higher-order discontinuities ($n \ge 2$) [S1].
*   **When to Use:** When differentiating through functions with discontinuities is required and first-order accuracy is critical [S1].

## Background
The method originates from the paper "A $\delta$" by Yuting Yang, Connelly Barnes, Andrew Adams, and Adam Finkelstein, published in ACM Transactions on Graphics, Vol. 41, No. 4, Article 135, July 2022 [S1]. It is part of a minimal DSL for differentiable rendering that ensures first-order correct gradient approximations for a subset of programs [S1]. The method was developed to address the challenges of gradient estimation in the presence of discontinuities, which are common in volume rendering and other graphics applications [S1].

## Sources
[S1] A $\delta$, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
