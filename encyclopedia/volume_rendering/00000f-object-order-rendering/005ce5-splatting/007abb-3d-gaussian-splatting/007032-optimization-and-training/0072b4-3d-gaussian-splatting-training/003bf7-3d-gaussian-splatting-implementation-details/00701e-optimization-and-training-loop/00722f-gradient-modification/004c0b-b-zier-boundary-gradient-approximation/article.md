# Bézier-boundary gradient approximation


## Overview
This method approximates the gradients of a discontinuous indicator function $g(\cdot)$ with respect to cubic Bézier curve control points, enabling backpropagation in Gaussian Splatting despite the function being piecewise constant and non-differentiable [S1]. It builds on [Gradient Modification](22461-gradient-modification.md) by computing a surrogate gradient via geometric interpolation of control point modifications to guide learning where standard backpropagation yields zero [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The current control point coordinates $c_{\text{curve}}$, the point $p=(x_p, y_p)$ being evaluated, the current indicator value $g_{sc}(p)$, and the loss gradient $\frac{\partial L}{\partial g_{sc}}$ [S1].
*   **Output:** The approximated partial derivative $\frac{\partial g}{\partial c_{\text{curve}}[0,0]}$ (and similarly for other coordinates) [S1].

**Data Structures:**
*   $c_{\text{curve}}$: Attribute storing control point coordinates. For 2D GS, shape is $\mathbb{R}^{4M \times 2}$ [S1]. For 3D GS, shape is $\mathbb{R}^{4M \times 3}$ [S1].
*   $M$: Hyperparameter for the number of control points per Gaussian. Value: 3 [S1].
*   $\epsilon$: Small epsilon value to prevent gradient explosion. Value: $10^{-5}$ if target > current, $-10^{-5}$ otherwise [S1].

**Method Steps:**
1.  **Chain Rule Decomposition:** The gradient of the indicator function $g(\cdot)$ with respect to the first control point's x-coordinate $c_{\text{curve}}[0,0]$ is decomposed using the chain rule [S1]:
    $$ \frac{\partial g}{\partial c_{\text{curve}}[0,0]} = \frac{\partial g}{\partial g_{sc}(p)} \times \frac{\partial g_{sc}(p)}{\partial c_{\text{curve}}[0,0]} $$
    where $g_{sc}(p)$ is the cubic Bézier curve function evaluated at $p$ [S1]. Since $g(\cdot)$ is differentiable with respect to $g_{sc}(\cdot)$, the problem reduces to approximating $\frac{\partial g_{sc}(p)}{\partial c_{\text{curve}}[0,0]}$ [S1].

2.  **Determine Modification Necessity:** Check if $g_{sc}(p)$ needs modification [S1]. Set $\frac{\partial g_{sc}(p)}{\partial c_{\text{curve}}[0,0]} = 0$ if any of the following conditions hold [S1]:
    *   $\frac{\partial L}{\partial g_{sc}} = 0$ (optimal state) [S1].
    *   $\frac{\partial L}{\partial g_{sc}} > 0$ and $g_{sc}(p) = 0$ (already at minimum) [S1].
    *   $\frac{\partial L}{\partial g_{sc}} < 0$ and $g_{sc}(p) = 1$ (already at maximum) [S1].

3.  **Solve for Target Value $\phi$:** If modification is needed, identify the target value $\phi$ for $c_{\text{curve}}[0,0]$ such that the Bézier curve passes through $p=(x_p, y_p)$ [S1]. Solve the system of equations derived from the cubic Bézier definition for $t$ and $\phi$ in $O(1)$ time [S1]:
    $$ x_p = (1-t)^3 \phi + 3(1-t)^2 t c[1,0] + 3(1-t)t^2 c[2,0] + t^3 c[3,0] $$
    $$ y_p = (1-t)^3 c[0,1] + 3(1-t)^2 t c[1,1] + 3(1-t)t^2 c[2,1] + t^3 c[3,1] $$
    Collect all real number solutions for $\phi$ into a set $S_\phi$ [S1].

4.  **Approximate Gradient Based on $S_\phi$:**
    *   **No Side:** If $S_\phi$ is empty, set $\frac{\partial g_{sc}(p)}{\partial c_{\text{curve}}[0,0]} = 0$ [S1]. This implies no real value of $c_{\text{curve}}[0,0]$ can cause the curve to pass through $p$ [S1].
    *   **Single Side:** If all solutions in $S_\phi$ lie on the same side of $c_{\text{curve}}[0,0]$, let $\phi_e$ be the solution nearest to $c_{\text{curve}}[0,0]$ [S1]. Approximate the gradient via linear interpolation [S1]:
        $$ \frac{\partial g_{sc}(p)}{\partial c_{\text{curve}}[0,0]} = \frac{g_{sc}(p) - \hat{g}_{sc}(p)}{\phi_e - c_{\text{curve}}[0,0] + \epsilon} $$
        where $\hat{g}_{sc}(p) = 1$ if $g_{sc}(p)=0$ else $0$, and $\epsilon = 10^{-5}$ if $\phi_e > c_{\text{curve}}[0,0]$ else $-10^{-5}$ [S1].
    *   **Both Sides:** If solutions exist on both left and right sides of $c_{\text{curve}}[0,0]$, let $\phi_1$ be the nearest solution from the left and $\phi_2$ be the nearest from the right [S1]. Approximate the gradient as the sum of two interpolation terms [S1]:
        $$ \frac{\partial g_{sc}(p)}{\partial c_{\text{curve}}[0,0]} = \frac{g_{sc}(p) - \hat{g}_{sc}(p)}{\phi_1 - c_{\text{curve}}[0,0] + \epsilon_1} + \frac{g_{sc}(p) - \hat{g}_{sc}(p)}{\phi_2 - c_{\text{curve}}[0,0] + \epsilon_2} $$
        where $\epsilon_1 = 10^{-5}$ if $\phi_1 > c_{\text{curve}}[0,0]$ else $-10^{-5}$, and $\epsilon_2 = 10^{-5}$ if $\phi_2 > c_{\text{curve}}[0,0]$ else $-10^{-5}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def bezier_boundary_gradient_approximation(c_curve, p, g_sc_p, dL_dg_sc, M=3):
    """
    Approximates the gradient of the discontinuous indicator function g(.)
    w.r.t. the first control point's x-coordinate c_curve[0,0].
    
    Args:
        c_curve: Array of control points, shape (4*M, 2) for 2D or (4*M, 3) for 3D.
        p: Tuple (x_p, y_p) representing the point being evaluated.
        g_sc_p: Current value of the Bézier curve function at p.
        dL_dg_sc: Gradient of the loss w.r.t. g_sc(p).
        M: Number of control points per Gaussian (default 3).
        
    Returns:
        Approximated gradient dL/dc_curve[0,0].
    """
    # Step 2: Determine if modification is needed
    if dL_dg_sc == 0:
        return 0.0
    if dL_dg_sc > 0 and g_sc_p == 0:
        return 0.0
    if dL_dg_sc < 0 and g_sc_p == 1:
        return 0.0

    # Step 3: Solve for target value phi
    c0, c1, c2, c3 = c_curve[0], c_curve[1], c_curve[2], c_curve[3]
    xp, yp = p

    # Solve cubic equation for t using the y-coordinate (independent of phi)
    # yp = (1-t)^3*c0[1] + 3(1-t)^2*t*c1[1] + 3(1-t)*t^2*c2[1] + t^3*c3[1]
    a_t3 = -c0[1] + 3*c1[1] - 3*c2[1] + c3[1]
    a_t2 = 3*c0[1] - 6*c1[1] + 3*c2[1]
    a_t1 = -3*c0[1] + 3*c1[1]
    a_t0 = c0[1] - yp

    t_roots = np.roots([a_t3, a_t2, a_t1, a_t0])
    valid_t = [np.real(t) for t in t_roots if np.isreal(t)]

    if not valid_t:
        return 0.0

    # Solve for phi using the x-coordinate equation for each valid t
    # xp = (1-t)^3*phi + 3(1-t)^2*t*c1[0] + 3(1-t)*t^2*c2[0] + t^3*c3[0]
    S_phi = []
    for t_val in valid_t:
        denom = (1 - t_val)**3
        if abs(denom) < 1e-9:
            continue
        numerator = xp - (3*(1-t_val)**2 * t_val * c1[0] + 3*(1-t_val)*t_val**2 * c2[0] + t_val**3 * c3[0])
        S_phi.append(numerator / denom)

    if not S_phi:
        return 0.0

    # Step 4: Approximate gradient based on S_phi
    current_c0_x = c_curve[0, 0]
    g_hat = 1.0 if g_sc_p == 0 else 0.0
    numerator = g_sc_p - g_hat

    left_solutions = [phi for phi in S_phi if phi < current_c0_x]
    right_solutions = [phi for phi in S_phi if phi > current_c0_x]

    grad = 0.0

    if not left_solutions and not right_solutions:
        # "No side" situation
        return 0.0

    if left_solutions and not right_solutions:
        # "Single side" situation (left)
        phi_e = min(left_solutions, key=lambda x: abs(x - current_c0_x))
        eps = 1e-5 if phi_e > current_c0_x else -1e-5
        grad = numerator / (phi_e - current_c0_x + eps)
    elif not left_solutions and right_solutions:
        # "Single side" situation (right)
        phi_e = min(right_solutions, key=lambda x: abs(x - current_c0_x))
        eps = 1e-5 if phi_e > current_c0_x else -1e-5
        grad = numerator / (phi_e - current_c0_x + eps)
    else:
        # "Both sides" situation
        phi_1 = max(left_solutions, key=lambda x: abs(x - current_c0_x))
        phi_2 = min(right_solutions, key=lambda x: abs(x - current_c0_x))

        eps_1 = 1e-5 if phi_1 > current_c0_x else -1e-5
        eps_2 = 1e-5 if phi_2 > current_c0_x else -1e-5

        grad += numerator / (phi_1 - current_c0_x + eps_1)
        grad += numerator / (phi_2 - current_c0_x + eps_2)

    return grad * dL_dg_sc
```

## Subtopics

### [Learned Static–Dynamic Partition](20807-learned-static-dynamic-partition.md)
A method to jointly optimize a binary gate $g_i$ and motion parameters to classify Gaussians as static or dynamic, using a hard-concrete relaxation with straight-through estimator. It solves the problem of incorrectly treating moving Gaussians as static, which leaves frozen copies of moving objects in the scene, by learning a sparse static-dynamic partition. It sets itself apart from sibling methods by explicitly maintaining a binary classification per Gaussian that is committed and frozen after training, enabling efficient rendering of static background without temporal overhead.

## Operating characteristics
*   **Time Complexity:** The core approximation step involves solving a cubic equation for $t$ and then a linear equation for $\phi$, which is stated to be $O(1)$ time complexity [S1].
*   **Memory Complexity:** Requires storing the control point attributes $c_{\text{curve}}$ with shape $\mathbb{R}^{4M \times 2}$ (2D) or $\mathbb{R}^{4M \times 3}$ (3D) [S1].
*   **Strengths:** Enables learning of discontinuities in Gaussian Splatting by providing non-zero gradients where standard backpropagation yields zero [S1].
*   **Limitations:** Relies on the geometric solvability of the Bézier curve passing through a point; if no solution exists, the gradient is zero, potentially stalling learning for certain configurations [S1].
*   **When to use:** When rendering scenes with sharp discontinuities or edges that require a discontinuous indicator function $g(\cdot)$ [S1].

## Background
The method was introduced in **DisC-GS: Discontinuity-aware Gaussian Splatting** by the authors of [S1] in 2024 [S1]. It addresses the limitation of standard Gaussian Splatting, which relies on differentiable rendering, by incorporating a discontinuous indicator function $g(\cdot)$ that is piecewise constant and non-differentiable [S1]. The technique is inspired by prior work [28] (cited in [S1]) and is used to enable seamless rendering of discontinuities in 3D scene representations [S1].

## Sources
[S1] DisC-GS: Discontinuity-aware Gaussian Splatting, https://arxiv.org/abs/2405.15196v2, fetched 2026-10-26
