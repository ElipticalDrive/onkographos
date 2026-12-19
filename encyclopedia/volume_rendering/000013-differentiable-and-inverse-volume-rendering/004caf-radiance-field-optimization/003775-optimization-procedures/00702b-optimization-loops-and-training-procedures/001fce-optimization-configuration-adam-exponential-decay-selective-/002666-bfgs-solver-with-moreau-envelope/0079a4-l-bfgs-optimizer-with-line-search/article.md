# L-BFGS Optimizer with Line Search

Also called: L-BFGS

## Overview
L-BFGS is a quasi-Newton optimizer used for inverse rendering problems where the objective function is convex and the input space is large, non-sparse, and non-symmetric [S1]. It solves the optimization loop by iteratively updating the state $\mathbf{x}$ using a search direction $\mathbf{p}$ and a step size $\alpha^*$ found via backtracking line search [S1]. It is distinguished from first-order optimizers by its second-order Hessian approximation, which converges in far fewer iterations despite a per-iteration performance overhead [S1].

## How it works
**Inputs:**
*   $\mathbf{x}$: Current state vector representing input patterns [S1].
*   $\mathcal{R}(\cdot)$: Rendering function mapping state to image [S1].
*   $\mathcal{L}(\cdot)$: Loss function comparing rendered image to target [S1].
*   $\mathbf{g}$: Gradient of the loss with respect to $\mathbf{x}$ [G].

**Outputs:**
*   $\mathbf{x}_{new}$: Updated state vector [S1].
*   $\alpha^*$: Optimal step size [S1].

**Data Structures:**
*   L-BFGS maintains a limited history of the last $m$ pairs of displacement vectors $(\mathbf{s}_k, \mathbf{y}_k)$ to approximate the inverse Hessian [G].
    *   $\mathbf{s}_k = \mathbf{x}_{k+1} - \mathbf{x}_k$ [G]
    *   $\mathbf{y}_k = \mathbf{g}_{k+1} - \mathbf{g}_k$ [G]
*   The history is stored as two lists of vectors of size $m$ [G].

**Algorithm Steps:**
1.  **Initialization:** Initialize $\mathbf{x}_0$ [G]. For the first 5 iterations, restrict the path depth of the renderer to 3 (ignoring scattering) to mitigate noise sensitivity [S1].
2.  **Gradient Computation:** Compute the gradient $\mathbf{g}_k = \nabla \mathcal{L}(\mathcal{R}(\mathbf{x}_k))$ [G].
3.  **Search Direction:** Compute the search direction $\mathbf{p}_k$ using the L-BFGS two-loop recursion on the history pairs $(\mathbf{s}, \mathbf{y})$ and the gradient $\mathbf{g}_k$ [G].
4.  **Line Search:** Find $\alpha^*$ that minimizes the loss along the search direction:
    $$ \alpha^* = \arg \min_{\alpha} \mathcal{L}(\mathcal{R}(\mathbf{x} + \alpha\mathbf{p})) \quad (16) $$
    This usually entails evaluating an expensive forward model several times at each gradient step [S1].
5.  **Update:** Update the state:
    $$ \mathbf{x}_{k+1} = \mathbf{x}_k + \alpha^* \mathbf{p}_k \quad (17) $$
6.  **History Update:** Compute $\mathbf{s}_k = \alpha^* \mathbf{p}_k$ and $\mathbf{y}_k = \mathbf{g}_{k+1} - \mathbf{g}_k$ [G]. Append to history, discarding the oldest pair if size exceeds $m$ [G].
7.  **Iteration:** Increment $k$ and repeat until convergence [G].

**Pitfalls:**
*   L-BFGS is sensitive to noisy gradients, especially in early iterations, which can result in high variance in the final patterns [S1].
*   The method assumes the objective function is convex; non-convexity may lead to poor Hessian approximation [S1].
*   The line search usually entails evaluating an expensive forward model several times at each gradient step [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def l_bfgs_line_search(x, g, history_s, history_y, m, render, loss, max_iter=100, alpha_init=1.0, rho=0.5, c1=1e-4, tol=1e-6):
    """
    x: current state vector
    g: current gradient vector
    history_s: list of last m s vectors
    history_y: list of last m y vectors
    m: memory size
    render: function R(x)
    loss: function L(R(x))
    """
    # Standard vector operations [G]
    def dot(a, b): return sum(a[i] * b[i] for i in range(len(a)))
    def norm(a): return (sum(a[i]**2 for i in range(len(a))))**0.5
    def add(a, b): return [a[i] + b[i] for i in range(len(a))]
    def scale(a, s): return [s * a[i] for i in range(len(a))]

    for k in range(max_iter):
        # Compute search direction p using L-BFGS two-loop recursion [G]
        q = g[:]
        for i in range(len(history_s) - 1, -1, -1):
            s_i, y_i = history_s[i], history_y[i]
            alpha_i = max(0.0, dot(s_i, q) / dot(y_i, s_i))
            q = add(q, scale(y_i, -alpha_i))
        if len(history_s) > 0:
            rho_val = 1.0 / dot(history_y[-1], history_s[-1])
            r = rho_val * dot(history_s[-1], q)
            p = add(q, scale(history_s[-1], r))
        else:
            p = scale(g, -1.0)

        # Backtracking line search for alpha* [G]
        alpha = alpha_init
        loss_x = loss(render(x))
        grad_dot_p = dot(g, p)
        while loss(render(add(x, scale(p, alpha)))) > loss_x + c1 * alpha * grad_dot_p:
            alpha *= rho
            if alpha < 1e-16:
                break

        # Update state
        x_new = add(x, scale(p, alpha))
        g_new = compute_gradient(render(x_new), loss) # [G] Standard gradient computation

        # Update history
        s = add(x_new, scale(x, -1.0))
        y = add(g_new, scale(g, -1.0))
        if len(history_s) == m:
            history_s.pop(0)
            history_y.pop(0)
        history_s.append(s)
        history_y.append(y)

        x = x_new
        g = g_new

        if norm(g) < tol:
            break
    return x
```

## Subtopics

### Linear Optimization Acceleration for L-BFGS
An optimization acceleration technique that exploits the linearity of the rendering operation with respect to emitted intensities to reduce the cost of backtracking line search [S1]. Instead of evaluating $\mathcal{L}(\mathcal{R}(\mathbf{x} + \alpha\mathbf{p}))$ multiple times, it pre-computes $\mathcal{R}(\mathbf{x})$ and $\mathcal{R}(\mathbf{p})$ once, allowing the line search to minimize $\mathcal{L}(\mathcal{R}(\mathbf{x}) + \alpha\mathcal{R}(\mathbf{p}))$ [S1]. This reduces the line search to only one additional rendering call per step [S1]. This optimization is specific to problems where the rendering operation is linear with respect to the input patterns (emitted intensities) and does not apply to general differentiable rendering tasks [S1].

## Operating characteristics
*   **Performance Overhead:** The second-order optimization adds a performance overhead of about 38% per iteration compared to first-order methods [S1].
*   **Convergence:** Converges in far fewer iterations than first-order optimizers [S1].
*   **Noise Sensitivity:** Highly sensitive to noisy gradients, particularly in the first iterations, leading to high variance in final patterns if not mitigated [S1].
*   **Applicability:** Suitable for large, non-sparse, non-symmetric input spaces with convex objective functions [S1]. Not suitable for general differentiable rendering tasks without the linearity assumption for acceleration [S1].

## Background
L-BFGS (Limited-memory BFGS) is a quasi-Newton optimizer originally proposed by Nocedal in 1980 [S1]. It is applied in the context of inverse rendering for tomographic volumetric additive manufacturing (TVAM), where the goal is to optimize absorption values stored on a grid to match a prescribed target geometry [S1]. The method is chosen because the problem space is extremely large, non-sparse, and non-symmetric, but the objective function is convex [S1]. To make L-BFGS effective in the presence of variance from ray tracing, better absorption accumulation strategies are used, and path depth is restricted in early iterations [S1].

## Sources
[S1] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26
