# Non-linear Chambolle-Pock algorithm

Also called: Partially learned dual proximal

## Overview
The non-linear Chambolle-Pock algorithm is an iterative primal-dual optimization method designed to solve ill-posed inverse problems by minimizing composite objective functions involving non-differentiable terms [S1]. It extends the standard Chambolle-Pock framework by allowing the proximal operators to be learned or non-linear, thereby incorporating data-driven components or memory into the reconstruction process [S1]. Unlike standard linear variants, this method is specifically tailored for scenarios where the forward operator or regularizer benefits from learned priors, such as directional wavelet coefficients, while maintaining the convergence guarantees of the primal-dual scheme [S1].

## How it works
The algorithm solves optimization problems of the form:

$$
\min_{f \in X} [\mathcal{F}(\mathcal{K}(f)) + \mathcal{G}(f)]
$$

where $X$ and $U$ are Banach spaces, $\mathcal{K}: X \rightarrow U$ is a (possibly non-linear) operator, $\mathcal{F}$ is a convex function on $U$, and $\mathcal{G}$ is a convex function on $X$ [S1]. The method relies on the proximal operators associated with $\mathcal{F}$ and $\mathcal{G}$, defined via their Fenchel conjugates [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Initial primal variable $f_0 \in X$ [S1].
    *   Initial dual variable $h_0 \in U$ [S1].
    *   Step sizes $\sigma, \tau > 0$ satisfying $\sigma\tau\|\mathcal{K}\|^2 < 1$ [S1].
    *   Extrapolation parameter $\theta \in [0, 1]$ [S1].
    *   Number of iterations $I$ [S1].
    *   Operators $\mathcal{K}$, $\mathcal{F}$, $\mathcal{G}$, and the adjoint operator $[\partial \mathcal{K}(f)]^*$ [S1].
*   **Output:**
    *   Reconstructed variable $f^I$ (or the sequence of iterates) [S1].

### Data Structures
The algorithm operates on variables in Banach spaces $X$ and $U$ [S1]. In practical implementations (e.g., tomography), these are typically discretized as vectors or grids [S1].
*   $f$: Primal variable (e.g., image/pixel basis, Fourier, wavelet, or shearlet coefficients) [S1].
*   $h$: Dual variable in the space $U$ [S1].
*   $\bar{f}$: Extrapolated primal variable [S1].

### Proximal Operators
The core of the algorithm involves two proximal operators [S1]:

1.  **Dual Proximal:**
    $$
    \text{prox}_{\sigma}(h) = \arg \min_{h' \in U} \left[ \mathcal{F}^*(h') + \frac{1}{2\sigma} \|h' - h\|_U^2 \right]
    $$
    where $\mathcal{F}^*$ is the Fenchel conjugate of $\mathcal{F}$ [S1].

2.  **Primal Proximal:**
    $$
    \text{prox}_{\tau}(f) = \arg \min_{f' \in X} \left[ \mathcal{G}(f') + \frac{1}{2\tau} \|f' - f\|_X^2 \right]
    $$

### Algorithm Steps
The iterative scheme proceeds as follows [S1]:

1.  **Initialization:** Set $f_0 \in X$, $h_0 \in U$ [S1]. Choose $\sigma, \tau > 0$ such that $\sigma\tau\|\mathcal{K}\|^2 < 1$ and $\theta \in [0, 1]$ [S1].
2.  **Iteration Loop:** For $i = 1, \dots, I$:
    a.  **Dual Update:**
        $$
        h^{i+1} = \text{prox}_{\sigma} \mathcal{F}^*(h^i + \sigma \mathcal{K}(\bar{f}^i))
        $$
    b.  **Primal Update:**
        $$
        f^{i+1} = \text{prox}_{\tau} \mathcal{G}(f^i - \tau[\partial \mathcal{K}(f^i)]^*(h^{i+1}))
        $$
        Here, $[\partial \mathcal{K}(f^i)]^*$ denotes the adjoint of the derivative (or subgradient) of $\mathcal{K}$ at $f^i$ [S1].
    c.  **Extrapolation:**
        $$
        \bar{f}^{i+1} = f^{i+1} + \theta(f^{i+1} - f^i)
        $$

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def non_linear_chambolle_pock(f0, h0, K, F_star, G, K_adjoint, sigma, tau, theta, I):
    """
    Implements the Non-linear Chambolle-Pock algorithm.
    
    Args:
        f0: Initial primal variable in X.
        h0: Initial dual variable in U.
        K: Operator mapping X to U. May be non-linear.
        F_star: Fenchel conjugate of F. Used in dual proximal.
        G: Function G. Used in primal proximal.
        K_adjoint: Function computing [partial K(f)]^*(h).
        sigma: Step size for dual variable.
        tau: Step size for primal variable.
        theta: Extrapolation parameter.
        I: Number of iterations.
        
    Returns:
        f: Reconstructed primal variable.
    """
    # Stability condition: sigma * tau * ||K||^2 < 1 must hold [S1].
    # Implementation of ||K||^2 estimation is not provided in the sources [S1].
    
    f = f0
    h = h0
    bar_f = f0  # Initialize extrapolated variable as f^0 [S1]
    
    for i in range(1, I + 1):
        # 1. Dual Update: h^{i+1} = prox_{sigma} F^*(h^i + sigma * K(bar_f^i))
        dual_input = h + sigma * K(bar_f)
        # The sources do not provide a generic closed-form solver for arbitrary F_star [S1].
        # In practice, this step solves the argmin formula for the dual proximal operator.
        h_new = solve_prox_dual(F_star, sigma, dual_input)
        
        # 2. Primal Update: f^{i+1} = prox_{tau} G(f^i - tau * [partial K(f^i)]^*(h^{i+1}))
        primal_input = f - tau * K_adjoint(f, h_new)
        # The sources do not provide a generic closed-form solver for arbitrary G [S1].
        # In practice, this step solves the argmin formula for the primal proximal operator.
        f_new = solve_prox_primal(G, tau, primal_input)
        
        # 3. Extrapolation: bar_f^{i+1} = f^{i+1} + theta * (f^{i+1} - f^i)
        bar_f_new = f_new + theta * (f_new - f)
        
        # Update variables for next iteration
        h = h_new
        f = f_new
        bar_f = bar_f_new
        
    return f

def solve_prox_dual(F_star, sigma, u):
    """
    Solves argmin_{h'} [ F_star(h') + 1/(2*sigma) * ||h' - u||^2 ].
    The specific implementation depends on the chosen F_star (e.g., closed-form for TV, 
    or a learned neural network for the partially learned dual proximal variant) [S1].
    """
    pass  # Implementation depends on specific F_star [S1]

def solve_prox_primal(G, tau, v):
    """
    Solves argmin_{f'} [ G(f') + 1/(2*tau) * ||f' - v||^2 ].
    For G(f) = 0, this returns v. For other G, it computes the minimizer [S1].
    """
    pass  # Implementation depends on specific G [S1]
```

### Parameters
*   $\sigma, \tau$: Step sizes for the dual and primal variables, respectively. They must satisfy $\sigma\tau\|\mathcal{K}\|^2 < 1$ [S1].
*   $\theta$: Extrapolation parameter, typically in $[0, 1]$ [S1].
*   $I$: Number of iterations [S1].

### Edge Cases and Pitfalls
*   **Stability Condition:** The product of step sizes and the squared norm of the operator must satisfy $\sigma\tau\|\mathcal{K}\|^2 < 1$ [S1].
*   **Non-linearity of $\mathcal{K}$:** If $\mathcal{K}$ is non-linear, the adjoint $[\partial \mathcal{K}(f^i)]^*$ must be correctly computed at each iteration [S1].
*   **Learning Component:** When using a "partially learned dual proximal," the learning component is applied to $\text{prox}_{\sigma} \mathcal{F}^*$ [S1]. Learning the dual proximal is preferred over the primal because it allows incorporating various operators (e.g., directional wavelet coefficients) into the learning process [S1].
*   **Memory Incorporation:** To incorporate memory, the operator $\mathcal{K}$ can be extended with zero components, e.g., $\mathcal{K}(f) := [\mathcal{T}(f), \nabla f, 0]$ mapping to $Y \times X^d \times X^M$ [S1].

## Operating characteristics
*   **Convergence:** The algorithm converges under the condition $\sigma\tau\|\mathcal{K}\|^2 < 1$ [S1].
*   **Flexibility:** It handles non-differentiable objective functions, making it suitable for TV regularization and other sparsity-promoting terms [S1].
*   **Learning Integration:** The "partially learned" variant allows data-driven priors to be integrated without breaking the primal-dual structure [S1].
*   **Discretization:** Works with pixel bases, Fourier, wavelet, or shearlet coefficients [S1].

## Background
The non-linear Chambolle-Pock algorithm is based on the gradient descent scheme but extended to handle non-differentiable objective functions, which are common in inverse problems [S1]. It is an extension of the Chambolle-Pock algorithm [9, 36] (cited in [S1]). The specific variant incorporating learning is referred to as "Partially learned dual proximal" [S1]. It was proposed to solve ill-posed inverse problems by combining iterative optimization with learned components [S1].

## Sources
[S1] Solving ill-posed inverse problems using iterative deep neural networks, https://doi.org/10.1088/1361-6420/aa9581, fetched 2026-10-29
