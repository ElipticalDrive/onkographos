# Non-linear Chambolle-Pock algorithm

Also called: Partially learned dual proximal

## Overview
The non-linear Chambolle-Pock algorithm is an iterative primal-dual optimization method designed to solve ill-posed inverse problems by minimizing composite objective functions involving non-differentiable terms [S1]. It extends the standard Chambolle-Pock framework by allowing the proximal operators to be learned or adapted, specifically via a partially learned dual proximal approach [S1]. Unlike standard gradient-based methods which are sub-optimal for non-differentiable objectives, this algorithm splits the problem into primal and dual sub-problems, leveraging the modular nature of proximal operators to handle complex constraints and regularizers [S1]. It is distinguished from siblings like [FISTA (Fast Iterative Shrinkage-Thresholding Algorithm)](18227-fista-fast-iterative-shrinkage-thresholding-algorithm.md) by its primal-dual structure and its specific capability to incorporate memory and diverse operators through the learning of the dual proximal operator [S1].

## How it works
The algorithm solves optimization problems of the form:
$$
\min_{f \in X} \left[ \mathcal{F}(\mathcal{K}(f)) + \mathcal{G}(f) \right]
$$
where $X$ and $U$ are Banach spaces [S1], $\mathcal{K}: X \rightarrow U$ is a possibly non-linear operator [S1], $\mathcal{F}: U \rightarrow \mathbb{R} \cup \{+\infty\}$ is a convex function [S1], and $\mathcal{G}: X \rightarrow \mathbb{R} \cup \{+\infty\}$ is a convex function [S1]. The term $\mathcal{F}^*$ denotes the Fenchel conjugate of $\mathcal{F}$ [S1].

### Inputs and Outputs
*   **Inputs**: Operator $\mathcal{K}$, its adjoint $[\partial \mathcal{K}(f)]^*$, functionals $\mathcal{F}$ and $\mathcal{G}$, initial primal variable $f_0 \in X$, initial dual variable $h_0 \in U$, step sizes $\sigma, \tau > 0$, extrapolation parameter $\theta \in [0, 1]$, and iteration count $I$ [S1].
*   **Output**: The final primal iterate $f^{I+1}$ [S1].

### Data Structures
*   **Primal Variable ($f$)**: A vector or tensor in space $X$ [S1].
*   **Dual Variable ($h$)**: A vector or tensor in space $U$ [S1].
*   **Extrapolated Primal Variable ($\bar{f}$)**: A temporary variable in $X$ used for the forward step [S1].

### Parameters
*   $\sigma, \tau$: Step sizes for the dual and primal updates, respectively [S1]. They must satisfy the stability condition $\sigma\tau\|\mathcal{K}\|^2 < 1$ [S1].
*   $\theta$: Extrapolation parameter constrained to $[0, 1]$ [S1].
*   $I$: Total number of iterations [S1].

### Proximal Operators
The core of the algorithm relies on two proximal operators [S1]:
1.  **Dual Proximal**:
    $$
    \text{prox}_{\sigma}(h) = \arg \min_{h' \in U} \left[ \mathcal{F}^*(h') + \frac{1}{2\sigma} \|h' - h\|_U^2 \right]
    $$
2.  **Primal Proximal**:
    $$
    \text{prox}_{\tau}(f) = \arg \min_{f' \in X} \left[ \mathcal{G}(f') + \frac{1}{2\tau} \|f' - f\|_X^2 \right]
    $$

In the partially learned variant, the dual proximal operator $\text{prox}_{\sigma}(h)$ is replaced by a learned model that approximates the minimization, allowing for the incorporation of prior knowledge or memory [S1]. Learning the dual proximal is preferred over learning the primal proximal because it allows the inclusion of various operators into the learning [S1].

### Numbered Steps
1.  **Initialization**: Choose $\sigma, \tau > 0$ such that $\sigma\tau\|\mathcal{K}\|^2 < 1$, $\theta \in [0, 1]$, and initialize $f_0 \in X$, $h_0 \in U$ [S1]. Set $\bar{f}^0 = f_0$ [S1].
2.  **Iteration Loop**: For $i = 1$ to $I$:
    3.  **Dual Update**: Compute the dual variable update using the dual proximal operator:
        $$
        h^{i+1} = \text{prox}_{\sigma}(h^i + \sigma \mathcal{K}(\bar{f}^i))
        $$
    4.  **Primal Update**: Compute the primal variable update using the primal proximal operator and the adjoint of the operator $\mathcal{K}$:
        $$
        f^{i+1} = \text{prox}_{\tau}(f^i - \tau [\partial \mathcal{K}(f^i)]^* (h^{i+1}))
        $$
    5.  **Extrapolation**: Compute the extrapolated primal variable for the next iteration's forward step:
        $$
        \bar{f}^{i+1} = f^{i+1} + \theta (f^{i+1} - f^i)
        $$

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def non_linear_chambolle_pock(K, K_adjoint, prox_dual, prox_primal, 
                              sigma, tau, theta, I, f0, h0):
    """
    Solves min_f [F(K(f)) + G(f)] using the non-linear Chambolle-Pock algorithm.
    
    Args:
        K: Operator function K(f) mapping X to U.
        K_adjoint: Adjoint operator function K_adjoint(h, f) computing [partial K(f)]^* h.
        prox_dual: Function computing prox_{sigma}(h).
        prox_primal: Function computing prox_{tau}(f).
        sigma: Step size for dual update.
        tau: Step size for primal update.
        theta: Extrapolation parameter in [0, 1].
        I: Number of iterations.
        f0: Initial primal variable in X.
        h0: Initial dual variable in U.
        
    Returns:
        f: The final primal iterate f^{I+1}.
    """
    f = f0.copy()
    h = h0.copy()
    f_bar = f0.copy()
    f_prev = f0.copy()
    
    for i in range(1, I + 1):
        # Dual Update: h^{i+1} = prox_{sigma}(h^i + sigma K(f_bar^i))
        h = prox_dual(h + sigma * K(f_bar), sigma)
        
        # Primal Update: f^{i+1} = prox_{tau}(f^i - tau [partial K(f^i)]^* h^{i+1})
        f = prox_primal(f - tau * K_adjoint(h, f), tau)
        
        # Extrapolation: f_bar^{i+1} = f^{i+1} + theta (f^{i+1} - f^i)
        f_bar = f + theta * (f - f_prev)
        
        f_prev = f.copy()
        
    return f
```

### Edge Cases and Pitfalls
*   **Stability Condition**: The step sizes $\sigma$ and $\tau$ must satisfy $\sigma\tau\|\mathcal{K}\|^2 < 1$ [S1].
*   **Non-linear Adjoint**: If $\mathcal{K}$ is non-linear, the term $[\partial \mathcal{K}(f^i)]^*$ represents the adjoint of the Jacobian of $\mathcal{K}$ at $f^i$ [S1].
*   **Memory Incorporation**: To incorporate memory, the operator $\mathcal{K}$ can be extended to include zero components, e.g., $\mathcal{K}(f) := [\mathcal{T}(f), \nabla f, 0]$ mapping to $Y \times X^d \times X^M$ [S1].
*   **Discretization**: The algorithm works with the simplest discretization of space $X$ (a pixel basis), but also supports other representations such as Fourier, wavelet, or shearlet coefficients [S1].

## Operating characteristics
*   **Time Complexity**: Each iteration requires one forward pass through $\mathcal{K}$, one adjoint pass through $[\partial \mathcal{K}(f)]^*$, and two proximal operator evaluations [S1].
*   **Memory Complexity**: Requires storage for $f$, $h$, $\bar{f}$, and intermediate buffers for $\mathcal{K}$ and its adjoint [G].
*   **Strengths**: Handles non-differentiable objective functions effectively [S1]. The partially learned variant allows for the incorporation of complex priors and memory effects that are difficult to encode analytically [S1]. Flexible discretization supports pixel, Fourier, wavelet, or shearlet bases [S1].
*   **Limitations**: Requires careful tuning of step sizes $\sigma$ and $\tau$ to satisfy the stability condition [S1].
*   **When to Use**: Suitable for ill-posed inverse problems where the objective function includes non-smooth regularizers and where standard gradient-based methods fail or converge slowly [S1]. Particularly advantageous when prior knowledge can be effectively encoded into a learned dual proximal operator [S1].

## Background
The Chambolle-Pock algorithm was originally introduced as a primal-dual splitting method for convex optimization problems [S1]. The non-linear variant extends this to handle non-linear operators $\mathcal{K}$ [S1]. The concept of partially learned dual proximal was proposed to integrate deep learning into the optimization loop, specifically by learning the dual proximal operator to capture complex priors [S1]. The method builds on [Proximal Algorithm](15292-proximal-algorithm.md), leveraging the modularity of proximal operators [S1].

## Sources
[S1] Solving ill-posed inverse problems using iterative deep neural networks, https://doi.org/10.1088/1361-6420/aa9581, fetched 2026-10-29
