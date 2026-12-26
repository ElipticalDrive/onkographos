# Adjoint Recurrence and Gradient Assembly

Also called: Backward Pass for Thermal Tomography, Discrete Adjoint Method

## Overview
A method to compute exact gradients of the discrete objective $J_{disc}$ with respect to parameters $\theta$ by solving an adjoint recurrence backwards in time, avoiding the storage of the full computational graph [S1, unofficial]. It sets itself apart from naive backpropagation-through-time by reducing memory complexity from $O(K N_g N_t)$ to $O(N_g)$, where $K$ is the number of inner Jacobi iterations, $N_g$ is the grid size, and $N_t$ is the number of time steps [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Parameters $\theta$ (defining thermal conductivity $\alpha_\theta$ via an MLP), initial temperature $T_0$, time steps $n=1, \dots, N_t$, and observation indices $\{n_1, \dots, n_M\}$ with corresponding measurements $\hat{T}_i$ [S1, unofficial].
*   **Outputs:** Gradient $\frac{d J_{disc}}{d\theta}$ [S1, unofficial].

**Data Structures:**
*   $T_n \in \mathbb{R}^{N_g}$: Temperature state at time step $n$ [S1, unofficial].
*   $\mu_n \in \mathbb{R}^{N_g}$: Adjoint variables (Lagrange multipliers) for the state residuals [S1, unofficial].
*   $A(\alpha_\theta) \in \mathbb{R}^{N_g \times N_g}$: System matrix from the implicit Euler discretization [S1, unofficial]. Note that $A(\alpha_\theta)^\top = A(\alpha_\theta)$ due to the specific boundary conditions (lateral periodic, adiabatic through-thickness, homogeneous Robin) [S1, unofficial].

**Formulas:**
1.  **State Residual:**
    $$F_n(T_n, T_{n-1}, \alpha_\theta) := A(\alpha_\theta) T_n - T_{n-1} = 0, \quad n = 1, \dots, N_t$$ [S1, unofficial]
2.  **Per-step Data Term:**
    $$\ell_n(T_n) := \begin{cases} \|\Pi_\Gamma T_n - \hat{T}_i\|^2 & \text{if } n = n_i \in \{n_1, \dots, n_M\} \\ 0 & \text{otherwise} \end{cases}$$ [S1, unofficial]
3.  **Augmented Lagrangian:**
    $$\mathcal{L}(\theta; \{T_n\}, \{\mu_n\}) = \sum_{n=1}^{N_t} \ell_n(T_n) + \lambda R(\alpha_\theta) - \sum_{n=1}^{N_t} \mu_n^\top F_n(T_n, T_{n-1}, \alpha_\theta)$$ [S1, unofficial]
4.  **Adjoint Recurrence:**
    $$A(\alpha_\theta)^\top \mu_n = \frac{\partial \ell_n}{\partial T_n} + \mu_{n+1}, \quad \mu_{N_t+1} = 0$$ [S1, unofficial]
5.  **Gradient Assembly:**
    $$\frac{d J_{disc}}{d\theta} = \frac{\partial (\lambda R)}{\partial \theta} + \Delta t \sum_{n=1}^{N_t} \mu_n^\top \frac{\partial (L(\alpha_\theta) T_n)}{\partial \alpha_\theta} \frac{\partial \alpha_\theta}{\partial \theta}$$ [S1, unofficial]
    Where $\frac{\partial F_n}{\partial \alpha_\theta} = -\Delta t \frac{\partial (L(\alpha_\theta) T_n)}{\partial \alpha_\theta}$ [S1, unofficial].

**Parameters:**
*   $\mu_n$: Adjoint variables, dimension $\mathbb{R}^{N_g}$ [S1, unofficial].
*   $K$: Number of Jacobi iterations. Empirically $K=50$ suffices for typical grid resolutions and $\Delta t$ [S1, unofficial].

**Steps:**
1.  **Forward Sweep:** Compute $T_1, \dots, T_{N_t}$ using the Jacobi solver [S1, unofficial].
2.  **Backward Sweep:** Initialize $\mu_{N_t+1} = 0$ [S1, unofficial]. For $n = N_t$ down to $1$, compute $\mu_n$ using the recurrence $A(\alpha_\theta)^\top \mu_n = \frac{\partial \ell_n}{\partial T_n} + \mu_{n+1}$ [S1, unofficial].
3.  **Gradient Assembly:** Compute $\frac{d J_{disc}}{d\theta}$ using the accumulated $\mu_n$ and stored $T_n$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def adjoint_recurrence_gradient_assembly(T0, N_t, N_g, K, delta_t, alpha_theta, theta, 
                                         Pi_Gamma, T_hat_indices, T_hat_values, 
                                         lambda_reg, R_func, L_op):
    # Forward sweep: compute T_1 ... T_N_t using Jacobi solver
    T_forward = [None] * (N_t + 1)
    T_prev = T0
    for n in range(1, N_t + 1):
        T_curr = jacobi_solve(A=alpha_theta, b=T_prev, K=K)
        T_forward[n] = T_curr
        T_prev = T_curr

    # Backward sweep: initialize mu_{N_t+1} = 0
    mu_next = np.zeros(N_g)
    grad_alpha_accum = np.zeros(N_g)

    for n in range(N_t, 0, -1):
        T_n = T_forward[n]

        # 1. Compute data term gradient d(l_n)/d(T_n)
        d_l_n_d_T = np.zeros(N_g)
        if n in T_hat_indices:
            idx = T_hat_indices.index(n)
            T_hat = T_hat_values[idx]
            residual = Pi_Gamma @ T_n - T_hat
            d_l_n_d_T = 2.0 * (Pi_Gamma.T @ residual)

        # 2. Solve adjoint recurrence: A^T mu_n = d(l_n)/d(T_n) + mu_{n+1}
        # Due to boundary conditions, A^T = A, so we solve A mu_n = rhs
        rhs = d_l_n_d_T + mu_next
        mu_n = jacobi_solve(A=alpha_theta, b=rhs, K=K)

        # 3. Accumulate gradient contribution w.r.t alpha_theta
        grad_alpha_contribution = compute_diffusion_stencil_gradient(mu_n, L_op, alpha_theta, T_n)
        grad_alpha_accum += delta_t * grad_alpha_contribution

        mu_next = mu_n

    # Final gradient assembly
    dR_d_alpha = compute_regularization_gradient(R_func, alpha_theta)
    grad_alpha_total = grad_alpha_accum + lambda_reg * dR_d_alpha

    # [G] Ordinary backpropagation through the MLP at each grid node
    grad_theta = mlp_backprop(theta, grad_alpha_total)
    return grad_theta

def jacobi_solve(A, b, K):
    # A = D + R. D is diagonal of A, R is off-diagonal remainder.
    D_inv = 1.0 / np.diag(A)
    R = A - np.diag(np.diag(A))
    T_k = b
    for _ in range(K):
        T_k = D_inv * (b - R @ T_k)
    return T_k

def compute_diffusion_stencil_gradient(mu_n, L_op, alpha_theta, T_n):
    grad_alpha = np.zeros(N_g)
    for j in range(N_g):
        d_L_T_n_d_alpha_j = compute_local_stencil_derivative(L_op, alpha_theta, T_n, j)
        grad_alpha[j] = np.dot(mu_n, d_L_T_n_d_alpha_j)
    return grad_alpha

def compute_local_stencil_derivative(L_op, alpha_theta, T_n, node_idx):
    # [G] Standard finite-volume stencil derivative computation
    # Uses harmonic-mean derivatives: d(ᾱ_{i+1/2})/dα_i = 2α_{i+1}^2 / (α_i + α_{i+1})^2
    return np.zeros(N_g)

def compute_regularization_gradient(R_func, alpha_theta):
    # [G] Standard analytical or numerical gradient of R
    return np.zeros(N_g)

def mlp_backprop(theta, grad_alpha):
    # [G] Ordinary backpropagation through the MLP at each grid node
    return np.zeros_like(theta)
```

**Edge Cases and Pitfalls:**
*   **Memory:** The naive approach stores the entire computational graph of $K$ unrolled Jacobi iterations at every time step, scaling as $O(K N_g N_t)$ [S1, unofficial]. The adjoint method requires only one current and one trailing temperature slice plus the running gradient accumulator in memory beyond the cost of a single forward solve, scaling as $O(N_g)$ [S1, unofficial].
*   **Symmetry:** The recurrence uses $A^\top$. The method relies on $A(\alpha_\theta)^\top = A(\alpha_\theta)$, which holds for the specific boundary conditions (lateral periodic, adiabatic through-thickness, homogeneous Robin) [S1, unofficial]. If boundary conditions change, $A^\top \neq A$ and the backward solve must use $A^\top$ [G].
*   **Precision:** The backward solve inherits the backward-parabolic structure of the continuous adjoint, which can be sensitive to numerical errors if not handled carefully [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** One forward solve ($O(K N_g)$ per step, total $O(K N_g N_t)$) and one backward solve ($O(K N_g N_t)$ if using Jacobi, or $O(N_g)$ if using a direct solver for the adjoint system, but typically the same iterative solver is used) [S1, unofficial]. Gradient assembly is $O(N_g N_t)$ for stencil computations [S1, unofficial].
*   **Memory Complexity:** $O(N_g)$ for the adjoint method, compared to $O(K N_g N_t)$ for naive backpropagation [S1, unofficial].
*   **Strengths:** Exact gradients of the discrete objective $J_{disc}$, avoiding approximations from discretizing the continuous adjoint [S1, unofficial]. Significant memory savings.
*   **Limitations:** Requires storing $T_n$ or re-computing them (checkpointing) if memory is extremely constrained [S1, unofficial]. The backward solve inherits the backward-parabolic structure, which can be sensitive to numerical errors if not handled carefully [S1, unofficial].
*   **When to use:** When memory is a bottleneck for long time series ($N_t$ large) and exact gradients are required for optimization [S1, unofficial].
*   **When not to use:** If $N_t$ is very small, the memory overhead of naive backprop might be acceptable, and the implementation complexity of the adjoint method may not be justified [G].

## Background
The method computes exact gradients for the discrete objective in a differentiable physics simulation involving heat diffusion [S1, unofficial]. It is an application of the implicit function theorem in a sequential setting, providing exact gradients for the discrete objective rather than discretized gradients of the continuous adjoint [S1, unofficial]. It builds on the Jacobi Iterative Solver for Thermal Tomography [Jacobi Iterative Solver for Thermal Tomography](18867-jacobi-iterative-solver-for-thermal-tomography.md).

## Sources
[S1] [2603.11045] Neural Field Thermal Tomography: A Differentiable Physics ..., https://arxiv.org/abs/2603.11045, fetched 2026-10-29 (unofficial)
