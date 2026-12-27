# Type-1 Direct Connection Algorithm


## Overview
The Type-1 Direct Connection Algorithm computes a refractive light path between a vertex $\mathbf{y}$ located on a medium boundary (defined by an implicit surface $g(\cdot)=0$) and a vertex $\mathbf{x}_0$ located inside the medium [S1]. It solves the boundary value problem by optimizing the initial velocity $\mathbf{v}_0$ of a ray propagated from $\mathbf{x}_0$ such that the ray intersects $\mathbf{y}$ [S1]. It is distinguished from Type-2 connections by its use of the explicit geometric constraint of the medium boundary, which provides a better-behaved loss function and faster convergence rates for surface intersections [S1].

## How it works
**Inputs:**
*   Source vertex $\mathbf{x}_0$ inside the medium [S1].
*   Target vertex $\mathbf{y}$ on the medium boundary [S1].
*   Implicit surface function $g(\mathbf{x})$ defining the boundary, where $g(\mathbf{y})=0$ [S1].
*   Refractive index field $n(\mathbf{x})$ [S1].
*   Initial guess for velocity $\mathbf{v}_0^0$ [S1].
*   Optimization parameters for BFGS (e.g., tolerance, max iterations) [G].

**Outputs:**
*   Optimized initial velocity $\mathbf{v}_0^*$ that defines the refractive path from $\mathbf{x}_0$ to $\mathbf{y}$ [S1].

**Data Structures:**
*   Ray state: $\mathbf{x}$ (position), $\mathbf{v}$ (direction/velocity), $s$ (geometric distance) [S1].
*   Jacobian matrices: $\frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0}$ ($3 \times 3$), $\frac{\partial \mathbf{v}_s}{\partial \mathbf{v}_0}$ ($3 \times 3$) [S1].
*   Gradient vector: $\nabla n(\mathbf{x})$ [S1].
*   Hessian matrix: $H_n(\mathbf{x})$ [S1].

**Steps:**

1.  **Define Loss Function:**
    Propagate a ray from $\mathbf{x}_0$ with initial velocity $\mathbf{v}_0$ using Hamilton's equations until it reaches the boundary [S1]. Let $\mathbf{x}_{s^*}$ be the position at geometric distance $s^*$, where $s^*$ is the distance at which $g(\mathbf{x}_{s^*}) = 0$ [S1]. Define the loss function:
    $$ \mathcal{L}(\mathbf{v}_0) = \frac{1}{2} \|\mathbf{x}_{s^*} - \mathbf{y}\|^2 $$
    The goal is to find $\mathbf{v}_0$ that minimizes $\mathcal{L}(\mathbf{v}_0)$ [S1].

2.  **Compute Gradient of Loss:**
    The gradient required for BFGS optimization is:
    $$ \frac{d\mathcal{L}}{d\mathbf{v}_0} = (\mathbf{x}_{s^*} - \mathbf{y})^T \frac{d\mathbf{x}_{s^*}}{d\mathbf{v}_0} \quad [S1] $$
    The total derivative $\frac{d\mathbf{x}_{s^*}}{d\mathbf{v}_0}$ accounts for the dependence of the final position on both the initial velocity and the final distance $s^*$:
    $$ \frac{d\mathbf{x}_{s^*}}{d\mathbf{v}_0} = \frac{\partial \mathbf{x}_{s^*}}{\partial \mathbf{v}_0} + \frac{\partial \mathbf{x}_{s^*}}{\partial s^*} \frac{ds^*}{d\mathbf{v}_0} \quad [S1] $$
    We calculate $\frac{ds^*}{d\mathbf{v}_0}$ using the implicit surface constraint $g(\mathbf{x}_{s^*}) = 0$, which implies $\frac{dg(\mathbf{x}_{s^*})}{d\mathbf{x}_{s^*}} \frac{d\mathbf{x}_{s^*}}{d\mathbf{v}_0} = 0$ [S1]:
    $$ \frac{ds^*}{d\mathbf{v}_0} = -\frac{\frac{dg(\mathbf{x}_{s^*})}{d\mathbf{x}_{s^*}} \frac{\partial \mathbf{x}_{s^*}}{\partial \mathbf{v}_0}}{\frac{dg(\mathbf{x}_{s^*})}{d\mathbf{x}_{s^*}} \frac{\partial \mathbf{x}_{s^*}}{\partial s^*}} \quad [S1] $$
    Substituting this back yields the final gradient expression:
    $$ \frac{d\mathbf{x}_{s^*}}{d\mathbf{v}_0} = \left( I_{3 \times 3} - \frac{\frac{\partial \mathbf{x}_{s^*}}{\partial s^*} \frac{dg(\mathbf{x}_{s^*})}{d\mathbf{x}_{s^*}}}{\frac{dg(\mathbf{x}_{s^*})}{d\mathbf{x}_{s^*}} \frac{\partial \mathbf{x}_{s^*}}{\partial s^*}} \right) \frac{\partial \mathbf{x}_{s^*}}{\partial \mathbf{v}_0} \quad [S1] $$
    where $\frac{dg(\mathbf{x}_{s^*})}{d\mathbf{x}_{s^*}}$ denotes the derivative of the implicit surface function [S1].

3.  **Compute Partial Derivatives via Symplectic Integration:**
    The terms $\frac{\partial \mathbf{x}_{s^*}}{\partial \mathbf{v}_0}$ and $\frac{\partial \mathbf{v}_{s^*}}{\partial \mathbf{v}_0}$ are computed by integrating the variational equations alongside the ray propagation [S1]. Initialize $\frac{\partial \mathbf{x}_0}{\partial \mathbf{v}_0} = \mathbf{0}_{3 \times 3}$ and $\frac{\partial \mathbf{v}_0}{\partial \mathbf{v}_0} = I_{3 \times 3}$ [G]. For each integration step of size $s$ (geometric distance), the source specifies a symplectic integration procedure [S1]:
    ```python
    def propagate_ray_with_variational(x0, v0, n_func, grad_n_func, hess_n_func, step_size, n_steps):
        x = list(x0)
        v = list(v0)
        Jx = [[0.0]*3 for _ in range(3)]
        Jv = [[1.0 if i==j else 0.0 for j in range(3)] for i in range(3)]
        for _ in range(n_steps):
            # Half-step velocity update
            v = [v[i] + 0.5 * step_size * grad_n_func(x)[i] for i in range(3)]
            # Half-step velocity Jacobian update: Jv += 0.5 * s * H_n(x) @ Jx
            H = hess_n_func(x)
            Jv = [[Jv[i][j] + 0.5 * step_size * sum(H[i][k] * Jx[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
            # Full-step position update: x += s * v / n(x)
            n_val = n_func(x)
            x = [x[i] + step_size * v[i] / n_val for i in range(3)]
            # Full-step position Jacobian update: Jx += s * ( - (v ⊗ ∇n)/n^2 @ Jx + (1/n) @ Jv )
            grad_n = grad_n_func(x)
            outer_v_grad = [[v[i] * grad_n[k] for k in range(3)] for i in range(3)]
            Jx = [[Jx[i][j] + step_size * (-sum(outer_v_grad[i][k] * Jx[k][j] for k in range(3)) / (n_val**2) + Jv[i][j] / n_val) for j in range(3)] for i in range(3)]
            # Half-step velocity update
            v = [v[i] + 0.5 * step_size * grad_n_func(x)[i] for i in range(3)]
            # Half-step velocity Jacobian update
            H = hess_n_func(x)
            Jv = [[Jv[i][j] + 0.5 * step_size * sum(H[i][k] * Jx[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        return x, v, Jx, Jv
    ```
    The function returns the final position $\mathbf{x}_{s^*}$, velocity $\mathbf{v}_{s^*}$, and Jacobians $\frac{\partial \mathbf{x}_{s^*}}{\partial \mathbf{v}_0}$, $\frac{\partial \mathbf{v}_{s^*}}{\partial \mathbf{v}_0}$ [S1].

4.  **Optimize:**
    Use the BFGS algorithm to minimize $\mathcal{L}(\mathbf{v}_0)$ using the computed gradient [S1]. The optimization iterates until convergence criteria are met [G].

**Pitfalls:**
*   **Undefined $s^*$ for non-solutions:** The geometric length $s^*$ is only strictly defined at the solution where $\mathbf{x}_{s^*} = \mathbf{y}$ [S1]. For arbitrary $\mathbf{v}_0$ during optimization, the ray may not hit $\mathbf{y}$ [S1]. The algorithm mitigates this by assuming $\mathbf{x}_{s^*}$ is the intersection with the boundary $g(\mathbf{x})=0$, making $s^*$ a well-defined function of $\mathbf{v}_0$ for all iterations [S1].

## Subtopics

### [Multiple direct connections estimation](23243-multiple-direct-connections-estimation.md)
Multiple direct connections estimation is an unbiased Monte Carlo technique for computing the total throughput when multiple stationary refractive paths exist between two points in a heterogeneous medium. It extends the Type-1 Direct Connection Algorithm by estimating the inverse probability of sampling each stationary path, ensuring that the sum of contributions from all possible paths is correctly accounted for without bias. Unlike biased estimators that assume a single dominant path, this method handles path multiplicity by resampling initial velocities until a new distinct path is found or convergence fails.

## Operating characteristics
*   **Complexity:** The method requires iterative optimization (BFGS). Each iteration involves a full ray trace with variational integration, which is $O(N)$ where $N$ is the number of integration steps [G]. The number of BFGS iterations depends on the complexity of the refractive index field and the initial guess [G].
*   **Performance:** Type-1 connections converge faster than Type-2 connections because the boundary constraint provides a more well-behaved loss function [S1]. The source notes that using Type-1 connections increases the number of converged cases by 10% compared to Type-2, reducing the need for reinitialization [S1].
*   **Strengths:** Handles heterogeneous media exactly (unbiased). Efficient for connections involving medium boundaries [S1].
*   **Limitations:** Requires the implicit surface representation $g(\mathbf{x})$. Computationally expensive due to the need for gradient computation and optimization [S1].

## Background
The Type-1 Direct Connection Algorithm was introduced in the context of path tracing estimators for refractive radiative transfer [S1]. It addresses the boundary value problem of finding a curve satisfying Hamilton's equations between two vertices, one on a medium boundary and one inside [S1]. It is part of a broader framework that includes Type-2 connections (both vertices inside) and multiple direct connections estimation [S1].

## Sources
[S1] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
