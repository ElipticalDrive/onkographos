# Gradient w.r.t. Initial Velocity

Also called: Derivative of ray position w.r.t. initial velocity, Derivative of ray position with respect to initial velocity, Velocity Gradient in Symplectic Integration

## Overview
This method computes the total derivative of the ray position $\mathbf{x}_{s^*}$ with respect to the initial velocity $\mathbf{v}_0$ during differentiable ray tracing in participating media [S1]. It extends the adjoint gradient computation by propagating velocity-dependent Jacobians through symplectic integration, distinguishing between Type-1 connections constrained by an implicit surface and Type-2 connections constrained by a target point [S1].

## How it works
### Inputs and Outputs
*   **Inputs**:
    *   $\mathbf{v}_0$: Initial velocity vector (3D).
    *   $s^*$: Path length parameter at the constraint point (surface intersection or target projection) [S1].
    *   $\mathbf{x}_{s^*}$: Ray position at $s^*$ [S1].
    *   $\mathbf{v}_{s^*}$: Ray velocity at $s^*$ [S1].
    *   $\frac{\partial \mathbf{x}_{s^*}}{\partial \mathbf{v}_0}$: Partial derivative of position w.r.t. initial velocity from the integrator [S1].
    *   $\frac{\partial \mathbf{v}_{s^*}}{\partial \mathbf{v}_0}$: Partial derivative of velocity w.r.t. initial velocity from the integrator [S1].
    *   $\frac{\partial \mathbf{x}_{s^*}}{\partial s^*}$: Partial derivative of position w.r.t. path length [S1].
    *   $\frac{\partial \mathbf{v}_{s^*}}{\partial s^*}$: Partial derivative of velocity w.r.t. path length [S1].
    *   $g(\mathbf{x})$: Implicit surface function (Type-1) [S1].
    *   $\mathbf{y}$: Target point (Type-2) [S1].
*   **Outputs**:
    *   $\frac{d\mathbf{x}_{s^*}}{d\mathbf{v}_0}$: Total derivative of ray position w.r.t. initial velocity [S1].

### Data Structures
The derivatives are $3 \times 3$ Jacobian matrices representing the linear mapping from initial velocity perturbations to state perturbations [S1].
*   $\mathbf{J}_{xv} = \frac{\partial \mathbf{x}_{s^*}}{\partial \mathbf{v}_0}$: Layout $3 \times 3$.
*   $\mathbf{J}_{vv} = \frac{\partial \mathbf{v}_{s^*}}{\partial \mathbf{v}_0}$: Layout $3 \times 3$.
*   $\mathbf{J}_{xs} = \frac{\partial \mathbf{x}_{s^*}}{\partial s^*}$: Layout $3 \times 1$ (column vector).
*   $\mathbf{J}_{vs} = \frac{\partial \mathbf{v}_{s^*}}{\partial s^*}$: Layout $3 \times 1$ (column vector).

### Steps and Formulas
1.  **Compute Partial Derivatives via Symplectic Integration**: The partial derivatives $\frac{\partial \mathbf{x}_{s^*}}{\partial \mathbf{v}_0}$ and $\frac{\partial \mathbf{v}_{s^*}}{\partial \mathbf{v}_0}$ are computed in parallel with the forward ray tracing using the symplectic integration procedure for Hamilton’s equations [S1].
2.  **Compute Path Length Derivatives**: The derivatives of the ray state with respect to the geometric distance $s$ are given by [S1]:
    $$
    \frac{\partial \mathbf{x}_s}{\partial s} = \frac{\mathbf{v}_s}{n(\mathbf{x}_s)}, \quad \frac{\partial \mathbf{v}_s}{\partial s} = n(\mathbf{x}_s)
    $$
    where $n(\mathbf{x}_s)$ is the refractive index [S1].
3.  **Compute Total Derivative for Type-1 Connections**: For Type-1 connections, the ray hits an implicit surface defined by $g(\mathbf{x}_{s^*}) = 0$ [S1]. The total derivative is [S1]:
    $$
    \frac{d\mathbf{x}_{s^*}}{d\mathbf{v}_0} = \left( I_{3 \times 3} - \frac{\frac{\partial \mathbf{x}_{s^*}}{\partial s^*} \frac{dg(\mathbf{x}_{s^*})}{d\mathbf{x}_{s^*}}}{\frac{dg(\mathbf{x}_{s^*})}{d\mathbf{x}_{s^*}} \frac{\partial \mathbf{x}_{s^*}}{\partial s^*}} \right) \frac{\partial \mathbf{x}_{s^*}}{\partial \mathbf{v}_0}
    $$
    where $I_{3 \times 3}$ is the $3 \times 3$ identity matrix, $\frac{dg(\mathbf{x}_{s^*})}{d\mathbf{x}_{s^*}}$ is the gradient of the implicit surface function (row vector), the numerator is an outer product ($3 \times 1$ times $1 \times 3$), and the denominator is a scalar dot product [S1].
4.  **Compute Total Derivative for Type-2 Connections**: For Type-2 connections, both vertices are inside the medium and the path length is defined as $s^* := \arg \min_s \|\mathbf{x}_s - \mathbf{y}\|^2$ [S1]. The derivative is [S1]:
    $$
    \frac{d\mathbf{x}_s}{d\mathbf{v}_0} = \left( \frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0} - \frac{\partial \mathbf{x}_s}{\partial s^*} \frac{\mathbf{v}_s^T \frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0} + (\mathbf{x}_s - \mathbf{y})^T \frac{\partial \mathbf{v}_s}{\partial \mathbf{v}_0}}{\mathbf{v}_s^T \frac{\partial \mathbf{x}_s}{\partial s^*} + (\mathbf{x}_s - \mathbf{y})^T \frac{\partial \mathbf{v}_s}{\partial s^*}} \right)
    $$
    where $\mathbf{y}$ is the target point, the numerator terms are row vectors ($1 \times 3$), and the denominator is a scalar [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def outer(a, b):
    return [[ai * bj for bj in b] for ai in a]

def eye(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]

def mat_mul(A, B):
    return [[dot(A[i], [B[k][j] for k in range(len(B))]) for j in range(len(B[0]))] for i in range(len(A))]

def mat_sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def compute_gradient_type1(dx_dv0, dx_ds, dg_dx):
    I = eye(3)
    outer_prod = outer(dx_ds, dg_dx)
    denom = dot(dg_dx, dx_ds)
    correction = [[val / denom for val in row] for row in outer_prod]
    return mat_sub(I, correction) @ dx_dv0

def compute_gradient_type2(dx_dv0, dv_dv0, dx_ds, dv_ds, v_s, x_s, y):
    diff = [x_s[i] - y[i] for i in range(3)]
    term1 = [dot(v_s, [dx_dv0[k][i] for k in range(3)]) for i in range(3)]
    term2 = [dot(diff, [dv_dv0[k][i] for k in range(3)]) for i in range(3)]
    numerator_row = [term1[i] + term2[i] for i in range(3)]
    denom1 = dot(v_s, dx_ds)
    denom2 = dot(diff, dv_ds)
    denom = denom1 + denom2
    if abs(denom) < 1e-9:
        return dx_dv0
    fraction_row = [val / denom for val in numerator_row]
    correction = outer(dx_ds, fraction_row)
    return mat_sub(dx_dv0, correction)
```

### Edge Cases and Pitfalls
*   **Division by Zero**: In Type-1, if $\frac{dg(\mathbf{x}_{s^*})}{d\mathbf{x}_{s^*}} \frac{\partial \mathbf{x}_{s^*}}{\partial s^*} = 0$, the ray is tangent to the surface or the surface gradient vanishes [S1]. In Type-2, a zero denominator indicates a degenerate constraint where the velocity or displacement vector is orthogonal to the path derivative [S1].
*   **Precision**: The symplectic integration must maintain high precision for the partial derivatives $\frac{\partial \mathbf{x}}{\partial \mathbf{v}_0}$ and $\frac{\partial \mathbf{v}}{\partial \mathbf{v}_0}$ to ensure accurate gradients [S1].
*   **Implicit Parameter Definition**: The definition of $s^*$ as $\arg \min_s \|\mathbf{x}_s - \mathbf{y}\|^2$ implies that $s^*$ depends on the ray path, requiring implicit or iterative resolution during the forward pass [S1].

## Subtopics

### Type-2 Connection Derivative
A formula to compute the total derivative of the ray position with respect to the initial velocity for type-2 connections, which corrects for the constraint that the ray must hit a target point $\mathbf{y}$ [S1]. It is used when both vertices of the connection are inside the medium, and the path length is determined by the shortest distance to the target point rather than an implicit surface intersection [S1].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per ray step for the derivative computation, assuming the partial derivatives are already computed by the symplectic integrator [S1]. The symplectic integration itself is $O(N)$ where $N$ is the number of steps [S1].
*   **Memory Complexity**: $O(1)$ additional memory for the $3 \times 3$ Jacobian matrices per ray [S1].
*   **Strengths**: Provides exact gradients for refractive ray tracing with implicit surfaces and target constraints, enabling differentiable rendering in complex media [S1].
*   **Limitations**: Requires the computation of partial derivatives during the forward pass, increasing memory and compute overhead [S1]. Degenerate cases (tangency, zero denominators) require special handling [S1].

## Background
This method originates from the work on path tracing estimators for refractive radiative transfer [S1]. It extends the adjoint method for differentiable volume rendering to handle velocity-dependent parameters in symplectic integration schemes [S1]. The distinction between Type-1 (implicit surface) and Type-2 (target point) connections allows for flexible handling of different boundary conditions in participating media [S1].

## Sources
[S1] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
