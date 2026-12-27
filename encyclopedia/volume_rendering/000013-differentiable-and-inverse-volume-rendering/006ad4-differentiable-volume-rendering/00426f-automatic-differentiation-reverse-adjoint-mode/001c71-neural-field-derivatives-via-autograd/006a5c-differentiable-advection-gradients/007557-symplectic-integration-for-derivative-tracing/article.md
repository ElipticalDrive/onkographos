# Symplectic Integration for Derivative Tracing

Also called: Ray Derivative Propagation, Symplectic Derivative Tracing, Symplectic Integration for Gradient of Loss

## Overview
Symplectic Integration for Derivative Tracing computes the Jacobians $\frac{\partial \mathbf{x}_{s^}}{\partial \mathbf{v}_0}$ and $\frac{\partial \mathbf{v}_{s^}}{\partial \mathbf{v}_0}$ required for the gradient of the loss function in Type-1 direct connections [S1]. It sets itself apart from standard adjoint methods by using a symplectic leapfrog integrator to propagate both the ray state and its sensitivity to the initial velocity simultaneously, which preserves the geometric structure of the Hamiltonian system during optimization [S1].

## How it works
The method computes the derivatives of the ray's position $\mathbf{x}_{s^}$ and velocity $\mathbf{v}_{s^}$ with respect to the initial velocity $\mathbf{v}_0$ at a target geometric distance $s^$ [S1]. These derivatives are necessary to calculate $\frac{d\mathcal{L}}{d\mathbf{v}_0}$ for BFGS optimization of initial ray conditions [S1].

**Inputs:**
- $n(\mathbf{x})$: Refractive index scalar field [S1].
- $\nabla n(\mathbf{x})$: Gradient of the refractive index [S1].
- $H_n(\mathbf{x})$: Hessian of the refractive index [S1].
- $\text{ray}(\mathbf{x}, \mathbf{v})$: Current ray state containing position $\mathbf{x}$ and velocity $\mathbf{v}$ [S1].
- $\frac{\partial \mathbf{x}_{s^}}{\partial \mathbf{v}_0}$: Position Jacobian, initialized to the zero matrix $O_3$ [S1].
- $\frac{\partial \mathbf{v}_{s^}}{\partial \mathbf{v}_0}$: Velocity Jacobian, initialized to the identity matrix $I_3$ [S1].
- $n\text{Steps}$: Number of integration steps [S1].
- $s$: Step size [S1].

**Outputs:**
- $\frac{\partial \mathbf{x}_{s^}}{\partial \mathbf{v}_0}$: Updated position Jacobian [S1].
- $\frac{\partial \mathbf{v}_{s^}}{\partial \mathbf{v}_0}$: Updated velocity Jacobian [S1].

**Formulas:**
The ray position $\mathbf{x}_s$ and velocity $\mathbf{v}_s$ at geometric distance $s$ are defined by Hamilton's equations in integral form [S1]:
$$\mathbf{x}_s = \mathbf{x}_0 + \int_0^s \frac{\mathbf{v}_s}{n(\mathbf{x}_s)} ds, \quad \mathbf{v}_s = \mathbf{v}_0 + \int_0^s \nabla n(\mathbf{x}_s) ds.$$
Differentiating with respect to $\mathbf{v}_0$ yields the propagation equations [S1]:
$$\frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0} = \int_0^s \left( -\frac{1}{n(\mathbf{x}_s)^2} \mathbf{v}_s \nabla n(\mathbf{x}_s) \frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0} + \frac{1}{n(\mathbf{x}_s)} \frac{\partial \mathbf{v}_s}{\partial \mathbf{v}_0} \right) ds,$$
$$\frac{\partial \mathbf{v}_s}{\partial \mathbf{v}_0} = I + \int_0^s H_n(\mathbf{x}_s) \frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0} ds.$$
The derivatives with respect to geometric distance are [S1]:
$$\frac{\partial \mathbf{x}_s}{\partial s} = \frac{\mathbf{v}_s}{n(\mathbf{x}_s)}, \quad \frac{\partial \mathbf{v}_s}{\partial s} = \nabla n(\mathbf{x}_s).$$

**Algorithm:**
The integration follows a symplectic leapfrog scheme [S1]. For each step $i$ from 1 to $n\text{Steps}$:
1. Evaluate the gradient $\nabla n(\mathbf{x})$, Hessian $H_n(\mathbf{x})$, and refractive index $n(\mathbf{x})$ at the current ray position [S1].
2. Update the ray velocity with a half-step: $\mathbf{v} \leftarrow \mathbf{v} + 0.5s \nabla n(\mathbf{x})$ [S1].
3. Update the velocity Jacobian: $\frac{\partial \mathbf{v}_s}{\partial \mathbf{v}_0} \leftarrow \frac{\partial \mathbf{v}_s}{\partial \mathbf{v}_0} + 0.5s H_n(\mathbf{x}) \frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0}$ [S1].
4. Update the ray position with a full step: $\mathbf{x} \leftarrow \mathbf{x} + s \frac{\mathbf{v}}{n(\mathbf{x})}$ [S1].
5. Update the position Jacobian: $\frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0} \leftarrow \frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0} + s \left( -\frac{\mathbf{v} \nabla n(\mathbf{x})}{n(\mathbf{x})^2} \frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0} + \frac{1}{n(\mathbf{x})} \frac{\partial \mathbf{v}_s}{\partial \mathbf{v}_0} \right)$, where $\mathbf{v} \nabla n(\mathbf{x})$ denotes the outer product acting on the Jacobian matrix [S1].
6. Update the ray velocity with a second half-step: $\mathbf{v} \leftarrow \mathbf{v} + 0.5s \nabla n(\mathbf{x})$ [S1].
7. Update the velocity Jacobian again: $\frac{\partial \mathbf{v}_s}{\partial \mathbf{v}_0} \leftarrow \frac{\partial \mathbf{v}_s}{\partial \mathbf{v}_0} + 0.5s H_n(\mathbf{x}) \frac{\partial \mathbf{x}_s}{\partial \mathbf{v}_0}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def symplectic_derivative_tracing(n_func, grad_n_func, hess_n_func, 
                                  ray_x, ray_v, dxdv, dvdv, n_steps, s):
    """
    Computes derivatives of ray state w.r.t initial velocity using symplectic integration.
    
    Args:
        n_func: Callable returning scalar n(x)
        grad_n_func: Callable returning vector grad_n(x)
        hess_n_func: Callable returning matrix H_n(x)
        ray_x: Current ray position vector (3,)
        ray_v: Current ray velocity vector (3,)
        dxdv: Position Jacobian matrix (3, 3), initialized to zeros
        dvdv: Velocity Jacobian matrix (3, 3), initialized to identity
        n_steps: Integer number of steps
        s: Float step size
        
    Returns:
        dxdv: Updated position Jacobian
        dvdv: Updated velocity Jacobian
    """
    def matmul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    
    def outer(v, w):
        return [[v[i] * w[j] for j in range(3)] for i in range(3)]
    
    for _ in range(n_steps):
        g_n = grad_n_func(ray_x)
        h_n = hess_n_func(ray_x)
        n_val = n_func(ray_x)
        
        # Half-step velocity update
        ray_v = [ray_v[i] + 0.5 * s * g_n[i] for i in range(3)]
        
        # Half-step velocity Jacobian update
        dvdv = [[dvdv[i][j] + 0.5 * s * sum(h_n[i][k] * dxdv[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        
        # Full-step position update
        ray_x = [ray_x[i] + s * ray_v[i] / n_val for i in range(3)]
        
        # Position Jacobian update
        v_g_outer = outer(ray_v, g_n)
        term = matmul(v_g_outer, dxdv)
        inv_n2 = 1.0 / (n_val ** 2)
        inv_n = 1.0 / n_val
        dxdv = [[dxdv[i][j] + s * (-term[i][j] * inv_n2 + inv_n * dvdv[i][j]) for j in range(3)] for i in range(3)]
        
        # Second half-step velocity update
        ray_v = [ray_v[i] + 0.5 * s * g_n[i] for i in range(3)]
        
        # Second half-step velocity Jacobian update
        dvdv = [[dvdv[i][j] + 0.5 * s * sum(h_n[i][k] * dxdv[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        
    return dxdv, dvdv
```

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Strengths:** Preserves the geometric structure of the Hamiltonian system during integration [S1].
- **Limitations:** Requires access to the Hessian of the refractive index $H_n(\mathbf{x})$, which may be expensive to compute or approximate [S1].

## Background
The method is described in "Path tracing estimators for refractive radiative transfer" [S1]. It is used to compute gradients for optimizing initial ray velocities to hit specific surface points in refractive media, enabling differentiable rendering techniques that rely on Type-1 direct connections [S1].

## Sources
[S1] Path tracing estimators for refractive radiative transfer, https://doi.org/10.1145/3414685.3417793, fetched 2026-10-29
