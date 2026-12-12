# Differentiable Advection Gradients

Also called: Differentiable SL Advection Gradients

## Overview
Differentiable Advection Gradients compute the backward pass for semi-Lagrangian (SL) advection operators in differentiable fluid reconstruction [S1]. They solve the problem of computing gradients of the advected field with respect to both the input scalar field (density) and the velocity field, enabling end-to-end optimization via automatic differentiation [S1].

## How it works
**Inputs:**
- $\rho_t$: Input scalar field (density) on a 3D grid [S1].
- $u_t$: Input velocity field on a 3D grid [S1].
- $\nabla \rho_{t+1}^A$: Gradient of the loss with respect to the advected output $A(\rho_t, u_t)$ [S1].

**Outputs:**
- $\nabla \rho_t^A$: Gradient with respect to the input density [S1].
- $\nabla u_t^A$: Gradient with respect to the input velocity [S1].

**Data Structures:**
- Grids are stored as dense 3D arrays [S1].
- Interpolation uses trilinear weights $w_i$ associated with the 8 neighboring grid cells for each particle trace [G].

**Algorithm Steps:**

1. **Forward Trace:** For each output voxel $(d, i, j)$ in the domain, trace the particle backward using $u_t$ to find the continuous source position $p$ in the $\rho_t$ grid [S1]. Store $p$ and the 8 trilinear interpolation weights $w_i$ [G].
2. **Compute $\nabla \rho_t^A$:** Scatter $\nabla \rho_{t+1}^A$ back to the 8 neighboring grid cells of $p$, scaled by $w_i$ [S1]. This implements $\partial A(s, u)/\partial s$, where gradients are scattered to the grid positions used for interpolation in the forward step, multiplied by interpolation weights [S1].
3. **Compute $\nabla u_t^A$:** Compute the spatial gradient $\nabla \rho_t$ at the source positions [G]. Advect $\nabla \rho_t$ using $u_t$ to obtain $A(\nabla \rho_t, u_t)$ [S1]. Multiply component-wise with $\nabla \rho_{t+1}^A$ [S1]. This implements $\partial A(s, u)/\partial u = A(\nabla s, u)$, where gradients are multiplied component-wise with the advected spatial gradients of the scalar grid $s$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def differentiable_sl_advection_backward(rho_t, u_t, grad_out, grid_shape):
    D, H, W = grid_shape
    grad_rho = np.zeros_like(rho_t)
    grad_u = np.zeros_like(u_t)
    
    # 1. Forward trace: compute source positions and trilinear weights
    source_pos = np.zeros((D, H, W, 3))
    weights = np.zeros((D, H, W, 8))
    for d in range(D):
        for i in range(H):
            for j in range(W):
                # Backward trace: p = (j, i, d) - u_t[d, i, j, :]
                p = np.array([j, i, d]) - u_t[d, i, j, :]
                source_pos[d, i, j] = p
                # Trilinear weights for 8 neighbors [G]
                fx, fy, fz = p - np.floor(p)
                weights[d, i, j] = [
                    (1-fx)*(1-fy)*(1-fz), fx*(1-fy)*(1-fz),
                    (1-fx)*fy*(1-fz), fx*fy*(1-fz),
                    (1-fx)*(1-fy)*fz, fx*(1-fy)*fz,
                    (1-fx)*fy*fz, fx*fy*fz
                ]
                
    # 2. Backward pass for scalar field rho_t
    for d in range(D):
        for i in range(H):
            for j in range(W):
                p = source_pos[d, i, j]
                w = weights[d, i, j]
                g = grad_out[d, i, j]
                # Scatter gradient to 8 neighboring grid cells scaled by weights [S1]
                for idx in range(8):
                    nx = int(np.floor(p[0])) + ((idx >> 0) & 1)
                    ny = int(np.floor(p[1])) + ((idx >> 1) & 1)
                    nz = int(np.floor(p[2])) + ((idx >> 2) & 1)
                    # Clamp to boundaries [S1]
                    nx = max(0, min(nx, W - 1))
                    ny = max(0, min(ny, H - 1))
                    nz = max(0, min(nz, D - 1))
                    grad_rho[d, nz, ny, nx] += w[idx] * g
                    
    # 3. Backward pass for velocity field u_t
    # Compute spatial gradient of rho_t using central differences [G]
    def compute_gradient(field):
        gx = np.zeros_like(field)
        gy = np.zeros_like(field)
        gz = np.zeros_like(field)
        gx[:, 1:-1, 1:-1] = (field[:, 1:-1, 2:] - field[:, 1:-1, :-2]) / 2.0
        gy[:, 1:-1, 1:-1] = (field[:, 2:, 1:-1] - field[:, :-2, 1:-1]) / 2.0
        gz[1:-1, :, 1:-1] = (field[2:, :, 1:-1] - field[:-2, :, 1:-1]) / 2.0
        return np.stack([gx, gy, gz], axis=-1)
        
    grad_rho_spatial = compute_gradient(rho_t)
    
    # Advect grad_rho_spatial using u_t [S1]
    advected_grad_rho = np.zeros_like(grad_rho_spatial)
    for d in range(D):
        for i in range(H):
            for j in range(W):
                p = source_pos[d, i, j]
                w = weights[d, i, j]
                for idx in range(8):
                    nx = int(np.floor(p[0])) + ((idx >> 0) & 1)
                    ny = int(np.floor(p[1])) + ((idx >> 1) & 1)
                    nz = int(np.floor(p[2])) + ((idx >> 2) & 1)
                    nx = max(0, min(nx, W - 1))
                    ny = max(0, min(ny, H - 1))
                    nz = max(0, min(nz, D - 1))
                    advected_grad_rho[d, i, j] += w[idx] * grad_rho_spatial[d, nz, ny, nx]
                    
    # Component-wise multiplication: grad_u = A(grad_rho_spatial, u_t) * grad_out [S1]
    grad_u = advected_grad_rho * grad_out
    return grad_rho, grad_u
```

**Edge Cases and Pitfalls:**
- **Boundary Handling:** Open boundaries are used for both density and velocity [S1]. Velocities at the boundaries are not constrained [S1]. Look-ups that fall outside of the volume are clamped to the boundary values, and their gradients are accumulated at the boundaries accordingly [S1].
- **Precision:** The scattering operation must handle overlapping contributions from multiple output voxels tracing to the same source voxel correctly via additive accumulation [G].

## Subtopics

### [Physical Prior / Transport Losses](20694-physical-prior-transport-losses.md)
Enforces temporal coherence and physical plausibility in fluid reconstruction by minimizing the discrepancy between predicted and observed states using a differentiable transport operator. Unlike standard temporal smoothing, this method explicitly incorporates the Navier-Stokes equations as a physical prior, ensuring that the reconstructed velocity and density fields adhere to incompressible fluid dynamics. It builds on [Differentiable Advection Gradients](20606-differentiable-advection-gradients.md) by providing the gradient signal necessary to update velocity fields from sparse or noisy observations.

### [Symplectic Integration for Derivative Tracing](23226-symplectic-integration-for-derivative-tracing.md)
Computes the Jacobians $\frac{\partial \mathbf{x}_{s^}}{\partial \mathbf{v}_0}$ and $\frac{\partial \mathbf{v}_{s^}}{\partial \mathbf{v}_0}$ required for the gradient of the loss function in Type-1 direct connections. It sets itself apart by using a symplectic integrator to propagate both the ray state and its sensitivity to the initial velocity, ensuring numerical stability and energy conservation during the optimization of initial conditions.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Efficient implementation via custom CUDA kernels; compatible with standard automatic differentiation frameworks when wrapped as a custom operation [S1].
- **Limitations:** Open boundaries are used, meaning velocities at boundaries are unconstrained and out-of-bounds lookups are clamped, which may require careful handling in specific scenes [S1].

## Background
The method is implemented as a custom TensorFlow CUDA operation to handle the non-differentiable nature of grid lookups in semi-Lagrangian advection [S1]. It enables the optimization of both density and velocity fields in differentiable fluid simulations by providing explicit gradients for the advection step [S1].

## Sources
[S1] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
