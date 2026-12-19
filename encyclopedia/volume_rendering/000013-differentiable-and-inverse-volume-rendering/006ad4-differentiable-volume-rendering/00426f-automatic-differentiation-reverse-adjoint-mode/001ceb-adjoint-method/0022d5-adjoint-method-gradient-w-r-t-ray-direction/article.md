# Adjoint Method > Gradient w.r.t Ray Direction

Also called: Gradient of Projection Weight w.r.t Ray Direction, xrt_ad_n (Geometry Gradient w.r.t Ray Direction)

## Overview
This method computes the gradient of the projection weight $P$ with respect to the ray direction $\mathbf{n}$, i.e., $\partial P / \partial n_{idx}$ [S1, unofficial]. It accounts for the implicit dependence of the ray entry point $p_a$ on $\mathbf{n}$ [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Ray direction gradient buffer `ray_n.grad`, entry point gradient buffer `p_a.grad`, and a factor `fac_t` representing the implicit dependence of $p_a$ on $\mathbf{n}$ [S1, unofficial].
- Output: Updated `ray_n.grad` containing the total gradient of the projection weight with respect to the ray direction [S1, unofficial].

**Data Structures:**
- `ray_n.grad`: Gradient buffer for the ray direction, size $L$ [S1, unofficial].
- `p_a.grad`: Gradient buffer for the entry point $p_a$, size $L$ [S1, unofficial].
- `fac_t`: Factor accounting for the implicit dependence of $p_a$ on $\mathbf{n}$, size $L$ or scalar [S1, unofficial].
- `buffer`: Temporary accumulation buffer of size $L$ [S1, unofficial].

**Steps:**
1. Compute the total gradient by adding the direct gradient component to the implicit dependence term: `ray_n.grad[idx] + fac_t * p_a.grad[idx]` [S1, unofficial].

**Formula:**
The total gradient is computed as:
$$ \frac{\partial P}{\partial n_{idx}} = \text{ray\_n.grad}[idx] + \text{fac\_t} \cdot \text{p\_a.grad}[idx] $$
Where:
- `ray_n.grad[idx]` is the direct gradient component for ray `idx` [S1, unofficial].
- `fac_t` is the factor accounting for the implicit dependence of the entry point $p_a$ on $\mathbf{n}$ [S1, unofficial].
- `p_a.grad[idx]` is the gradient of the loss with respect to the entry point $p_a$ [S1, unofficial].

**Parameters:**
- `fac_t`: Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gradient_wrt_ray_direction(ray_n_grad, p_a_grad, fac_t, idx):
    """
    Computes the total gradient of the projection weight w.r.t. ray direction.
    
    Args:
        ray_n_grad: Current gradient of the projection w.r.t. ray direction (L, D).
        p_a_grad: Gradient of the projection w.r.t. entry point (L, D).
        fac_t: Factor accounting for implicit dependence of entry point on direction (L,) or scalar.
        idx: Index of the ray.
        
    Returns:
        Updated ray_n_grad[idx].
    """
    # Get the gradient of the entry point for the current ray
    pa_grad = p_a_grad[idx]
    
    # Compute the contribution from the implicit dependence of the entry point on the direction
    implicit_grad = fac_t * pa_grad
    
    # Add this contribution to the existing direct gradient
    ray_n_grad[idx] = ray_n_grad[idx] + implicit_grad
    
    return ray_n_grad[idx]
```

## Subtopics

### [Gradient w.r.t. Initial Velocity](23227-gradient-w-r-t-initial-velocity.md)
This method computes the total derivative of the ray position $\mathbf{x}_{s^*}$ with respect to the initial velocity $\mathbf{v}_0$ during differentiable ray tracing in participating media. It extends the adjoint gradient computation by propagating velocity-dependent Jacobians through symplectic integration, distinguishing between Type-1 connections constrained by an implicit surface and Type-2 connections constrained by a target point. It is chosen when velocity-dependent geometric dependencies must be differentiated through symplectic integrators.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] HaouchatY/differentiable_xrt, https://github.com/HaouchatY/differentiable_xrt, fetched 2026-10-27 (unofficial)
