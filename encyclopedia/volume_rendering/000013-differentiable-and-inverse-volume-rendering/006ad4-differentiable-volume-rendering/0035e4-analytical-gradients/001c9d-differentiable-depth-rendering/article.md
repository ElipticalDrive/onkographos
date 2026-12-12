# Differentiable Depth Rendering

Also called: Differentiable Depth Rendering via Implicit Function Theorem, IFT-based gradients, Differentiable Depth via Implicit Function Theorem (IFT) Surrogate, IFT Surrogate, IFT-based differentiable rendering, surrogate gradient for depth

## Overview
Differentiable Depth Rendering computes exact gradients of rendered depth values with respect to implicit function parameters by applying the Implicit Function Theorem (IFT) [S2, unofficial]. It solves the problem of backpropagating through discrete surface intersection algorithms such as bisection or sphere tracing, which are non-differentiable due to discrete branching and termination logic [S2, unofficial]. Unlike sibling methods that backpropagate through the entire tracing loop or approximate gradients by ignoring high-order terms, this method uses a surrogate expression for the backward pass that yields exact derivatives while allowing the forward pass to remain robust and non-differentiable [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   Ray origins $\mathbf{o}$ and directions $\mathbf{d}$ for each pixel [S2, unofficial].
    *   Implicit function $f(\mathbf{x}; \boldsymbol{\theta})$ parameterized by $\boldsymbol{\theta}$, returning scalar field values [S2, unofficial].
    *   Forward depth estimate $t_{\text{det}}$ obtained via a robust, non-differentiable solver (e.g., bisection) [S2, unofficial].
*   **Outputs:**
    *   Differentiable depth tensor $t_{\text{surr}}$ compatible with automatic differentiation frameworks [S2, unofficial].

**Data Structures:**
*   **Hit Mask:** Boolean array indicating pixels where a surface intersection was found [S2, unofficial].
*   **Detached Depth:** Tensor $t_{\text{det}}$ containing forward pass depth values, detached from the computational graph to prevent gradient flow through the solver [S2, unofficial].
*   **Surface Points:** 3D coordinates $\mathbf{p}^* = \mathbf{o} + t_{\text{det}} \mathbf{d}$ at the intersection [S2, unofficial].

**Parameters:**
*   `grad_clamp`: Minimum absolute value for the directional derivative $\nabla_{\mathbf{x}} f \cdot \mathbf{d}$ to prevent division by zero for grazing rays. Default value is $10^{-6}$ [S2, unofficial].
*   `dtype`: Floating-point precision. `float64` is recommended for numerical stability during gradient computation [S2, unofficial].

**Steps:**
1.  **Forward Pass (Non-Differentiable):** Use a robust solver (e.g., NumPy-based bisection) to find the root $t$ such that $f(\mathbf{o} + t\mathbf{d}; \boldsymbol{\theta}) = 0$ [S2, unofficial]. Store the result as $t_{\text{det}}$, detached from the autograd graph [S2, unofficial]. Compute surface points $\mathbf{p}^* = \mathbf{o} + t_{\text{det}} \mathbf{d}$ [S2, unofficial].
2.  **Extract hit indices and corresponding $t$ values:** `hit_idx = torch.where(hit_mask)` and `t_hit = t_detached[hit_idx]` [S2, unofficial].
3.  **Compute surface points for hit pixels:** `p_star = origins[hit_idx] + t_hit[:, None] * directions[hit_idx]` [S2, unofficial].
4.  **Convert to tensor with `requires_grad=True`:** `p_star = p_star.detach().requires_grad_(True)` [S2, unofficial].
5.  **Evaluate implicit function and compute spatial gradient:** `f_vals = f(p_star)` and `(grad_x,) = torch.autograd.grad(f_vals.sum(), p_star, create_graph=True)` [S2, unofficial].
6.  **Compute directional derivative:** `dot = (grad_x * directions[hit_idx]).sum(dim=-1)` [S2, unofficial].
7.  **Clamp directional derivative to avoid division by zero:** `dot_clamped = torch.where(torch.abs(dot) < grad_clamp, torch.where(dot >= 0, torch.full_like(dot, grad_clamp), torch.full_like(dot, -grad_clamp)), dot)` [S2, unofficial].
8.  **Compute IFT surrogate depth:** `t_surr = t_det - f_vals / dot_clamped` [S2, unofficial].
9.  **Scatter surrogate depth:** Scatter `t_surr` into the full depth tensor at hit indices [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def differentiable_depth_rendering(
    origins: torch.Tensor,
    directions: torch.Tensor,
    implicit_func,
    t_detached: torch.Tensor,
    hit_mask: torch.Tensor,
    grad_clamp: float = 1e-6
) -> torch.Tensor:
    """
    Compute differentiable depth using IFT surrogate.
    
    Args:
        origins: (H, W, 3) ray origins.
        directions: (H, W, 3) ray directions.
        implicit_func: Callable f(p) -> values.
        t_detached: (H, W) forward depth, detached from graph.
        hit_mask: (H, W) boolean mask of hit pixels.
        grad_clamp: Clamping value for directional derivative.
        
    Returns:
        t_surr: (H, W) differentiable depth tensor.
    """
    # Initialize output tensor
    t_surr = torch.zeros_like(t_detached)
    
    # Extract hit indices
    hit_idx = torch.where(hit_mask)
    if len(hit_idx[0]) == 0:
        return t_surr
        
    # Extract t values and ray data for hit pixels
    t_hit = t_detached[hit_idx]
    o_hit = origins[hit_idx]
    d_hit = directions[hit_idx]
    
    # Compute surface points
    p_star = o_hit + t_hit[:, None] * d_hit
    
    # Convert to tensor with requires_grad=True
    p_star = p_star.detach().requires_grad_(True)
    
    # Evaluate implicit function
    f_vals = implicit_func(p_star)
    
    # Compute spatial gradient via autograd
    (grad_x,) = torch.autograd.grad(f_vals.sum(), p_star, create_graph=True)
    
    # Compute directional derivative
    dot = (grad_x * d_hit).sum(dim=-1)
    
    # Clamp directional derivative
    dot_clamped = torch.where(
        torch.abs(dot) < grad_clamp,
        torch.where(dot >= 0, torch.full_like(dot, grad_clamp), torch.full_like(dot, -grad_clamp)),
        dot
    )
    
    # Compute IFT surrogate
    t_surr_hit = t_hit - f_vals / dot_clamped
    
    # Scatter back
    t_surr[hit_idx] = t_surr_hit
    
    return t_surr
```

**Edge Cases and Pitfalls:**
*   **Grazing Rays:** When the ray direction is nearly perpendicular to the surface normal, $\nabla_{\mathbf{x}} f \cdot \mathbf{d} \approx 0$, leading to numerical instability [S2, unofficial].
*   **Non-Hit Pixels:** The method only applies to pixels where a surface intersection was found [S2, unofficial].
*   **Implicit Function Evaluation:** The implicit function must be differentiable with respect to its spatial input $\mathbf{x}$ [S2, unofficial].

## Subtopics

### [Depth from Ray Distance](5665-depth-from-ray-distance.md)
Converts scalar ray distance to camera-space depth. Sets itself apart by providing a direct geometric projection rather than computing statistical moments or threshold crossings. Choose when interpreting differentiable volume rendering outputs for standard depth maps and RGB-D sensors.

### [Approximated Gradient Back-Propagation](5666-approximated-gradient-back-propagation.md)
Approximates gradients by ignoring high-order terms to reduce memory usage. Sets itself apart by operating on implicit surface representations with approximate gradients instead of exact IFT derivatives. Choose when memory is constrained and approximate gradients suffice for optimization.

## Operating characteristics
*   Provides exact gradients without differentiating through the bisection algorithm, enabling robust forward tracing [S2, unofficial].
*   Strengths: Exact gradients, robust forward pass, simple implementation via surrogate [S2, unofficial].
*   Limitations: Requires differentiable implicit function, sensitive to grazing rays [S2, unofficial].
*   When to use: When exact gradients are needed for optimization with implicit surfaces [S2, unofficial].
*   When not to use: Not given in the sources.

## Background
The method is implemented in the `isoray` library, specifically in `isoray/torch/render.py` [S2, unofficial]. It leverages the Implicit Function Theorem to compute exact depth gradients with respect to implicit function parameters, avoiding the need to differentiate through the bisection trace [S2, unofficial]. This approach allows for robust forward tracing without differentiable bisection [S2, unofficial].

## Sources
[S1] DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing, https://doi.org/10.1109/cvpr42600.2020.00209, fetched 2026-10-26
[S2] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
