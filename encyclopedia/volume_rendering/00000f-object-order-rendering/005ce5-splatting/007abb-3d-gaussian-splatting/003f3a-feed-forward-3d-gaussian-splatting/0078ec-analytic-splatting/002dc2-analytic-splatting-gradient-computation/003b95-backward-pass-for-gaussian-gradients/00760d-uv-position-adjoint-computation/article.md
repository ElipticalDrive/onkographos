# UV Position Adjoint Computation

Also called: Gradient of splat position, Position gradient via filter derivative

## Overview
This method computes the gradient of a scalar loss $\mathcal{L}$ with respect to the splat position $u_i$ by reverse-mode differentiation through the filter-weighted lookup, avoiding analytical filter gradients [S1, unofficial]. It backpropagates pixel errors through the splatting operation by relying on the AD engine to handle the filter's spatial derivative $\frac{\partial F}{\partial u_i}$ [S1, unofficial].

## How it works
**Inputs:**
- Pixel gradient tensor $\delta I$, where $\delta I[p] = \frac{\partial \mathcal{L}}{\partial I[p]}$ [S1, unofficial].
- Splat radiance $L_i$ [S1, unofficial].
- Per-sample normalization factor $s$ [S1, unofficial].
- Splat position $u_i$ [S1, unofficial].
- Reconstruction filter function $F(u_i, p)$ [S1, unofficial].
- Filter support pixels $p$ [S1, unofficial].

**Outputs:**
- Position adjoint $\frac{\partial \mathcal{L}}{\partial u_i}$ [S1, unofficial].

**Data Structures:**
- The computation operates within a local AD scope [S1, unofficial]. No global state is materialized [S1, unofficial]. The adjoint tensor $\delta I$ is accessed via gather operations [S1, unofficial].

**Steps:**
1. Enable gradient tracking on $u_i$ within a local AD scope [S1, unofficial].
2. For each pixel $p$ in the filter's support, compute the filter weight $w = F(u_i, p)$ [S1, unofficial].
3. Backpropagate through the filter-weighted lookup: the AD engine gathers $\delta I[p]$ for all $p$ in the support, multiplies by $L_i$ and $s$, and computes $\frac{\partial \mathcal{L}}{\partial u_i}$ via the chain rule through $F$ [S1, unofficial].

**Formula:**
The theoretical gradient is defined as [S1, unofficial]:
$$
\frac{\partial \mathcal{L}}{\partial u_i} = \sum_p \frac{\partial \mathcal{L}}{\partial I[p]} \cdot L_i \cdot s \cdot \frac{\partial F(u_i, p)}{\partial u_i}
$$
Where:
- $\frac{\partial \mathcal{L}}{\partial I[p]}$ is the pixel gradient [S1, unofficial].
- $L_i$ is the splat radiance [S1, unofficial].
- $s$ is the per-sample normalization factor [S1, unofficial].
- $\frac{\partial F(u_i, p)}{\partial u_i}$ is the spatial derivative of the reconstruction filter [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_uv_position_adjoint(u_i, L_i, s, delta_I, filter_func, filter_deriv, support_pixels):
    grad_u_i = zeros_like(u_i)
    for p in support_pixels:
        # Accumulate gradient contribution from each pixel in the filter support
        grad_u_i += delta_I[p] * L_i * s * filter_deriv(u_i, p)
    return grad_u_i
```
*Note: In practice, `filter_deriv` is computed automatically by symbolic AD engines via reverse-mode differentiation, avoiding explicit analytical derivatives [S1, unofficial].*

**Parameters:**
- $s$: Per-sample normalization factor in the splatting operation [S1, unofficial].
- Filter $F$: Reconstruction filter mapping position and pixel coordinates to weights [S1, unofficial].

**Edge Cases:**
- The sum runs only over pixels $p$ in the filter's support [S1, unofficial].
- The inverse of the accumulated Jacobian $J_{0 \rightarrow j}^{\text{ray}}$ can be singular, which may affect upstream gradient computation [S1, unofficial].

## Subtopics

### [Explicit Camera-Space Position Gradient for Gaussian Splatting](24444-explicit-camera-space-position-gradient-for-gaussian-splatti.md)
This method computes the explicit gradient of the Gaussian splatting energy $E$ with respect to the 3D camera-space position $\mathbf{p} = (X, Y, Z)^\top$ of a Gaussian center $\boldsymbol{\mu}$. It solves the problem of backpropagating loss gradients through the differentiable rendering pipeline for 3D Gaussian Splatting, specifically addressing the degeneracy issues present in 2D Gaussian Splatting (2DGS) where gradients are confined to a fixed plane. Unlike standard 2DGS, this method proves that the gradient $\nabla_p E$ is not confined to any fixed plane, ensuring non-degenerate optimization for 3D scenes. It builds on [UV Position Adjoint Computation](23394-uv-position-adjoint-computation.md) by providing the closed-form analytical derivatives required to update the 3D position parameters directly.

## Operating characteristics
- **Time Complexity:** Proportional to the number of pixels in the filter support. Computed once per vertex in ResLRB, and at every vertex during Pass 2 in LRB-3-pass [S1, unofficial].
- **Memory Complexity:** Constant memory. The computation executes inside the symbolic loop without materializing additional global state [S1, unofficial].
- **Strengths:** Avoids analytical filter gradients; implemented on top of symbolic AD engines such as DrJit [S1, unofficial].
- **Limitations:** Relies on the AD engine's efficiency; may be slower than analytical derivatives if the filter is complex [G].

## Background
This method is part of the Constant-Memory Differentiable Light Tracing framework, implemented in Mitsuba 3 using DrJit [S1, unofficial]. It is used in Gaussian Splatting variants (ResLRB, LRB-3-pass) to compute position gradients for training [S1, unofficial].

## Sources
[S1] Constant-Memory Differentiable Light Tracing, https://arxiv.org/abs/2609.32920, fetched 2026-10-29 (unofficial)
