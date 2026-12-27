# Ray Compositing for Training (Uncertainty)


## Overview
This method composites rays for training neural radiance fields by computing gradients for volume density ($\sigma$), RGB colors, ambient light, and a scalar uncertainty value per pixel [S1, unofficial]. It builds on [Training Ray Compositing (Sigma)](3868-training-ray-compositing-sigma.md) by extending the backward pass to handle uncertainty gradients [S1, unofficial].

## How it works
**Inputs:**
- `sigmas`: Tensor of shape $[N, K]$, volume density at $K$ samples along $N$ rays.
- `rgbs`: Tensor of shape $[N, K, 3]$, RGB color at $K$ samples.
- `ambient`: Tensor of shape $[N, K, 3]$, ambient light contribution.
- `uncertainty`: Tensor of shape $[N, K]$, per-sample uncertainty estimates ($\beta$).
- `depths`: Tensor of shape $[N, K]$, distances of samples from the camera.
- `deltas`: Tensor of shape $[N, K-1]$, distances between adjacent samples.
- `T_thresh`: Float, threshold for transmittance culling (default $10^{-4}$) [S1, unofficial].

**Outputs:**
- `comp_rgb`: Composite RGB image $[N, 3]$.
- `comp_uncertainty`: Composite uncertainty image $[N]$.
- `comp_depth`: Composite depth image $[N]$.
- `comp_alpha`: Composite alpha image $[N]$.

**Data Structures:**
- `uncertainty_sum`: Tensor of shape $[N]$ for intermediate accumulation [S1, unofficial].
- Tensors must be contiguous in memory before kernel invocation [S1, unofficial].

**Algorithm:**

1.  **Forward Pass:**
    1.  Ensure `uncertainty` tensor is contiguous [S1, unofficial].
    2.  Allocate `uncertainty_sum` tensor of size $N$ initialized to zero [S1, unofficial].
    3.  For each ray $i$, compute transmittance $T_k = \exp(-\sum_{j=0}^{k-1} \sigma_{i,j} \delta_{i,j})$ and weight $w_{i,k} = T_k (1 - \exp(-\sigma_{i,k} \delta_{i,k}))$ [G].
    4.  Accumulate $C_i = \sum_k w_{i,k} c_{i,k}$, $D_i = \sum_k w_{i,k} d_{i,k}$, $\alpha_i = \sum_k w_{i,k}$, and $U_i = \sum_k w_{i,k} \beta_{i,k}$ [G].
    5.  Store $U_i$ in `uncertainty_sum` [S1, unofficial].
    6.  Save tensors (`sigmas`, `rgbs`, `uncertainty`, `depths`, `deltas`, `T_thresh`) for the backward pass [S1, unofficial].

2.  **Backward Pass:**
    1.  Ensure `grad_uncertainty_sum` (gradient of the loss w.r.t. `comp_uncertainty`) is contiguous [S1, unofficial].
    2.  Initialize `grad_uncertainty` tensor of shape $[N, K]$ with zeros [S1, unofficial].
    3.  Compute gradients for $\sigma$, RGB, ambient, and uncertainty using the chain rule through the weighted sum [G].
    4.  The gradient for uncertainty is $\frac{\partial L}{\partial \beta_{i,k}} = \frac{\partial L}{\partial U_i} \cdot w_{i,k}$ [G].
    5.  Gradients for $\sigma$ and RGB account for the dependency of weights $w_{i,k}$ on $\sigma$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

def composite_rays_train_uncertainty_forward(sigmas, rgbs, ambient, uncertainty, depths, deltas, T_thresh):
    N, K = sigmas.shape
    comp_rgb = torch.zeros(N, 3, device=sigmas.device)
    comp_depth = torch.zeros(N, device=sigmas.device)
    comp_alpha = torch.zeros(N, device=sigmas.device)
    uncertainty_sum = torch.zeros(N, device=sigmas.device)
    
    # Ensure contiguity as per source requirements [S1, unofficial]
    if not uncertainty.is_contiguous():
        uncertainty = uncertainty.contiguous()
        
    for i in range(N):
        T = 1.0
        r_rgb = [0.0, 0.0, 0.0]
        r_depth = 0.0
        r_alpha = 0.0
        r_uncertainty = 0.0
        
        for k in range(K):
            if T < T_thresh:
                break
            delta = deltas[i, k] if k < K - 1 else deltas[i, K - 2]
            alpha_k = 1.0 - math.exp(-sigmas[i, k] * delta)
            w = T * alpha_k
            r_rgb[0] += w * rgbs[i, k, 0]
            r_rgb[1] += w * rgbs[i, k, 1]
            r_rgb[2] += w * rgbs[i, k, 2]
            r_depth += w * depths[i, k]
            r_alpha += w
            r_uncertainty += w * uncertainty[i, k]
            T *= (1.0 - alpha_k)
            
        comp_rgb[i] = torch.tensor(r_rgb, device=sigmas.device)
        comp_depth[i] = r_depth
        comp_alpha[i] = r_alpha
        uncertainty_sum[i] = r_uncertainty
        
    return comp_rgb, comp_depth, comp_alpha, uncertainty_sum

def composite_rays_train_uncertainty_backward(grad_output_rgb, grad_output_depth, grad_output_alpha, grad_output_uncertainty, saved_tensors):
    sigmas, rgbs, ambient, uncertainty, depths, deltas, T_thresh = saved_tensors
    N, K = sigmas.shape
    
    # Ensure contiguity [S1, unofficial]
    if not grad_output_uncertainty.is_contiguous():
        grad_output_uncertainty = grad_output_uncertainty.contiguous()
        
    grad_sigmas = torch.zeros_like(sigmas)
    grad_rgbs = torch.zeros_like(rgbs)
    grad_ambient = torch.zeros_like(ambient)
    grad_uncertainty = torch.zeros_like(uncertainty)
    
    for i in range(N):
        T = 1.0
        for k in range(K):
            if T < T_thresh:
                break
            delta = deltas[i, k] if k < K - 1 else deltas[i, K - 2]
            alpha_k = 1.0 - math.exp(-sigmas[i, k] * delta)
            w = T * alpha_k
            
            # Gradients for RGB, depth, uncertainty [G]
            grad_rgbs[i, k] = w * grad_output_rgb[i]
            grad_uncertainty[i, k] = w * grad_output_uncertainty[i]
            grad_sigmas[i, k] += delta * T * (1.0 - alpha_k) * (
                (grad_output_rgb[i] * rgbs[i, k]).sum() +
                grad_output_depth[i] * depths[i, k] +
                grad_output_uncertainty[i] * uncertainty[i, k] +
                grad_output_alpha[i]
            )
            T *= (1.0 - alpha_k)
            
    return grad_sigmas, grad_rgbs, grad_ambient, grad_uncertainty
```

**Parameters:**
- `T_thresh`: Float, default $10^{-4}$ [S1, unofficial].

**Edge Cases:**
- Non-contiguous tensors require explicit contiguity enforcement before kernel launch [S1, unofficial].
- Precision: Standard floating-point precision issues in exponential calculations for transmittance may occur [G].

## Subtopics

### [Uncertainty Rendering](14231-uncertainty-rendering.md)
Computes a scalar uncertainty value per pixel by weighting per-sample uncertainty estimates (`betas`) along a ray with transmittance weights. It provides a separate uncertainty channel for downstream processing, distinguishing it from direct opacity modulation that alters the rendered RGB or alpha.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of rays $N$ and samples $K$, $O(NK)$ [G].
- **Memory Complexity:** $O(NK)$ for input tensors and $O(N)$ for the `uncertainty_sum` accumulator [S1, unofficial].
- **Performance:** Comparable to standard training compositing, with minor overhead from the additional uncertainty accumulation and gradient computation [G].
- **Strengths:** Enables learning of uncertainty metrics for downstream tasks like filtering or adaptive sampling [G].
- **Limitations:** Requires explicit uncertainty estimates ($\beta$) as input; does not generate them internally [G].

## Background
This method is part of the ER-NeRF framework, which extends NeRF with audio and visual cues for talking head synthesis [S1, unofficial]. The uncertainty compositing technique allows the model to quantify its confidence in rendered pixels, potentially aiding in robust training and evaluation [S1, unofficial].

## Sources
[S1] Fictionarry/ER-NeRF, https://github.com/Fictionarry/ER-NeRF, fetched 2026-10-26 (unofficial)
