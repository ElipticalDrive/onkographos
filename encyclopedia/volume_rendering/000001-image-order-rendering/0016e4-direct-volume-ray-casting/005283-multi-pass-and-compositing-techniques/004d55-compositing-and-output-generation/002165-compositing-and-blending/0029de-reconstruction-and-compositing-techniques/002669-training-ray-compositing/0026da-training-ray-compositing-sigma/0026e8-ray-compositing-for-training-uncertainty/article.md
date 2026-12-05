# Ray Compositing for Training (Uncertainty)


## Overview
This method composites rays for training neural radiance fields by computing gradients for volume density ($\sigma$), RGB colors, ambient light, and a scalar uncertainty value per pixel [S1, unofficial]. It distinguishes itself from standard training compositing by explicitly propagating uncertainty estimates through the ray-marching process, allowing the model to learn confidence metrics alongside appearance [S1, unofficial]. It builds on [Training Ray Compositing (Sigma)](3868-training-ray-compositing-sigma.md) by extending the backward pass to handle uncertainty gradients.

## How it works
**Inputs:**
- `sigmas`: Tensor of shape $[N, K]$, volume density at $K$ samples along $N$ rays.
- `rgbs`: Tensor of shape $[N, K, 3]$, RGB color at $K$ samples.
- `ambient`: Tensor of shape $[N, K, 3]$, ambient light contribution.
- `uncertainty`: Tensor of shape $[N, K]$, per-sample uncertainty estimates (often denoted as $\beta$).
- `depths`: Tensor of shape $[N, K]$, distances of samples from the camera.
- `deltas`: Tensor of shape $[N, K-1]$, distances between adjacent samples.
- `T_thresh`: Float, threshold for transmittance culling (default $10^{-4}$) [S1, unofficial].

**Outputs:**
- `comp_rgb`: Composite RGB image $[N, 3]$.
- `comp_uncertainty`: Composite uncertainty image $[N]$.
- `comp_depth`: Composite depth image $[N]$.
- `comp_alpha`: Composite alpha image $[N]$.

**Data Structures:**
- Tensors are assumed to be contiguous in memory. If not, they must be made contiguous before kernel invocation [S1, unofficial].
- Intermediate storage: `uncertainty_sum` tensor of shape $[N]$ to accumulate weighted uncertainty [S1, unofficial].

**Algorithm:**

1.  **Forward Pass:**
    1.  Ensure `uncertainty` tensor is contiguous.
    2.  Allocate `uncertainty_sum` tensor of size $N$ initialized to zero.
    3.  Invoke the CUDA kernel `_backend.composite_rays_train_uncertainty_forward`. This kernel performs the standard volume rendering integration for RGB and depth while simultaneously accumulating the uncertainty.
        -   For each ray $i$, compute transmittance $T_k = \exp(-\sum_{j=0}^{k-1} \sigma_{i,j} \delta_{i,j})$.
        -   Compute weight $w_{i,k} = T_k (1 - \exp(-\sigma_{i,k} \delta_{i,k}))$.
        -   Composite RGB: $C_i = \sum_{k} w_{i,k} c_{i,k}$.
        -   Composite Uncertainty: $U_i = \sum_{k} w_{i,k} \beta_{i,k}$. This is stored in `uncertainty_sum` [S1, unofficial].
        -   Composite Depth: $D_i = \sum_{k} w_{i,k} d_{i,k}$.
        -   Composite Alpha: $\alpha_i = \sum_{k} w_{i,k}$.
    4.  Save tensors (`sigmas`, `rgbs`, `uncertainty`, `depths`, `deltas`, `T_thresh`) for the backward pass.

2.  **Backward Pass:**
    1.  Ensure `grad_uncertainty_sum` (gradient of the loss w.r.t. `comp_uncertainty`) is contiguous.
    2.  Initialize `grad_uncertainty` tensor of shape $[N, K]$ with zeros.
    3.  Invoke the CUDA kernel `_backend.composite_rays_train_uncertainty_backward`.
        -   This kernel computes gradients for $\sigma$, RGB, ambient, and uncertainty.
        -   The gradient for uncertainty $\beta_{i,k}$ is derived from the chain rule through the weighted sum $U_i$. Specifically, $\frac{\partial L}{\partial \beta_{i,k}} = \frac{\partial L}{\partial U_i} \cdot w_{i,k}$ [S1, unofficial].
        -   Gradients for $\sigma$ and RGB are computed similarly to standard training compositing, accounting for the dependency of weights $w_{i,k}$ on $\sigma$.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def composite_rays_train_uncertainty_forward(sigmas, rgbs, ambient, uncertainty, depths, deltas, T_thresh):
    """
    Forward pass for ray compositing with uncertainty.
    """
    # Ensure contiguity as per source requirements [S1, unofficial]
    if not uncertainty.is_contiguous():
        uncertainty = uncertainty.contiguous()
    
    N, K = sigmas.shape
    uncertainty_sum = torch.zeros(N, device=sigmas.device)
    
    # Call backend kernel [S1, unofficial]
    # The kernel handles the integration loop and accumulation
    comp_rgb, comp_depth, comp_alpha, uncertainty_sum = _backend.composite_rays_train_uncertainty_forward(
        sigmas, rgbs, ambient, uncertainty, depths, deltas, T_thresh
    )
    
    return comp_rgb, comp_depth, comp_alpha, uncertainty_sum

def composite_rays_train_uncertainty_backward(grad_output_rgb, grad_output_depth, grad_output_alpha, grad_output_uncertainty, saved_tensors):
    """
    Backward pass for ray compositing with uncertainty.
    """
    sigmas, rgbs, ambient, uncertainty, depths, deltas, T_thresh = saved_tensors
    
    # Ensure contiguity [S1, unofficial]
    if not grad_output_uncertainty.is_contiguous():
        grad_output_uncertainty = grad_output_uncertainty.contiguous()
        
    N, K = sigmas.shape
    grad_uncertainty = torch.zeros_like(uncertainty)
    
    # Call backend kernel [S1, unofficial]
    grad_sigmas, grad_rgbs, grad_ambient, grad_uncertainty = _backend.composite_rays_train_uncertainty_backward(
        grad_output_rgb, grad_output_depth, grad_output_alpha, grad_output_uncertainty,
        sigmas, rgbs, ambient, uncertainty, depths, deltas, T_thresh
    )
    
    return grad_sigmas, grad_rgbs, grad_ambient, grad_uncertainty
```

**Parameters:**
- `T_thresh`: Float, default $10^{-4}$. Used to cull rays with low transmittance to save computation [S1, unofficial].

**Edge Cases:**
- Non-contiguous tensors: The method explicitly requires uncertainty tensors to be contiguous before kernel launch [S1, unofficial].
- Precision: Standard floating-point precision issues in exponential calculations for transmittance may occur; ensure stable implementation in the backend kernel.

## Subtopics

### [Uncertainty Rendering](14231-uncertainty-rendering.md)
Uncertainty Rendering computes a scalar uncertainty value per pixel by weighting per-sample uncertainty estimates (`betas`) along a ray with transmittance weights.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of rays $N$ and samples $K$, $O(NK)$. The uncertainty accumulation adds negligible overhead to the standard volume rendering pass.
- **Memory Complexity:** $O(NK)$ for input tensors and $O(N)$ for the `uncertainty_sum` accumulator.
- **Performance:** Performance is comparable to standard training compositing, with minor overhead from the additional uncertainty accumulation and gradient computation.
- **Strengths:** Enables learning of uncertainty metrics, which can be used for downstream tasks like filtering or adaptive sampling.
- **Limitations:** Requires explicit uncertainty estimates ($\beta$) as input; does not generate them internally.

## Background
This method is part of the ER-NeRF framework, which extends NeRF with audio and visual cues for talking head synthesis [S1, unofficial]. The uncertainty compositing technique allows the model to quantify its confidence in rendered pixels, potentially aiding in robust training and evaluation.

## Sources
[S1] Fictionarry/ER-NeRF, https://github.com/Fictionarry/ER-NeRF, fetched 2026-10-26 (unofficial)
