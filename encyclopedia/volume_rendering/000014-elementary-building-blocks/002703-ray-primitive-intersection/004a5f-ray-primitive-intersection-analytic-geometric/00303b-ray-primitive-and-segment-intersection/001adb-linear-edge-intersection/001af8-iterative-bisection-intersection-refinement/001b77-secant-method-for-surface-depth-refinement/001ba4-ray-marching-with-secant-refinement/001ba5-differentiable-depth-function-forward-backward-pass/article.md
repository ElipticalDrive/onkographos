# Differentiable Depth Function Forward/Backward Pass

Also called: DepthFunction.backward, DepthFunction.forward

## Overview
This method implements a custom PyTorch `Autograd.Function` that wraps the ray marching process to enable gradient flow from the predicted depth values back to the neural decoder parameters and latent codes [S1, unofficial].

## How it works
**Inputs:**
- `ray0`: Ray origins, shape $(N, 3)$.
- `ray_direction`: Ray directions, shape $(N, 3)$.
- `decoder`: Neural network evaluating occupancy logits.
- `c`: Latent code tensor, shape $(N, D)$ or broadcastable.
- `n_steps`: Coarse sampling steps.
- `n_secant_steps`: Secant refinement steps.
- `tau`: Temperature or threshold parameter.
- `depth_range`: Tuple $(d_{min}, d_{max})$ defining the sampling interval.
- `method`: String specifying the marching strategy.
- `check_cube_intersection`: Boolean flag for boundary checks.
- `max_points`: Maximum number of points to store.
- `grad_output`: Upstream gradient w.r.t. the forward output, shape $(N)$.

**Outputs:**
- `d_pred`: Predicted depth values, shape $(N)$.
- `p_pred`: Predicted point coordinates along the rays, shape $(N, 3)$.

**Data Structures:**
- Standard floating-point tensors are used [G].

**Steps:**

1.  **Forward Pass:**
    1.  Call `perform_ray_marching` with the inputs to compute initial depth predictions $d_{pred}$, point coordinates $p_{pred}$, a hit `mask`, and a non-occupied `mask_0_not_occupied` [S1, unofficial].
    2.  Set invalid depths to infinity: $d_{pred}[mask==0] = \infty$ [S1, unofficial].
    3.  Set invalid depths to zero: $d_{pred}[mask\_0\_not\_occupied==0] = 0$ [S1, unofficial].
    4.  Save `ray0`, `ray_direction`, `d_pred`, `p_pred`, `c`, `mask`, and `grad_output` for the backward pass [S1, unofficial].
    5.  Return $d_{pred}$ and $p_{pred}$.

2.  **Backward Pass:**
    1.  Retrieve saved tensors and the `decoder` [S1, unofficial].
    2.  Enable gradient computation for $p_{pred}$ [S1, unofficial].
    3.  Evaluate the decoder at the predicted points $p_{pred}$ to get occupancy logits:
        $$ f_p = \text{decoder}(p_{pred}, c, \text{only\_occupancy}=\text{True}) $$
        [S1, unofficial].
    4.  Compute the gradient of $f_p$ with respect to $p_{pred}$:
        $$ \text{grad\_p} = \frac{\partial f_p}{\partial p_{pred}} $$
        [S1, unofficial].
    5.  Compute the dot product of this gradient with the ray direction vector:
        $$ \text{grad\_p\_dot\_v} = \sum_{dim} (\text{grad\_p} \cdot \text{ray\_direction}) $$
        [S1, unofficial].
    6.  Clamp small gradients to prevent division by zero: let $\epsilon = 10^{-3}$ [S1, unofficial]:
        $$ \text{grad\_p\_dot\_v}[|\text{grad\_p\_dot\_v}| < \epsilon] = \epsilon $$
        Set gradients for invalid masks to 1:
        $$ \text{grad\_p\_dot\_v}[mask == 0] = 1 $$
        [S1, unofficial].
    7.  Compute the output gradients w.r.t. the depth prediction:
        $$ \text{grad\_outputs} = - \frac{\text{grad\_output}}{\text{grad\_p\_dot\_v}} \cdot mask $$
        [S1, unofficial].
    8.  Compute the gradient w.r.t. the latent code $c$:
        $$ \text{grad\_c} = \frac{\partial f_p}{\partial c} $$
        using $\text{grad\_outputs}$ as the upstream gradient [S1, unofficial].
    9.  Compute the gradient w.r.t. the decoder parameters $\phi$:
        $$ \text{grad\_\phi} = \frac{\partial f_p}{\partial \phi} $$
        using $\text{grad\_outputs}$ as the upstream gradient [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def perform_ray_marching(ray0, ray_direction, decoder, c, n_steps, n_secant_steps, tau, depth_range, method, check_cube_intersection, max_points):
    # Implementation details are in the parent article [Parent](1042-ray-marching-with-secant-refinement.md).
    return d_pred, p_pred, mask, mask_0_not_occupied

class DepthFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ray0, ray_direction, decoder, c, n_steps, n_secant_steps, tau, depth_range, method, check_cube_intersection, max_points, grad_output):
        d_pred, p_pred, mask, mask_0_not_occupied = perform_ray_marching(
            ray0, ray_direction, decoder, c, n_steps, n_secant_steps, tau, depth_range, method, check_cube_intersection, max_points
        )
        d_pred[mask == 0] = float('inf')
        d_pred[mask_0_not_occupied == 0] = 0.0
        ctx.save_for_backward(ray0, ray_direction, d_pred, p_pred, c)
        ctx.mask = mask
        ctx.grad_output = grad_output
        ctx.decoder = decoder
        return d_pred, p_pred

    @staticmethod
    def backward(ctx, grad_d_pred, grad_p_pred):
        ray0, ray_direction, d_pred, p_pred, c = ctx.saved_tensors
        mask = ctx.mask
        grad_output = ctx.grad_output
        decoder = ctx.decoder

        p_pred.requires_grad = True
        f_p = decoder(p_pred, c, only_occupancy=True)
        grad_p = torch.autograd.grad(f_p, p_pred, grad_outputs=torch.ones_like(f_p), create_graph=True)[0]
        grad_p_dot_v = torch.sum(grad_p * ray_direction, dim=1)

        epsilon = 1e-3
        mask_small = grad_p_dot_v.abs() < epsilon
        grad_p_dot_v[mask_small] = epsilon
        grad_p_dot_v[mask == 0] = 1.0

        grad_outputs = - (grad_output / grad_p_dot_v) * mask.float()

        grad_c = torch.autograd.grad(f_p, c, grad_outputs=grad_outputs, retain_graph=True)[0]
        grad_phi = torch.autograd.grad(f_p, list(decoder.parameters()), grad_outputs=grad_outputs, retain_graph=True)

        return (None, None, None, grad_c, None, None, None, None, None, None, None, None)
```

**Parameters:**
- $\epsilon$: Gradient clamping threshold, typically $10^{-3}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- Division by zero in the backward pass if the gradient along the ray direction is zero. Mitigated by clamping with $\epsilon$ [S1, unofficial].
- Invalid depths (background) must be handled separately to prevent gradient leakage into background pixels. Masks are used to zero out or set gradients to 1 for these cases [S1, unofficial].

## Subtopics

### [DepthPredictor](4097-depthpredictor.md)
The `DepthPredictor` is a PyTorch `nn.Module` that implements a depth prediction pipeline by integrating a distribution sampler with conversion functions.

### [Monocular Depth Predictor with Distribution Sampling](3879-monocular-depth-predictor-with-distribution-sampling.md)
A neural network module that predicts a depth distribution for each ray from image features by discretizing the depth range into buckets, predicting a probability density function (PDF) and intra-bucket offsets, and sampling from this distribution to determine depth values.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Enables end-to-end training of neural implicit representations with depth supervision [G].
- **Limitations:** Relies on the assumption that the occupancy function is differentiable [G]. Clamping gradients may introduce bias [G]. Performance depends on the efficiency of the underlying ray marching procedure [G].

## Background
This method is part of a differentiable volumetric rendering pipeline designed to compute gradients through the ray marching process to optimize neural decoder parameters and latent codes [G].

## Sources
[S1] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
