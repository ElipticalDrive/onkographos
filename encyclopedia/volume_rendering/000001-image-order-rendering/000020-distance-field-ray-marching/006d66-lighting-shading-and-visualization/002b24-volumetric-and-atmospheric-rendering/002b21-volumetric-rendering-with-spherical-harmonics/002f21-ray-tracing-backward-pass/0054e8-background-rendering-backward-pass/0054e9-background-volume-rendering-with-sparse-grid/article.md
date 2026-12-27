# Background Volume Rendering with Sparse Grid
## Overview
Background Volume Rendering with Sparse Grid is a technique for rendering unbounded or distant background elements (e.g., sky, distant geometry) using a separate sparse grid structure distinct from the foreground scene representation [S1, unofficial]. It allows for efficient rendering of background content by treating it as a separate volumetric field accessed via ray traversal, enabling different resolution and sampling strategies for background versus foreground [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origins and directions, background sparse grid data (`grid.background_data`), background grid links (`grid.background_links`), optional gradient output (`grad_output`), and optimization parameters (`opt.stop_thresh`, `sparsity_loss`) [S1, unofficial].
*   **Outputs:** Rendered RGB color and transmittance for the background contribution; gradients for background density/color (`grad_background_out`) and mask/visibility (`mask_background_out`) if in backward mode [S1, unofficial].

**Data Structures:**
*   **PackedGridOutputGrads:** A structure containing:
    *   `grad_background_out`: Gradient for background density/color data.
    *   `mask_background_out`: Gradient for background mask/visibility data [S1, unofficial].
*   **Background Grid:** Accessed via `grid.background_links` and `grid.background_data`, distinct from foreground grids [S1, unofficial].

**Algorithm Steps:**

1.  **Ray Initialization and Bounds:** For each ray, determine the spatial bounds of the intersection with the background grid using `ray_find_bounds_bg` [S1, unofficial].
2.  **Transmittance Check (Skip Condition):** If the logarithmic transmittance `log_transmit` is less than `-25.0`, skip the ray entirely to save computation, assuming negligible contribution [S1, unofficial].
3.  **Forward Pass (`render_background_forward`):** Iterate through ray samples within the background bounds [S1, unofficial].
    *   **Accumulation:** Accumulate color and transmittance [S1, unofficial]. The color contribution is computed as `total_color += max(color, 0.0) * weight` [S1, unofficial]. Note: The source snippet uses `grad_output[i]` in the forward accumulation formula, which is a variable name reuse for the weight/transmission factor [S1, unofficial].
    *   **Transmittance Update:** Update `log_transmit` based on density and step size [S1, unofficial].
    *   **Termination:** If the transmittance drops below a threshold, terminate the ray: `if exp(log_transmit) < opt.stop_thresh, break` [S1, unofficial].
    *   **Sparsity Regularization (Optional):** If `sparsity_loss > 0.0`, add a regularization term to the density gradient `curr_grad_sigma` [S1, unofficial]. Two variants are mentioned:
        *   Cauchy version (from SNeRG): `curr_grad_sigma += sparsity_loss * (4 * sigma / (1 + 2 * (sigma * sigma)))` [S1, unofficial].
        *   Alphs version (from PlenOctrees): `curr_grad_sigma += sparsity_loss * exp(-pcnt) * ray.world_step` [S1, unofficial].
4.  **Gradient Computation (Backward Pass):**
    *   **Sigma Gradient:** Compute the gradient for density (`curr_grad_sigma`) using the chain rule involving accumulated color, transmittance, and step size: `curr_grad_sigma = ray.world_step * (invr_last - invr_mid) * (total_color * exp(log_transmit) - accum)` [S1, unofficial]. Where `invr_last` and `invr_mid` are inverse ray positions, and `accum` is the accumulated transmittance/color term [S1, unofficial].
    *   **Gradient Normalization (if `grad_out_is_rgb`):** If the gradient output is RGB, normalize the residual: `norm_factor = 2.0 / (3 * N_rays)` and `grad_out[i] = resid * norm_factor` [S1, unofficial]. Otherwise, copy `grad_output` directly [S1, unofficial].
    *   **Propagate Gradients:** Update `PackedGridOutputGrads` using `trilerp_backward_bg_one` [S1, unofficial]. This function updates `grad_background_out` and optionally `mask_background_out` based on `curr_grad_sigma` (or `curr_grad_color` for color gradients) [S1, unofficial].

**Parameters:**
*   `sparsity_loss`: Scalar weight for sparsity regularization [S1, unofficial]. Typical values are $> 0.0$ to encourage transparency in background regions [S1, unofficial].
*   `stop_thresh`: Transmittance threshold for early ray termination [S1, unofficial]. Expressed as a value for `log_transmit` in the check $\exp(\log\_transmit) < opt.stop\_thresh$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_find_bounds_bg(ray, grid):
    """Standard AABB intersection for background grid [G]."""
    # Returns (t_min, t_max) or None if no intersection
    # Implementation depends on grid coordinate system; assumes axis-aligned bounds
    return (0.0, 1000.0)  # Placeholder bounds for demonstration [G]

def trilerp_backward_bg_one(grid, ray, grad_sigma, grad_color, grads):
    """Standard trilinear interpolation backward pass for sparse grid gradient scatter [G]."""
    pos = ray.position
    # Scatter gradient to 8 neighboring grid vertices
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                corner = pos + [dx, dy, dz]
                weight = math.prod([abs(corner[i] - pos[i]) for i in range(3)])
                grads.grad_background_out[corner] += grad_sigma * weight
                if grad_color is not None:
                    grads.mask_background_out[corner] += grad_color * weight

def render_background_forward(ray, grid, opt):
    """Forward pass for background volume rendering."""
    bounds = ray_find_bounds_bg(ray, grid)
    if bounds is None:
        return 0.0, 0.0, 0.0

    total_color = 0.0
    log_transmit = 0.0
    accum = 0.0
    curr_grad_sigma = 0.0

    for sample in ray.march(bounds):
        sigma, color = grid.sample_background(sample.position)
        color = max(color, 0.0)
        
        step = ray.world_step
        weight = math.exp(log_transmit) * (1.0 - math.exp(-sigma * step))
        total_color += color * weight
        log_transmit += -sigma * step
        
        if math.exp(log_transmit) < opt.stop_thresh:
            break
            
        if opt.sparsity_loss > 0.0:
            # Cauchy version from SNeRG
            curr_grad_sigma += opt.sparsity_loss * (4.0 * sigma / (1.0 + 2.0 * (sigma * sigma)))
            # Alphs version from PlenOctrees: curr_grad_sigma += opt.sparsity_loss * math.exp(-pcnt) * step

    return total_color, math.exp(log_transmit), curr_grad_sigma

def render_background_backward(ray, grid, grad_output, opt, grad_out_is_rgb=False):
    """Backward pass for background volume rendering."""
    if ray.log_transmit < -25.0:
        return PackedGridOutputGrads()

    if grad_out_is_rgb:
        N_rays = len(ray.origins)
        norm_factor = 2.0 / (3.0 * N_rays)
        grad_output = grad_output * norm_factor

    curr_grad_sigma = ray.world_step * (ray.invr_last - ray.invr_mid) * (ray.total_color * math.exp(ray.log_transmit) - ray.accum)
    
    grads = PackedGridOutputGrads()
    trilerp_backward_bg_one(grid, ray, curr_grad_sigma, grad_output, grads)
    return grads

class PackedGridOutputGrads:
    def __init__(self):
        self.grad_background_out = None
        self.mask_background_out = None
```

**Edge Cases and Pitfalls:**
*   **Low Transmittance Rays:** Rays with `log_transmit < -25.0` are skipped [S1, unofficial]. This assumes negligible contribution but may miss subtle background details in very transparent regions [S1, unofficial].
*   **Variable Name Reuse:** The source snippet uses `grad_output` in the forward accumulation formula, which is likely a misnomer for weight/transmission [S1, unofficial]. Implementers should use standard volume rendering accumulation `weight * color` [S1, unofficial].
*   **Sparsity Regularization:** The choice between Cauchy and Alphs versions depends on the specific background representation (SNeRG vs. PlenOctrees) [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of ray samples within the background grid bounds [S1, unofficial]. Early termination based on `stop_thresh` reduces average case complexity [S1, unofficial]. Skipping rays with `log_transmit < -25.0` further optimizes performance [S1, unofficial].
*   **Memory Complexity:** Proportional to the size of the background sparse grid (`grid.background_data`, `grid.background_links`) [S1, unofficial]. Separate from foreground grid memory [S1, unofficial].
*   **Strengths:** Efficient rendering of unbounded backgrounds; separate resolution/sampling for background vs. foreground; early termination and ray skipping optimize performance [S1, unofficial].
*   **Limitations:** Requires separate grid management; sparsity regularization parameters need tuning; low transmittance ray skipping may lose detail [S1, unofficial].
*   **When to Use:** When rendering scenes with significant distant or unbounded background elements that benefit from sparse representation [S1, unofficial].

## Background
This method is part of the JNeRF project, an unofficial implementation of NeRF using the Jittor framework [S1, unofficial]. It extends standard volume rendering by introducing a separate sparse grid for background elements, allowing for more flexible and efficient handling of large-scale scenes [S1, unofficial].

## Sources
[S1] Jittor/JNeRF, https://github.com/Jittor/JNeRF, fetched 2026-10-27 (unofficial)
