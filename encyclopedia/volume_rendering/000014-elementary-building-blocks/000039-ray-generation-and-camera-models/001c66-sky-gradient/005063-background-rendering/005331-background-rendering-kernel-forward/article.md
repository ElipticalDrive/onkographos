# Background Rendering Kernel (Forward)
## Overview
A CUDA kernel that renders the background color for rays that have transmitted through the volume [S1, unofficial]. It composites the background environment onto the accumulated volume color for rays that have not been fully occluded [G].
## How it works
**Inputs and Outputs:**
- `grid`: Background environment data structure.
- `ray_origins`, `ray_directions`: Per-ray origin and direction vectors.
- `options`: Rendering configuration parameters.
- `log_transmit`: Per-ray logarithmic transmission values.
- `output`: Buffer for the resulting background color.
- `num_rays`: Total number of rays processed by the kernel.

**Data Structures:**
- `log_transmit`: Array of floats, indexed by `ray_id`. Stores the natural logarithm of the accumulated transmission along the ray through the volume.

**Steps:**
1. **Initialize Ray Specification**: Extract ray origins and directions from the input buffers for the current thread's `ray_id`.
2. **Find Background Bounds**: Compute the intersection interval of the ray with the background environment bounds using the slab method.
3. **Check Occlusion**: If `log_transmit[ray_id] < -25.0`, the ray is considered highly occluded and the thread returns early, skipping background rendering.
4. **Render Background Forward**: Composite the background layers onto the output buffer using the ray specification, transmission value, and configuration options.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_background_kernel_forward(grid, ray_origins, ray_directions, options, log_transmit, output, num_rays):
    ray_id = threadIdx.x + blockIdx.x * blockDim.x
    if ray_id >= num_rays:
        return

    origin = ray_origins[ray_id]
    direction = ray_directions[ray_id]

    # Step 2: Find background bounds (slab method)
    t_min, t_max = compute_ray_box_bounds(origin, direction, grid.bg_min, grid.bg_max)
    if t_min is None:
        return

    # Step 3: Check occlusion
    if log_transmit[ray_id] < -25.0:
        return

    # Step 4: Render background forward
    # Sources do not provide the internal compositing logic for render_background_forward.
    # It accumulates color from background layers and adds an ambient term based on transmission.
    composite_background_layers(origin, direction, options, log_transmit[ray_id], output, ray_id)

def compute_ray_box_bounds(origin, direction, box_min, box_max):
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if abs(direction[i]) < 1e-8:
            if origin[i] < box_min[i] or origin[i] > box_max[i]:
                return None
            t_min_i = -float('inf')
            t_max_i = float('inf')
        else:
            t_min_i = (box_min[i] - origin[i]) / direction[i]
            t_max_i = (box_max[i] - origin[i]) / direction[i]
            if t_min_i > t_max_i:
                t_min_i, t_max_i = t_max_i, t_min_i
        t_min = max(t_min, t_min_i)
        t_max = min(t_max, t_max_i)
        if t_min > t_max:
            return None
    return t_min, t_max
```

**Parameters:**
- `log_transmit` threshold: `-25.0`. Rays with transmission less than $e^{-25}$ are skipped.

**Edge Cases and Pitfalls:**
- **High Occlusion**: Rays with very low transmission (log value < -25) are skipped to save computation.
- **Degenerate Directions**: Rays with zero direction components are handled by the slab method; if the origin lies outside the box along that axis, the ray misses the bounds entirely.
- **Precision**: Division by near-zero direction components is guarded by a small epsilon threshold to prevent numerical instability.

## Subtopics

### [Background Rendering via Concentric Spheres](15340-background-rendering-via-concentric-spheres.md)
This method renders the background environment for rays that have transmitted through the volume by sampling a layered spherical map. It differs from standard equirectangular sampling by using concentric spheres to distribute samples, which helps mitigate aliasing and provides a structured traversal of the background layers. It serves as the final compositing stage in the background rendering kernel, accumulating color from the background layers and adding a constant ambient term based on remaining transmission.

### Background Rendering Kernel (Backward)
Computes gradients for the forward background rendering pass [S2, unofficial]. It begins by computing `ray_id` and performing an early exit if `log_transmit[ray_id] < -25.0` [S2, unofficial]. It constructs the ray specification and computes background bounds via `ray_find_bounds_bg(ray_spec, grid, opt, ray_id)` [S2, unofficial]. It computes the gradient output: if `grad_out_is_rgb`, `grad_out[i] = (color_cache[ray_id * 3 + i] - grad_output[ray_id * 3 + i]) * (2.f / (3 * Q))`; otherwise it copies `grad_output` [S2, unofficial]. Finally, it calls the backward background compositing routine `render_background_backward(grid, grad_out, ray_spec, opt, log_transmit[ray_id], accum[ray_id], sparsity_loss, grads)` [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S2] OSHMOS/IPRF, https://github.com/OSHMOS/IPRF, fetched 2026-10-27 (unofficial)
