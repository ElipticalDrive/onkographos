# Iterative Adaptive Sampling Rendering
## Overview
Iterative Adaptive Sampling Rendering is an image-order volume rendering method that processes rays in chunks and dynamically adjusts the number of samples per ray based on remaining opacity budget [S1, unofficial]. Unlike fixed-step marching, it stops sampling a ray early if it becomes sufficiently opaque, and reduces sample counts for rays that have already accumulated significant color, thereby concentrating queries on transparent or complex regions [S1, unofficial]. It builds on [Adaptive Sampling and Resolution](1412-adaptive-sampling-and-resolution.md) by implementing a control loop that modulates step size via sample count limits rather than spatial resolution changes [G].

## How it works
**Inputs:**
* Ray origins and directions (batched) [G].
* Volume representation: implicit function `rgb_sigma_fn` and occupancy grid traversal logic `traverse_grids` [S1, unofficial].
* `max_samples`: Maximum total samples per ray [S1, unofficial].
* `alpha_thre`: Threshold for filtering high-opacity samples [S1, unofficial].
* `early_stop_eps`: Epsilon for early termination based on accumulated opacity [S1, unofficial].

**Outputs:**
* Rendered RGB image, accumulated opacity, and depth buffers [S1, unofficial].

**Data Structures:**
* `opacity`, `depth`, `rgb`: Tensors of shape $(N, 1)$ or $(N, 3)$ initialized to zeros, where $N$ is the number of rays [S1, unofficial].
* `ray_mask`: Boolean tensor of shape $(N,)$ initialized to `True`, tracking rays that are not yet fully opaque [S1, unofficial].
* `RayIntervals`: Contains `vals` (edge positions), `is_left`, `is_right`, and optional `packed_info` or `ray_indices` for flattened batched interval data [S1, unofficial].

**Algorithm:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def iterative_adaptive_sampling_rendering(rays, max_samples, alpha_thre, early_stop_eps=1e-4):
    N_rays = rays.shape[0]
    opacity = torch.zeros(N_rays, 1)
    depth = torch.zeros(N_rays, 1)
    rgb = torch.zeros(N_rays, 3)
    ray_mask = torch.ones(N_rays, dtype=bool)
    iter_samples = 0
    min_samples = 1

    while iter_samples < max_samples:
        n_alive = ray_mask.sum().item()
        if n_alive == 0:
            break

        n_samples = max(min(N_rays // n_alive, 64), min_samples)

        # Traverse occupancy grid to get intervals for alive rays
        intervals = traverse_grids(rays[ray_mask], n_samples)

        # Extract interval edges from vals using boolean masks
        t_starts = intervals.vals[intervals.is_left]
        t_ends = intervals.vals[intervals.is_right]

        # Query volume function
        rgbs, sigmas = rgb_sigma_fn(t_starts, t_ends)

        # Compute weights and alphas
        prefix_trans = 1.0 - opacity[ray_mask]
        weights, trans, alphas = render_weight_from_density(sigmas, t_starts, t_ends, prefix_trans)

        # Filter high-opacity samples
        if alpha_thre > 0:
            valid_mask = alphas < alpha_thre
            rgbs = rgbs[valid_mask]
            sigmas = sigmas[valid_mask]
            weights = weights[valid_mask]
            alphas = alphas[valid_mask]
            t_starts = t_starts[valid_mask]
            t_ends = t_ends[valid_mask]
        else:
            valid_mask = torch.ones_like(alphas, dtype=bool)

        # Accumulate results along rays
        accumulate_along_rays(rgb, opacity, depth, rgbs, weights, t_starts, t_ends)

        # Update ray mask for early stopping based on opacity threshold
        ray_mask[ray_mask] = opacity[ray_mask] < 1.0 - early_stop_eps

        iter_samples += n_samples

    return rgb, opacity, depth

def render_weight_from_density(sigmas, t_starts, t_ends, prefix_trans):
    dt = t_ends - t_starts
    alphas = 1.0 - torch.exp(-sigmas * dt)
    trans = prefix_trans * (1.0 - alphas)
    weights = prefix_trans * alphas
    return weights, trans, alphas

def accumulate_along_rays(rgb, opacity, depth, rgbs, weights, t_starts, t_ends):
    rgb += weights.unsqueeze(-1) * rgbs
    opacity += weights
    t_mids = (t_starts + t_ends) / 2.0
    depth += weights.unsqueeze(-1) * t_mids.unsqueeze(-1)

def traverse_grays(rays, n_samples):
    # Standard occupancy grid traversal returning RayIntervals with vals, is_left, is_right
    pass

def rgb_sigma_fn(t_starts, t_ends):
    # Standard implicit function query returning RGB and sigma tensors
    pass
```

**Parameters:**
* `max_samples`: Controls the upper bound of computational cost [S1, unofficial].
* `early_stop_eps`: Default $10^{-4}$ [S1, unofficial].
* `alpha_thre`: Threshold for sample filtering. Not given in the sources.

**Edge Cases:**
* If `n_alive` becomes 0 before `max_samples` is reached, the loop terminates early [S1, unofficial].
* Precision issues in transmittance calculation are mitigated by the `alpha_thre` filter [S1, unofficial].

## Subtopics

### [Uniforms::Iteration](19913-uniforms-iteration.md)
Updates shader uniforms (resolution, step counts) based on iteration count. Chose when dynamic parameter updates are needed outside the core ray marching loop.

## Operating characteristics
Not given in the sources.

## Background
This method represents a practical implementation of iterative adaptive sampling for neural volume rendering, leveraging occupancy grids for efficient ray traversal [S1, unofficial].

## Sources
[S1] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
