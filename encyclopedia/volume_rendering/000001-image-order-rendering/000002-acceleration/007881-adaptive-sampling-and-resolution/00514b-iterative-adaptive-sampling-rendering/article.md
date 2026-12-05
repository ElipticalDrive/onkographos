# Iterative Adaptive Sampling Rendering


## Overview
Iterative Adaptive Sampling Rendering is an image-order volume rendering technique that accelerates ray marching by processing rays in dynamic batches and terminating rays that have accumulated sufficient opacity [G]. Unlike fixed-step marching, it adapts the number of samples per ray based on the ratio of alive rays to total rays, ensuring computational resources are concentrated on rays that are still interacting with the volume [S1, unofficial]. It is distinct from [Resolution Adaptation](3063-resolution-adaptation.md) because it maintains a fixed spatial resolution while varying the temporal sampling density along the ray depth [G].

## How it works
**Inputs:**
- Ray origins and directions.
- A density/rgb function `rgb_sigma_fn` that queries the volume [S1, unofficial].
- `max_samples`: Maximum total samples per ray [S1, unofficial].
- `alpha_thre`: Threshold to filter insignificant samples [S1, unofficial].
- `early_stop_eps`: Epsilon for opacity threshold to stop early, default $10^{-4}$ [S1, unofficial].
- `cone_angle`: Parameter determining minimum samples per step [S1, unofficial].

**Outputs:**
- Final RGB image tensor.
- Accumulated depth and opacity tensors [S1, unofficial].

**Data Structures:**
- `opacity`: Tensor of shape `(num_rays)`, initialized to 0 [S1, unofficial].
- `depth`: Tensor of shape `(num_rays)`, initialized to 0 [S1, unofficial].
- `rgb`: Tensor of shape `(num_rays, 3)`, initialized to 0 [S1, unofficial].
- `ray_mask`: Boolean tensor of shape `(num_rays)`, initialized to `True`, indicates rays that are not yet fully opaque [S1, unofficial].
- `RayIntervals`: A structure containing `vals` (edge positions), `is_left`/`is_right` (edge types), and optional `packed_info` or `ray_indices` for flattened batched data [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def iterative_adaptive_sampling_rendering(ray_origins, ray_directions, rgb_sigma_fn, 
                                          max_samples, alpha_thre=0.0, 
                                          early_stop_eps=1e-4, cone_angle=0.0):
    num_rays = ray_origins.shape[0]
    opacity = torch.zeros(num_rays)
    depth = torch.zeros(num_rays)
    rgb = torch.zeros(num_rays, 3)
    ray_mask = torch.ones(num_rays, dtype=torch.bool)
    iter_samples = 0

    min_samples = 1 if cone_angle == 0 else 4

    while iter_samples < max_samples:
        n_alive = ray_mask.sum().item()
        if n_alive == 0:
            break

        n_samples = max(min(num_rays // n_alive, 64), min_samples)

        intervals = traverse_grids(ray_origins[ray_mask], ray_directions[ray_mask], n_samples)

        t_starts = intervals.is_left
        t_ends = intervals.is_right

        rgbs, sigmas = rgb_sigma_fn(t_starts, t_ends)

        prefix_trans = 1.0 - opacity[ray_mask]
        # [G] Standard volume rendering: alpha = 1 - exp(-sigma * dt), weight = alpha * prefix_trans
        dt = t_ends - t_starts
        alphas = 1.0 - torch.exp(-sigmas * dt)
        weights = alphas * prefix_trans.unsqueeze(1)

        if alpha_thre > 0:
            valid = alphas >= alpha_thre
            rgbs = rgbs[valid]
            sigmas = sigmas[valid]
            weights = weights[valid]
            t_starts = t_starts[valid]
            t_ends = t_ends[valid]

        # [G] Standard accumulation along rays
        opacity[ray_mask] += weights.sum(dim=1)
        rgb[ray_mask] += (weights.unsqueeze(1) * rgbs).sum(dim=1)
        depth[ray_mask] += (weights.unsqueeze(1) * (t_starts + t_ends) / 2).sum(dim=1)

        ray_mask[ray_mask] = opacity[ray_mask] < (1.0 - early_stop_eps)

        iter_samples += n_samples

    return rgb, depth, opacity
```

**Parameters:**
- `max_samples`: Controls the upper bound of sampling [S1, unofficial].
- `early_stop_eps`: Default $10^{-4}$ [S1, unofficial].
- `alpha_thre`: Threshold for sample filtering [S1, unofficial].

**Edge Cases:**
- If `n_alive` becomes 0 before `max_samples`, the loop terminates early [S1, unofficial].
- If `cone_angle` is 0, the minimum sampling rate is reduced to 1 to handle degenerate or thin structures [S1, unofficial].

## Subtopics

### [Uniforms::Iteration](19913-uniforms-iteration.md)
A utility for synchronizing shader uniforms (resolution, step counts) with the iteration count, distinct from the core sampling logic.

## Operating characteristics
- **Time Complexity:** Proportional to the number of alive rays times the batch size, adapting to keep the workload balanced, typically capping at 64 samples per ray per iteration [S1, unofficial].
- **Memory Complexity:** Linear with respect to the number of rays for the accumulation tensors (`opacity`, `depth`, `rgb`) [G].
- **Strengths:** Efficiently skips empty space by terminating rays early, adapts to varying density by adjusting batch sizes [S1, unofficial].
- **Limitations:** Requires multiple passes over the ray data, performance depends heavily on the efficiency of `traverse_grids` [G].
- **When to use:** High-density volumes where many rays terminate early [G].
- **When not to use:** Very sparse volumes where most rays traverse the entire depth, as the overhead of managing alive rays may outweigh benefits [G].

## Background
Represents a practical implementation of iterative adaptive sampling for neural radiance fields and voxel-based volumes, focusing on GPU-efficient batched processing [G].

## Sources
[S1] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
