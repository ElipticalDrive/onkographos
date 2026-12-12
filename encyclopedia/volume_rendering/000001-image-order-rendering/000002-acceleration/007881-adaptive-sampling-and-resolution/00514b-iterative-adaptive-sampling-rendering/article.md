# Iterative Adaptive Sampling Rendering


## Overview
Iterative Adaptive Sampling Rendering is an image-order volume rendering method that accelerates ray marching by processing rays in chunks and dynamically adjusting the number of samples per ray based on remaining opacity budget [S1, unofficial]. Unlike fixed-step marching, it stops sampling a ray early if it becomes sufficiently opaque, and reduces sample counts for rays that have already accumulated significant color, thereby concentrating queries on transparent or complex regions [S1, unofficial]. It builds on [Adaptive Sampling and Resolution](1412-adaptive-sampling-and-resolution.md) by implementing a control loop that modulates step size via sample count limits rather than spatial resolution changes.

## How it works
**Inputs:**
*   Ray origins and directions (batched).
*   Volume representation (implicit function `rgb_sigma_fn` and occupancy grid traversal logic `traverse_grids`).
*   `max_samples`: Maximum total samples allowed per ray [S1, unofficial].
*   `alpha_thre`: Threshold for filtering high-opacity samples [S1, unofficial].
*   `early_stop_eps`: Epsilon for early termination based on accumulated opacity [S1, unofficial].
*   `cone_angle`: Parameter determining minimum sample count [S1, unofficial].

**Outputs:**
*   Rendered RGB image.
*   Accumulated opacity and depth buffers.

**Data Structures:**
*   `opacity`, `depth`, `rgb`: Tensors of shape $(N, 3)$ or $(N, 1)$ initialized to zeros, where $N$ is the number of rays [S1, unofficial].
*   `ray_mask`: Boolean tensor of shape $(N,)$ initialized to `True`, tracking rays that are not yet fully opaque [S1, unofficial].
*   `RayIntervals`: Contains `vals` (edge positions), `is_left`, `is_right`, and optional `packed_info` or `ray_indices` for flattened batched interval data [S1, unofficial].

**Algorithm:**

1.  **Initialization:**
    *   Set `opacity`, `depth`, `rgb` to zero tensors.
    *   Set `ray_mask` to all `True`.
    *   Set `iter_samples = 0`.
    *   Determine `min_samples`: if `cone_angle == 0`, `min_samples = 1`; else `min_samples = 4` [S1, unofficial].

2.  **Iterative Loop:**
    While `iter_samples < max_samples`:
    *   Identify `n_alive` rays where `ray_mask` is `True`. If `n_alive == 0`, break [S1, unofficial].
    *   Calculate `n_samples` for this iteration:
        $$ n_{samples} = \max(\min(\lfloor \frac{N_{rays}}{n_{alive}} \rfloor, 64), \text{min\_samples}) $$
        where $N_{rays}$ is the total number of rays [S1, unofficial].
    *   Call `traverse_grids` to obtain `RayIntervals` for the `n_alive` rays, limiting the number of intervals to `n_samples` per ray [S1, unofficial].
    *   Extract `t_starts` and `t_ends` from `intervals.is_left` and `intervals.is_right` respectively [S1, unofficial].
    *   Query the volume function `rgb_sigma_fn` at sample points within these intervals to get RGB colors and densities ($\sigma$) [S1, unofficial].
    *   Compute transmittance weights and alphas using the standard volume rendering equation with prefix transmittance $T_{prefix} = 1 - \text{opacity}$:
        $$ \alpha_i = 1 - \exp(-\sigma_i \cdot \Delta t_i) $$
        $$ w_i = T_{prefix} \cdot \alpha_i \cdot \exp\left(-\sum_{j<i} \sigma_j \Delta t_j\right) $$
        (Implementation detail: `render_weight_from_density` handles this accumulation) [S1, unofficial].
    *   **Filtering:** If `alpha_thre > 0`, discard samples where $\alpha_i \ge \text{alpha\_thre}$ to avoid numerical instability or over-sampling opaque regions [S1, unofficial].
    *   **Accumulation:** Update `rgb`, `opacity`, and `depth` buffers using `accumulate_along_rays_` with the computed weights and sample values [S1, unofficial].
    *   Update `ray_mask`: Set to `False` for rays where accumulated opacity $\ge 1 - \text{early\_stop\_eps}$ [S1, unofficial].
    *   Increment `iter_samples` by `n_samples` [S1, unofficial].

**Parameters:**
*   `max_samples`: Controls the upper bound of computational cost. Typical values depend on scene complexity [S1, unofficial].
*   `early_stop_eps`: Default $10^{-4}$ [S1, unofficial].
*   `alpha_thre`: Threshold for sample filtering. Not given in the sources.

**Edge Cases:**
*   If `n_alive` becomes 0 before `max_samples` is reached, the loop terminates early [S1, unofficial].
*   Precision issues in transmittance calculation are mitigated by the `alpha_thre` filter [S1, unofficial].

## Subtopics

### [Uniforms::Iteration](19913-uniforms-iteration.md)
Updates shader uniforms (resolution, step counts) based on iteration count. Chose when dynamic parameter updates are needed outside the core ray marching loop.

## Operating characteristics
*   **Time Complexity:** Proportional to the total number of samples taken, which is bounded by $N_{rays} \times \text{max\_samples}$ but typically significantly lower due to early stopping and adaptive reduction [S1, unofficial].
*   **Memory Complexity:** $O(N_{rays})$ for buffers and $O(N_{rays} \times \text{max\_samples})$ for interval storage during traversal [S1, unofficial].
*   **Strengths:** Efficiently handles scenes with large transparent regions by skipping unnecessary samples; adapts to varying density complexity [S1, unofficial].
*   **Limitations:** Performance depends heavily on the efficiency of `traverse_grids`; may produce noisy results if `max_samples` is too low for complex geometries [S1, unofficial].
*   **When to use:** Real-time or interactive volume rendering where visual fidelity can be traded for speed, and scenes have significant empty space [S1, unofficial].

## Background
This method is implemented in the `taylor-nerf` repository, specifically in the `render_image_with_occgrid_test` function [S1, unofficial]. It represents a practical implementation of iterative adaptive sampling for neural volume rendering, leveraging occupancy grids for efficient ray traversal [S1, unofficial].

## Sources
[S1] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
