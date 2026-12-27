# Combined Sampling (Occupancy Grid + Proposal Network)
Also called: stacked sampling

## Overview
Combined sampling is a two-stage acceleration technique for neural radiance fields that stacks an occupancy grid on top of a proposal network to reduce the number of rays processed and shrink the near-far plane for remaining rays [S1]. It leverages transmittance estimation from both structures to skip empty space more effectively than either method alone [S1]. It differs from [VF-NeRF Rendering Pipeline](3302-vf-nerf-rendering-pipeline.md) by using a learned proposal network for initial density estimation rather than a fixed grid, and from [Coarse-Fine Sampling](8172-coarse-fine-sampling.md) by explicitly combining a sparse spatial index with a neural density prior to prune rays before the final fine sampling stage [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera ray origin $\mathbf{o}$ and direction $\mathbf{d}$; a pre-trained proposal network $N_p$ outputting density or transmittance estimates; a pre-computed occupancy grid $G$ storing binary occupancy values for voxels; near and far clipping planes $t_{min}, t_{max}$ [G].
*   **Outputs:** A set of sample points $\{t_i\}$ along the ray for the final volume rendering stage; a boolean flag indicating if the ray is fully skipped [G].

**Data Structures:**
1.  **Occupancy Grid ($G$):** A 3D hash map or uniform grid mapping voxel coordinates to binary values (occupied/unoccupied) [G].
2.  **Proposal Network ($N_p$):** A lightweight neural network that takes 3D coordinates $\mathbf{x}$ and outputs density or transmittance estimates [S1].

**Numbered Steps:**
1.  **Initial Proposal Sampling:** Sample $N_{prop}$ points uniformly along the ray $[\mathbf{o}, \mathbf{d}]$ within $[t_{min}, t_{max}]$ [G]. Use the proposal network to estimate transmittance and select initial samples [S1].
2.  **Ray Pruning via Occupancy Grid:** Apply the occupancy grid to further filter rays or shrink the near-far bounds for the remaining rays [S1].
3.  **Final Sampling:** Perform final sampling based on the combined transmittance estimates [S1].

**Formulas:**
Not given in the sources.

**Parameters:**
*   $N_{prop}$: Number of proposal samples. Typical values not given in the sources.
*   $N_{fine}$: Number of final samples. Typical values not given in the sources.
*   $\tau_{skip}$: Transmittance threshold for skipping. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point errors in cumulative transmittance calculation may lead to incorrect pruning [G].
*   **Boundaries:** Degenerate rays (origin inside a voxel) require careful handling of grid queries [G].
*   **Empty Space:** The method is most effective in scenes with significant empty space, as the occupancy grid can skip these regions entirely [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def combined_sampling(ray_o, ray_d, t_min, t_max, proposal_network, occupancy_grid, N_prop, N_fine):
    # Step 1: Initial Proposal Sampling
    t_prop = [t_min + i * (t_max - t_min) / (N_prop - 1) for i in range(N_prop)]
    # Evaluate proposal network to estimate transmittance and select initial samples [S1]
    # Standard cumulative transmittance calculation [G]
    sigma_prop = [proposal_network(ray_o + ray_d * t) for t in t_prop]
    delta_t = [t_prop[i+1] - t_prop[i] for i in range(N_prop - 1)]
    delta_t = [0.0] + delta_t
    T_prop = []
    cum_sum = 0.0
    for s, d in zip(sigma_prop, delta_t):
        T_prop.append(math.exp(-cum_sum))
        cum_sum += s * d

    # Step 2: Ray Pruning via Occupancy Grid
    # Query occupancy grid along ray segment to find occupied intervals [G]
    # Standard 3D grid ray traversal determines occupied voxel boundaries [G]
    occupied_intervals = [] # Result of grid traversal [G]
    if not occupied_intervals:
        return [], True

    # Step 3: Shrinking Near-Far Bounds
    # Determine first and last occupied bounds along the ray [G]
    t_first_occ, t_last_occ = occupied_intervals[0][0], occupied_intervals[-1][1]
    t_eff_min = max(t_min, t_first_occ)
    t_eff_max = min(t_max, t_last_occ)
    if t_eff_max <= t_eff_min:
        return [], True

    # Step 4: Final Sampling
    # Perform final sampling based on combined transmittance estimates [S1]
    t_fine = [t_eff_min + i * (t_eff_max - t_eff_min) / (N_fine - 1) for i in range(N_fine)]
    return t_fine, False
```

## Subtopics

### [Hierarchical Importance Sampling](6773-hierarchical-importance-sampling.md)
Hierarchical Importance Sampling is a strategy for efficiently selecting sample points along rays in Neural Radiance Fields (NeRF) by using coarse density estimates to guide the placement of fine samples. It employs multiple levels of importance sampling to reduce the number of samples required for rendering. For the NeRF synthetic dataset, it uses an occupancy grid for efficient sampling, while for real-world 360 datasets, it uses two levels of importance sampling implemented by Multiresolution Hash Grids (MHGs). It builds on [Combined Sampling (Occupancy Grid + Proposal Network)](1626-combined-sampling-occupancy-grid-proposal-network.md) by providing the specific mechanism for the proposal stage when occupancy grids are insufficient or when higher fidelity is required.

## Operating characteristics
*   **Time Complexity:** Reduces the number of rays processed by the final, more expensive neural network by skipping empty space [S1].
*   **Memory Complexity:** Requires memory for the occupancy grid and the proposal network [S1].
*   **Measured Performance:** On the NeRF-Synthetic dataset using HashEncoding from Instant-NGP, quality improved from 31.40dB to 32.35dB PSNR; Training time reduced from 5.2min to 4.3min [S1].
*   **Scaling:** More effective on datasets with significant empty space (e.g., NeRF-Synthetic) compared to those with dense geometry (e.g., Mip-NeRF 360) [S1].
*   **Strengths:** Significant speedup and quality improvement on sparse scenes [S1].
*   **Limitations:** Less effective on dense scenes where the occupancy grid cannot skip many rays [S1].
*   **When to use:** Scenes with large empty regions [S1].
*   **When not to use:** Not explicitly specified in the sources, though the proposal network alone performs better on dense 360 datasets [S1].

## Background
Originated in the context of efficient NeRF training and rendering, specifically within the NerfAcc library [S1]. The method was developed to address the inefficiency of single-stage sampling methods by combining the spatial skipping capabilities of occupancy grids with the density-awareness of proposal networks [S1]. It is used in modern NeRF acceleration frameworks to improve training speed and inference quality [S1].

## Sources
[S1] NerfAcc: Efficient Sampling Accelerates NeRFs, https://doi.org/10.1109/iccv51070.2023.01699, fetched 2026-10-26
