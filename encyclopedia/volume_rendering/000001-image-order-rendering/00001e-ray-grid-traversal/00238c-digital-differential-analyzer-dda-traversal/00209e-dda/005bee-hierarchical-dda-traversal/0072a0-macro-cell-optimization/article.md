# Macro-Cell Optimization

Also called: Macro-Cell Acceleration, Online Macro-Cell Construction

## Overview
Macro-Cell Optimization is an acceleration technique for neural volume rendering that reduces the computational cost of neural network inferences by grouping voxels into disjoint, closely packed macro-cells [S1]. It solves the problem of high evaluation latency in neural radiance fields by storing precomputed bounds (value range and maximum opacity $\mu_{\max}$) for each cell, allowing the renderer to skip transparent regions and minimize null collisions during ray marching [S1]. The method traverses the macro-cell grid using a 3D Digital Differential Analyzer (DDA) and applies opacity bounds for early termination, differing from flat DDA by operating on coarse cells rather than individual voxels [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A neural volume representation (implicit density function $\mu(\mathbf{x})$), volume dimensions $D_x, D_y, D_z$, macro-cell size $N_g$, and a transfer function mapping density to opacity [S1].
- **Output:** A traversal state that yields hit positions or terminates rays based on accumulated optical thickness [S1].

**Data Structures:**
The acceleration structure is a 3D grid of macro-cells [S1].
- **Layout:** The grid dimensions are $\lceil D_x / N_g \rceil \times \lceil D_y / N_g \rceil \times \lceil D_z / N_g \rceil$ [S1].
- **Fields per Macro-Cell:**
  - `min_val`: Minimum density value among all voxels in the cell [S1].
  - `max_val`: Maximum density value among all voxels in the cell [S1].
  - `mu_max`: Maximum opacity derived from `max_val` via the transfer function [S1].
- **Packing:** Stored as a flat array or hash map depending on sparsity [S1].
- **Boundary Handling:** If volume dimensions are not an integer multiple of $N_g$, the macro-cell grid extends beyond the volume domain, which is acceptable [S1].

**Parameters:**
- $N_g$: Macro-cell size per dimension. Default: 64 [S1].
- $s_1$: Minimum adaptive step size. Default: 1 [S1].
- $s_2$: Maximum adaptive step size. Default: 64 [S1].
- $p$: Exponent for adaptive step calculation. Default: 2 [S1].

**Algorithm Steps:**

1. **Initialization:**
   - Construct the macro-cell grid. For each macro-cell, iterate over its constituent voxels (or use training samples for online construction) to determine `min_val`, `max_val`, and `mu_max` [S1].
   - For each primary ray, generate a target optical thickness $\tau_{\text{target}}$ using a uniform random number $\zeta \sim \mathcal{U}_{[0,1]}$:
     $$ \tau_{\text{target}} = -\log(1 - \zeta) $$
   - Initialize current optical thickness $\tau_n = 0$ [S1].

2. **Ray Traversal Loop:**
   - Traverse the ray through the macro-cell grid using 3D DDA [S1].
   - For each visited macro-cell $i$:
     - **Transparency Check:** If the macro-cell is transparent (e.g., `mu_max` is 0), bypass it entirely and advance to the next macro-cell [S1].
     - **Adaptive Step Size:** Calculate the adaptive step size $\bar{s}$ for the current macro-cell based on its maximum density $\mu$ (derived from `max_val`):
       $$ \bar{s} = \max(s_1 + (s_2 - s_1) \cdot |\min(\mu, 1) - 1|^p, s_1) $$
       where $\mu$ is the density corresponding to `max_val` [S1].
     - **Segment Sampling:** Perform regular sampling within the macro-cell using step size $\bar{s}$. Let $s$ be the actual step size taken.
     - **Opacity Correction:** Correct the sampled opacity $\alpha$ to account for the variable step size:
       $$ \bar{\alpha} = 1 - (1 - \alpha)^{s / \bar{s}} $$
     - **Accumulation:** Update the accumulated optical thickness $\tau_n$ using the macro-cell's maximum opacity bound $\mu_{\max}^i$ and the segment length $s_i$:
       $$ \tau_n = \sum_{i=0}^n \mu_{\max}^i \times s_i $$
       The source uses $\mu_{\max}$ in the accumulation formula to bound the optical thickness for the target check [S1].
     - **Termination Check:** If $\tau_n > \tau_{\text{target}}$, the ray has hit. Step backward to find the exact hit position within the current macro-cell and terminate the ray [S1].

3. **Online Update (Optional):**
   - If using online training, update the macro-cell value range fields using training samples generated in each step. This process is embarrassingly parallelizable and has negligible overhead [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def macro_cell_optimization(ray_origin, ray_dir, t_min, t_max, volume_dims, Ng, mu_max_grid, max_density_grid, evaluate_neural_volume, transfer_function):
    # 1. Initialization
    zeta = random.uniform(0, 1)
    tau_target = -math.log(1 - zeta)
    tau_n = 0.0
    
    Dx, Dy, Dz = volume_dims
    nx, ny, nz = math.ceil(Dx / Ng), math.ceil(Dy / Ng), math.ceil(Dz / Ng)
    
    # 2. DDA State Initialization for Macro-Cell Grid
    step = [1 if ray_dir[i] > 0 else -1 for i in range(3)]
    delta = [Ng / abs(ray_dir[i]) if ray_dir[i] != 0 else float('inf') for i in range(3)]
    t_next = [float('inf')] * 3
    voxel = [0, 0, 0]
    
    for i in range(3):
        if ray_dir[i] != 0:
            t_next[i] = t_min + (voxel[i] * Ng - ray_origin[i]) / ray_dir[i]
    
    t = t_min
    
    while t < t_max:
        # Query macro-cell bounds (handle boundary extension gracefully)
        cx, cy, cz = voxel[0] % nx, voxel[1] % ny, voxel[2] % nz
        mu_max = mu_max_grid[cx, cy, cz]
        mu = max_density_grid[cx, cy, cz]
        
        # Transparency check
        if mu_max == 0:
            min_idx = t_next.index(min(t_next))
            t = t_next[min_idx]
            voxel[min_idx] += step[min_idx]
            t_next[min_idx] += delta[min_idx]
            continue
            
        # Compute exit time from current macro-cell
        t_exit = min(t_max, min(t_next))
        s = t_exit - t
        
        # Adaptive step size calculation
        s1, s2, p = 1.0, 64.0, 2.0
        s_bar = max(s1 + (s2 - s1) * abs(min(mu, 1.0) - 1.0)**p, s1)
        
        # Sample within segment
        num_samples = math.ceil(s / s_bar)
        for k in range(num_samples):
            t_sample = t + k * s_bar
            if t_sample >= t_exit:
                break
            s_actual = min(s_bar, t_exit - t_sample)
            
            pos = ray_origin + ray_dir * t_sample
            density = evaluate_neural_volume(pos)
            alpha = transfer_function(density)
            alpha_bar = 1.0 - (1.0 - alpha)**(s_actual / s_bar)
            
            tau_n += mu_max * s_actual
            
            if tau_n > tau_target:
                # Step backward to find exact hit
                return find_exact_hit(t_sample - s_actual, t_sample, tau_target, tau_n - mu_max * s_actual, mu_max)
        
        # Advance DDA
        min_idx = t_next.index(min(t_next))
        t = t_next[min_idx]
        voxel[min_idx] += step[min_idx]
        t_next[min_idx] += delta[min_idx]
        
    return None

def find_exact_hit(t_prev, t_curr, tau_target, tau_n_prev, mu_max):
    # Linear interpolation for exact hit within the segment
    # tau(t) = tau_n_prev + mu_max * (t - t_prev)
    # Solve for t: t = t_prev + (tau_target - tau_n_prev) / mu_max
    if mu_max == 0:
        return t_curr
    return t_prev + (tau_target - tau_n_prev) / mu_max
```

## Operating characteristics
- **Time Complexity:** Reduces the number of neural network inferences by skipping transparent macro-cells and using adaptive step sizes [S1]. The number of samples fluctuates based on density but is bounded by $s_1$ and $s_2$ [S1].
- **Memory Complexity:** Requires storage for the macro-cell grid [S1]. With $N_g=64$, the grid size is reduced by a factor of $64^3$ compared to per-voxel storage, but each cell stores bounds [S1]. The memory footprint is balanced by $N_g$ [S1].
- **Performance:** Substantial speed improvements observed in neural volume rendering due to minimized null collisions and fewer inferences [S1].
- **Strengths:** Effective for sparse or transparent volumes; online construction allows for dynamic updates during training [S1].
- **Limitations:** Adaptive sampling causes fluctuating sample counts, requiring stream compaction to remove terminated rays [S1]. Performance depends on the accuracy of the opacity bounds; if bounds are loose, null collisions increase [S1].

## Background
Macro-Cell Optimization was introduced in the context of interactive volume visualization using multi-resolution hash encoding [S1]. It builds on the work of Hofmann et al. [46] for target optical thickness generation and Morrical et al. [47] for adaptive step sizing [S1]. The method is particularly relevant for neural radiance fields where evaluation cost is high [S1].

## Sources
[S1] Interactive Volume Visualization via Multi-Resolution Hash Encoding, https://arxiv.org/abs/2207.11620, fetched 2026-10-26
