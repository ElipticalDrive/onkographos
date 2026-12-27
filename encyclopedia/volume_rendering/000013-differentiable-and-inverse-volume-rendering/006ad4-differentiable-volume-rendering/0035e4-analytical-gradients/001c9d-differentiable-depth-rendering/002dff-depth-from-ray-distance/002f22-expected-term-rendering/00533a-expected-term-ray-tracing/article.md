# Expected Term Ray Tracing

Also called: Expected Term Rendering Kernel, Plenoxel Expected Term Ray Tracing

## Overview
Expected Term Ray Tracing computes the expected distance to the first opaque surface along a ray traversing a sparse voxel grid [S1, S2, unofficial]. It differs from standard volume rendering, which integrates color and density, by outputting a scalar metric representing the mean distance to the first significant density threshold [S1, S2, unofficial]. It differs from its sibling [Plenoxel Sigma Threshold Ray Tracing](14911-plenoxel-sigma-threshold-ray-tracing.md) by integrating the weighted distance contribution across samples rather than returning a hard binary threshold distance [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray specification ($ray$) containing origin, direction, $t_{min}$, $t_{max}$; Sparse voxel grid ($grid$) containing density data; Options ($opt$) containing $sigma\_thresh$, $stop\_thresh$, $step\_size$.
*   **Output:** Expected term value ($out$).

**Data Structures:**
*   **Ray:** Contains $t_{min}$, $t_{max}$, direction vector, origin.
*   **Grid:** Contains $density\_data$, a sparse representation of volume density $\sigma$.
*   **Options:**
    *   $sigma\_thresh$: Density threshold for surface approximation.
    *   $stop\_thresh$: Transmittance threshold for early termination.
    *   $step\_size$: Step size for ray marching in world units.

**Algorithm:**
1.  **Validation:** If $ray.t_{min} > ray.t_{max}$, set $*out = 0.0$ and return [S2, unofficial].
2.  **Initialization:**
    *   Set current distance $t = ray.t_{min}$ [S2, unofficial].
    *   Set accumulator $outv = 0.0$ [S2, unofficial].
    *   Set logarithmic transmittance $log\_transmit = 0.0$ [S2, unofficial].
3.  **Ray Marching Loop:** While $t \le ray.t_{max}$:
    *   Compute ray position at $t$ [S1, S2, unofficial].
    *   Compute lattice indices and fractional position for trilinear interpolation [S1, S2, unofficial].
    *   Trilinearly interpolate density $\sigma$ from $grid.density\_data$ [S1, S2, unofficial].
    *   If $\sigma > opt.sigma\_thresh$:
        *   Compute optical depth increment $pcnt = ray.world\_step \times \sigma$ [S2, unofficial]. Note: $ray.world\_step$ corresponds to $opt.step\_size$ [S1, S2, unofficial].
        *   Compute weight: $weight = \exp(log\_transmit) \times (1 - \exp(-pcnt))$ [S1, S2, unofficial].
        *   Update log transmittance: $log\_transmit \leftarrow log\_transmit - pcnt$ [S1, S2, unofficial].
        *   Accumulate expected term: $outv \leftarrow outv + weight \times (t / opt.step\_size) \times ray.world\_step$ [S1, S2, unofficial].
    *   **Early Termination:** If $\exp(log\_transmit) < opt.stop\_thresh$:
        *   Set $log\_transmit = -1000.0$ (approximating $-\infty$) [S1, S2, unofficial].
        *   Break loop [S1, S2, unofficial].
    *   Advance $t \leftarrow t + opt.step\_size$ [S1, S2, unofficial].
4.  **Finalize:** Set $*out = outv$ [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_ray_expected_term(grid, ray, opt):
    # 1. Validation
    if ray.t_min > ray.t_max:
        return 0.0

    # 2. Initialization
    t = ray.t_min
    outv = 0.0
    log_transmit = 0.0
    step_size = opt.step_size
    
    # Precompute exp(stop_thresh) for comparison if needed, 
    # though source checks exp(log_transmit) directly.
    
    # 3. Ray Marching
    while t <= ray.t_max:
        # Compute ray position and lattice indices
        # Implementation detail: fmaf, clamp, floor, fractional pos [S1, unofficial]
        pos = ray.origin + t * ray.direction
        lattice, frac_pos = get_lattice_and_fractional(pos, grid)
        
        # Trilinearly interpolate density
        sigma = trilinear_interpolate(grid.density_data, lattice, frac_pos)
        
        if sigma > opt.sigma_thresh:
            # Compute optical depth increment
            pcnt = step_size * sigma
            
            # Compute weight: transmittance * (1 - exp(-optical_depth))
            # Note: exp(log_transmit) is the current transmittance T(t)
            weight = exp(log_transmit) * (1.0 - exp(-pcnt))
            
            # Update log transmittance
            log_transmit -= pcnt
            
            # Accumulate expected term
            # Formula: weight * (t / step_size) * step_size
            # Simplifies to: weight * t
            # However, source explicitly writes: weight * (t / opt.step_size) * ray.world_step
            # Assuming ray.world_step == step_size
            outv += weight * (t / step_size) * step_size
            
        # Early termination check
        if exp(log_transmit) < opt.stop_thresh:
            log_transmit = -1000.0
            break
            
        # Advance
        t += step_size
        
    return outv
```

**Parameters:**
*   $sigma\_thresh$: Density threshold. Not given in the sources.
*   $stop\_thresh$: Transmittance threshold for early termination. Not given in the sources.
*   $step\_size$: Step size for ray marching. Not given in the sources.

**Edge Cases and Pitfalls:**
*   If $ray.t_{min} > ray.t_{max}$, the function returns 0.0 [S2, unofficial].
*   Precision issues may arise if $log\_transmit$ becomes very negative; the source uses $-1000.0$ as a proxy for $-\infty$ to prevent underflow or invalid states [S1, S2, unofficial].

## Subtopics

### [Plenoxel Sigma Threshold Ray Tracing](14911-plenoxel-sigma-threshold-ray-tracing.md)
Computes the distance to the first sample where density exceeds a threshold. Choose this when a binary opaque/transparent surface approximation is needed rather than a probabilistic expected distance.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of steps along the ray within $[t_{min}, t_{max}]$. Complexity is $O((t_{max} - t_{min}) / step\_size)$ [S1, S2, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray, excluding the grid storage [S1, S2, unofficial].
*   **Performance:** Implemented as a CUDA kernel for parallel execution on GPU [S1, S2, unofficial].
*   **Strengths:** Provides a differentiable metric for expected depth/surface distance, useful for uncertainty estimation or specific loss functions [S1, unofficial].
*   **Limitations:** Relies on a density threshold which may not accurately represent complex surfaces if the threshold is poorly chosen. Performance depends heavily on $step\_size$ and grid sparsity.

## Background
The method is part of the Plenoxel framework and related implementations such as NeRF-Factory and IPRF [S1, S2, unofficial]. It is used in differentiable volume rendering contexts, specifically for analytical gradients and depth estimation [S1, S2, unofficial]. The specific implementation details are derived from CUDA kernels in these repositories [S1, S2, unofficial].

## Sources
[S1] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S2] OSHMOS/IPRF, https://github.com/OSHMOS/IPRF, fetched 2026-10-27 (unofficial)
