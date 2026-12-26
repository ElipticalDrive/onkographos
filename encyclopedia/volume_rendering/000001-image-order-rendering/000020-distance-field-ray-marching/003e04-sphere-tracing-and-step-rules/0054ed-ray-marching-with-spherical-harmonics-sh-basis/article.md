# Ray Marching with Spherical Harmonics (SH) Basis

Also called: JNeRF Forward/Backward Ray Marching

## Overview
This method performs differentiable volume rendering by ray marching through a 3D grid where radiance and density are represented using Spherical Harmonics (SH) basis functions [S1, unofficial]. It solves the rendering equation by accumulating weighted color contributions along a ray, while simultaneously computing gradients for the SH coefficients, density, and mask values to enable end-to-end training of neural radiance fields or volumetric representations [S1, unofficial]. It differs from standard ray marching by parameterizing the angular dependence of the emitted radiance using SH, allowing for smooth view-dependent effects, and by providing explicit backward pass implementations for gradient propagation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, SH grid data (coefficients for radiance and density, grid links, stride, size, basis dimension), and optimization parameters (`stop_thresh`, `sparsity_loss`, `gout`, `step_size`) [S1, unofficial].
*   **Output:** Accumulated color, alpha (transmission), and gradients for SH coefficients, density, and mask [S1, unofficial].

**Data Structures:**
The implementation relies on shared memory arrays for warp-level reduction, specifically sized for the number of rays per block and the SH basis dimension (`grid.basis_dim`, typically 9 for degree 1) [S1, unofficial]:
*   `sphfunc_val[TRACE_RAY_BKWD_CUDA_RAYS_PER_BLOCK][9]`: Stores SH function values for each ray in the warp [S1, unofficial].
*   `grad_sphfunc_val[TRACE_RAY_CUDA_RAYS_PER_BLOCK][9]`: Accumulates gradients for SH coefficients [S1, unofficial].
*   `ray_spec[TRACE_RAY_BKWD_CUDA_RAYS_PER_BLOCK]`: Ray-specific temporary storage [S1, unofficial].
*   `temp_storage[TRACE_RAY_CUDA_RAYS_PER_BLOCK]`: Temporary storage for reductions [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Initialize `log_transmit` to 0.0 or an input value [S1, unofficial]. Initialize `accum` (accumulated color) to 0.0 [S1, unofficial].
2.  **Marching Loop:** Iterate over ray steps $t$ with increment `opt.step_size` [S1, unofficial].
    *   **Sample:** Evaluate the scene at the current ray position to obtain density $\sigma$ and SH radiance coefficients [S1, unofficial].
    *   **Compute Transmittance Weight:** Calculate `pcnt = step_size * sigma` [S1, unofficial]. Compute the weight for the current segment:
        $$ \text{weight} = \exp(\text{log\_transmit}) \times (1 - \exp(-\text{pcnt})) $$
    *   **Update Transmission:** Update the log-transmittance for the next step:
        $$ \text{log\_transmit} \leftarrow \text{log\_transmit} - \text{pcnt} $$
    *   **Termination:** If $\exp(\text{log\_transmit}) < \text{opt.stop\_thresh}$, terminate the ray march [S1, unofficial].
    *   **Accumulate Color:** Compute the weighted color contribution [S1, unofficial]. In a GPU warp, this is done via segmented sum:
        $$ \text{lane\_color\_total} = \text{WarpReducef}(\text{temp\_storage}).\text{HeadSegmentedSum}(\text{weighted\_lane\_color}, \text{lane\_colorgrp\_id} == 0) + 0.5f $$
        Clamp to non-negative:
        $$ \text{total\_color} = \max(\text{lane\_color\_total}, 0.f) $$
        Determine if clamping occurred:
        $$ \text{color\_in\_01} = (\text{total\_color} == \text{lane\_color\_total}) $$
    *   **Gradient Computation:**
        *   Apply gradient output scaling:
            $$ \text{total\_color} \leftarrow \text{total\_color} \times \text{gout} $$
        *   Compute common gradient factor:
            $$ \text{grad\_common} = \text{weight} \times \text{color\_in\_01} \times \text{gout} $$
        *   Compute SH gradient contribution:
            $$ \text{curr\_grad\_color} = \text{sphfunc\_val}[\text{lane\_colorgrp\_id}] \times \text{grad\_common} $$
        *   If `grid.basis_type != BASIS_TYPE_SH`, compute SH function gradients:
            $$ \text{curr\_grad\_sphfunc} = \text{lane\_color} \times \text{grad\_common} $$
            Perform warp shuffle down/add reductions for `curr_grad_sphfunc` with offsets `2 * grid.basis_dim` and `grid.basis_dim` [S1, unofficial]. Accumulate into `grad_sphfunc_val[lane_id]` if `lane_id < grid.basis_dim` [S1, unofficial].
    *   **Density Gradient:**
        *   Update accumulation variable:
            $$ \text{accum} \leftarrow \text{accum} - \text{weight} \times \text{total\_color} $$
        *   Compute density gradient:
            $$ \text{curr\_grad\_sigma} = \text{step\_size} \times (\text{total\_color} \times \exp(\text{log\_transmit}) - \text{accum}) $$
        *   If `sparsity_loss > 0.f`, add sparsity gradient (Cauchy version):
            $$ \text{curr\_grad\_sigma} \leftarrow \text{curr\_grad\_sigma} + \text{sparsity\_loss} \times \frac{4 \sigma}{1 + 2 (\sigma \sigma)} $$
            [S1, unofficial]
3.  **Backward Propagation:**
    *   Call `trilerp_backward_cuvol_one` to propagate color gradients to SH coefficients, passing `grid.links`, `grads.grad_sh_out`, `grid.stride_x`, `grid.size[2]`, `grid.sh_data_dim`, `ray.l`, `ray.pos`, `curr_grad_color`, `lane_id` [S1, unofficial].
    *   If `lane_id == 0`, call `trilerp_backward_cuvol_one_density` to propagate density gradients, passing `grid.links`, `grads.grad_density_out`, `grads.mask_out`, `grid.stride_x`, `grid.size[2]`, `ray.l`, `ray.pos`, `curr_grad_sigma` [S1, unofficial].

**Parameters:**
*   `opt.stop_thresh`: Threshold for exponential transmission to stop ray marching. Typical value not specified [S1, unofficial].
*   `sparsity_loss`: Weight for sparsity regularization term. If > 0, adds gradient based on Cauchy function [S1, unofficial].
*   `beta_loss`: Value subtracted from final accumulation `accum` before storing, likely to cancel background contribution [S1, unofficial].
*   `gout`: Gradient output scaling factor [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Clamping:** The algorithm explicitly checks if color clamping occurred (`color_in_01`) to ensure correct gradient flow, as clamping breaks differentiability [S1, unofficial].
*   **Warp Reductions:** Correct use of warp shuffle masks and offsets is critical for parallel reduction of gradients across lanes in a warp [S1, unofficial].
*   **Sparsity Regularization:** The choice of sparsity loss function (Cauchy vs. Alphs) affects the gradient magnitude for low-density regions [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trace_ray_backward(ray_origin, ray_direction, grid, opt, grads):
    """
    Backward ray marching with SH basis.
    Args:
        ray_origin: Camera origin (vec3)
        ray_direction: Normalized ray direction (vec3)
        grid: Grid structure containing links, stride, size, basis_dim, basis_type
        opt: Optimization parameters (stop_thresh, sparsity_loss, gout, step_size)
        grads: Gradient containers (grad_sh_out, grad_density_out, mask_out)
    Returns:
        total_color: Accumulated color
        accum: Accumulated transmission variable
    """
    log_transmit = 0.0
    accum = 0.0
    grad_common = 0.0
    grad_sphfunc_val = [0.0] * grid.basis_dim
    t = 0.0

    for _ in range(opt.max_steps):
        if math.exp(log_transmit) < opt.stop_thresh:
            break

        pos = ray_origin + ray_direction * t
        sigma, sphfunc_val = sample_grid(pos, grid)
        pcnt = opt.step_size * sigma
        weight = math.exp(log_transmit) * (1.0 - math.exp(-pcnt))
        log_transmit -= pcnt

        weighted_lane_color = [c * weight for c in sphfunc_val]
        lane_color_total = sum(weighted_lane_color) + 0.5
        total_color = max(lane_color_total, 0.0)
        color_in_01 = (total_color == lane_color_total)

        total_color *= opt.gout
        grad_common = weight * color_in_01 * opt.gout
        curr_grad_color = [c * grad_common for c in sphfunc_val]

        if grid.basis_type != "BASIS_TYPE_SH":
            curr_grad_sphfunc = [c * grad_common for c in sphfunc_val]
            for i in range(grid.basis_dim):
                grad_sphfunc_val[i] += curr_grad_sphfunc[i]

        accum -= weight * total_color
        curr_grad_sigma = opt.step_size * (total_color * math.exp(log_transmit) - accum)

        if opt.sparsity_loss > 0.0:
            curr_grad_sigma += opt.sparsity_loss * (4.0 * sigma / (1.0 + 2.0 * sigma * sigma))

        trilerp_backward_cuvol_one(grid, grads.grad_sh_out, curr_grad_color, pos)
        trilerp_backward_cuvol_one_density(grid, grads, curr_grad_sigma, pos)

        t += opt.step_size

    return total_color, accum

def sample_grid(pos, grid):
    """Trilinear interpolation of density and SH coefficients from grid [G]."""
    # Fetch grid values at pos using trilinear interpolation
    pass

def trilerp_backward_cuvol_one(grid, grad_sh_out, curr_grad_color, pos):
    """Propagate color gradients to SH coefficients via trilinear interpolation backward pass [G]."""
    # Compute trilinear interpolation weights for pos, distribute curr_grad_color to neighboring cells in grad_sh_out
    pass

def trilerp_backward_cuvol_one_density(grid, grads, curr_grad_sigma, pos):
    """Propagate density gradients to grid cells and mask [G]."""
    # Compute trilinear interpolation weights for pos, distribute curr_grad_sigma to grad_density_out and mask_out
    pass
```

## Subtopics

### [Spherical Harmonics Expansion for Scattering](24187-spherical-harmonics-expansion-for-scattering.md)
This method evaluates the extinction coefficient $\sigma_t(\omega)$ at each step of ray marching between scattering events using a spherical harmonics (SH) expansion. It enables the rendering of materials with anisotropic scattering properties, such as micro-flake or wood structures, by replacing isotropic assumptions with direction-dependent extinction. It differs from its parent [Ray Marching with Spherical Harmonics (SH) Basis](15339-ray-marching-with-spherical-harmonics-sh-basis.md) by specifically addressing the evaluation of the extinction term rather than just the phase function or radiance propagation.

### Endless Cloud Animation with Spherical Harmonics
An endless cloud animation illuminated by sunlight and skylight with multiple scattering, using precomputed spherical harmonics and binary tree clustering [S2]. The binary tree contains sample points in leaf nodes, and error and mean values in interior nodes [S2]. The transmittance for each lighted voxel is clustered through sample points using a binary tree structure [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of ray steps and the SH basis dimension [S1, unofficial].
*   **Memory Complexity:** Proportional to the size of the SH grid and the shared memory requirements for warp reductions [S1, unofficial].
*   **Performance:** The method is designed for GPU execution, leveraging CUDA warp shuffles for efficient parallel reduction [S1, unofficial]. Performance scales with the resolution of the SH grid and the complexity of the scene representation [S1, unofficial].
*   **Strengths:** Enables differentiable rendering with view-dependent effects via SH [S1, unofficial]. Provides explicit gradients for training neural radiance fields [S1, unofficial].
*   **Limitations:** Requires careful handling of warp reductions and gradient clamping [S1, unofficial]. The choice of SH basis dimension affects both accuracy and computational cost [S1, unofficial].

## Background
The method is implemented in JNeRF, an unofficial Jittor-based implementation of Neural Radiance Fields [S1, unofficial]. It builds upon the principles of volume rendering and spherical harmonics for representing angular functions [G]. The use of SH for radiance representation allows for compact storage and smooth interpolation of view-dependent appearance [G]. The backward pass implementation enables end-to-end training of the SH coefficients and density values [S1, unofficial].

## Sources
[S1] Jittor/JNeRF, https://github.com/Jittor/JNeRF, fetched 2026-10-27 (unofficial)
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
