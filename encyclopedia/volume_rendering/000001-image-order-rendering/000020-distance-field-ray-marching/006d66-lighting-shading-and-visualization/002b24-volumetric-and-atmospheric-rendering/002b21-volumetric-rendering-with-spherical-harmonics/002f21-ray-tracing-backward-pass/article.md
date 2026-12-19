# Ray Tracing Backward Pass

Also called: Backward Ray Tracing with Spherical Harmonics, Plenoxel Ray Tracing (Backward), volume_render_cuvol_backward [S1, unofficial]

## Overview
The Ray Tracing Backward Pass is a CUDA kernel that computes gradients for the forward volume rendering pass, specifically for spherical harmonic (SH) coefficients, density fields, and auxiliary losses [S1, S2, S3, unofficial]. It backpropagates gradients from the rendered output to the volumetric parameters and ray specifications [S2, S3, unofficial]. It integrates beta and sparsity loss gradients directly into the accumulation buffer [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `grad_output` (gradient of loss w.r.t. output color, shape `[num_rays, 3]`), `color_cache` (forward pass output colors, shape `[num_rays, 3]`), `grid` (volumetric data structure containing density and SH coefficients), `ray_spec` (ray origins and directions), `opt` (ray marching options), `beta_loss` (scalar), `sparsity_loss` (scalar), `grad_out_is_rgb` (boolean flag) [S1, S2, S3, unofficial].
*   **Outputs:** `grads` (structure containing gradients for SH basis coefficients `grad_basis_out`, density, etc.), optional `accum_out` (accumulated gradient), optional `log_transmit_out` (logarithmic transmittance gradient) [S1, S2, S3, unofficial].

**Data Structures:**
*   **Shared Memory:** Allocated per block with dimensions defined by `TRACE_RAY_BKWD_CUDA_RAYS_PER_BLOCK` (typically 32 or 64 rays per block) and `grid.sh_data_dim` (SH dimension, typically 9 for 2nd order) [S3, unofficial].
    *   `sphfunc_val[TRACE_RAY_BKWD_CUDA_RAYS_PER_BLOCK][9]`: Stores forward SH function values [S3, unofficial].
    *   `grad_sphfunc_val[TRACE_RAY_CUDA_RAYS_PER_BLOCK][9]`: Accumulates SH function gradients [S3, unofficial].
    *   `ray_spec[TRACE_RAY_BKWD_CUDA_RAYS_PER_BLOCK]`: Ray specification data [S3, unofficial].
    *   `temp_storage[TRACE_RAY_CUDA_RAYS_PER_BLOCK]`: Temporary storage for warp reduction [S3, unofficial].
*   **Grid Structure:** Contains `density_data` (trilinearly interpolated density $\sigma$), SH coefficient tensors, and metadata like `basis_dim` and `sh_data_dim` [S3, unofficial].

**Numbered Steps:**
1.  **Thread ID Calculation:** Calculate global thread ID `tid`. Derive `ray_id = tid >> 5`, `ray_blk_id = threadIdx.x >> 5`, and `lane_id = threadIdx.x & 0x1F` (lane within warp) [S2, S3, unofficial].
2.  **Early Exit Check:** If `lane_id >= grid.sh_data_dim`, return immediately. This ensures only lanes corresponding to active SH coefficients perform computation [S2, S3, unofficial].
3.  **Initialization:** Initialize `grad_sphfunc_val[ray_blk_id][lane_id] = 0.f` for `lane_id < grid.basis_dim` [S2, S3, unofficial]. Set `ray_spec` from origins and directions, extracting direction vector `vdir` [S2, unofficial].
4.  **Gradient Output Preparation:** If `grad_out_is_rgb` is true, compute residual: `resid = color_cache[ray_id * 3 + i] - grad_output[ray_id * 3 + i]` for $i \in \{0, 1, 2\}$ [S3, unofficial]. Calculate normalization factor: `norm_factor = 2.f / (3 * Q)`, where $Q$ is the number of rays or batch size [S2, S3, unofficial]. Compute `grad_out[i] = resid * norm_factor` [S2, S3, unofficial]. If `grad_out_is_rgb` is false, `grad_out[i] = grad_output[i]` [S2, S3, unofficial].
5.  **Initial Accumulation (Beta Loss):** If `beta_loss > 0.f`, compute `transmit_in = exp(log_transmit_in)` [S1, unofficial]. Update `beta_loss *= (1 - transmit_in / (1 - transmit_in + 1e-3))` [S1, unofficial]. Add `beta_loss` to the initial accumulation value `accum` [S1, unofficial].
6.  **Ray Bounds:** If `lane_id == 0`, compute ray bounds using `ray_find_bounds(ray_spec[ray_blk_id], grid, opt, ray_id)` [S2, S3, unofficial]. If `ray.tmin > ray.tmax`, write `accum` to `*accum_out` (if not null) and `0` to `*log_transmit_out` (if not null), then return [S1, unofficial].
7.  **Forward SH Evaluation:** Compute ray position and lattice indices (identical to forward pass) [S1, S3, unofficial]. Call `calc_sphfunc(grid, lane_id, ray_id, vdir, sphfunc_val[ray_blk_id])` to evaluate SH basis functions for the current ray direction [S2, S3, unofficial].
8.  **Density Interpolation:** Trilinearly interpolate density $\sigma$ from `grid.density_data` at the current ray position [S1, S3, unofficial].
9.  **Backward Ray Tracing Core:** Synchronize warp threads: `__syncwarp((1U << grid.sh_data_dim) - 1)` [S2, S3, unofficial]. Call `trace_ray_cuvol_backward(grid, grad_out, color_cache + ray_id * 3, ray_spec[ray_blk_id], opt, lane_id, sphfunc_val[ray_blk_id], grad_sphfunc_val[ray_blk_id], temp_storage[ray_blk_id], log_transmit_in == nullptr ? 0.f : log_transmit_in[ray_id], beta_loss, sparsity_loss, grads, accum_out, log_transmit_out)` [S2, S3, unofficial]. This internal function performs the ray marching backward pass, accumulating gradients for density and SH coefficients into `grad_sphfunc_val` and `grads` [S2, unofficial].
10. **SH Gradient Backward:** Call `calc_sphfunc_backward(grid, lane_id, ray_id, vdir, sphfunc_val[ray_blk_id], grad_sphfunc_val[ray_blk_id], grads.grad_basis_out)` [S2, S3, unofficial]. This computes the gradient of the loss with respect to the SH coefficients by combining the forward SH values and the accumulated SH function gradients [S2, S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_ray_backward_kernel(
    grad_output, color_cache, grid, ray_spec, opt,
    beta_loss, sparsity_loss, grad_out_is_rgb,
    accum_out, log_transmit_out, log_transmit_in,
    tid, thread_idx, Q, block_rays, sh_data_dim, basis_dim
):
    # Thread ID Calculation
    ray_id = tid >> 5
    ray_blk_id = thread_idx >> 5
    lane_id = thread_idx & 0x1F

    # Early Exit Check
    if lane_id >= sh_data_dim:
        return

    # Shared Memory Initialization
    sphfunc_val = [[0.0] * 9 for _ in range(block_rays)]
    grad_sphfunc_val = [[0.0] * 9 for _ in range(block_rays)]
    ray_spec_block = [None] * block_rays
    temp_storage = [0.0] * block_rays

    if lane_id < basis_dim:
        grad_sphfunc_val[ray_blk_id][lane_id] = 0.0

    # Set ray_spec and extract direction
    ray_spec_block[ray_blk_id] = ray_spec[ray_id]
    vdir = ray_spec_block[ray_blk_id].direction

    # Gradient Output Preparation
    grad_out = [0.0, 0.0, 0.0]
    if grad_out_is_rgb:
        norm_factor = 2.0 / (3.0 * Q)
        for i in range(3):
            resid = color_cache[ray_id * 3 + i] - grad_output[ray_id * 3 + i]
            grad_out[i] = resid * norm_factor
    else:
        for i in range(3):
            grad_out[i] = grad_output[i]

    # Initial Accumulation (Beta Loss)
    accum = 0.0
    if beta_loss > 0.0:
        transmit_in = math.exp(log_transmit_in[ray_id])
        beta_loss_term = beta_loss * (1.0 - transmit_in / (1.0 - transmit_in + 1e-3))
        accum += beta_loss_term

    # Ray Bounds
    if lane_id == 0:
        ray_find_bounds(ray_spec_block[ray_blk_id], grid, opt, ray_id)
        if ray_spec_block[ray_blk_id].tmin > ray_spec_block[ray_blk_id].tmax:
            if accum_out is not None:
                accum_out[ray_id] = accum
            if log_transmit_out is not None:
                log_transmit_out[ray_id] = 0.0
            return

    # Forward SH Evaluation
    # Standard SH basis evaluation for direction vdir [G]
    compute_sh_values(grid, lane_id, ray_id, vdir, sphfunc_val[ray_blk_id])

    # Density Interpolation
    # Standard trilinear interpolation at ray position [G]
    sigma = trilinear_interpolate(grid.density_data, ray_position(ray_spec_block[ray_blk_id]))

    # Synchronize warp threads
    # In CUDA: __syncwarp((1U << sh_data_dim) - 1)
    sync_warp((1 << sh_data_dim) - 1)

    # Backward Ray Tracing Core
    # Differentiable volume rendering integration [G]
    trace_ray_cuvol_backward(
        grid=grid,
        grad_out=grad_out,
        color_cache=color_cache[ray_id * 3 : ray_id * 3 + 3],
        ray_spec=ray_spec_block[ray_blk_id],
        opt=opt,
        lane_id=lane_id,
        sphfunc_val=sphfunc_val[ray_blk_id],
        grad_sphfunc_val=grad_sphfunc_val[ray_blk_id],
        temp_storage=temp_storage[ray_blk_id],
        log_transmit_val=log_transmit_in[ray_id] if log_transmit_in is not None else 0.0,
        beta_loss=beta_loss,
        sparsity_loss=sparsity_loss,
        grads=grads,
        accum_out=accum_out,
        log_transmit_out=log_transmit_out
    )

    # SH Gradient Backward
    # Standard SH coefficient gradient computation [G]
    compute_sh_grad_backward(
        grid=grid,
        lane_id=lane_id,
        ray_id=ray_id,
        vdir=vdir,
        sphfunc_val=sphfunc_val[ray_blk_id],
        grad_sphfunc_val=grad_sphfunc_val[ray_blk_id],
        grad_basis_out=grads.grad_basis_out
    )

# Helper definitions for standard operations
def ray_position(spec):
    return spec.origin + spec.direction * spec.tmin  # [G]

def trilinear_interpolate(data, pos):
    # Standard trilinear interpolation on 3D grid data [G]
    return 0.0  # [G]

def compute_sh_values(grid, lane, ray, vdir, out):
    # Standard SH basis function evaluation for order L [G]
    pass  # [G]

def trace_ray_cuvol_backward(grid, grad_out, color_cache, ray_spec, opt, lane, sphfunc_val, grad_sphfunc_val, temp_storage, log_transmit_val, beta_loss, sparsity_loss, grads, accum_out, log_transmit_out):
    # Standard differentiable volume rendering backward pass [G]
    pass  # [G]

def compute_sh_grad_backward(grid, lane, ray, vdir, sphfunc_val, grad_sphfunc_val, grad_basis_out):
    # Standard SH coefficient gradient accumulation [G]
    pass  # [G]

def sync_warp(mask):
    # Standard warp synchronization barrier [G]
    pass  # [G]

def ray_find_bounds(spec, grid, opt, ray_id):
    # Standard ray-aabb intersection for marching bounds [G]
    pass  # [G]
```

**Parameters:**
*   `beta_loss`: Float scalar for beta distribution sparsity loss. If $> 0$, its gradient contribution is added to the accumulation [S1, S2, S3, unofficial].
*   `sparsity_loss`: Float scalar for sparsity regularization loss (e.g., from SNeRG/PlenOctrees). Passed to the backward kernel [S1, S2, S3, unofficial].
*   `grad_out_is_rgb`: Boolean flag indicating if the gradient output is in RGB space, affecting the normalization factor calculation [S3, unofficial].
*   `Q`: Number of rays or batch size, used in normalization factor $2/(3Q)$ [S2, S3, unofficial].
*   `TRACE_RAY_BKWD_CUDA_RAYS_PER_BLOCK`: Block dimension for rays, typically 32 or 64 [S3, unofficial].
*   `grid.sh_data_dim`: Active SH data dimension, typically 9 for 2nd order [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Invalid Ray Bounds:** If `ray.tmin > ray.tmax`, the kernel returns early to avoid invalid memory access or division by zero [S1, unofficial].
*   **SH Dimension Mismatch:** Threads with `lane_id >= grid.sh_data_dim` must exit early to prevent out-of-bounds shared memory access [S2, S3, unofficial].
*   **Warp Synchronization:** `__syncwarp` is critical to ensure all lanes have computed their forward SH values before the backward pass begins [S2, S3, unofficial].

## Subtopics

### Fused Volume Rendering with Losses
This variant integrates the backward pass with the forward rendering kernel to optimize performance by fusing operations and loss computations [S2, unofficial]. It allocates an accumulation tensor if background rendering is used and launches the kernel with specific block configurations (`CUDA_N_BLOCKS_NEEDED(Q * WARP_SIZE, TRACE_RAY_CUDA_THREADS)`) [S2, unofficial]. It passes `beta_loss` and `sparsity_loss` directly to the backward kernel, allowing these regularization terms to be computed and backpropagated in the same pass as the main volume rendering gradient [S2, unofficial]. This reduces kernel launch overhead and memory bandwidth usage by avoiding separate passes for loss gradients [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays and the number of SH coefficients ($O(N_{rays} \cdot N_{SH})$) [S2, S3, unofficial]. The cost is dominated by the ray marching steps and SH evaluations per sample point [S2, S3, unofficial].
*   **Memory Complexity:** $O(N_{rays\_per\_block} \cdot N_{SH})$ for shared memory per block [S3, unofficial]. Global memory usage is proportional to the grid size and the number of rays [S2, S3, unofficial].
*   **Performance:** Highly optimized for NVIDIA GPUs using CUDA [S2, S3, unofficial]. Performance scales with the number of rays and the resolution of the volumetric grid [S2, S3, unofficial].
*   **Strengths:** Efficient gradient computation for SH-based volumetric rendering [S2, S3, unofficial]. Integrates well with regularization losses [S3, unofficial].
*   **Limitations:** Requires significant shared memory for higher-order SH [S2, S3, unofficial]. Performance may degrade with very large SH dimensions due to shared memory contention [S2, S3, unofficial].
*   **When to Use:** Training neural radiance fields with view-dependent shading using SH [S2, S3, unofficial].
*   **When Not to Use:** Inference-only scenarios (forward pass is sufficient), or when using non-SH basis functions [S2, S3, unofficial].

## Background
The Ray Tracing Backward Pass is part of the NeRF-Factory and svox2 frameworks, developed by POSTECH, KAIST, and Kakao Brain Corp. [S1, S2, unofficial]. It builds upon the principles of differentiable volumetric rendering and Spherical Harmonics for view-dependent effects [S1, S2, unofficial]. The method is designed to efficiently train high-quality neural radiance fields by providing accurate gradients for the SH coefficients and density fields [S1, S2, unofficial]. It is used in state-of-the-art neural rendering pipelines that require fast training and high-quality view-dependent shading [S1, S2, unofficial].

## Sources
[S1] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S2] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
[S3] OSHMOS/IPRF, https://github.com/OSHMOS/IPRF, fetched 2026-10-27 (unofficial)
