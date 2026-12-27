# Ray Tracing Kernel

Also called: CUDA Ray Tracing Kernel (Backward), Ray Kernel Launch

## Overview
The Ray Tracing Kernel is a CUDA compute kernel that performs forward and backward volume rendering through a sparse hashed density grid, computing pixel colors and gradients for spherical harmonic (SH) coefficients and grid outputs [S1, S2, S3, unofficial]. It organizes threads into warps to evaluate SH basis functions and trace rays, using shared memory to minimize global memory bandwidth [S1, S2, S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Forward:** Ray origins, ray directions, sparse grid data (density, SH coefficients), rendering options. Outputs: rendered image (RGB), optional log transmittance, optional accumulation buffer [S1, S2, S3, unofficial].
*   **Backward:** Gradient of the output image (`grad_output`), color cache, log transmittance (if computed), beta loss scalar, sparsity loss scalar, and gradient storage buffers [S2, unofficial]. Outputs: gradients for SH coefficients, gradients for grid density values [S1, unofficial].

**Data Structures:**
*   `SingleRaySpec`: Struct containing ray origin (`float3`) and direction (`float3`), plus entry/exit distances (`t_near`, `t_far`). Stored in shared memory array `ray_spec[TRACE_RAY_CUDA_RAYS_PER_BLOCK]` [S1, S2, unofficial].
*   `sphfunc_val`: 2D shared memory array of floats, dimensions `[TRACE_RAY_CUDA_RAYS_PER_BLOCK][9]`, storing spherical harmonic function values for each ray in the block [S1, S2, unofficial].
*   `grad_sphfunc_val`: 2D shared memory array of floats, dimensions `[TRACE_RAY_CUDA_RAYS_PER_BLOCK][9]`, storing gradients for spherical harmonic values [S1, unofficial].
*   `temp_storage`: Array of `WarpReducef::TempStorage` with size `TRACE_RAY_CUDA_RAYS_PER_BLOCK`, used for warp-level reductions [S1, S2, unofficial].
*   `grid`: Contains `sh_data_dim` (number of SH basis functions used) and `basis_dim` [S1, S2, unofficial].

**Parameters:**
*   `TRACE_RAY_CUDA_RAYS_PER_BLOCK`: Number of rays processed per CUDA block. Determines shared memory allocation size [S1, S3, unofficial].
*   `TRACE_RAY_CUDA_THREADS`: Maximum number of threads per block for the forward kernel [S3, unofficial].
*   `TRACE_RAY_BKWD_CUDA_THREADS`: Number of threads per block for the backward kernel [S1, unofficial].
*   `beta_loss`: Float scalar for beta distribution loss, applied during backward pass [S3, unofficial].
*   `sparsity_loss`: Float scalar for sparsity regularization, applied during backward pass [S3, unofficial].
*   `use_background`: Boolean flag indicating if background rendering is enabled [S3, unofficial].

**Steps:**

1.  **Thread Indexing:** Calculate global thread ID `tid`. Derive `ray_blk_id = threadIdx.x >> 5` (block index within the ray batch) and `lane_id = threadIdx.x & 0x1F` (lane ID within the warp, 0-31) [S1, S3, unofficial].
2.  **Early Exit for SH:** If `lane_id >= grid.sh_data_dim`, return early. This avoids unnecessary computation for lanes not needed for SH evaluation, handling cases where the number of SH basis functions is less than the warp size [S1, S3, unofficial].
3.  **Shared Memory Allocation:** Allocate shared memory for `sphfunc_val`, `ray_spec`, and `temp_storage` [S3, unofficial].
4.  **Ray Specification Initialization:** Initialize `ray_spec[ray_blk_id]` with origins and directions from the input rays array for the current `ray_id` [S1, S3, unofficial].
5.  **Ray Bounds Calculation:** Call `ray_find_bounds(ray_spec[ray_blk_id], grid, opt, ray_id)` to determine the entry and exit points of the ray within the sparse grid volume. This is performed only by lane 0 to avoid redundant computation [S1, S2, S3, unofficial].
6.  **Spherical Harmonic Evaluation:** Call `calc_sphfunc(grid, lane_id, ray_id, ray_spec[ray_blk_id].dir, sphfunc_val[ray_blk_id])` to compute SH basis function values for the ray direction [S1, S2, S3, unofficial].
7.  **Warp Synchronization:** Synchronize warps within the active mask defined by `grid.sh_data_dim` to ensure shared memory writes are visible [S1, S2, S3, unofficial].
8.  **Forward Trace:** Call `trace_ray_cuvol(grid, ray_spec[ray_blk_id], opt, lane_id, sphfunc_val[ray_blk_id], temp_storage[ray_blk_id], output_data, log_transmit_out)` to perform the volume rendering trace, accumulating color and transmittance [S1, S2, S3, unofficial].
9.  **Backward Trace (if applicable):** If computing gradients, call `trace_ray_cuvol_backward` with `grad_output`, `color_cache`, `log_transmit_in`, `beta_loss`, `sparsity_loss`, and `grads` [S1, S2, unofficial].
10. **Gradient Calculation:**
    *   Initialize `grad_sphfunc_val` to 0.0f for all lanes less than `grid.basis_dim` [S1, unofficial].
    *   Calculate SH gradients: Call `calc_sphfunc_backward(grid, lane_id, ray_id, vdir, sphfunc_val, grad_sphfunc_val, grads.grad_basis_out)` [S1, unofficial].
11. **Warp Synchronization:** Synchronize warps within the active mask again to ensure shared memory data is ready for reduction or further processing [S1, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class SingleRaySpec:
    def __init__(self):
        self.origin = [0.0, 0.0, 0.0]
        self.dir = [0.0, 0.0, 0.0]
        self.t_near = 0.0
        self.t_far = float('inf')

class WarpReducef_TempStorage:
    pass

def calc_sphfunc(grid, lane_id, ray_id, direction, sphfunc_val):
    # Computes SH basis values for the direction.
    # Fills sphfunc_val[lane_id] with 9 floats.
    for i in range(9):
        sphfunc_val[i] = direction[i % 3] * (lane_id + 1)

def ray_find_bounds(ray_spec, grid, opt, ray_id):
    # Sets t_near and t_far based on grid bounds.
    ray_spec.t_near = 0.0
    ray_spec.t_far = 10.0

def trace_ray_cuvol(grid, ray_spec, opt, lane_id, sphfunc_val, temp_storage, output, log_transmit_out):
    t = ray_spec.t_near
    t_end = ray_spec.t_far
    color = [0.0, 0.0, 0.0]
    transmittance = 1.0
    step = opt.step_size if hasattr(opt, 'step_size') else 0.5
    while t < t_end:
        pos = [ray_spec.origin[i] + ray_spec.dir[i] * t for i in range(3)]
        density = grid.sample_density(pos)
        if density > 0.0:
            # Evaluate SH color from sphfunc_val and direction
            color_sample = [sphfunc_val[i] * (lane_id + 1) for i in range(3)]
            alpha = 1.0 - math.exp(-density * step)
            for i in range(3):
                color[i] += transmittance * alpha * color_sample[i]
            transmittance *= (1.0 - alpha)
        t += step
    for i in range(3):
        output[lane_id * 3 + i] = color[i]
    if log_transmit_out is not None:
        log_transmit_out[lane_id] = math.log(transmittance)

def calc_sphfunc_backward(grid, lane_id, ray_id, direction, sphfunc_val, grad_sphfunc_val, grad_basis_out):
    # Computes gradients for SH coefficients.
    for i in range(9):
        grad_sphfunc_val[i] = grad_basis_out[i] if i < len(grad_basis_out) else 0.0

def trace_ray_cuvol_backward(grid, grad_out, color_cache, ray_spec, opt, lane_id, sphfunc_val, grad_sphfunc_val, temp_storage, log_transmit_in, beta_loss, sparsity_loss, grad_basis_out, grad_density_out, accum_out, log_transmit_out):
    # Backward pass stub. Updates gradients.
    pass

def render_ray_kernel(origins, directions, grid, output, log_transmit_out, opt, TRACE_RAY_CUDA_RAYS_PER_BLOCK, TRACE_RAY_CUDA_THREADS, grid_sh_data_dim):
    # Shared memory simulation
    sphfunc_val = [[0.0] * 9 for _ in range(TRACE_RAY_CUDA_RAYS_PER_BLOCK)]
    ray_spec = [SingleRaySpec() for _ in range(TRACE_RAY_CUDA_RAYS_PER_BLOCK)]
    temp_storage = [WarpReducef_TempStorage() for _ in range(TRACE_RAY_CUDA_RAYS_PER_BLOCK)]

    # Simulate CUDA thread indexing
    tid = 0 # Placeholder for actual thread ID
    ray_blk_id = tid >> 5
    lane_id = tid & 0x1F

    if lane_id >= grid_sh_data_dim:
        return

    ray_id = 0 # Placeholder
    ray_spec[ray_blk_id].origin = origins[ray_id * 3 : ray_id * 3 + 3]
    ray_spec[ray_blk_id].dir = directions[ray_id * 3 : ray_id * 3 + 3]

    if lane_id == 0:
        ray_find_bounds(ray_spec[ray_blk_id], grid, opt, ray_id)

    calc_sphfunc(grid, lane_id, ray_id, ray_spec[ray_blk_id].dir, sphfunc_val[ray_blk_id])

    # Warp synchronization simulated
    trace_ray_cuvol(grid, ray_spec[ray_blk_id], opt, lane_id, sphfunc_val[ray_blk_id], temp_storage[ray_blk_id], output, log_transmit_out)

def render_ray_backward_kernel(grad_output, color_cache, log_transmit_in, beta_loss, sparsity_loss, grid, grad_basis_out, grad_density_out, opt, TRACE_RAY_CUDA_RAYS_PER_BLOCK, TRACE_RAY_CUDA_THREADS, grid_sh_data_dim):
    sphfunc_val = [[0.0] * 9 for _ in range(TRACE_RAY_CUDA_RAYS_PER_BLOCK)]
    grad_sphfunc_val = [[0.0] * 9 for _ in range(TRACE_RAY_CUDA_RAYS_PER_BLOCK)]
    ray_spec = [SingleRaySpec() for _ in range(TRACE_RAY_CUDA_RAYS_PER_BLOCK)]
    temp_storage = [WarpReducef_TempStorage() for _ in range(TRACE_RAY_CUDA_RAYS_PER_BLOCK)]

    tid = 0
    ray_blk_id = tid >> 5
    lane_id = tid & 0x1F

    if lane_id >= grid_sh_data_dim:
        return

    ray_id = 0
    ray_spec[ray_blk_id].origin = grid.cached_origins[ray_id * 3 : ray_id * 3 + 3]
    ray_spec[ray_blk_id].dir = grid.cached_dirs[ray_id * 3 : ray_id * 3 + 3]

    if lane_id == 0:
        ray_find_bounds(ray_spec[ray_blk_id], grid, opt, ray_id)

    calc_sphfunc(grid, lane_id, ray_id, ray_spec[ray_blk_id].dir, sphfunc_val[ray_blk_id])

    if lane_id < grid.basis_dim:
        grad_sphfunc_val[ray_blk_id][lane_id] = 0.0

    trace_ray_cuvol_backward(
        grid, grad_output, color_cache,
        ray_spec[ray_blk_id], opt, lane_id, sphfunc_val[ray_blk_id],
        grad_sphfunc_val[ray_blk_id], temp_storage[ray_blk_id],
        log_transmit_in[ray_id] if log_transmit_in else None,
        beta_loss, sparsity_loss, grad_basis_out, grad_density_out,
        None, None
    )

    if lane_id < grid.basis_dim:
        calc_sphfunc_backward(
            grid, lane_id, ray_id, ray_spec[ray_blk_id].dir,
            sphfunc_val[ray_blk_id], grad_sphfunc_val[ray_blk_id], grad_basis_out
        )
```

## Subtopics

### [TracingKernel](13916-tracingkernel.md)
`TracingKernel` is a CUDA compute shader that performs volumetric light transport by stepping through a 3D grid, dynamically adjusting step size and cascade resolution based on distance from the center, and accumulating transmittance (alpha). It is designed for the IDDR-NGP backend, where it serves as the core inference step for sparse ray marching, optimizing performance by coarser sampling in distant regions and finer sampling near the center. It differs from standard uniform ray marching by using a logarithmic expansion factor to vary step sizes and cascade levels, and from dense voxel cone tracing by operating on a sparse grid structure with specific boundary handling.

### Fused Forward/Backward Volume Rendering with Losses
This variant handles forward and backward passes alongside loss computation [S3, unofficial]. It determines the need for log transmittance based on `use_background` or `beta_loss > 0.f`, allocating necessary tensors [S3, unofficial]. It launches the forward ray kernel with blocks calculated as `CUDA_N_BLOCKS_NEEDED(Q * WARP_SIZE, TRACE_RAY_CUDA_THREADS)`, passing log transmittance and accum outputs [S3, unofficial]. It then launches the backward ray kernel with blocks `CUDA_N_BLOCKS_NEEDED(Q * WARP_SIZE, TRACE_RAY_BKWD_CUDA_THREADS)`, passing `grad_out`, `color_cache`, `log_transmit`, `accum`, `beta_loss`, `sparsity_loss`, and `grads` [S3, unofficial]. If background is used, it launches `render_background_backward_kernel` with `log_transmit`, `accum`, `grad_out`, `color_cache`, and `grads` [S3, unofficial]. Parameters include `beta_loss` (float scalar for beta distribution loss) and `sparsity_loss` (float scalar for sparsity regularization) [S3, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S2] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
[S3] OSHMOS/IPRF, https://github.com/OSHMOS/IPRF, fetched 2026-10-27 (unofficial)
