# Ray Tracing Kernel

Also called: CUDA Ray Tracing Kernel (Backward), Ray Kernel Launch

## Overview
The Ray Tracing Kernel is a CUDA compute kernel that performs forward and backward volume rendering through a sparse hashed density grid, computing pixel colors and gradients for spherical harmonic (SH) coefficients and grid outputs [S1, S2, S3, unofficial]. It serves as the core inference and training step for the IDDR-NGP backend, optimizing performance by coarser sampling in distant regions and finer sampling near the center [S1, unofficial]. It differs from standard uniform ray marching by using a logarithmic expansion factor to vary step sizes and cascade levels, and from dense voxel cone tracing by operating on a sparse grid structure with specific boundary handling [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Forward:** Ray origins, ray directions, sparse grid data (density, SH coefficients), rendering options. Outputs: rendered image (RGB), optional log transmittance, optional accumulation buffer.
*   **Backward:** Gradient of the output image (`grad_output`), color cache, log transmittance (if computed), beta loss scalar, sparsity loss scalar, and gradient storage buffers. Outputs: gradients for SH coefficients, gradients for grid density values.

**Data Structures:**
*   `SingleRaySpec`: Struct containing ray origin (`float3`) and direction (`float3`). Stored in shared memory array `ray_spec[TRACE_RAY_CUDA_RAYS_PER_BLOCK]` [S1, S2, unofficial].
*   `sphfunc_val`: 2D shared memory array of floats, dimensions `[TRACE_RAY_CUDA_RAYS_PER_BLOCK][9]`, storing spherical harmonic function values for each ray in the block [S1, S2, unofficial].
*   `grad_sphfunc_val`: 2D shared memory array of floats, dimensions `[TRACE_RAY_CUDA_RAYS_PER_BLOCK][9]`, storing gradients for spherical harmonic values [S1, unofficial].
*   `temp_storage`: Array of `WarpReducef::TempStorage` with size `TRACE_RAY_CUDA_RAYS_PER_BLOCK`, used for warp-level reductions [S1, S2, unofficial].
*   `grid`: Contains `sh_data_dim` (number of SH basis functions used), `basis_dim`, and sparse grid data pointers [S1, S2, S3, unofficial].

**Parameters:**
*   `TRACE_RAY_CUDA_RAYS_PER_BLOCK`: Number of rays processed per CUDA block. Determines shared memory allocation size [S1, S3, unofficial].
*   `TRACE_RAY_CUDA_THREADS`: Maximum number of threads per block for the forward kernel [S3, unofficial].
*   `TRACE_RAY_BKWD_CUDA_THREADS`: Number of threads per block for the backward kernel [S1, unofficial].
*   `beta_loss`: Float scalar for beta distribution loss, applied during backward pass [S3, unofficial].
*   `sparsity_loss`: Float scalar for sparsity regularization, applied during backward pass [S3, unofficial].
*   `use_background`: Boolean flag indicating if background rendering is enabled [S3, unofficial].

**Steps:**

1.  **Thread Indexing:** Calculate global thread ID `tid`. Derive `ray_blk_id = threadIdx.x >> 5` (block index within the ray batch) and `lane_id = threadIdx.x & 0x1F` (lane ID within the warp, 0-31) [S1, S3, unofficial].
2.  **Early Exit for SH:** If `lane_id >= grid.sh_data_dim`, return early. This avoids unnecessary computation for lanes not needed for SH evaluation, handling cases where the number of SH basis functions is less than the warp size [S1, S2, S3, unofficial].
3.  **Shared Memory Allocation:** Allocate shared memory for `sphfunc_val`, `ray_spec`, and `temp_storage` [S3, unofficial].
4.  **Ray Specification Initialization:** Initialize `ray_spec[ray_blk_id]` with origins and directions from the input rays array for the current `ray_id` [S1, S3, unofficial].
5.  **Ray Bounds Calculation:** Call `ray_find_bounds(ray_spec[ray_blk_id], grid, opt, ray_id)` to determine the entry and exit points of the ray within the sparse grid volume. This is typically performed only by lane 0 to avoid redundant computation [S1, S2, S3, unofficial].
6.  **Spherical Harmonic Evaluation:** Call `calc_sphfunc(grid, lane_id, ray_id, ray_spec[ray_blk_id].dir, sphfunc_val[ray_blk_id])` to compute SH basis function values for the ray direction [S1, S2, S3, unofficial].
7.  **Warp Synchronization:** Synchronize warps within the active mask defined by `grid.sh_data_dim` using `__syncwarp((1U << grid.sh_data_dim) - 1)` to ensure shared memory writes are visible [S1, S2, S3, unofficial].
8.  **Forward Trace:** Call `trace_ray_cuvol(grid, ray_spec[ray_blk_id], opt, lane_id, sphfunc_val[ray_blk_id], temp_storage[ray_blk_id], output_data, log_transmit_out)` to perform the volume rendering trace, accumulating color and transmittance [S1, S2, S3, unofficial].
9.  **Backward Trace (if applicable):** If computing gradients, call `trace_ray_cuvol_backward` with `grad_output`, `color_cache`, `log_transmit_in`, `beta_loss`, `sparsity_loss`, and `grads` [S1, S2, unofficial].
10. **Gradient Calculation:**
    *   Initialize `grad_sphfunc_val` to 0.0f for all lanes less than `grid.basis_dim` [S1, unofficial].
    *   Calculate SH gradients: Call `calc_sphfunc_backward(grid, lane_id, ray_id, vdir, sphfunc_val, grad_sphfunc_val, grads.grad_basis_out)` [S1, unofficial].
    *   Compute gradient output: If `grad_out_is_rgb` is true, calculate `resid = color_cache - grad_output`, then `grad_out[i] = resid * norm_factor` where `norm_factor = 2.f / (3 * Q)` (Q is likely the number of channels or a normalization constant). Otherwise, `grad_out[i] = grad_output[i]` [S1, unofficial].
11. **Warp Synchronization:** Synchronize warps within the active mask again to ensure shared memory data is ready for reduction or further processing [S1, S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Forward Kernel
__global__ void render_ray_kernel(
    const float* origins,
    const float* directions,
    const GridData* grid,
    float* output,
    float* log_transmit_out,
    Options opt) {

    // Shared memory declarations
    __shared__ float sphfunc_val[TRACE_RAY_CUDA_RAYS_PER_BLOCK][9];
    __shared__ SingleRaySpec ray_spec[TRACE_RAY_CUDA_RAYS_PER_BLOCK];
    __shared__ typename WarpReducef::TempStorage temp_storage[TRACE_RAY_CUDA_RAYS_PER_BLOCK];

    // Thread indexing
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int ray_blk_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 0x1F;

    // Early exit for SH lanes
    if (lane_id >= grid->sh_data_dim) {
        return;
    }

    // Initialize ray spec
    int ray_id = blockIdx.x * TRACE_RAY_CUDA_RAYS_PER_BLOCK + ray_blk_id;
    ray_spec[ray_blk_id].origin = origins[ray_id * 3];
    ray_spec[ray_blk_id].dir = directions[ray_id * 3];
    // ... initialize other components of ray_spec ...

    // Find ray bounds (typically done by lane 0)
    if (lane_id == 0) {
        ray_find_bounds(ray_spec[ray_blk_id], grid, opt, ray_id);
    }
    __syncthreads(); // Ensure bounds are computed before trace

    // Calculate SH values
    calc_sphfunc(grid, lane_id, ray_id, ray_spec[ray_blk_id].dir, sphfunc_val[ray_blk_id]);

    // Synchronize warps for SH data
    __syncwarp((1U << grid->sh_data_dim) - 1);

    // Trace ray
    trace_ray_cuvol(
        grid,
        ray_spec[ray_blk_id],
        opt,
        lane_id,
        sphfunc_val[ray_blk_id],
        temp_storage[ray_blk_id],
        output + ray_id * 3, // Assuming RGB output
        log_transmit_out ? (log_transmit_out + ray_id) : nullptr
    );
}

# Backward Kernel
__global__ void render_ray_backward_kernel(
    const float* grad_output,
    const float* color_cache,
    const float* log_transmit_in,
    float beta_loss,
    float sparsity_loss,
    GridData* grid,
    float* grad_basis_out,
    float* grad_density_out,
    Options opt) {

    // Shared memory declarations
    __shared__ float sphfunc_val[TRACE_RAY_CUDA_RAYS_PER_BLOCK][9];
    __shared__ float grad_sphfunc_val[TRACE_RAY_CUDA_RAYS_PER_BLOCK][9];
    __shared__ SingleRaySpec ray_spec[TRACE_RAY_CUDA_RAYS_PER_BLOCK];
    __shared__ typename WarpReducef::TempStorage temp_storage[TRACE_RAY_CUDA_RAYS_PER_BLOCK];

    // Thread indexing
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int ray_blk_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 0x1F;

    // Early exit for SH lanes
    if (lane_id >= grid->sh_data_dim) {
        return;
    }

    // Initialize ray spec
    int ray_id = blockIdx.x * TRACE_RAY_CUDA_RAYS_PER_BLOCK + ray_blk_id;
    // ... load origins/directions from grid or cached data ...

    // Find ray bounds
    if (lane_id == 0) {
        ray_find_bounds(ray_spec[ray_blk_id], grid, opt, ray_id);
    }
    __syncthreads();

    // Calculate SH values (forward pass values needed for backward)
    calc_sphfunc(grid, lane_id, ray_id, ray_spec[ray_blk_id].dir, sphfunc_val[ray_blk_id]);

    // Synchronize warps
    __syncwarp((1U << grid->sh_data_dim) - 1);

    // Initialize gradient SH values
    if (lane_id < grid->basis_dim) {
        grad_sphfunc_val[ray_blk_id][lane_id] = 0.0f;
    }

    // Compute gradient output
    float grad_out[3];
    if (grad_out_is_rgb) {
        float resid[3];
        for (int i = 0; i < 3; ++i) {
            resid[i] = color_cache[ray_id * 3 + i] - grad_output[ray_id * 3 + i];
            grad_out[i] = resid[i] * (2.0f / (3.0f * Q)); // Q is normalization constant
        }
    } else {
        for (int i = 0; i < 3; ++i) {
            grad_out[i] = grad_output[ray_id * 3 + i];
        }
    }

    // Trace ray backward
    trace_ray_cuvol_backward(
        grid,
        grad_out,
        color_cache + ray_id * 3,
        ray_spec[ray_blk_id],
        opt,
        lane_id,
        sphfunc_val[ray_blk_id],
        grad_sphfunc_val[ray_blk_id],
        temp_storage[ray_blk_id],
        log_transmit_in ? (log_transmit_in + ray_id) : nullptr,
        beta_loss,
        sparsity_loss,
        grad_basis_out,
        grad_density_out,
        nullptr, // accum_out
        nullptr  // log_transmit_out
    );

    // Calculate SH gradients
    if (lane_id < grid->basis_dim) {
        calc_sphfunc_backward(
            grid,
            lane_id,
            ray_id,
            ray_spec[ray_blk_id].dir,
            sphfunc_val[ray_blk_id],
            grad_sphfunc_val[ray_blk_id],
            grad_basis_out
        );
    }

    // Synchronize warps
    __syncwarp((1U << grid->sh_data_dim) - 1);
}
```

## Subtopics

### [TracingKernel](13916-tracingkernel.md)
`TracingKernel` is a CUDA compute shader that performs volumetric light transport by stepping through a 3D grid, dynamically adjusting step size and cascade resolution based on distance from the center, and accumulating transmittance (alpha). It is designed for the IDDR-NGP backend, where it serves as the core inference step for sparse ray marching, optimizing performance by coarser sampling in distant regions and finer sampling near the center. It differs from standard uniform ray marching by using a logarithmic expansion factor to vary step sizes and cascade levels, and from dense voxel cone tracing by operating on a sparse grid structure with specific boundary handling.

### Fused Forward/Backward Volume Rendering with Losses
This variant fuses the forward and backward passes with loss computation. It determines the need for log transmittance based on `use_background` or `beta_loss > 0.f`, allocating necessary tensors [S3, unofficial]. It launches the forward ray kernel with blocks calculated as `CUDA_N_BLOCKS_NEEDED(Q * WARP_SIZE, TRACE_RAY_CUDA_THREADS)`, passing log transmittance and accum outputs [S3, unofficial]. It then launches the backward ray kernel with blocks `CUDA_N_BLOCKS_NEEDED(Q * WARP_SIZE, TRACE_RAY_BKWD_CUDA_THREADS)`, passing `grad_out`, `color_cache`, `log_transmit`, `accum`, `beta_loss`, `sparsity_loss`, and `grads` [S3, unofficial]. If background is used, it launches `render_background_backward_kernel` with `log_transmit`, `accum`, `grad_out`, `color_cache`, and `grads` [S3, unofficial]. Parameters include `beta_loss` (float scalar for beta distribution loss) and `sparsity_loss` (float scalar for sparsity regularization) [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays and the number of samples per ray. The use of sparse grids and adaptive step sizes reduces the effective number of samples compared to dense grids.
*   **Memory Complexity:** Dominated by the shared memory allocation per block (`TRACE_RAY_CUDA_RAYS_PER_BLOCK * (9 + sizeof(SingleRaySpec) + sizeof(WarpReducef::TempStorage))` floats) and the global memory for the sparse grid and ray data.
*   **Measured Performance:** Performance scales with the number of rays and the complexity of the scene (density variations). The IDDR-NGP backend's sparse grid structure allows for efficient rendering of large volumes with high resolution by only sampling active regions [S1, unofficial].
*   **Strengths:** Efficient handling of sparse volumes, adaptive sampling for quality/performance trade-off, integrated gradient computation for training.
*   **Limitations:** Performance can degrade if the sparse grid is dense or if rays traverse many empty regions without early termination. Shared memory usage limits the number of rays per block.
*   **When to Use:** Ideal for training and inference of neural radiance fields using sparse hashed grids, especially when gradients are needed for optimization.
*   **When Not to Use:** Not suitable for dense, uniform voxel grids where simpler cone tracing might be more efficient, or for real-time applications with extremely strict latency constraints where the overhead of sparse grid traversal is prohibitive.

## Background
The Ray Tracing Kernel originates from the IDDR-NGP backend, part of the neural radiance field rendering ecosystem. It was developed to enable efficient training and inference of sparse neural radiance fields using CUDA. The kernel integrates spherical harmonic evaluation, adaptive ray marching, and gradient computation into a single optimized CUDA kernel, leveraging shared memory and warp-level primitives for performance. It is used in projects like `nerf-factory` and `svox2` for high-quality neural rendering [S1, S2, S3, unofficial].

## Sources
[S1] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S2] sxyu/svox2, https://github.com/sxyu/svox2, fetched 2026-10-27 (unofficial)
[S3] OSHMOS/IPRF, https://github.com/OSHMOS/IPRF, fetched 2026-10-27 (unofficial)
