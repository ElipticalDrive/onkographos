# Triton-accelerated Volume Raycasting

Also called: FlashDRR Triton Kernel, Triton-based Volume Raycasting, fused volume rendering

## Overview
Triton-accelerated Volume Raycasting is a fused GPU rendering technique that uses the Triton compiler to perform volume raycasting, avoiding the materialization of intermediate ray-sample tensors in High Bandwidth Memory (HBM) to reduce memory footprint and increase speed [S1, unofficial]. It differs from standard PyTorch-based volume rendering by fusing the ray-marching loop into a single kernel, which eliminates the super-linear memory degradation and cache thrashing observed in non-fused implementations at high resolutions [S1, unofficial]. It builds on [Hardware-Accelerated Volume Rendering](5616-hardware-accelerated-volume-rendering.md) by replacing the standard software-based accumulation loop with a fused Triton kernel [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric grid stored in texture memory, a view matrix defining the camera pose, a transformation matrix from RAS (scanner) to IJK (voxel) coordinates, and a boolean flag `triton` to select the kernel implementation [S1, unofficial].
*   **Output:** A 2D rendered image corresponding to the camera view [S1, unofficial].

**Data Structures:**
*   **Volumetric Grid:** Stored in GPU texture memory to leverage hardware trilinear interpolation [G].
*   **Ray Samples:** The number of samples per ray (`ray_samples`) is a configurable parameter, typically 384 or 512 [S1, unofficial].
*   **Intermediate Tensors:** In standard PyTorch, intermediate samples for all rays are materialized in HBM [S1, unofficial]. In the Triton kernel, these are kept in thread-local registers, avoiding HBM materialization [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** The `VolumeRaycaster` class is instantiated with parameters `ray_samples` and `resolution` [S1, unofficial]. The `triton` flag is set to `True` to enable the fused kernel [S1, unofficial].
2.  **Ray Generation:** For each pixel in the output image, a ray is generated based on the camera's view matrix and projection [G].
3.  **Ray Marching (Fused):** The Triton kernel launches one thread block per tile, with each thread handling one or more rays [S1, unofficial]. The thread iterates `ray_samples` times along the ray [G]. In each iteration, it samples the 3D texture using hardware trilinear interpolation to get color $C(x)$ and opacity $\alpha(x)$ [G]. It updates the accumulated color and opacity using front-to-back compositing equations defined in the parent article [G]. Crucially, the accumulation variables ($C_{out}, \alpha_{out}$) are stored in thread-local registers, not global memory [S1, unofficial].
4.  **Atomic Accumulation:** If multiple threads contribute to the same output pixel (e.g., in a tile-based approach), atomic operations (`tl.atomic_add`) are used to write the final accumulated values to the output buffer [S1, unofficial].
5.  **Output:** The final color and opacity values are written to the output image buffer [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import triton
import triton.language as tl

@triton.jit
def volume_ray_cast_kernel(
    grid_ptr, view_mat_ptr, ras2ijk_ptr, output_ptr,
    ray_samples, H, W, stride_h, stride_w,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    tile_h = BLOCK_SIZE
    tile_w = BLOCK_SIZE
    h_start = (pid // (W // tile_w)) * tile_h
    w_start = (pid % (W // tile_w)) * tile_w
    h_end = min(h_start + tile_h, H)
    w_end = min(w_start + tile_w, W)

    acc_color = tl.zeros((3,), dtype=tl.float32)
    acc_alpha = tl.zeros((1,), dtype=tl.float32)

    view_mat = tl.load(view_mat_ptr)
    ras2ijk = tl.load(ras2ijk_ptr)

    for h in range(h_start, h_end):
        for w in range(w_start, w_end):
            ray_o = view_mat[12:15]
            ray_d = view_mat[16:19]
            delta_s = 1.0 / ray_samples
            local_c = tl.zeros((3,), dtype=tl.float32)
            local_a = tl.zeros((1,), dtype=tl.float32)

            for i in range(ray_samples):
                p_i = ray_o + i * delta_s * ray_d
                ijk_pos = ras2ijk @ p_i
                C_i, alpha_i = trilinear_sample(grid_ptr, ijk_pos)
                local_c = local_c + (1.0 - local_a) * alpha_i * C_i
                local_a = local_a + (1.0 - local_a) * alpha_i
                if local_a >= 1.0:
                    break

            acc_color = acc_color + local_c
            acc_alpha = acc_alpha + local_a

    tl.atomic_add(output_ptr, acc_color)

@triton.jit
def trilinear_sample(grid_ptr, pos):
    # Hardware trilinear interpolation retrieves color and opacity [G]
    C = tl.load(grid_ptr, pos)
    alpha = tl.load(grid_ptr, pos, interpolation='trilinear')
    return C, alpha
```

**Pitfalls:**
*   The `tl.atomic_add` operation is order-nondeterministic, requiring gradient checks to use looser tolerances (`atol=1e-4`, `rtol=1e-3`) and `nondet_tol=1e-6` [S1, unofficial].
*   Standard PyTorch execution degrades super-linearly beyond 1024x1024 resolution due to memory bandwidth limits and cache thrashing [S1, unofficial].

## Subtopics

### [Per-ray register accumulation for volume rendering](3044-per-ray-register-accumulation-for-volume-rendering.md)
A forward-pass optimization that eliminates per-sample global-memory read-modify-write operations by accumulating RGB, depth, and opacity in per-thread stack-allocated registers. It differs from the baseline by writing each per-ray output exactly once to global memory after the ray marching loop completes, significantly reducing global memory traffic.

## Operating characteristics
Time complexity scales linearly with the total number of rays rendered [S1, unofficial]. Standard PyTorch execution degrades super-linearly beyond 1024x1024 resolution due to memory bandwidth limits and cache thrashing [S1, unofficial]. At 2048x2048 resolution with 256 samples, the Triton kernel reduces iteration time from 1804.32 ms to 9.16 ms, a 197x speedup [S1, unofficial]. Memory footprint remains near-constant below 430 MiB, achieving a 99.5% reduction compared to standard PyTorch at high workloads [S1, unofficial]. At 1024x1024 resolution with 512 samples, standard PyTorch evaluation memory is ~12.4 GB, while Triton evaluation memory is 110.7 MiB and training memory is 121.6 MiB [S1, unofficial]. Triton training step time is 15.4 ms, adding ~3.05x overhead compared to its own evaluation, whereas standard PyTorch adds ~1.31x overhead [S1, unofficial]. Strengths include predictable linear scaling and drastically reduced VRAM usage; limitations include order-nondeterministic atomic writes requiring relaxed gradient tolerances [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] pcarnah/flashdrr, https://github.com/pcarnah/flashdrr, fetched 2026-10-26 (unofficial)
