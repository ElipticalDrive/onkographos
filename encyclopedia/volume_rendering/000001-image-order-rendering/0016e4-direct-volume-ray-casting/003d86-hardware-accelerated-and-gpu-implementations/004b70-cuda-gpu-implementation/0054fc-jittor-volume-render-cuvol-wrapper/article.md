# Jittor Volume Render Cuvol Wrapper
## Overview
The Jittor Volume Render Cuvol Wrapper is a custom Jittor function that fuses the forward and backward passes of volume rendering, including background integration, into a single CUDA kernel launch sequence [S1, unofficial]. It manages memory aliases and gradient propagation for a sparse grid representation [S1, unofficial]. It differs from standard CPU-based ray marchers by executing the core ray casting logic on the GPU via CUDA while maintaining compatibility with Jittor's automatic differentiation engine [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Inputs:** A sparse grid object (containing density, SH coefficients, basis data, links, offsets, scaling), ray origins and directions (tensors), and a `RenderOptions` struct [S1, unofficial].
*   **Outputs:** Rendered color buffer, and optionally a log-transparency buffer if background rendering is enabled [S1, unofficial].

**Data Structures:**
*   **RenderOptions:** A struct passed to CUDA kernels containing `background_brightness` (float), `step_size` (float), `sigma_thresh` (float), `stop_thresh` (float), `near_clip` (float), `use_spheric_clip` (bool), and `last_sample_opaque` (bool) [S1, unofficial].
*   **Sparse Grid:** Contains `_links` (connectivity), `_offset`, `_scaling`, `basis_dim`, `basis_type`, `basis_data`, `density_data`, `sh_data`, `background_links`, and `background_data` [S1, unofficial].

**Steps:**
1.  **Prepare Grid Offsets and Scaling:** If `grid_coords` is true, use identity scaling [S1, unofficial]. Otherwise, scale grid offsets and scaling by the number of links: `gsz = jt.array(np.array(grid._links.shape[0])); self._grid_offset = grid._offset*gsz-0.5; self._grid_scaling = grid._scaling*gsz;` [S1, unofficial].
2.  **Initialize Log Transmit Buffer:** If background rendering is enabled, create an empty buffer `log_transmit` with shape `[rays.origins.shape[0]]` and dtype matching `rays.origins`, then call `.stop_grad()` to prevent gradient flow through this buffer during backpropagation [S1, unofficial].
3.  **Launch Forward CUDA Kernel:** Pass grid data (density, SH, links, offset, scaling, background links/data, basis info), ray origins/directions, `RenderOptions`, output buffer, and `log_transmit` pointer (or `nullptr` if no background) to `render_ray_kernel` [S1, unofficial].
4.  **Launch Background Kernel:** If background is used, launch `render_background_kernel` subsequently to handle background color integration using the `log_transmit` buffer [S1, unofficial].
5.  **Gradient Computation:** Initialize gradient buffers for density, SH, basis, and background data [S1, unofficial]. Determine if gradients are needed for basis and background data based on `requires_grad` flags [S1, unofficial].
6.  **Launch Backward CUDA Kernel:** Pass gradients, color cache, rays, `RenderOptions`, and output gradient structure to `render_ray_backward_kernel` [S1, unofficial].
7.  **Launch Background Backward Kernel:** If background is used, launch `render_background_backward_kernel` to compute gradients related to background parameters [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class VolumeRenderCuvol:
    def execute(self, grid, rays, opt, use_background=False):
        # 1. Prepare grid offsets and scaling [S1, unofficial]
        if grid.grid_coords:
            self._grid_offset = 0.0
            self._grid_scaling = 1.0
        else:
            gsz = np.array(grid._links.shape[0])
            self._grid_offset = grid._offset * gsz - 0.5
            self._grid_scaling = grid._scaling * gsz

        # 2. Initialize log_transmit buffer if background is used [S1, unofficial]
        if use_background:
            self.log_transmit = np.empty(rays.origins.shape[0], dtype=rays.origins.dtype)
            # Jittor tensor method to stop gradient propagation [G]
        else:
            self.log_transmit = None

        # 3. Initialize output and cache buffers [G]
        N = rays.origins.shape[0]
        output = np.zeros((N, 4), dtype=rays.origins.dtype)
        color_cache = np.zeros((N, 4), dtype=rays.origins.dtype)

        # 4. Launch forward CUDA kernel [S1, unofficial]
        # render_ray_kernel<<<blocks, TRACE_RAY_CUDA_THREADS>>>(
        #     grid_density_data, grid_sh_data, grid_links, grid_offset, grid_scaling,
        #     grid_background_links, grid_background_data, grid.basis_dim, grid.basis_type, grid_basis_data,
        #     rays_origins, rays_dirs, opt, output,
        #     self.log_transmit if use_background else None)

        # 5. Launch background kernel if needed [S1, unofficial]
        if use_background:
            # render_background_kernel<<<blocks, TRACE_RAY_CUDA_THREADS>>>(...)

        return output, color_cache

    def grad(self, grad_output):
        # 6. Initialize gradient buffers [S1, unofficial]
        grad_density = np.zeros_like(self.grid.density_data)
        grad_sh = np.zeros_like(self.grid.sh_data)
        grad_basis = np.zeros_like(self.grid.basis_data)
        grad_background = np.zeros_like(self.grid.background_data) if self.grid.requires_grad_background else None

        # 7. Launch backward CUDA kernel [S1, unofficial]
        # render_ray_backward_kernel<<<blocks, TRACE_RAY_CUDA_THREADS>>>(
        #     grad_density, grad_sh, grad_basis, color_cache, rays, opt, grad_output)

        # 8. Launch background backward kernel if needed [S1, unofficial]
        if self.use_background:
            # render_background_backward_kernel<<<blocks, TRACE_RAY_CUDA_THREADS>>>(...)

        return grad_density, grad_sh, grad_basis, grad_background
```

**Parameters:**
*   `opt`: `RenderOptions` struct passed to CUDA kernels [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision depends on the underlying CUDA compilation flags and hardware [S1, unofficial].
*   **Background Rendering:** If `use_background` is true, the `log_transmit` buffer must be correctly initialized and passed to both forward and backward kernels [S1, unofficial].
*   **Grid Scaling:** Incorrect handling of `_links` and `_offset` scaling can lead to out-of-bounds access [S1, unofficial].

## Subtopics

### Slab-based Raycasting
Uses slab-based traversal for efficient ray-grid intersection. Choose when the grid is dense and regular. [11383-slab-based-raycasting.md]

### GPU-accelerated ray casting
General GPU acceleration techniques. Choose when hardware acceleration is needed but specific sparse grid optimizations are not required. [12256-gpu-accelerated-ray-casting.md]

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Fuses forward and backward passes into a single CUDA kernel launch sequence, managing memory aliases and gradient propagation for a sparse grid representation [S1, unofficial].
*   **Limitations:** Requires the Jittor framework and CUDA-capable hardware [S1, unofficial].
*   **When to use:** When using Jittor for differentiable volume rendering with sparse data and needing GPU acceleration [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The Jittor Volume Render Cuvol Wrapper is a custom function developed to leverage Jittor's custom function capabilities for efficient GPU-accelerated volume rendering with automatic differentiation [S1, unofficial]. It builds on the [CUDA GPU Implementation](13016-cuda-gpu-implementation.md) to provide seamless integration with Jittor's computational graph [S1, unofficial].

## Sources
[S1] Jittor/JNeRF, https://github.com/Jittor/JNeRF, fetched 2026-10-27 (unofficial)
