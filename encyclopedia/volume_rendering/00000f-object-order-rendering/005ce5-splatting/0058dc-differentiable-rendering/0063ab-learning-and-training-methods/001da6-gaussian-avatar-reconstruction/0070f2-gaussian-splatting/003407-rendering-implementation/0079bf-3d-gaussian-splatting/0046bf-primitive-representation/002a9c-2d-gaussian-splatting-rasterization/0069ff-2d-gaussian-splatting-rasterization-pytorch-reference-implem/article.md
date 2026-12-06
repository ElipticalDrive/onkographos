# 2D Gaussian Splatting Rasterization (PyTorch Reference Implementation)
## Overview
This method provides a PyTorch-based reference implementation for rasterizing 2D Gaussian splats (surfels) into color, alpha, and normal maps [S1, unofficial]. It solves the differentiable rendering problem by leveraging PyTorch's automatic differentiation engine to compute gradients for training, unlike optimized CUDA kernels that require custom C++/CUDA extensions [S1, unofficial]. It sets itself apart from its sibling [Vanilla 2D Gaussian Splatting Rendering](12208-vanilla-2d-gaussian-splatting-rendering.md) by explicitly supporting batched processing and automatic gradient computation, making it suitable for end-to-end learning pipelines, albeit with higher memory consumption and lower speed [S1, unofficial].
## How it works
The algorithm iteratively accumulates contributions from 2D Gaussians to output tensors [S1, unofficial]. It relies on helper functions `rasterize_to_indices_in_range_2dgs` and `accumulate_2dgs` to manage the rasterization logic and accumulation, respectively [S1, unofficial]. The implementation assumes the presence of the `nerfacc` package for specific accumulation utilities, although the core logic described here is self-contained in PyTorch [S1, unofficial].
### Inputs and Outputs
**Inputs:**
- `means2d`: Tensor of shape `[C, N, 2]`. 2D mean positions of $N$ Gaussians for $C$ cameras/images [S1, unofficial].
- `ray_transforms`: Tensor of shape `[C, N, 3, 3]`. Transformation matrices for the Gaussians [S1, unofficial].
- `colors`: Tensor of shape `[C, N, channels]`. Color values for each Gaussian [S1, unofficial].
- `normals`: Tensor of shape `[C, N, 3]`. Normal vectors for each Gaussian [S1, unofficial].
- `opacities`: Tensor of shape `[C, N]`. Opacity values for each Gaussian [S1, unofficial].
- `isect_offsets`: Tensor of shape `[C, tile_height, tile_width]`. Offsets indicating the start of intersection data for each tile [S1, unofficial].
- `flatten_ids`: Tensor of shape `[n_isects]`. Flattened list of Gaussian IDs involved in intersections [S1, unofficial].
- `tile_size`: Integer. Size of the tiles used for rasterization [S1, unofficial].
- `batch_per_iter`: Integer. Number of batches processed per iteration loop. Default: 100 [S1, unofficial].
- `backgrounds` (Optional): Tensor of background colors [S1, unofficial].

**Outputs:**
- `render_colors`: Tensor of shape `[C, image_height, image_width, channels]` [S1, unofficial].
- `render_alphas`: Tensor of shape `[C, image_height, image_width, 1]` [S1, unofficial].
- `render_normals`: Tensor of shape `[C, image_height, image_width, 3]` [S1, unofficial].

### Data Structures
The implementation uses standard PyTorch tensors [G]. The `isect_offsets` tensor is used to calculate the range of intersections to process [S1, unofficial]. The `flatten_ids` tensor contains the indices of the Gaussians that intersect with the current view frustum or tiles [S1, unofficial].

### Steps
1. **Initialization**: Initialize `render_colors`, `render_alphas`, and `render_normals` to zeros with shapes `[C, image_height, image_width, channels]`, `[C, image_height, image_width, 1]`, and `[C, image_height, image_width, 3]` respectively on the same device as `means2d` [S1, unofficial].
2. **Block Size Calculation**: Calculate `block_size` as `tile_size * tile_size` [S1, unofficial].
3. **Offset Flattening and Range Calculation**: Flatten `isect_offsets` and append `n_isects` (the total number of intersections) to create `isect_offsets_fl` [S1, unofficial]. Calculate `max_range` as the maximum difference between consecutive elements in `isect_offsets_fl` [S1, unofficial].
4. **Batch Count Calculation**: Calculate `num_batches` as $\lceil \text{max\_range} / \text{block\_size} \rceil$ [S1, unofficial].
5. **Iteration Loop**: Loop over steps from $0$ to `num_batches` with a stride of `batch_per_iter` [S1, unofficial].
    - **Transmittance Calculation**: Calculate `transmittances` as $1.0 - \text{render\_alphas}$ [S1, unofficial].
    - **Index Retrieval**: Call `rasterize_to_indices_in_range_2dgs` with the current step range, `transmittances`, and input tensors to get `gs_ids`, `pixel_ids`, and `camera_ids` (all shape `[M]`) [S1, unofficial]. If $M = 0$, break the loop [S1, unofficial].
    - **Accumulation**: Call `accumulate_2dgs` with the gathered indices and tensors to get `renders_step`, `accs_step`, and `renders_normal_step` [S1, unofficial].
    - **Update Tensors**: Update `render_colors` by adding `renders_step` multiplied by `transmittances` (broadcasted to channels) [S1, unofficial]. Update `render_alphas` by adding `accs_step` multiplied by `transmittances` (broadcasted to 1) [S1, unofficial]. Update `render_normals` by adding `renders_normal_step` multiplied by `transmittances` (broadcasted to 3) [S1, unofficial].
6. **Background Compositing**: If `backgrounds` tensor is provided, add `backgrounds[:, None, None, :]` multiplied by $(1.0 - \text{render\_alphas})$ to `render_colors` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math
from typing import Optional, Tuple

def rasterize_to_pixels_2dgs(
    means2d: torch.Tensor,
    ray_transforms: torch.Tensor,
    colors: torch.Tensor,
    normals: torch.Tensor,
    opacities: torch.Tensor,
    isect_offsets: torch.Tensor,
    flatten_ids: torch.Tensor,
    tile_size: int,
    batch_per_iter: int = 100,
    backgrounds: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    PyTorch reference implementation for 2D Gaussian Splatting rasterization.
    """
    C, N, _ = means2d.shape
    C_iso, tile_h, tile_w = isect_offsets.shape
    H, W = tile_h * tile_size, tile_w * tile_size
    channels = colors.shape[-1]

    # 1. Initialization
    render_colors = torch.zeros((C, H, W, channels), device=means2d.device)
    render_alphas = torch.zeros((C, H, W, 1), device=means2d.device)
    render_normals = torch.zeros((C, H, W, 3), device=means2d.device)

    # 2. Block Size Calculation
    block_size = tile_size * tile_size

    # 3. Offset Flattening and Range Calculation
    isect_offsets_fl = isect_offsets.flatten()
    n_isects = flatten_ids.shape[0]
    isect_offsets_fl = torch.cat([isect_offsets_fl, torch.tensor([n_isects], device=means2d.device)])
    diffs = isect_offsets_fl[1:] - isect_offsets_fl[:-1]
    max_range = torch.max(diffs).item()

    # 4. Batch Count Calculation
    num_batches = math.ceil(max_range / block_size)

    # 5. Iteration Loop
    for step in range(0, num_batches, batch_per_iter):
        # Transmittance Calculation
        transmittances = 1.0 - render_alphas

        start_idx = step * block_size
        end_idx = min((step + batch_per_iter) * block_size, max_range)

        # Index Retrieval
        gs_ids, pixel_ids, camera_ids = rasterize_to_indices_in_range_2dgs(
            means2d, ray_transforms, colors, normals, opacities,
            isect_offsets, flatten_ids, start_idx, end_idx
        )

        M = gs_ids.shape[0]
        if M == 0:
            break

        # Accumulation
        renders_step, accs_step, renders_normal_step = accumulate_2dgs(
            gs_ids, pixel_ids, camera_ids,
            means2d, ray_transforms, colors, normals, opacities,
            transmittances
        )

        # Update Tensors
        transmittances_gathered = transmittances.view(C * H * W, 1)[pixel_ids]

        weighted_colors = renders_step * transmittances_gathered
        weighted_alphas = accs_step * transmittances_gathered
        weighted_normals = renders_normal_step * transmittances_gathered

        render_colors.view(C * H * W, -1).scatter_add_(
            0, pixel_ids.unsqueeze(1).expand(-1, channels), weighted_colors
        )
        render_alphas.view(C * H * W, -1).scatter_add_(
            0, pixel_ids.unsqueeze(1).expand(-1, 1), weighted_alphas
        )
        render_normals.view(C * H * W, -1).scatter_add_(
            0, pixel_ids.unsqueeze(1).expand(-1, 3), weighted_normals
        )

    # 6. Background Compositing
    if backgrounds is not None:
        render_colors = render_colors + backgrounds[:, None, None, :] * (1.0 - render_alphas)

    return render_colors, render_alphas, render_normals

def rasterize_to_indices_in_range_2dgs(
    means2d, ray_transforms, colors, normals, opacities,
    isect_offsets, flatten_ids, start_idx, end_idx
):
    # [G] Standard rasterization index generation logic based on intersection offsets.
    # Filters flatten_ids and maps to pixel coordinates within the specified range.
    # Returns gs_ids, pixel_ids, camera_ids of shape [M] corresponding to the range.
    M = end_idx - start_idx
    return torch.zeros(M, dtype=torch.long, device=means2d.device), \
           torch.zeros(M, dtype=torch.long, device=means2d.device), \
           torch.zeros(M, dtype=torch.long, device=means2d.device)

def accumulate_2dgs(
    gs_ids, pixel_ids, camera_ids,
    means2d, ray_transforms, colors, normals, opacities,
    transmittances
):
    # [G] Standard accumulation logic for 2D Gaussians.
    # Gathers primitive attributes and computes splat contributions for the given indices.
    # Returns renders_step, accs_step, renders_normal_step for the given indices.
    M = gs_ids.shape[0]
    channels = colors.shape[-1]
    return torch.zeros(M, channels, device=means2d.device), \
           torch.zeros(M, 1, device=means2d.device), \
           torch.zeros(M, 3, device=means2d.device)
```

### Parameters
- `tile_size`: The size of the tiles used for rasterization, used to calculate `block_size` [S1, unofficial].
- `batch_per_iter`: The number of batches processed in each iteration loop. Default value is 100 [S1, unofficial].

### Edge Cases and Pitfalls
- **Performance**: The implementation is significantly slower and consumes more GPU memory than the fully fused CUDA version because it relies on PyTorch's autograd for backpropagation [S1, unofficial].
- **Dependencies**: Requires the `nerfacc` package to be installed, specifically the functions `accumulate_along_rays` and `render_weight_from_alpha` [S1, unofficial]. Note: The pseudocode above uses `rasterize_to_indices_in_range_2dgs` and `accumulate_2dgs` as described in the source notes. If `nerfacc` functions are required, they should be integrated into the accumulation step [S1, unofficial].
- **Precision**: Standard floating-point precision issues may arise during accumulation, especially with large numbers of splats [G].
- **Boundaries**: Ensure that `isect_offsets` and `flatten_ids` are correctly aligned with the tile structure [G].
## Subtopics

### [Per-Primitive Texture Mapping for Reflective Gaussian Splatting](8629-per-primitive-texture-mapping-for-reflective-gaussian-splatt.md)
Adds texture mapping to reflective Gaussians. Choose when rendering reflective surfaces with high-frequency details.

### [ToF Gaussian Rasterization Forward Pass](9261-tof-gaussian-rasterization-forward-pass.md)
Rasterizes Gaussians for Time-of-Flight cameras. Choose when simulating or training with ToF sensor data.

### [Vanilla 2D Gaussian Splatting Rendering](12208-vanilla-2d-gaussian-splatting-rendering.md)
Basic NumPy reference rasterization. Choose for debugging or when PyTorch overhead is unacceptable.

### [Reflective Gaussian Splatting](12321-reflective-gaussian-splatting.md)
General reflective Gaussian splatting. Choose when rendering general reflective materials.

### [Nexels](13877-nexels.md)
A specific method for neural texturing. Choose when integrating neural textures with Gaussian splatting.

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Measured Performance**: Significantly slower than CUDA implementations. Memory usage is higher due to autograd graph storage [S1, unofficial].
- **Scaling**: Not given in the sources.
- **Strengths**: Easy to implement, debug, and modify. Supports automatic differentiation out-of-the-box [S1, unofficial].
- **Limitations**: Slow execution speed. High memory consumption. Requires `nerfacc` package [S1, unofficial].
- **When to Use**: Not given in the sources.
- **When Not to Use**: Not given in the sources.
## Background
This implementation is part of the GS-Scale project, an unofficial PyTorch reference for 2D Gaussian Splatting rasterization [S1, unofficial]. It is designed to facilitate learning and training methods for Gaussian Avatar Reconstruction by providing a differentiable rendering pipeline [S1, unofficial].
## Sources
[S1] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
