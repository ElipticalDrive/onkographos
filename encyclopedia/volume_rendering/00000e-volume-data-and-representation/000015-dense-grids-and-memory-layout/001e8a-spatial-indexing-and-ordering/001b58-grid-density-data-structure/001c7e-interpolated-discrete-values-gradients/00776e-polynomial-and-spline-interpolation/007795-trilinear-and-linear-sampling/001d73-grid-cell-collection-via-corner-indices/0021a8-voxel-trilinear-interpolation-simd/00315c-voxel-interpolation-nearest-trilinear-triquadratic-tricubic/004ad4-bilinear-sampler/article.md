# Bilinear Sampler

Also called: Grid Sample Wrapper, 3D/2D Grid Sampling

## Overview
The Bilinear Sampler samples values from a dense grid (image or volume) at arbitrary floating-point coordinates using bilinear (2D) or trilinear (3D) interpolation [S1, unofficial]. It handles coordinate conventions for `align_corners` and `padding_mode` while supporting 2D and 3D inputs [S1, unofficial]. It builds on [Voxel Interpolation (Nearest, Trilinear, Triquadratic, Tricubic)](6486-voxel-interpolation-nearest-trilinear-triquadratic-tricubic.md) as a specific order-1 interpolation implementation exposed via deep learning frameworks [G].

## How it works
The method maps input coordinates from pixel/voxel space to normalized grid space $[-1, 1]$, performs interpolation, and handles boundary conditions [S1, unofficial].

### Inputs and Outputs
*   **Input Grid ($I$):** A tensor of shape $(B, C, H, W)$ for 2D or $(B, C, T, H, W)$ for 3D, where $B$ is batch size, $C$ is channels, and $H, W, T$ are spatial dimensions [S1, unofficial].
*   **Coordinates ($U$):** A tensor of shape $(B, H_o, W_o, 2)$ for 2D or $(B, T_o, H_o, W_o, 3)$ for 3D, representing the sampling locations in pixel/voxel space [S1, unofficial]. For batched feature sampling, $N$ may replace spatial dimensions [S1, unofficial].
*   **Output ($O$):** A tensor of shape $(B, C, N)$ or $(B, C, H_o, W_o)$ containing the interpolated values [S1, unofficial].

### Data Structures and Layout
*   **Grid:** Stored as a contiguous tensor [G]. For 3D sampling, spatial dimensions are transposed to $(D, H, W)$ layout before sampling [S1, unofficial].
*   **Coordinates:** Stored as floating-point values in the last dimension [S1, unofficial].

### Parameters
*   **`align_corners` (bool):** Determines coordinate mapping [S1, unofficial].
    *   If `True`: The range is $[0, \text{size}-1]$ and the normalization scale is $2 / (\text{size} - 1)$ [S1, unofficial].
    *   If `False`: The range is $[0, \text{size}]$ and the normalization scale is $2 / \text{size}$ [S1, unofficial].
*   **`padding_mode` (str):** Defines behavior for coordinates outside $[-1, 1]$, defaulting to `'border'` [S1, unofficial].

### Normalization Formula
Coordinates are normalized to $[-1, 1]$ before sampling [S1, unofficial]. Let $p$ be a coordinate value (e.g., $x$) and $S$ be the corresponding grid size (e.g., $W$) [S1, unofficial].

If `align_corners` is True:
$$ p_{\text{norm}} = \frac{2 \cdot p}{S - 1} - 1 $$

If `align_corners` is False:
$$ p_{\text{norm}} = \frac{2 \cdot p}{S} - 1 $$

For 3D inputs with coordinate order $(t, x, y)$, coordinates are reordered to $(x, y, t)$ to match the grid's spatial layout [S1, unofficial].

### Steps
1.  **Preprocessing:** Clone and detach coordinates, convert to input device and dtype [S1, unofficial]. If the grid has one more dimension than coordinates, add a batch dimension to the grid using `unsqueeze(0)` [S5, unofficial]. If coordinates are 2D, add a batch dimension using `unsqueeze(0)` [S5, unofficial]. If the input is 3D, reorder coordinates from $(t, x, y)$ to $(x, y, t)$ [S1, unofficial]. Transpose the input grid spatial dimensions to $(D, H, W)$ if required [S1, unofficial].
2.  **Normalization:** Extract spatial coordinates from $U$ [S1, unofficial]. Compute scale: if `align_corners` is True, scale is $2 / \max(\text{size} - 1, 1)$ for each size in reversed(sizes); else scale is $2 / \text{size}$ [S1, unofficial]. Multiply coordinates by scale and subtract 1 [S1, unofficial]. Concatenate normalized coordinates along the last dimension to form the sampling grid $G$ [S1, unofficial].
3.  **Interpolation:** Call the underlying bilinear/trilinear sampler with the input grid $I$, sampling grid $G$, `align_corners`, and `padding_mode` [S1, unofficial]. Compute weights for the 4 (2D) or 8 (3D) surrounding grid points and return the weighted sum [G].
4.  **Post-processing:** Squeeze any singleton dimensions added during batching [S1, unofficial]. If a validity mask is requested, return a boolean mask where coordinates are within $(-1, 1)$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bilinear_sampler(input_grid, coords, align_corners=True, padding_mode='border'):
    # input_grid: Tensor of shape (B, C, H, W) or (B, C, T, H, W)
    # coords: Tensor of shape (B, H_o, W_o, 2) or (B, T_o, H_o, W_o, 3)
    
    # 1. Preprocessing
    coords = clone_and_detach(coords)
    coords = to_device_and_dtype(coords, input_grid.device, input_grid.dtype)
    
    # Handle batch dimensions
    if input_grid.dim() == coords.dim() + 1:
        input_grid = input_grid.unsqueeze(0)
    if coords.dim() == 2:
        coords = coords.unsqueeze(0)
        
    # If 3D, reorder coords from (t, x, y) to (x, y, t)
    if input_grid.dim() == 5:
        coords = coords[..., [1, 2, 0]]
        input_grid = input_grid.permute(0, 1, 4, 2, 3)
        
    # 2. Normalization
    sizes = input_grid.shape[2:]
    normalized_coords = []
    for i, size in enumerate(sizes):
        coord = coords[..., i]
        if align_corners:
            scale = 2.0 / max(size - 1, 1)
        else:
            scale = 2.0 / size
        normalized_coords.append(coord * scale - 1.0)
    grid = stack(normalized_coords, dim=-1)
    
    # 3. Interpolation
    if grid.dim() == 3:
        grid = grid.unsqueeze(1)
    elif grid.dim() == 4:
        grid = grid.unsqueeze(1)
        
    output = trilinear_sample(input_grid, grid, padding_mode)
    
    # 4. Post-processing
    output = output.squeeze(2)
    return output

def trilinear_sample(grid, coords, padding_mode):
    # coords: (B, 1, N, 1, D) or (B, 1, N, D)
    # grid: (B, C, D, H, W) or (B, C, H, W)
    # Clamp coordinates to valid range based on padding_mode
    coords = clamp(coords, -1.0, 1.0) if padding_mode == 'border' else coords
    
    # Extract integer and fractional parts
    coords_floor = floor(coords)
    coords_frac = coords - coords_floor
    
    # Compute interpolation weights
    w_x = coords_frac[..., 0]
    w_y = coords_frac[..., 1]
    w_z = coords_frac[..., 2] if coords.shape[-1] == 3 else 1.0
    
    # Gather 8 surrounding grid points and compute weighted sum
    # [G] Standard trilinear interpolation kernel implementation
    return weighted_sum
```

### Edge Cases and Pitfalls
*   **Scale Computation:** The normalization scale depends on `align_corners`: if True, scale is $2 / \max(\text{size} - 1, 1)$; if False, scale is $2 / \text{size}$ [S1, unofficial].
*   **Dimension Ordering:** For 3D inputs, coordinates are reordered from $(t, x, y)$ to $(x, y, t)$ to match the grid's spatial layout [S1, unofficial].
*   **Batch Dimension Handling:** If the grid has one more dimension than coordinates, add a batch dimension to the grid using `unsqueeze(0)` [S5, unofficial]. If coordinates are 2D, add a batch dimension using `unsqueeze(0)` [S5, unofficial].
*   **Boundary Conditions:** Coordinates outside $[-1, 1]$ are handled by `padding_mode`, which defaults to `'border'` [S1, unofficial].

## Subtopics

### [Image Sampling via Grid Sample](15200-image-sampling-via-grid-sample.md)
This method samples image colors at specific 2D pixel coordinates using PyTorch's `grid_sample` function with bilinear interpolation. It differs from the parent [Bilinear Sampler](12826-bilinear-sampler.md) by enforcing a specific coordinate transformation pipeline (negation and permutation) required by ray bundle structures [G].

### Sample Features 4D
Samples spatial features from 4D and 5D tensors at given coordinates using bilinear interpolation, returning features per point [S1, unofficial]. It wraps the standard sampler and permutes output from $(B, C, R, 1)$ to $(B, R, C)$ [S1, unofficial].

### PointRend Point Sampling
Samples features at specific 2D coordinates using `point_sample`, which wraps `grid_sample` [S6, unofficial]. It normalizes point coordinates from $[0, 1]$ to $[-1, 1]$ and supports uncertainty-based sampling with oversampling and importance sampling ratios [S6, unofficial]. It generates regular grid point coordinates and affine transformation matrices for sampling [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of sampling points [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for storing output and intermediate grid tensors [G].
*   **Performance:** Highly optimized in deep learning frameworks using CUDA kernels for GPU acceleration [G].
*   **Strengths:** Differentiable, allowing gradients to flow back to coordinates and grid values; efficient for batched operations [G].
*   **Limitations:** Requires coordinates normalized to $[-1, 1]$; boundary handling can introduce artifacts if misconfigured [G].

## Background
The Bilinear Sampler is a fundamental component in differentiable rendering and spatial transformation networks [G]. It is implemented in major deep learning frameworks such as PyTorch (`torch.nn.functional.grid_sample`) and TensorFlow (`tf.image.gridsample`) [G]. It originated from the need to make spatial transformations and feature sampling differentiable, enabling end-to-end training of models involving geometric operations [G]. It is widely used in 3D vision, neural rendering, and image registration [G].

## Sources
[S1] InternRobotics/AnySplat, https://github.com/InternRobotics/AnySplat, fetched 2026-10-27 (unofficial)
[S2] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
[S3] tomluetjen/torchskradon, https://github.com/tomluetjen/torchskradon, fetched 2026-10-27 (unofficial)
[S4] xmed-lab/DIF-Gaussian, https://github.com/xmed-lab/DIF-Gaussian, fetched 2026-10-27 (unofficial)
[S5] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S6] sxyu/pixel-nerf, https://github.com/sxyu/pixel-nerf, fetched 2026-10-26 (unofficial)
