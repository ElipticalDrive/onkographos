# Bilinear Image Sampling
## Overview
Bilinear Image Sampling extracts color values from a batch of 2D images at specified 2D pixel coordinates using bilinear interpolation [S1, unofficial]. It maps continuous texture coordinates to discrete pixel grids while maintaining spatial continuity [G]. It differs from nearest-neighbor sampling by providing smooth gradients [G].
## How it works
**Inputs:**
- `images`: A tensor of shape `[batch_size, H, W, C]`, where $H$ is height, $W$ is width, and $C$ is the number of channels [S1, unofficial].
- `xy_grid`: A tensor of shape `[N, 2]` containing $N$ 2D coordinates $(x, y)$ [S1, unofficial].
**Outputs:**
- `sampled_colors`: A tensor of shape `[N, C]` containing the interpolated color values [S1, unofficial].
**Data Structures:**
- The input images are treated as 4D tensors [S1, unofficial]. The coordinate grid is a 2D tensor of floating-point values [S1, unofficial].
**Steps:**
1. **Coordinate Adjustment**: Flip the sign of the $y$-coordinates in `xy_grid` [S1, unofficial].
2. **Reshaping**: Reshape `xy_grid` from `[N, 2]` to `[batch_size, N, 1, 2]` to broadcast across the batch dimension [S1, unofficial].
3. **Permutation**: Permute `images` from `[batch_size, H, W, C]` to `[batch_size, C, H, W]` [S1, unofficial].
4. **Interpolation**: Apply bilinear interpolation using `torch.nn.functional.grid_sample` with `mode="bilinear"` and `align_corners=True` [S1, unofficial].
5. **Reshaping Output**: Reshape the result to `[N, C]` to return the sampled colors [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def bilinear_image_sampling(images: torch.Tensor, xy_grid: torch.Tensor) -> torch.Tensor:
    # Step 1: Flip y-coordinates
    xy_grid_adjusted = xy_grid.clone()
    xy_grid_adjusted[:, 1] = -xy_grid_adjusted[:, 1]
    
    # Step 2: Reshape xy_grid to [batch_size, N, 1, 2]
    batch_size = images.shape[0]
    xy_grid_broadcast = xy_grid_adjusted.unsqueeze(0).unsqueeze(2).expand(batch_size, -1, 1, 2)
    
    # Step 3: Permute images to [batch_size, C, H, W]
    images_permuted = images.permute(0, 3, 1, 2)
    
    # Step 4: Bilinear interpolation
    sampled = F.grid_sample(
        images_permuted,
        xy_grid_broadcast,
        mode="bilinear",
        align_corners=True
    )
    
    # Step 5: Reshape output to [N, C]
    # sampled shape is [batch_size, C, 1, N]
    sampled_colors = sampled.squeeze(2).permute(0, 2, 1)
    return sampled_colors[0]
```
**Parameters:**
- `align_corners`: Boolean, default `True`. Ensures corner pixels align with grid boundaries during interpolation, preventing coordinate scaling artifacts at image edges [S1, unofficial].
- `mode`: String, default `"bilinear"`. Specifies the interpolation kernel [S1, unofficial].
**Edge Cases and Pitfalls:**
- **Coordinate Range**: `grid_sample` expects coordinates in the range $[-1, 1]$ [G]. If `xy_grid` contains pixel indices, they must be normalized to $[-1, 1]$ before sampling [G].
- **Boundary Handling**: With `align_corners=True`, coordinates outside $[-1, 1]$ return padding values (usually 0) [G].
- **Precision**: Floating-point precision in coordinate calculation can lead to slight misalignments; `align_corners=True` mitigates this for integer pixel centers [S1, unofficial].
## Subtopics

### [Summed-Area Table (SAT) Construction](24463-summed-area-table-sat-construction.md)
A Summed-Area Table (SAT) is a 2D grid data structure where each cell stores the cumulative sum of all elements in a source table from the origin to that cell, enabling constant-time filtering of arbitrary rectangular regions. It is primarily used in pre-integrated volume rendering to efficiently sample 2D transfer functions, allowing for accurate integration of color and opacity over texture coordinates [G]. Unlike standard mip-maps which were historically preferred for filtering, SATs leverage modern GPU texture support to provide exact integral values with minimal memory overhead [G].

## Operating characteristics
- **Time Complexity**: $O(N)$ for $N$ samples, as bilinear interpolation is a constant-time operation per sample [G].
- **Memory Complexity**: $O(H \times W \times C)$ to store the input images [G].
- **Performance**: Highly efficient on GPUs due to optimized `grid_sample` kernels [G].
- **Strengths**: Smooth interpolation, easy to implement using standard libraries, supports batch processing [G].
- **Limitations**: Requires coordinate normalization; `align_corners=True` may cause slight distortion at edges compared to `align_corners=False` for non-integer coordinates [G].
## Background
This method is part of the broader volume rendering pipeline, specifically within the sampling stage where texture coordinates are mapped to color values [S1, unofficial]. It is commonly used in neural radiance fields (NeRF) and other implicit rendering techniques where environmental maps or transfer functions are sampled [G].
## Sources
[S1] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
