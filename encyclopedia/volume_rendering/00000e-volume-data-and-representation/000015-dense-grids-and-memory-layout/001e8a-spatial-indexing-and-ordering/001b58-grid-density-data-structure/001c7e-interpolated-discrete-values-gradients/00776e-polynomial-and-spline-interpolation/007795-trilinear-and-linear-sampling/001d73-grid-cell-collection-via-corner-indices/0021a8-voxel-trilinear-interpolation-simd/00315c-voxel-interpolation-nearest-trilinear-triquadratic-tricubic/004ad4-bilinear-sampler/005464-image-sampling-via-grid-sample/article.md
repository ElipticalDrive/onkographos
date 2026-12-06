# Image Sampling via Grid Sample
## Overview
This method samples image colors at specific 2D pixel coordinates using PyTorch's `grid_sample` function with bilinear interpolation [S1, unofficial].
## How it works
**Inputs:**
- `images`: A tensor containing image data.
- `xy_grid`: A tensor containing 2D pixel coordinates for sampling [S1, unofficial].
**Outputs:**
- `sampled_colors`: A flattened tensor of sampled color values [S1, unofficial].
**Data Structures:**
- `xy_grid`: Contains normalized 2D coordinates $(x, y)$ [S1, unofficial].
**Steps:**
1. Extract `batch_size` and `spatial_size` from the `images` tensor [S1, unofficial].
2. Reshape `xy_grid` to `(batch_size, -1, 1, 2)` and negate it [S1, unofficial].
3. Permute `images` to `(0, 3, 1, 2)` format [S1, unofficial].
4. Call `torch.nn.functional.grid_sample` with `aligned_corners=True` and `mode='bilinear'` [S1, unofficial].
5. Permute the result back to `(0, 2, 3, 1)` and view as `(-1, images.shape[-1])` [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def image_sampling_via_grid_sample(images: torch.Tensor, xy_grid: torch.Tensor) -> torch.Tensor:
    # 1. Extract batch_size and spatial_size
    batch_size = images.shape[0]
    spatial_size = images.shape[1:3]
    
    # 2. Reshape xy_grid to (batch_size, -1, 1, 2) and negate
    xy_grid_reshaped = xy_grid.view(batch_size, -1, 1, 2)
    xy_grid_negated = -xy_grid_reshaped
    
    # 3. Permute images to (0, 3, 1, 2) format
    images_permuted = images.permute(0, 3, 1, 2)
    
    # 4. Call grid_sample with aligned corners and bilinear mode
    sampled = F.grid_sample(
        images_permuted,
        xy_grid_negated,
        mode='bilinear',
        align_corners=True
    )
    
    # 5. Permute result back to (0, 2, 3, 1) and view as (-1, images.shape[-1])
    sampled_permuted = sampled.permute(0, 2, 3, 1)
    sampled_colors = sampled_permuted.view(-1, images.shape[-1])
    
    return sampled_colors
```
**Edge Cases and Pitfalls:**
- `align_corners` must be set to `True` as specified in the source [S1, unofficial].
- The `xy_grid` tensor must be reshaped to `(batch_size, -1, 1, 2)` before negation to match the expected input dimensions for `grid_sample` [S1, unofficial].
- The batch dimension must be preserved through permutation and reshaping operations to prevent shape mismatches during sampling [S1, unofficial].
## Subtopics

### [SRNO3D Query RGB](22967-srno3d-query-rgb.md)
SRNO3D Query RGB samples 3D feature maps at query coordinates by weighting eight corner samples according to the relative volume of the sub-cells they represent, then adding a residual from bilinear upsampling of the input. It differs from standard Image Sampling via Grid Sample by incorporating spatial volume awareness into the sampling weights. Choose this variant when volume-aware feature aggregation is required rather than standard coordinate-based color sampling.

## Operating characteristics
Time and memory complexity, measured performance, scaling behavior, strengths, limitations, and usage recommendations are not given in the sources [S1, unofficial].
## Background
The method is implemented in the `l3d_assignment3` repository [S1, unofficial].
## Sources
[S1] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
