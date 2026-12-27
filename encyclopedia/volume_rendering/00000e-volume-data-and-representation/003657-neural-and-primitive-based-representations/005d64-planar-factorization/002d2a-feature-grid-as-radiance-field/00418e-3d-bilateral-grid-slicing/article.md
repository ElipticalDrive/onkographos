# 3D Bilateral Grid Slicing

Also called: 3D Bilateral Grid, Bilateral Grid Color Correction, Bilateral Grid Slicing, Bilateral Guided Radiance Field Processing, BilateralGrid.forward

## Overview
3D Bilateral Grid Slicing is a technique for storing and retrieving spatially-varying affine transformations conditioned on 2D spatial coordinates and a color guidance dimension, primarily used for color correction or style transfer in neural rendering [S1, unofficial][S2, unofficial][S4, unofficial][S5, unofficial]. It solves the problem of view-dependent color correction by learning a continuous function that maps pixel coordinates and colors to affine matrices, allowing efficient approximation of non-linear color transformations like Image Signal Processing (ISP) [S2, unofficial][S3, unofficial][S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Spatial coordinates $xy$ in range $[0, 1]$, RGB color values in range $[0, 1]$, and optional grid indices $idx$ for multi-view scenarios [S2, unofficial][S4, unofficial][S5, unofficial].
*   **Output:** Transformed RGB colors and the corresponding $3 \times 4$ affine transformation matrices [S2, unofficial][S4, unofficial][S5, unofficial].

**Data Structures:**
The bilateral grid is stored as a 5-D tensor `grids` with shape $(N, 12, L, H, W)$ [S2, unofficial][S4, unofficial][S5, unofficial]:
*   $N$: Number of grids (views).
*   $12$: Number of coefficients per affine matrix (flattened $3 \times 4$ matrix).
*   $L$: Guidance dimension size (default/typical value: 8) [S3, unofficial][S4, unofficial][S5, unofficial].
*   $H$: Grid height (default/typical value: 16) [S3, unofficial][S4, unofficial][S5, unofficial].
*   $W$: Grid width (default/typical value: 16) [S3, unofficial][S4, unofficial][S5, unofficial].

**Parameters:**
*   `grid_X` (int): Grid width $W$. Default: 16 [S3, unofficial][S4, unofficial][S5, unofficial].
*   `grid_Y` (int): Grid height $H$. Default: 16 [S3, unofficial][S4, unofficial][S5, unofficial].
*   `grid_W` (int): Grid guidance dimension $L$. Default: 8 [S3, unofficial][S4, unofficial][S5, unofficial].

**Initialization:**
The grid is initialized with identity affine transformations repeated across all spatial and guidance cells [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial]. The identity affine matrix is a 12-element vector $[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]$ [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].

**Steps:**
1.  **Initialize Grid:** Create a tensor of shape $(N, 12, L, H, W)$ filled with the identity affine parameters [S2, unofficial][S4, unofficial][S5, unofficial].
2.  **Compute Guidance:** Convert input RGB values to a grayscale guidance coordinate $z$ using BT.601 weights [S1, unofficial][S2, unofficial][S4, unofficial][S5, unofficial]:
    $$ z = 2.0 \times (0.299 R + 0.587 G + 0.114 B) - 1.0 $$
    This maps RGB $[0, 1]$ to guidance $[-1, 1]$ [S2, unofficial][S4, unofficial][S5, unofficial].
3.  **Rescale Spatial Coordinates:** Rescale spatial coordinates $xy$ from $[0, 1]$ to $[-1, 1]$ for grid sampling [S1, unofficial][S2, unofficial][S4, unofficial]:
    $$ xy_{scaled} = (xy - 0.5) \times 2 $$
4.  **Construct Sampling Coordinates:** Concatenate the rescaled spatial coordinates $xy_{scaled}$ and the guidance coordinate $z$ to form 3D coordinates $xyz$ of shape $(..., 3)$ [S2, unofficial][S4, unofficial].
5.  **Handle Multi-View Indexing:** If grid indices $idx$ are provided and contain a single unique view, unsqueeze batch dimensions and use that grid directly to avoid tensor indexing overhead; otherwise, flatten and index the grid batch by $idx$ [S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
6.  **Sample Grid:** Perform trilinear interpolation using `F.grid_sample` with `mode='trilinear'`, `align_corners=True`, and `padding_mode='border'` to extract the 12 coefficients for each coordinate [S2, unofficial][S4, unofficial].
7.  **Reshape Matrices:** Permute and reshape the sampled coefficients from shape $(N, 12, H_{out}, W_{out}, L_{out})$ to $(N, H_{out}, W_{out}, L_{out}, 12)$ and then into $3 \times 4$ affine matrices [S2, unofficial][S4, unofficial][S5, unofficial].
8.  **Apply Transformation:** Apply the affine transformation to the input RGB values [S3, unofficial][S5, unofficial]:
    $$ C_{out} = M_{3\times3} C_{in} + T_{3\times1} $$
    where $M$ is the first 3 columns of the affine matrix and $T$ is the last 3 elements [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def init_bilateral_grid(num_views, grid_X=16, grid_Y=16, grid_W=8):
    """Initialize a 3D bilateral grid with identity affine transformations."""
    identity_affine = torch.tensor([1., 0, 0, 0, 0, 1., 0, 0, 0, 0, 1., 0.])
    grid_flat = identity_affine.repeat(num_views, grid_W * grid_Y * grid_X, 1)
    grid = grid_flat.reshape(num_views, grid_W, grid_Y, grid_X, 12)
    grid = grid.permute(0, 4, 1, 2, 3)
    return grid

def slice_bilateral_grid(grids, xy, rgb, idx=None):
    """
    Slice a 3D bilateral grid to retrieve affine transformations.
    
    Args:
        grids: Tensor of shape (N, 12, L, H, W)
        xy: Spatial coordinates of shape (..., 2) in range [0, 1]
        rgb: RGB values of shape (..., 3) in range [0, 1]
        idx: Optional grid indices of shape (...)
        
    Returns:
        affine_mats: Tensor of shape (..., 3, 4)
    """
    if idx is not None:
        unique_idx = torch.unique(idx)
        if len(unique_idx) == 1:
            grid = grids[unique_idx.item()]
            xy = xy.unsqueeze(0)
            rgb = rgb.unsqueeze(0)
        else:
            if idx.ndim == 4:
                idx = idx[:, 0, 0, 0]
            elif idx.ndim == 3:
                idx = idx[:, 0, 0]
            elif idx.ndim == 2:
                idx = idx[:, 0]
            grid = grids[idx]

    weights = torch.tensor([0.299, 0.587, 0.114])
    guidance = (rgb @ weights) * 2.0 - 1.0
    xy_scaled = (xy - 0.5) * 2
    coords = torch.cat([xy_scaled, guidance], dim=-1)

    sampled = F.grid_sample(grid, coords, mode='trilinear', align_corners=True, padding_mode='border')
    sampled = sampled.permute(0, 2, 3, 4, 1)
    affine_mats = sampled.reshape(*sampled.shape[:-1], 3, 4)
    return affine_mats

def apply_affine_transform(affine_mats, rgb):
    """Apply affine transformation to RGB values."""
    M = affine_mats[..., :3]
    T = affine_mats[..., 3]
    return torch.matmul(M, rgb.unsqueeze(-1)).squeeze(-1) + T
```

**Edge Cases and Pitfalls:**
*   Input dimensions must be 2D, 3D, 4D, or 5D; otherwise a `ValueError` is raised [S1, unofficial][S4, unofficial].
*   When `grid_idx` contains a unique index, tensor indexing is bypassed to prevent data copy and extra memory overhead [S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].
*   Precision and boundary handling rely on `align_corners=True` and `padding_mode='border'` during sampling [S2, unofficial][S4, unofficial].

## Subtopics

### [Low-rank 4D Bilateral Grid](10587-low-rank-4d-bilateral-grid.md)
The Low-rank 4D Bilateral Grid is a memory-efficient variant of the 3D Bilateral Grid Slicing method that extends color transformation to 3D spatial coordinates and a guidance dimension (typically grayscale intensity derived from RGB). It solves the problem of view-dependent color correction and appearance modeling in neural rendering by approximating a continuous function that maps 3D position $(x, y, z)$ and color guidance $w$ to affine transformation matrices. It sets itself apart from its parent, 3D Bilateral Grid Slicing, by operating in 4D space (3D spatial + 1D guidance) and using Canonical Polyadic (CP) decomposition to store the grid factors, significantly reducing memory usage and computation costs compared to a dense 4D grid.

## Operating characteristics
**Time and Memory Complexity:**
*   Memory complexity is $O(N \cdot 12 \cdot L \cdot H \cdot W)$ for storing the grid parameters [S2, unofficial].
*   Time complexity is dominated by `F.grid_sample`, which is $O(N \cdot m \cdot h \cdot w)$ for sampling [S2, unofficial].

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Efficiently approximates non-linear color transformations like ISP [S2, unofficial][S5, unofficial]. Allows for spatially-varying color correction [S1, unofficial][S4, unofficial].
*   **Limitations:** Limited to 2D spatial coordinates and 1D color guidance, making it suitable for planar color correction rather than volumetric appearance modeling. Requires careful handling of multi-view indexing to avoid overhead [S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial].

**When to Use:**
Use when view-dependent color correction or style transfer is needed in neural rendering, particularly when computational efficiency is a priority and 2D spatial guidance is sufficient [S2, unofficial].

**When Not to Use:**
Do not use when full volumetric appearance modeling is required, as the method only operates on 2D spatial coordinates and a single guidance dimension [S4, unofficial].

## Background
**Origin:**
The 3D Bilateral Grid Slicing method is used in the research project 'Bilateral Guided Radiance Field Processing' for approximating ISP (Image Signal Processing) and bilateral guided training [S2, unofficial].

**History and Development:**
Not given in the sources.

**Where it is Used:**
Used in neural rendering pipelines for color correction, style transfer, and ISP approximation [S2, unofficial][S4, unofficial].

## Sources
[S1] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
[S2] nerfstudio-project/gsplat, https://github.com/nerfstudio-project/gsplat, fetched 2026-10-27 (unofficial)
[S3] yzslab/gaussian-splatting-lightning, https://github.com/yzslab/gaussian-splatting-lightning, fetched 2026-10-27 (unofficial)
[S4] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
[S5] meshroomHub/mrGSplat, https://github.com/meshroomHub/mrGSplat, fetched 2026-10-27 (unofficial)
