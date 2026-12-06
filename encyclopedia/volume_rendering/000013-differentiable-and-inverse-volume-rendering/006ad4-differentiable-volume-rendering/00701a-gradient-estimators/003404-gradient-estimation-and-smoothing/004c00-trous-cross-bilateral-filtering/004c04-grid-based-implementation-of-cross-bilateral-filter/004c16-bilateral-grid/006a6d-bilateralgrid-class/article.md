# BilateralGrid Class

Also called: Bilateral Grid Slicing

## Overview
The `BilateralGrid` class is a PyTorch module that implements a grid-based cross-bilateral filter for efficient color correction [S1, S2, unofficial]. It solves the problem of applying spatially and color-adaptive affine transformations to input images by storing transformation parameters in a sparse 5D tensor and retrieving them via trilinear interpolation [S2, unofficial]. It differs from standard bilateral filtering by operating on a pre-computed grid of affine matrices rather than computing weights on the fly, enabling high-performance inference in rendering pipelines [S2, unofficial].

## How it works
The method operates by initializing a 5D grid of affine transformation parameters, normalizing input coordinates into the grid's coordinate space, sampling the grid using bilinear interpolation, and applying the resulting affine transforms to the input colors [S2, unofficial].

### Inputs and Outputs
- **Inputs**:
  - `grids`: A 5-D tensor of shape `(N, 12, L, H, W)` containing the bilateral grid parameters [S1, S2, unofficial].
  - `rgb`: Input color tensor of shape `(..., H, W, 3)` representing RGB values [S2, unofficial].
  - `grid_idx` (optional): Indices to select specific grids from `N` [S2, unofficial].
- **Outputs**:
  - `rgb_out`: Transformed color tensor of shape `(..., H, W, 3)` [S2, unofficial].

### Data Structures
The bilateral grid is stored as a 5-D tensor with the following layout [S1, S2, unofficial]:
- **Shape**: `(N, 12, L, H, W)`
- **N**: Number of bilateral grids (e.g., number of views) [S1, S2, unofficial].
- **12**: Number of affine coefficients per cell, representing a flattened $3 \times 4$ affine transformation matrix [S1, S2, unofficial].
- **L**: Guidance dimension size (grayscale/luma) [S1, S2, unofficial].
- **H**: Grid height (spatial Y) [S1, S2, unofficial].
- **W**: Grid width (spatial X) [S1, S2, unofficial].
The module also maintains a buffer `rgb2gray_weight` defined as the tensor `[[0.299, 0.587, 0.114]]` for BT.601 RGB-to-gray conversion [S1, unofficial].

### Parameters
- `num` (int): The number of bilateral grids/views [S1, unofficial].
- `grid_X` (int): Grid width $W$. Default: 16 [S2, unofficial].
- `grid_Y` (int): Grid height $H$. Default: 16 [S2, unofficial].
- `grid_W` (int): Grid guidance dimension $L$. Default: 8 [S1, S2, unofficial].

### Initialization
The grid is initialized as an identity affine transformation repeated across all spatial and guidance dimensions [S2, unofficial]. The identity matrix parameters are flattened into a 12-element vector: `[1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0]` [S2, unofficial].

### Steps
1. **Coordinate Rescaling**: Rescale spatial coordinates $xy$ from the range $[0, 1]$ to $[-1, 1]$ using the formula [S2, unofficial]:
   $$xy_{rescaled} = (xy - 0.5) \times 2$$
2. **Grayscale Conversion**: Convert input RGB values to grayscale guidance using BT.601 weights [S2, unofficial]:
   $$gray = (R \times 0.299 + G \times 0.587 + B \times 0.114) \times 2.0 - 1.0$$
   This maps the guidance value to the range $[-1, 1]$ [S2, unofficial].
3. **Grid Coordinate Formation**: Concatenate the rescaled spatial coordinates and the grayscale guidance to form the 3D slicing coordinates [S2, unofficial]:
   $$grid_{xyz} = [grid_{xy}, grid_z]$$
   where $grid_{xy}$ are the rescaled spatial coordinates and $grid_z$ is the grayscale guidance [S2, unofficial].
4. **Grid Sampling**: Sample the grid values at the slicing coordinates using bilinear interpolation with aligned corners and border padding [S2, unofficial]:
   $$affine_{mats} = \text{grid\_sample}(grids, grid_{xyz}, \text{mode}="bilinear", \text{align\_corners}=\text{True}, \text{padding\_mode}="border")$$
   The output shape is `(..., 12)` [S2, unofficial].
5. **Reshaping**: Reshape the sampled affine matrices from shape `(..., 12)` to `(..., 3, 4)` to represent $3 \times 4$ affine transformation matrices [S2, unofficial].
6. **Affine Transformation**: Apply the retrieved affine transformation to the input RGB color [S2, unofficial]:
   $$rgb_{out} = M_{0:3} \times rgb + M_{3}$$
   where $M$ is the $3 \times 4$ affine matrix, $M_{0:3}$ are the first three columns (linear transform), and $M_{3}$ is the fourth column (translation) [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

class BilateralGrid(torch.nn.Module):
    def __init__(self, num=1, grid_X=16, grid_Y=16, grid_W=8):
        super().__init__()
        self.num = num
        self.grid_X = grid_X
        self.grid_Y = grid_Y
        self.grid_W = grid_W
        # Identity affine transformation flattened: [1,0,0, 0,1,0, 0,0,1, 0,0,0]
        identity_params = torch.tensor([1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0])
        # Shape: (N, 12, L, H, W)
        self.grids = torch.nn.Parameter(
            identity_params.view(1, 12, 1, 1, 1).repeat(num, 1, grid_W, grid_Y, grid_X)
        )
        # BT.601 weights for RGB to Gray
        self.rgb2gray_weight = torch.tensor([[0.299, 0.587, 0.114]])

    def forward(self, rgb, grid_idx=None):
        """
        Args:
            rgb: Input color tensor of shape (..., H, W, 3) with values in [0, 1]
            grid_idx: Optional index to select specific grid from N. 
                      If None, assumes single grid or broadcasts.
        Returns:
            rgb_out: Transformed color tensor of shape (..., H, W, 3)
        """
        # 1. Grayscale Conversion
        # gray = (R * 0.299 + G * 0.587 + B * 0.114) * 2.0 - 1.0
        gray = torch.sum(rgb * self.rgb2gray_weight, dim=-1, keepdim=True) * 2.0 - 1.0  # (..., H, W, 1)

        # 2. Spatial Coordinate Generation and Rescaling
        H, W = rgb.shape[-3], rgb.shape[-2]
        y_coords = torch.linspace(0, 1, H, device=rgb.device)
        x_coords = torch.linspace(0, 1, W, device=rgb.device)
        xx, yy = torch.meshgrid(x_coords, y_coords, indexing='xy')
        spatial_coords = torch.stack([xx, yy], dim=-1).unsqueeze(0)  # (1, H, W, 2)
        xy_rescaled = (spatial_coords - 0.5) * 2  # (1, H, W, 2)

        # 3. Form 3D slicing coordinates [x, y, z]
        # Broadcast spatial coords to match batch dim
        batch_size = rgb.shape[0] if rgb.dim() > 3 else 1
        grid_xy = xy_rescaled.expand(batch_size, H, W, 2)
        grid_z = gray
        grid_xyz = torch.cat([grid_xy, grid_z], dim=-1)  # (B, H, W, 3)

        # 4. Handle grid_idx pitfall: avoid tensor indexing if unique index
        if grid_idx is not None and grid_idx.numel() == 1:
            current_grids = self.grids[grid_idx.item()]
        else:
            current_grids = self.grids  # (N, 12, L, H, W)

        # 5. Grid Sampling
        # F.grid_sample expects grid of shape (N, H_out, W_out, D_out, 3)
        # We reshape grid_xyz to (B, H, W, 1, 3) to sample at D_out=1
        grid_xyz_3d = grid_xyz.view(grid_xyz.shape[0], H, W, 1, 3)
        # Expand current_grids to match batch if N=1
        if current_grids.shape[0] == 1:
            current_grids = current_grids.expand(grid_xyz.shape[0], -1, -1, -1, -1)
        affine_mats = F.grid_sample(
            current_grids, grid_xyz_3d, mode="bilinear",
            align_corners=True, padding_mode="border"
        )  # (B, 12, H, W, 1)

        # 6. Reshape and Apply Affine Transformation
        affine_mats = affine_mats.squeeze(-1).permute(0, 2, 3, 1)  # (B, H, W, 12)
        affine_mats = affine_mats.view(-1, 3, 4)  # (B*H*W, 3, 4)
        rgb_flat = rgb.view(-1, 3)

        # rgb_out = M[0:3] * rgb + M[3]
        linear_part = torch.bmm(affine_mats[:, :3, :], rgb_flat.unsqueeze(-1)).squeeze(-1)
        translation_part = affine_mats[:, 3, :]
        rgb_out_flat = linear_part + translation_part

        # Reshape back to original spatial dimensions
        rgb_out = rgb_out_flat.view(rgb.shape)
        return rgb_out
```

### Edge Cases and Pitfalls
- **Boundaries**: Border padding is used during grid sampling to handle coordinates outside the $[-1, 1]$ range [S2, unofficial].
- **Memory Overhead**: If `grid_idx` contains a unique index for all pixels from a single view, the implementation avoids tensor indexing to prevent data copy and extra memory overhead [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The Bilateral Grid class is implemented as a PyTorch module for efficient color correction [S1, S2, unofficial]. It is used in projects like Difix3D and AnySplat for feed-forward 3D Gaussian Splatting and color correction [S1, S2, unofficial].

## Sources
[S1] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
[S2] InternRobotics/AnySplat, https://github.com/InternRobotics/AnySplat, fetched 2026-10-27 (unofficial)
