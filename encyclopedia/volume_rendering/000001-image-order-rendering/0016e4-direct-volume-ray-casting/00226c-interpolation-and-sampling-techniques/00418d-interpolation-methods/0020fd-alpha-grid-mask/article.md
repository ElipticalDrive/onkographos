# Alpha Grid Mask

Also called: Alpha Grid Mask Sampling, Alpha Volume Sampling

## Overview
Alpha Grid Mask is a module that samples alpha (opacity) values from a precomputed 3D alpha volume using grid sampling with normalized coordinates [S1, S2, S3, unofficial]. It enables ray filtering based on opacity by providing efficient access to alpha values at arbitrary 3D coordinates [S2, unofficial]. It sets itself apart from sibling interpolation methods by specifically targeting the extraction of scalar alpha values for culling or masking purposes, leveraging hardware-accelerated grid sampling routines [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of 3D sample coordinates $\mathbf{xyz}_{sampled}$ (shape $[N, 3]$ or batched $[B, N, 3]$) and an internal state containing the alpha volume and bounding box [S1, S2, unofficial].
- Output: A tensor of sampled alpha values $\alpha$ (shape $[N]$ or $[B, N]$) [S1, S3, unofficial].

**Data Structures:**
The module maintains the following fields [S2, S3, unofficial]:
- `device`: The computational device (e.g., CUDA) [S1, unofficial].
- `aabb`: Axis-aligned bounding box, a tensor of shape $[2, 3]$ defining the minimum and maximum coordinates of the volume [S1, S2, S3, unofficial].
- `aabbSize`: Tensor of shape $[3]$, computed as $\mathbf{aabb}[1] - \mathbf{aabb}[0]$ [S2, S3, unofficial].
- `invgridSize`: Tensor of shape $[3]$, computed as $2.0 / \mathbf{aabbSize}$ [S1, S2, unofficial].
- `alpha_volume`: A 3D tensor storing the alpha values. The shape is typically $[1, 1, H, W, D]$ or $[1, 1, D, H, W]$ depending on the library's channel-first convention [S2, S3, unofficial].
- `gridSize`: A LongTensor of shape $[3]$ representing the dimensions $(H, W, D)$ of the alpha volume [S2, S3, unofficial].

**Steps:**
1. **Normalize Coordinates**: Map the input world-space coordinates $\mathbf{xyz}_{sampled}$ to the $[-1, 1]$ range expected by the grid sampler [S1, S2, S3, unofficial].
   $$ \mathbf{xyz}_{norm} = (\mathbf{xyz}_{sampled} - \mathbf{aabb}[0]) \times \mathbf{invgridSize} - 1 $$
   Here, $\mathbf{aabb}[0]$ is the minimum corner $[x_{min}, y_{min}, z_{min}]$ [S1, S2, S3, unofficial].
2. **Reshape for Sampling**: Reshape $\mathbf{xyz}_{norm}$ to match the input format required by the grid sampling function, typically $[1, N, 1, 1, 3]$ where $N$ is the number of points [S1, S2, S3, unofficial].
3. **Grid Sample**: Perform trilinear interpolation using the library's grid sampling function (e.g., `F.grid_sample` in PyTorch) with `align_corners=True` [S1, S2, S3, unofficial].
   $$ \alpha_{raw} = \text{grid\_sample}(\text{alpha\_volume}, \mathbf{xyz}_{norm}, \text{align\_corners}=\text{True}) $$
4. **Reshape Output**: Flatten the result to return a 1D tensor of alpha values [S1, S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

class AlphaGridMask:
    def __init__(self, alpha_volume, aabb, device='cuda'):
        self.device = device
        self.aabb = aabb.to(device)
        self.aabbSize = self.aabb[1] - self.aabb[0]
        self.invgridSize = 2.0 / self.aabbSize
        self.alpha_volume = alpha_volume.to(device)
        self.gridSize = torch.tensor(alpha_volume.shape[-3:], dtype=torch.long, device=device)

    def normalize_coord(self, xyz_sampled):
        return (xyz_sampled - self.aabb[0]) * self.invgridSize - 1

    def sample_alpha(self, xyz_sampled):
        xyz_norm = self.normalize_coord(xyz_sampled)
        xyz_norm = xyz_norm.view(1, -1, 1, 1, 3)
        alpha_vals = F.grid_sample(self.alpha_volume, xyz_norm, align_corners=True).view(-1)
        return alpha_vals
```

**Parameters:**
- `device`: The device for tensor operations (e.g., 'cuda') [S1, unofficial].
- `aabb`: Axis-aligned bounding box defined by min and max coordinates [S1, unofficial].
- `alpha_volume`: 3D tensor of alpha values [S1, unofficial].

**Edge Cases and Pitfalls:**
- **`invgridSize` Shape**: When `aabbSize` is a tensor of shape $[3]$, `invgridSize` also becomes shape $[3]$ [S2, unofficial].
- **Broadcasting**: The normalization step $(\mathbf{xyz}_{sampled} - \mathbf{aabb}[0]) \times \mathbf{invgridSize}$ relies on broadcasting to apply per-dimension scaling [S2, unofficial].
- **Alignment**: The use of `align_corners=True` affects how the corners of the grid map to the normalized coordinates and must be consistent with how the volume was constructed [S1, S2, S3, unofficial].
- **Coordinate Bounds**: Coordinates outside the $[-1, 1]$ normalized range will result in zero or boundary values depending on the grid sampler's padding mode [G].

## Subtopics

### [Sample Opacities from Mask](2510-sample-opacities-from-mask.md)
Samples opacity values from a mask volume for each point position, mapping raw mask values to a specified opacity range. It builds on Alpha Grid Mask by providing the specific interpolation and scaling logic required to convert raw mask data into usable opacity values for volume rendering or culling.

## Operating characteristics
- **Time Complexity**: $O(N)$ for $N$ sample points, as each point requires a constant number of arithmetic operations for normalization and a single grid sampling call [G].
- **Memory Complexity**: $O(H \times W \times D)$ to store the alpha volume, where $H, W, D$ are the volume dimensions [S2, S3, unofficial].
- **Performance**: Efficient due to the use of hardware-accelerated grid sampling (e.g., PyTorch's `F.grid_sample`) [S2, unofficial].
- **Strengths**: Fast, differentiable (if using PyTorch), and easy to integrate into neural rendering pipelines [S1, S2, unofficial].
- **Limitations**: Requires the alpha volume to be precomputed and stored in memory [S1, S2, unofficial].

## Background
Alpha Grid Mask is used in neural radiance field and tensor factorization methods to efficiently sample opacity values for ray marching [S1, S2, unofficial].

## Sources
[S1] Nemo1999/Joint-TensoRF, https://github.com/Nemo1999/Joint-TensoRF, fetched 2026-10-27 (unofficial)
[S2] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S3] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
