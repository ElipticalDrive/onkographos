# Hybrid Representation - Dense Grid

Also called: Dense Grid SDF

## Overview
A hybrid representation method for 3D objects that uses trainable feature points located at voxel corners in a dense grid structure, interpolated to obtain occupancy values, and processed by small MLPs [S1, unofficial]. It addresses the trade-off between the high storage costs of discrete grids, which grow $O(N^d)$ in space complexity, and the long training and inference times of MLPs with positional encodings, making dense grids more practical for this task despite storage costs [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of 3D coordinates $\mathbf{x} \in \mathbb{R}^3$.
- Output: A scalar occupancy or signed distance value for each coordinate.

**Data Structures:**
- **Grid ($G$):** A 3D tensor storing trainable feature vectors at each voxel corner. The resolution is determined by the level of detail (LOD) parameters [S1, unofficial].
- **Transform Matrix ($M$):** A $4 \times 4$ matrix mapping normalized grid coordinates to the object's bounding box $[b_{min}, b_{max}]^3$ [S1, unofficial].

**Parameters:**
- `base_lod`: Base level of detail exponent, typically $2^2 = 4$ [S1, unofficial].
- `num_lod`: Number of levels of detail, typically 5 [S1, unofficial].
- `grid_dim`: Dimensionality of the grid, fixed at 3 [S1, unofficial].
- `interpolation_type`: Interpolation method, typically 'trilinear' [S1, unofficial].

**Steps:**
1. **Coordinate Transformation:** Map input points to normalized grid coordinates using the inverse of the transform matrix $M$. The forward transform scales coordinates by $\frac{b_{max} - b_{min}}{res}$ and translates by $b_{min}$ [S1, unofficial].
2. **Trilinear Interpolation:** For each normalized point, compute the 8 surrounding voxel corner indices. Calculate interpolation weights from the fractional coordinates. Retrieve the feature vectors at these corners and compute the weighted sum to obtain the interpolated feature vector [S1, unofficial].
3. **MLP Processing:** Feed the interpolated feature vector through a small MLP (e.g., a linear layer `fc1`) to produce the final output value [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class HybridDenseGrid(nn.Module):
    def __init__(self, res, feat_dim, base_lod=4, num_lod=5, grid_dim=3):
        super().__init__()
        self.res = res
        self.feat_dim = feat_dim
        self.base_lod = base_lod
        self.num_lod = num_lod
        self.grid_dim = grid_dim
        self.grid = nn.Parameter(torch.randn(res, res, res, feat_dim))
        self.fc1 = nn.Linear(feat_dim, 1)
        self.transform_matrix = None

    def trilinear_interpolation(self, points, grid, res):
        # Scale points to grid indices [0, res-1]
        x = points[:, 0] * (res - 1)
        y = points[:, 1] * (res - 1)
        z = points[:, 2] * (res - 1)

        # Get floor indices and clamp to valid range
        x1 = torch.clamp(torch.floor(x).long(), 0, res - 1)
        y1 = torch.clamp(torch.floor(y).long(), 0, res - 1)
        z1 = torch.clamp(torch.floor(z).long(), 0, res - 1)

        # Get ceil indices
        x2 = torch.clamp(x1 + 1, 0, res - 1)
        y2 = torch.clamp(y1 + 1, 0, res - 1)
        z2 = torch.clamp(z1 + 1, 0, res - 1)

        # Compute fractional weights
        dx = x - x1.float()
        dy = y - y1.float()
        dz = z - z1.float()

        # Flatten grid for indexing
        grid_flat = grid.reshape(-1, self.feat_dim)

        # Helper to compute flattened index
        def get_idx(x, y, z):
            return x + y * res + z * res * res

        # Gather 8 corner features
        idx1 = get_idx(x1, y1, z1)
        idx2 = get_idx(x2, y1, z1)
        idx3 = get_idx(x1, y2, z1)
        idx4 = get_idx(x2, y2, z1)
        idx5 = get_idx(x1, y1, z2)
        idx6 = get_idx(x2, y1, z2)
        idx7 = get_idx(x1, y2, z2)
        idx8 = get_idx(x2, y2, z2)

        f1 = grid_flat[idx1]
        f2 = grid_flat[idx2]
        f3 = grid_flat[idx3]
        f4 = grid_flat[idx4]
        f5 = grid_flat[idx5]
        f6 = grid_flat[idx6]
        f7 = grid_flat[idx7]
        f8 = grid_flat[idx8]

        # Trilinear interpolation weights
        w1 = (1 - dx) * (1 - dy) * (1 - dz)
        w2 = dx * (1 - dy) * (1 - dz)
        w3 = (1 - dx) * dy * (1 - dz)
        w4 = dx * dy * (1 - dz)
        w5 = (1 - dx) * (1 - dy) * dz
        w6 = dx * (1 - dy) * dz
        w7 = (1 - dx) * dy * dz
        w8 = dx * dy * dz

        # Weighted sum
        feat = (w1.unsqueeze(1) * f1 +
                w2.unsqueeze(1) * f2 +
                w3.unsqueeze(1) * f3 +
                w4.unsqueeze(1) * f4 +
                w5.unsqueeze(1) * f5 +
                w6.unsqueeze(1) * f6 +
                w7.unsqueeze(1) * f7 +
                w8.unsqueeze(1) * f8)
        return feat

    def forward(self, coords):
        # Inverse transform matrix computation [G]
        if self.transform_matrix is not None:
            ones = torch.ones(coords.shape[0], 1, device=coords.device)
            coords_homo = torch.cat([coords, ones], dim=1)
            normalized_coords = torch.matmul(coords_homo, self.transform_matrix[:3, :3].T) + self.transform_matrix[:3, 3]
        else:
            normalized_coords = coords

        # Interpolate features from the grid
        feat = self.trilinear_interpolation(normalized_coords, self.grid, self.res)

        # Process through MLP
        out = self.fc1(feat)
        return out
```

**Edge Cases and Pitfalls:**
- **Storage:** Higher levels of detail improve approximation but require more storage space [S1, unofficial].
- **Precision:** Floating-point precision issues may arise when computing interpolation weights for points very close to grid boundaries. Clamping indices is necessary to avoid out-of-bounds access [G].
- **Boundary Conditions:** Points outside the bounding box must be handled explicitly, typically by returning a default value (e.g., 1 for occupancy) [G].

## Operating characteristics
- **Time Complexity:** Interpolation is $O(1)$ per point, and MLP processing is $O(D)$ where $D$ is the feature dimension. Total time is linear in the number of points $N$ [G].
- **Memory Complexity:** $O(T^3 \cdot D)$, where $T$ is the grid resolution and $D$ is the feature dimension. This is significantly higher than pure MLPs but lower than dense voxel grids for high-resolution representations [G].
- **Measured Performance:** On `bunny.obj` with single LOD [256], Loss was 0.04765, Model Size 65573.1455 KB, Chamfer Distance 0.0522, Hausdorff Distance 0.6208. With single LOD [64], Loss was 0.04765, Model Size 1061.1455 KB, Chamfer Distance 0.1743, Hausdorff Distance 0.6561. With multiple LODs [16, 32, 64, 128, 256], Loss was 0.03538, Model Size 74933.9961 KB, Chamfer Distance 0.0282, Hausdorff Distance 0.8449 [S1, unofficial].
- **Strengths:** More practical than pure MLPs for tasks requiring fast inference and explicit geometry extraction (e.g., marching cubes) [S1, unofficial].
- **Limitations:** High storage costs compared to sparse representations. Performance degrades if the grid resolution is insufficient for the object's complexity [S1, unofficial].

## Background
The method is described in an unofficial GitHub repository implementing SDF fitting using neural fields with a dense grid structure [S1, unofficial]. It builds on the concept of hybrid representations that combine the explicit nature of grids with the flexibility of neural networks [G].

## Sources
[S1] SDF-fitting-using-Neural-Fields-, https://github.com/AmrMSharafeldin/SDF-fitting-using-Neural-Fields-, fetched 2026-12-26 (unofficial)
