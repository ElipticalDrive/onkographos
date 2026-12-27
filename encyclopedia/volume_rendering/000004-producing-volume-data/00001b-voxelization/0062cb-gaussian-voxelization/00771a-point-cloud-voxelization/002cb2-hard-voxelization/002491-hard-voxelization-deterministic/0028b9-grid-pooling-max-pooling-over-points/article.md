# Grid Pooling (Max Pooling over Points)
Also called: Point-to-Grid Max Pooling

## Overview
Grid Pooling aggregates point cloud features into a fixed-size 3D voxel grid by performing max-pooling within each grid cell [S1, unofficial]. It maps a set of $N$ points with $C$-dimensional features to a $W \times H \times D$ grid where each cell stores the maximum feature value among points falling into that cell [S1, unofficial]. It differs from its sibling [Hard Voxelization (Deterministic)](3321-hard-voxelization-deterministic.md) by explicitly tracking the index of the point that achieved the maximum value to enable differentiable backpropagation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `point` tensor of shape $(N, 3)$ containing 3D coordinates [S1, unofficial].
- Input: `feat_points` tensor of shape $(N, C)$ containing features for each point [S1, unofficial].
- Input: `shape` tensor of shape $(3)$ containing grid dimensions $(W, H, D)$ [S1, unofficial].
- Input: `grid_size` float defining the physical size of each grid cell (typically 1.0) [S1, unofficial].
- Output: `feat_cell` tensor of shape $(W \times H \times D, C)$ storing the maximum feature values [S1, unofficial].
- Output: `indices` tensor of shape $(W \times H \times D, C)$ storing the global point index that achieved the max value for each cell and feature channel [S1, unofficial].

**Data Structures:**
- `feat_cell`: Float tensor, initialized to negative infinity [S1, unofficial].
- `indices`: Long tensor, initialized to -1 to indicate empty cells or invalid states [S1, unofficial].

**Parameters:**
- `grid_size`: Constant float, typically 1.0 [S1, unofficial].
- `eps`: Constant float, typically $10^{-8}$, declared for numerical stability in comparisons or divisions, though not explicitly used in the provided CPU implementation snippet [S1, unofficial].

**Algorithm Steps:**
1. **Initialization**: Initialize `feat_cell` with negative infinity and `indices` with -1 for all cells $(i, j, k)$ where $0 \le i < W, 0 \le j < H, 0 \le k < D$ [S1, unofficial].
2. **Forward Pass**: Iterate through all grid cells using nested loops for $i$ from $0$ to $W-1$, $j$ from $0$ to $H-1$, and $k$ from $0$ to $D-1$ [S1, unofficial]. For each cell $(i, j, k)$, identify points $p$ such that their coordinates satisfy: $i \cdot \text{grid\_size} \le x_p < (i+1) \cdot \text{grid\_size}$, $j \cdot \text{grid\_size} \le y_p < (j+1) \cdot \text{grid\_size}$, and $k \cdot \text{grid\_size} \le z_p < (k+1) \cdot \text{grid\_size}$ [S1, unofficial]. If no points fall into the cell, skip to the next cell [S1, unofficial]. For each feature dimension $c \in [0, C-1]$, find the point $p^*$ that maximizes `feat_points[p, c]` [S1, unofficial]. Store the maximum value in `feat_cell` at the linear index `i*H*D + j*D + k` for channel $c$ [S1, unofficial]. Store the global point index $p^*$ in `indices` at the same linear index and channel [S1, unofficial].
3. **Backward Pass**: Iterate through all output cells and all channels $C$ [S1, unofficial]. For each cell $(i, j, k)$ and channel $c$, retrieve the stored global point index $p$ from `indices` at the linear index `i*H*D + j*D + k` for channel $c$ [S1, unofficial]. If $p < 0$ (empty cell), skip [S1, unofficial]. Propagate the gradient from the output gradient tensor `grad_output` to the input feature gradient tensor `grad_feat_points` by assigning `grad_feat_points[p, c] = grad_output[i*H*D + j*D + k, c]` [S1, unofficial]. Note: The reference implementation uses an assignment operation (`set2d`), which overwrites the value [S1, unofficial]. If multiple cells select the same point as their max, only the last processed cell's gradient is retained [S1, unofficial]. Standard max pooling backpropagation should sum gradients for all cells where the point was the max [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def grid_pooling_forward(points, feat_points, shape, grid_size=1.0):
    """
    points: Tensor of shape (N, 3)
    feat_points: Tensor of shape (N, C)
    shape: Tuple (W, H, D)
    grid_size: Float
    Returns: feat_cell (W*H*D, C), indices (W*H*D, C)
    """
    N, C = feat_points.shape
    W, H, D = shape
    num_cells = W * H * D
    
    # Initialize outputs: feat_cell to -inf, indices to -1 [S1, unofficial]
    feat_cell = torch.full((num_cells, C), float('-inf'), dtype=feat_points.dtype, device=feat_points.device)
    indices = torch.full((num_cells, C), -1, dtype=torch.long, device=points.device)
    
    for i in range(W):
        x_min, x_max = i * grid_size, (i + 1) * grid_size
        for j in range(H):
            y_min, y_max = j * grid_size, (j + 1) * grid_size
            for k in range(D):
                z_min, z_max = k * grid_size, (k + 1) * grid_size
                cell_idx = i * H * D + j * D + k
                
                # Find points in this cell [S1, unofficial]
                mask = (points[:, 0] >= x_min) & (points[:, 0] < x_max) & \
                       (points[:, 1] >= y_min) & (points[:, 1] < y_max) & \
                       (points[:, 2] >= z_min) & (points[:, 2] < z_max)
                
                point_indices_in_cell = torch.nonzero(mask, as_tuple=False).squeeze(1)
                if point_indices_in_cell.numel() == 0:
                    continue
                
                # Max pooling over the point dimension (dim 0) [S1, unofficial]
                cell_features = feat_points[point_indices_in_cell]
                max_vals, max_indices_local = torch.max(cell_features, dim=0)
                
                # Convert local indices to global point indices [S1, unofficial]
                global_indices = point_indices_in_cell[max_indices_local]
                
                # Copy to output at linear index [S1, unofficial]
                feat_cell[cell_idx, :] = max_vals
                indices[cell_idx, :] = global_indices
                
    return feat_cell, indices

def grid_pooling_backward(grad_output, indices, N):
    """
    grad_output: Tensor of shape (W*H*D, C)
    indices: Tensor of shape (W*H*D, C)
    N: int, number of points
    Returns: grad_feat_points (N, C)
    """
    grad_feat_points = torch.zeros((N, grad_output.shape[1]), dtype=grad_output.dtype, device=grad_output.device)
    
    indices_flat = indices.view(-1)
    grad_flat = grad_output.view(-1)
    
    valid_mask = indices_flat >= 0
    valid_indices = indices_flat[valid_mask]
    valid_grads = grad_flat[valid_mask]
    
    # Reference uses set2d (overwrite), not add [S1, unofficial]
    for idx, grad in zip(valid_indices, valid_grads):
        grad_feat_points[idx] = grad
        
    return grad_feat_points
```

**Edge Cases and Pitfalls:**
- **Empty Cells**: If no point falls into a grid cell, `indices` remains -1 [S1, unofficial]. The backward pass must check for $p < 0$ to prevent invalid memory access [S1, unofficial].
- **Gradient Assignment Pitfall**: The reference C implementation uses `THFloatTensor_set2d`, which overwrites the gradient value [S1, unofficial]. If multiple cells select the same point as their max, only the last processed cell's gradient is retained [S1, unofficial]. Standard max pooling backpropagation should sum gradients for all cells where the point was the max [S1, unofficial].
- **Precision**: The `eps` parameter is declared but not used in the provided CPU snippet [S1, unofficial]. Numerical stability should be ensured in comparisons if features are very close [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(W \cdot H \cdot D \cdot P_{avg})$ for the forward pass, where $P_{avg}$ is the average number of points per cell [S1, unofficial]. The backward pass is $O(W \cdot H \cdot D \cdot C)$ [S1, unofficial].
- **Memory Complexity**: $O(W \cdot H \cdot D \cdot C)$ for `feat_cell` and `indices` [S1, unofficial].
- **Strengths**: Differentiable, allowing gradients to flow back to point features [S1, unofficial].
- **Limitations**: The reference implementation uses an overwrite operation for gradient assignment, which can lead to incorrect gradients if multiple cells select the same point [S1, unofficial].
- **When to use**: When point cloud features need to be aggregated into a voxel grid for subsequent 3D CNN or grid-based processing, and differentiability is required [S1, unofficial].

## Background
Grid Pooling is used in deep learning architectures for 3D point cloud processing, specifically in methods that combine point-based features with voxel-based representations [S1, unofficial].

## Sources
[S1] yiyiliao/deep_marching_cubes, https://github.com/yiyiliao/deep_marching_cubes, fetched 2026-10-26 (unofficial)
