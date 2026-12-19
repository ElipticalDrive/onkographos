# Weighted Voxel Center Computation from Points

Also called: Weighted Mean Voxel Center

## Overview
This method computes the spatial center of a voxel by calculating the weighted mean of 3D points falling within that voxel, using depth confidence scores as weights [S1, unofficial]. It differs from simple arithmetic averaging by prioritizing points with higher depth reliability, which mitigates bias from noisy or occluded points [S1, unofficial]. It builds on [DCX Points-to-Voxels](3783-dcx-points-to-voxels.md) by introducing confidence-based weighting into the aggregation step [S1, unofficial].

## How it works
**Inputs:**
- `points`: Tensor of shape $(N, 3)$ containing 3D coordinates.
- `voxel_indices`: Tensor of shape $(N,)$ mapping each point to a voxel ID.
- `depth_conf`: Tensor of shape $(N,)$ or $(N, 1)$ containing depth confidence weights. Optional.
- `inverse_id`: Tensor of shape $(N,)$ mapping points to compressed voxel indices. Optional.
- `num_voxels`: Integer, total number of unique voxels. Optional.

**Outputs:**
- `centers`: Tensor of shape $(K, 3)$ containing the computed voxel centers, where $K$ is the number of active voxels.

**Data Structures:**
- `weighted_point_sums`: Tensor $(K, 3)$, accumulates $\sum (p_i \cdot w_i)$.
- `weight_sums`: Tensor $(K, 1)$, accumulates $\sum w_i$.
- `point_sums`: Tensor $(K, 3)$, accumulates $\sum p_i$.
- `point_counts`: Tensor $(K, 1)$, accumulates $\sum 1$.

**Steps:**
1. Validate `points` shape is $(N, 3)$ and raise `ValueError` if not [S1, unofficial].
2. Determine `inverse_id` and `num_voxels`: if `inverse_id` is `None`, compute it using `torch.unique(voxel_indices, return_inverse=True)` and set `num_voxels` to the number of unique values; if `inverse_id` is provided but `num_voxels` is `None`, set `num_voxels` to `inverse_id.max() + 1` [S1, unofficial].
3. Construct weights `W`: if `depth_conf` is `None`, set $W_i = 1$ for all $i$; otherwise, move `depth_conf` to the same device as `points`, reshape to $(N, 1)$ by taking the mean over the last dimension if needed, and clamp the minimum value to 0 [S1, unofficial].
4. Initialize accumulators of size $(num\_voxels, 3)$ for `weighted_point_sums` and `point_sums`, and $(num\_voxels, 1)$ for `weight_sums` and `point_counts` with zeros [S1, unofficial].
5. Accumulate weighted points: `weighted_point_sums.index_add_(0, inverse_id, points * W)` [S1, unofficial].
6. Accumulate weights: `weight_sums.index_add_(0, inverse_id, W)` [S1, unofficial].
7. Accumulate raw points: `point_sums.index_add_(0, inverse_id, points)` [S1, unofficial].
8. Accumulate point counts: `point_counts.index_add_(0, inverse_id, torch.ones_like(W))` [S1, unofficial].
9. Compute weighted centers: $C_{weighted} = \frac{weighted\_point\_sums}{\text{clamp}(weight\_sums, 10^{-12})}$ [S1, unofficial].
10. Compute mean centers: $C_{mean} = \frac{point\_sums}{\text{clamp}(point\_counts, 1)}$ [S1, unofficial].
11. Select final centers: for each voxel $k$, if $weight\_sums_k > 0$, use $C_{weighted}[k]$, else use $C_{mean}[k]$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_weighted_voxel_centers(points, voxel_indices, depth_conf=None, inverse_id=None, num_voxels=None):
    # 1. Validate input
    if points.shape[1] != 3:
        raise ValueError("Points must have shape (N, 3)")
    
    N = points.shape[0]
    device = points.device
    
    # 2. Determine inverse_id and num_voxels
    if inverse_id is None:
        unique_voxels, inverse_id = torch.unique(voxel_indices, return_inverse=True)
        num_voxels = unique_voxels.shape[0]
    else:
        if num_voxels is None:
            num_voxels = inverse_id.max().item() + 1
            
    # 3. Construct weights
    if depth_conf is None:
        weights = torch.ones(N, 1, device=device)
    else:
        weights = depth_conf.to(device)
        if weights.dim() > 1:
            weights = weights.mean(dim=-1, keepdim=True)
        weights = torch.clamp(weights, min=0.0)
        
    # 4. Initialize accumulators
    weighted_point_sums = torch.zeros(num_voxels, 3, device=device)
    weight_sums = torch.zeros(num_voxels, 1, device=device)
    point_sums = torch.zeros(num_voxels, 3, device=device)
    point_counts = torch.zeros(num_voxels, 1, device=device)
    
    # 5-8. Accumulate
    weighted_point_sums.index_add_(0, inverse_id, points * weights)
    weight_sums.index_add_(0, inverse_id, weights)
    point_sums.index_add_(0, inverse_id, points)
    point_counts.index_add_(0, inverse_id, torch.ones_like(weights))
    
    # 9. Compute weighted centers
    safe_weight_sums = torch.clamp(weight_sums, min=1e-12)
    weighted_centers = weighted_point_sums / safe_weight_sums
    
    # 10. Compute mean centers
    safe_point_counts = torch.clamp(point_counts, min=1)
    mean_centers = point_sums / safe_point_counts
    
    # 11. Select final centers
    use_weighted = weight_sums > 0
    use_weighted_expanded = use_weighted.expand_as(weighted_centers)
    final_centers = torch.where(use_weighted_expanded, weighted_centers, mean_centers)
    
    return final_centers
```

**Parameters:**
- `depth_conf`: Confidence values. Typical values are in $[0, 1]$. Not given in the sources.
- `clamp_min`: Minimum value for weight sum denominator. Default $10^{-12}$ [S1, unofficial].

**Edge Cases:**
- **No points in voxel:** `weight_sums` and `point_counts` are zero. The method falls back to `mean_centers` (which is $0/0$ handled by clamping `point_counts` to 1, resulting in $0$) or `weighted_centers` (which is $0/10^{-12}$ resulting in $0$). The final result is zero vector [S1, unofficial].
- **Zero confidence weights:** If all `depth_conf` are 0, `weight_sums` is 0. The method falls back to `mean_centers` [S1, unofficial].
- **Negative confidence:** Confidence values are clamped to a minimum of 0 [S1, unofficial].

## Subtopics

### [Fill-Height Inference via PoCA](21377-fill-height-inference-via-poca.md)
Fill-Height Inference via PoCA is a regression method that predicts the fill-level of a furnace by computing a weighted average of the z-positions of Points of Closest Approach (PoCAs) from muon trajectories. It differs from voxel-based density reconstruction methods by directly estimating the fill-height indicator without computing X0 (radiation length) predictions for voxels, making it computationally more efficient. The method sets itself apart by incorporating transverse (xy) weighting to mitigate bias from PoCAs located in furnace walls, leveraging the monotonic relationship between the mean PoCA z-position and the fill-height.

## Operating characteristics
- **Time Complexity:** $O(N)$ for accumulation, $O(K)$ for final selection, where $N$ is number of points and $K$ is number of voxels [S1, unofficial].
- **Memory Complexity:** $O(K)$ for accumulators [S1, unofficial].
- **Strengths:** Incorporates confidence information; handles sparse voxels efficiently via indexing [S1, unofficial].
- **Limitations:** Requires `voxel_indices` or ability to compute them; sensitive to confidence scale if not normalized [S1, unofficial].

## Background
This method originates from the VGGT codebase [S1, unofficial].

## Sources
[S1] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
