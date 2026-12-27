# Ball Point Query and Local Grouping
Also called: Ball Query, PointNet Local Feature Extraction, Radius Neighbor Search
## Overview
Ball Point Query and Local Grouping groups points within a specified radius around each query point and returns a fixed-size tensor by padding with the first valid neighbor if the neighborhood is sparse [S1, unofficial]. It is used for local feature aggregation and relative coordinate computation [S1, unofficial].
## How it works
**Inputs:**
- `xyz`: Tensor of all points in the cloud, shape `[B, N, 3]` (Batch, Number of Points, Coordinates) [S1, unofficial].
- `new_xyz`: Tensor of query points, shape `[B, S, 3]` [S1, unofficial].
- `radius`: Float, maximum Euclidean distance for neighbor inclusion [S1, unofficial].
- `nsample`: Integer, maximum number of neighbors to return per query point [S1, unofficial].

**Outputs:**
- `group_idx`: Tensor of indices, shape `[B, S, nsample]`, containing indices into `xyz` for each query point's neighborhood [S1, unofficial].

**Data Structures:**
- Indices are stored as integers. The padding strategy ensures `group_idx` always has shape `[B, S, nsample]` [S1, unofficial].

**Steps:**
1. Compute squared distances between query points `new_xyz` and all points `xyz` [S1, unofficial].
2. Mask indices where distance exceeds `radius**2` with `N` (the total number of points in the cloud) [S1, unofficial].
3. Sort indices along the last dimension [S1, unofficial].
4. Keep top `nsample` indices [S1, unofficial].
5. Replace any remaining `N` padding with the first valid index in each group [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def ball_point_query_and_local_grouping(xyz, new_xyz, radius, nsample):
    B, N, _ = xyz.shape
    _, S, _ = new_xyz.shape
    # Compute squared distances: [B, S, N]
    diff = new_xyz[:, :, None, :] - xyz[:, None, :, :]
    sqrdists = torch.sum(diff ** 2, dim=3)
    # Initialize indices [B, S, N]
    group_idx = torch.arange(N, device=xyz.device).unsqueeze(0).unsqueeze(0).expand(B, S, N)
    # Mask indices where distance > radius^2 with N
    group_idx[sqrdists > radius ** 2] = N
    # Sort indices along the last dimension
    group_idx, _ = torch.sort(group_idx, dim=-1)
    # Keep top nsample
    group_idx = group_idx[:, :, :nsample]
    # Find the first valid neighbor for each query point
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    # Create mask for invalid indices (still N)
    mask = group_idx == N
    # Replace invalid indices with the first valid neighbor
    group_idx[mask] = group_first[mask]
    return group_idx
```

**Parameters:**
- `radius`: Maximum distance for neighbor inclusion [S1, unofficial].
- `nsample`: Maximum number of neighbors to return [S1, unofficial].

**Edge Cases and Pitfalls:**
- If fewer than `nsample` neighbors are found within the radius, the remaining slots are filled with the first neighbor's index to avoid shape mismatches in downstream operations [S1, unofficial].

## Subtopics

### [PointNetSetAbstraction](21603-pointnetsetabstraction.md)
A hierarchical feature learning layer for point clouds that samples points, groups local neighborhoods, and aggregates features using MLPs and max pooling. It extends Ball Point Query and Local Grouping by introducing a sampling step and a learnable aggregation mechanism, allowing the network to process point clouds at multiple scales while maintaining permutation invariance. Choose it when hierarchical multi-scale feature extraction is required.

## Operating characteristics
- Time and memory complexity: Not given in the sources [G].
- Measured performance: Not given in the sources [G].
- Strengths: Ensures fixed-size output for downstream operations by padding with the first valid neighbor [S1, unofficial].
- Limitations: Not given in the sources [G].
- When to use: When local neighborhoods must be grouped into fixed-size tensors for feature aggregation [S1, unofficial].
- When not: Not given in the sources [G].

## Background
Not given in the sources [G].

## Sources
[S1] Amazingren/Gaussian-JEPA, https://github.com/Amazingren/Gaussian-JEPA, fetched 2026-10-27 (unofficial)
