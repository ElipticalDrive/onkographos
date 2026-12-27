# Point Resampling with Neighbor Masking

Also called: Point Resampling

## Overview
Point Resampling with Neighbor Masking resamples a point cloud based on active and neighbor status, supporting partial, percentage, and full resampling strategies [S1, unofficial]. It operates within the context of tetrahedral grid generation for volume rendering, specifically as part of the TetWeave pipeline [S1, unofficial]. The method selectively retains or discards points by evaluating their spatial relationship to active regions in the underlying Signed Distance Field (SDF) and tetrahedral connectivity [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: `x_nx3` (shape $(N, 3)$) containing point coordinates; `sdf` (Signed Distance Field); `tets` (tetrahedral mesh connectivity); `strategy` (string: `"partial"`, `"percentage"`, or `"full"`); `percentage` (float, fraction of active points to discard, default 0.9) [S1, unofficial].
- **Outputs**: `mask` (shape $(N,)$) boolean array where `True` indicates a retained point; `resampled_points` (shape $(M, 3)$) subset of `x_nx3` [S1, unofficial].

**Data Structures**
- **Neighbor Map**: Implicitly derived from `tets` [S1, unofficial].
- **Active Points**: Points influencing the SDF or lying on the isosurface, retrieved via `get_active_points(sdf, tets)` [S1, unofficial].
- **Neighbor Points**: Points adjacent to active points in the tetrahedral grid, retrieved via `neighbor_active_points(sdf, tets)` [S1, unofficial].

**Steps**
1. **Partial Resampling**: Identifies all neighbor points of active regions and retains them [S1, unofficial].
2. **Percentage Resampling**: Identifies active points and their neighbors, shuffles the active points, discards a specified percentage (default 90%) of them, and retains the remaining active points plus all neighbor points [S1, unofficial].
3. **Full Resampling**: Retains all points in the input cloud [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def resample_points(x_nx3, sdf, tets, strategy="partial", percentage=0.9):
    N = x_nx3.shape[0]
    mask = np.zeros(N, dtype=bool)
    
    if strategy == "partial":
        neighbor_ids = neighbor_active_points(sdf, tets)
        mask[neighbor_ids] = True
    elif strategy == "percentage":
        active_ids = get_active_points(sdf, tets)
        neighbor_ids = neighbor_active_points(sdf, tets)
        mask[active_ids] = True
        true_indices = np.where(mask)[0]
        np.random.shuffle(true_indices)
        num_to_discard = int(len(true_indices) * percentage)
        mask[true_indices[:num_to_discard]] = False
        mask[neighbor_ids] = True
    elif strategy == "full":
        # Source notes mention "create all-False mask" but set nb_resampled_points to N.
        # Logically, mask=True retains points, so we set all True for consistency.
        mask[:] = True
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
        
    resampled_points = x_nx3[mask]
    return mask, resampled_points

# Helper functions not detailed in the source code [G]
def get_active_points(sdf, tets):
    # Returns indices of points influencing the SDF or lying on the isosurface.
    return np.array([], dtype=int)

def neighbor_active_points(sdf, tets):
    # Returns indices of points adjacent to active points in the tetrahedral grid.
    return np.array([], dtype=int)
```

**Parameters**
- `percentage`: Typical value 0.9 (90% of active points are discarded) [S1, unofficial].
- `strategy`: Selects between `"partial"`, `"percentage"`, and `"full"` modes [S1, unofficial].

**Edge Cases and Pitfalls**
- **Precision**: SDF evaluation precision determines active point classification [G].
- **Boundaries**: Points on the domain boundary may have incomplete neighbor sets [G].
- **Degenerate Input**: Empty `tets` or undefined `sdf` cause failures [G].
- **Counting Ambiguity**: The source notes state `count resampled points as sum of ~mask`, which implies `mask=True` denotes kept points and `~mask` denotes discarded points, though the phrasing is ambiguous [S1, unofficial].

## Subtopics

### [Error-Driven Point Resampling & Grid Aggregation](5425-error-driven-point-resampling-grid-aggregation.md)
This method refines a point cloud for tetrahedral grid rendering by accumulating per-pixel rendering errors from multiple camera views into a 3D voxel grid to compute mean error density. It guides point resampling by spawning new points directly within error-weighted voxels, avoiding the aggressive thresholding or cleaning that typically degrades quality or inflates memory usage in naive point-growing strategies. It builds on [Point Resampling with Neighbor Masking](2710-point-resampling-with-neighbor-masking.md) by providing the error metric that drives the resampling decisions.

### [Random Point Subsampling](6215-random-point-subsampling.md)
Random Point Subsampling selects a random subset of points from a given set of points without replacement. It serves as a fundamental resampling primitive within [Point Resampling with Neighbor Masking](2710-point-resampling-with-neighbor-masking.md), providing a baseline strategy for reducing point cloud density by ignoring spatial distribution or error metrics.

### [A-buffer Sampling Method](12360-a-buffer-sampling-method.md)
The A-buffer sampling method maps scattered input data points onto a rectangular grid by accumulating weighted contributions from all nearby points, rather than selecting a single nearest neighbor. It solves the problem of converting unstructured point cloud data into a structured voxel grid suitable for volume rendering. It differs from its sibling [Z-buffer Sampling Method](5425-z-buffer-sampling-method.md) by preserving data accuracy through weighted averaging instead of nearest-neighbor assignment, producing more accurate images at the cost of higher computational time.

### Radius-Based Point Cloud Downsampling
Radius-Based Point Cloud Downsampling reduces point cloud density by keeping one point per neighborhood defined by a radius [S2, unofficial]. It fits a KD-tree on the point cloud and queries radius neighbors for each point. It iterates through points, and if a point is not masked, it masks all its neighbors and keeps the point [S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from scipy.spatial import cKDTree

def radius_downsample(points, radius):
    tree = cKDTree(points)
    mask = np.ones(points.shape[0], dtype=bool)
    for i, idxs in enumerate(tree.query_ball_point(points, radius)):
        if mask[i]:
            mask[idxs] = False
            mask[i] = True
    return points[mask]
```

## Operating characteristics
- **Time Complexity**: Depends on neighbor search; KD-tree queries are $O(\log N)$ on average, and the resampling step is $O(N)$ [G].
- **Memory Complexity**: $O(N)$ for the mask and point cloud storage [G].
- **Measured Performance**: Compressing a model from 1.0MB to 345.5kB by discarding inactive points and converting values to `float16` [S1, unofficial].
- **Strengths**: Preserves geometric fidelity by keeping neighbor points; flexible strategies (partial, percentage, full) [S1, unofficial].
- **Limitations**: Requires SDF and tetrahedral mesh; neighbor computation can be expensive for large point clouds [G].
- **When to Use**: When voxelizing point clouds for tetrahedral grid rendering and memory/compute is a constraint [S1, unofficial].
- **When Not to Use**: When uniform sampling is sufficient or when SDF is not available [G].

## Background
Point Resampling with Neighbor Masking was introduced in the context of TetWeave, a method for isosurface extraction using on-the-fly Delaunay tetrahedral grids for gradient-based mesh optimization [S1, unofficial]. The method was developed by Alexandre Binninger, Ruben Wiersma, Philipp Herholz, and Olga Sorkine-Hornung, and published in SIGGRAPH 2025 [S1, unofficial]. It builds on open source codebases of FlexiCubes and DMTet [S1, unofficial].

## Sources
[S1] AlexandreBinninger/TetWeave, https://github.com/AlexandreBinninger/TetWeave, fetched 2026-10-27 (unofficial)
[S2] zju3dv/PGSR, https://github.com/zju3dv/PGSR, fetched 2026-10-27 (unofficial)
