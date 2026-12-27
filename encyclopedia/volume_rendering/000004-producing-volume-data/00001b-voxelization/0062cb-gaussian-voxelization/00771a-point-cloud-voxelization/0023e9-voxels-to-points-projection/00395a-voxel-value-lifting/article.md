# Voxel Value Lifting
## Overview
Voxel Value Lifting maps per-voxel values back to the original point rows using a pre-computed point-to-voxel mapping [S1, unofficial]. It differs from its parent, [Voxels to Points Projection](3172-voxels-to-points-projection.md), by relying on a direct integer index mapping rather than geometric projection or segment IDs [S1, unofficial].
## How it works
**Inputs:**
1. `voxel_values`: A 1D array of length $V$, containing one value per voxel [S1, unofficial].
2. `point_to_voxel`: A 1D int64 array of length $N$, where $N$ is the number of points [S1, unofficial]. Each element stores the index of the voxel containing the corresponding point, or $-1$ for points with invalid coordinates or features [S1, unofficial].
3. `fill_value`: A scalar value assigned to points that do not map to a valid voxel, defaulting to 255 to represent an ignore label [S1, unofficial].

**Outputs:**
1. `lifted_values`: A 1D array of length $N$ containing the voxel value for each point [S1, unofficial].

**Data Structures:**
- `point_to_voxel`: Int64 array where valid indices fall in $[0, V-1]$ and invalid mappings are explicitly marked as $-1$ [S1, unofficial].

**Steps:**
1. Initialize `lifted_values` as a 1D array of length $N$ filled with `fill_value` [S1, unofficial].
2. Identify valid point indices where `point_to_voxel[i] >= 0` [S1, unofficial].
3. For each valid point $i$, assign `lifted_values[i] = voxel_values[point_to_voxel[i]]` [S1, unofficial].
4. Points with `point_to_voxel[i] == -1` retain the `fill_value` [S1, unofficial].

**Formula:**
$$L_i = \begin{cases} V_{P_i} & \text{if } P_i \ge 0 \\ F & \text{if } P_i = -1 \end{cases}$$
where $L$ is the output array, $V$ is `voxel_values`, $P$ is `point_to_voxel`, and $F$ is `fill_value` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def lift_voxel_values(voxel_values: np.ndarray, point_to_voxel: np.ndarray, fill_value: float = 255.0) -> np.ndarray:
    """Map voxel values back to points using point_to_voxel indices."""
    N = point_to_voxel.shape[0]
    lifted_values = np.full(N, fill_value, dtype=voxel_values.dtype)
    valid_mask = point_to_voxel >= 0
    lifted_values[valid_mask] = voxel_values[point_to_voxel[valid_mask]]
    return lifted_values
```

**Parameters:**
- `fill_value`: Defaults to 255 to represent an ignore label [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Invalid Indices:** Points with invalid coordinates or features receive a mapping of $-1$ [S1, unofficial]. The method must check for this to avoid out-of-bounds access or incorrect data retrieval [S1, unofficial].
- **Precision:** Coordinates and features normalize to float64; mappings and point IDs use int64 [S1, unofficial].
- **NaNs/Infinities:** Nonfinite coordinate or feature rows are retained in the point cloud but excluded during voxelization [S1, unofficial].
## Subtopics

### [3D Feature Construction via Lifting and Voxelization](13053-3d-feature-construction-via-lifting-and-voxelization.md)
This method constructs a dense 3D feature volume from multi-view 2D features by lifting unstructured point clouds into a global coordinate system and aggregating them into a regular voxel grid. It differs from local feature aggregation by first projecting 2D features into 3D space via depth unprojection and rigid transformation, then using average pooling to aggregate features within voxels. Choose it when global contextual information is required for downstream volume rendering tasks.

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths:** Deterministic mapping; preserves original point IDs separately from row positions [S1, unofficial].
- **Limitations:** Requires a pre-computed `point_to_voxel` mapping; maps points outside the voxel grid bounds to $-1$ [S1, unofficial].
- **When to Use:** When voxelization has already been performed and a direct mapping exists [S1, unofficial].
- **When Not to Use:** Not given in the sources [G].
## Background
This method is part of a pipeline for processing point clouds and voxel grids [S1, unofficial]. It is used in applications such as 3D object detection and segmentation where features are computed on a voxel grid and then lifted back to points for further processing or rendering [S1, unofficial].
## Sources
[S1] ajavanma/pointcloud-core, https://github.com/ajavanma/pointcloud-core, fetched 2026-10-27 (unofficial)
