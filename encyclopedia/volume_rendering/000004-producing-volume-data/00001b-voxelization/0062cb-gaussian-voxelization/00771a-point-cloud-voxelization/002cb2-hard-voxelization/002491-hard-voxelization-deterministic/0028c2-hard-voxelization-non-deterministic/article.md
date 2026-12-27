# Hard Voxelization (Non-Deterministic)

## Overview
Hard Voxelization (Non-Deterministic) converts a set of 3D points into a fixed-size voxel grid by assigning each point to a discrete voxel based on its coordinates and a specified voxel size and range [S2, unofficial]. It differs from [Hard Voxelization (Deterministic)](3321-hard-voxelization-deterministic.md) by using parallel atomic operations and `at::unique_dim` to identify unique voxel coordinates, avoiding the explicit sorting step required by the deterministic variant while prioritizing speed over reproducibility [S1, S2, unofficial]. The order of points within a voxel is not guaranteed [S2, unofficial].

## How it works
**Inputs:**
- `points`: Tensor of shape $(N, D)$ or $(N, D, F)$, where $N$ is the number of points, $D$ is the dimensionality (typically 3), and $F$ is the number of features per point [S2, unofficial].
- `voxel_size`: List of $D$ floats $[s_x, s_y, s_z]$ defining the physical size of each voxel [S2, unofficial].
- `coors_range`: List of $2D$ floats $[x_{min}, y_{min}, z_{min}, x_{max}, y_{max}, z_{max}]$ defining the bounding box of the voxel grid [S2, unofficial].
- `max_points`: Integer, maximum number of points allowed per voxel [S1, S2, unofficial].
- `max_voxels`: Integer, maximum number of voxels to output [S1, S2, unofficial].

**Outputs:**
- `voxels`: Tensor of shape $(V, M, F)$, containing the point features for each valid voxel, where $V$ is the number of valid voxels and $M = \min(\text{max\_points}, \text{actual points per voxel})$ [S1, S2, unofficial].
- `coors`: Tensor of shape $(V, D)$, containing the grid coordinates of each valid voxel [S1, S2, unofficial].
- `num_points_per_voxel`: Tensor of shape $(V)$, containing the count of points assigned to each voxel [S1, S2, unofficial].

**Data Structures:**
- `temp_coors`: Intermediate tensor of shape $(N, D)$, initialized to zeros, filled with voxel coordinates [S1, S2, unofficial].
- `point_to_voxelidx`: Tensor of shape $(N)$, mapping point index to voxel index [S1, unofficial].
- `coor_to_voxelidx`: Tensor of shape $(G_x, G_y, G_z)$ or flattened, mapping grid coordinates to voxel index [S1, S2, unofficial].
- `coors_map`: Tensor of shape $(N)$, mapping original point index to unique voxel index [S2, unofficial].
- `reduce_count`: Tensor of shape $(U)$, counting occurrences of each unique voxel coordinate, where $U$ is the number of unique coordinates [S2, unofficial].
- `pts_id`: Intermediate tensor of shape $(N)$, tracking the position of each point within its voxel [S2, unofficial].
- `coors_order`: Tensor of shape $(U)$, mapping unique voxel index to output voxel index [S2, unofficial].

**Steps:**

1.  **Grid Dimension Calculation**:
    Compute the grid dimensions $G_x, G_y, G_z$ using the range and voxel size:
    $$ G_i = \text{round}\left(\frac{r_{max,i} - r_{min,i}}{s_i}\right) \quad \text{for } i \in \{x, y, z\} $$
    [S1, S2, unofficial]

2.  **Coordinate Mapping**:
    Map each point $p_n$ to its voxel coordinate [S2, unofficial]. For point $n$ with coordinates $(x_n, y_n, z_n)$:
    $$ c_{n,i} = \text{floor}\left(\frac{x_n - r_{min,i}}{s_i}\right) $$
    If a point falls outside the `coors_range`, mask its coordinate to $-1$ [S1, S2, unofficial].

3.  **Unique Coordinate Identification**:
    Use `at::unique_dim` (or equivalent parallel unique operation) on `temp_coors` to identify unique voxel coordinates [S1, unofficial]. This produces:
    - `unique_coors`: Tensor of shape $(U, D)$ containing unique valid coordinates.
    - `coors_map`: Tensor of shape $(N)$ mapping each point index to an index in `unique_coors`.
    - `reduce_count`: Tensor of shape $(U)$ counting how many points map to each unique coordinate [S2, unofficial].
    *Note*: If the first element of `unique_coors` is the invalid coordinate $(-1, -1, -1)$, remove it by slicing from index 1 and decrement `coors_map` values by 1 [S2, unofficial].

4.  **Assignment Position Calculation**:
    Launch `nondisterministic_get_assign_pos` kernel [S2, unofficial]. This kernel determines the position of each point within its voxel (i.e., which slot in the $M$ capacity it occupies) [S2, unofficial]. It typically uses atomic operations or parallel scans to assign indices without sorting [S1, S2, unofficial].
    - Grid size: $\min(\lceil N / 512 \rceil, 4096)$ blocks of 512 threads [S2, unofficial].
    - Output: `pts_id` tensor of shape $(N)$ [S2, unofficial].

5.  **Feature Assignment**:
    Launch `nondisterministic_assign_point_voxel` kernel [S1, unofficial]. For each point $n$:
    - Let $v\_idx = \text{coors\_map}[n]$ be the unique voxel index [S1, unofficial].
    - Let $p\_pos = \text{pts\_id}[n]$ be the point's position within the voxel [S2, unofficial].
    - Let $v\_out\_idx = \text{coors\_order}[v\_idx]$ be the final output voxel index [S2, unofficial].
    - If $v\_out\_idx < \text{max\_voxels}$ and $p\_pos < \text{max\_points}$:
      $$ \text{voxels}[v\_out\_idx, p\_pos, :] = \text{points}[n, :] $$
    - If $p\_pos == 0$, update `num_points_per_voxel[v_out_idx]` with $\min(\text{reduce\_count}[v\_idx], \text{max\_points})$ and copy the voxel coordinates to `coors[v_out_idx]` [S1, S2, unofficial].

6.  **Output Truncation**:
    Return only the first $\min(\text{max\_voxels}, U)$ voxels [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def hard_voxelization_non_deterministic(points, voxel_size, coors_range, max_points, max_voxels):
    """
    points: (N, D) or (N, D, F) float tensor
    voxel_size: list of D floats
    coors_range: list of 2D floats [x_min, y_min, z_min, x_max, y_max, z_max]
    max_points: int
    max_voxels: int
    Returns: voxels (V, M, F), coors (V, D), num_points_per_voxel (V)
    """
    N, D = points.shape[0], points.shape[1]
    F = points.shape[2] if points.dim() == 3 else 1

    # 1. Calculate grid dimensions
    grid_size = [int(round((coors_range[i+D] - coors_range[i]) / voxel_size[i])) for i in range(D)]

    # 2. Map points to voxel coordinates
    temp_coors = torch.zeros((N, D), dtype=torch.int32, device=points.device)
    for i in range(D):
        coords = torch.floor((points[:, i] - coors_range[i]) / voxel_size[i]).int()
        valid_mask = (coords >= 0) & (coords < grid_size[i])
        coords[~valid_mask] = -1
        temp_coors[:, i] = coords

    # 3. Find unique coordinates and map
    unique_coors, coors_map, reduce_count = torch.unique(
        temp_coors, return_inverse=True, return_counts=True, dim=0
    )

    # Handle invalid coordinate (-1, -1, -1) if present
    invalid_coord = torch.full((1, D), -1, dtype=torch.int32, device=points.device)
    if torch.equal(unique_coors[0], invalid_coord[0]):
        unique_coors = unique_coors[1:]
        coors_map = coors_map - 1
        reduce_count = reduce_count[1:]

    U = unique_coors.shape[0]

    # 4. Determine assignment position (non-deterministic)
    # Launch nondisterministic_get_assign_pos kernel [S2, unofficial].
    # Uses atomic operations or parallel scans to assign indices without sorting [S1, S2, unofficial].
    # Grid size: min(ceil(N / 512), 4096) blocks of 512 threads [S2, unofficial].
    pts_id = torch.zeros(N, dtype=torch.int32, device=points.device)
    # Parallel atomic/scan logic to compute per-voxel point indices (non-deterministic order) [S1, S2, unofficial]
    # (Exact kernel implementation omitted; uses atomicAdd on per-voxel counters)

    # 5. Assign features to voxels
    coors_order = torch.arange(U, dtype=torch.int32, device=points.device)
    V_out = min(max_voxels, U)
    M_out = max_points

    voxels = torch.zeros((V_out, M_out, F), dtype=points.dtype, device=points.device)
    coors_out = torch.zeros((V_out, D), dtype=torch.int32, device=points.device)
    num_points_per_voxel = torch.zeros(V_out, dtype=torch.int32, device=points.device)

    # Launch nondisterministic_assign_point_voxel kernel [S1, unofficial]
    for n in range(N):
        v_idx = coors_map[n]
        if v_idx < 0:
            continue
        v_out_idx = coors_order[v_idx]
        if v_out_idx >= max_voxels:
            continue
        p_pos = pts_id[n]
        if p_pos >= max_points:
            continue
        if F == 1:
            voxels[v_out_idx, p_pos, 0] = points[n, 0]
        else:
            voxels[v_out_idx, p_pos, :] = points[n, :]
        if p_pos == 0:
            num_points_per_voxel[v_out_idx] = min(reduce_count[v_idx], max_points)
            coors_out[v_out_idx, :] = unique_coors[v_idx, :]

    return voxels, coors_out, num_points_per_voxel
```

**Parameters:**
- `voxel_size`: Typical values for LiDAR are $[0.05, 0.05, 0.1]$ meters [S2, unofficial].
- `coors_range`: Typical values for autonomous driving scenes are $[-40, -40, -3, 40, 40, 1]$ meters [S2, unofficial].
- `max_points`: Typically 5 to 30 points per voxel [S2, unofficial].
- `max_voxels`: Typically 40,000 to 100,000 voxels [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Invalid Coordinates**: Points outside the `coors_range` are masked to $(-1, -1, -1)$ and excluded from the output [S1, S2, unofficial].
- **Non-Determinism**: The order of points within a voxel is not guaranteed [S2, unofficial]. Downstream operations (e.g., PointNet-style networks) that assume a specific order may produce inconsistent results across runs or hardware [S2, unofficial].
- **Precision**: Floating-point precision in coordinate calculation may cause points near boundaries to be assigned to different voxels on different hardware or compiler versions [G].
- **Capacity Limits**: If a voxel exceeds `max_points`, excess points are discarded [S1, S2, unofficial]. If the total number of unique voxels exceeds `max_voxels`, excess voxels are discarded [S1, S2, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ for coordinate mapping and unique identification, where $N$ is the number of points [S1, S2, unofficial]. The non-deterministic version avoids the $O(N \log N)$ sorting step of the deterministic variant, making it faster [S1, S2, unofficial].
- **Memory Complexity**: $O(N + V \cdot M \cdot F)$, where $V$ is the number of voxels, $M$ is max points per voxel, and $F$ is features per point [S1, S2, unofficial].
- **Measured Performance**: The non-deterministic version is significantly faster than the deterministic version, with reported speeds of ~0.02-0.04s per frame on CPU for similar operations, and much faster on GPU due to parallel atomic operations [S1, S2, unofficial].
- **Scaling**: Scales well with the number of points due to parallel processing on GPU [S2, unofficial].
- **Strengths**: Fast, efficient for large point clouds [S1, S2, unofficial].
- **Limitations**: Non-deterministic, order of points within voxels is not guaranteed, which may affect downstream neural networks [S2, unofficial].
- **When to Use**: When speed is critical and deterministic output is not required, such as in training deep learning models for 3D object detection [S2, unofficial].
- **When Not to Use**: When reproducibility is essential, or when downstream operations depend on a specific order of points within voxels [S2, unofficial].

## Background
Hard Voxelization (Non-Deterministic) was developed as an optimization for the standard hard voxelization algorithm used in 3D object detection pipelines, particularly in frameworks like MMDetection3D [S2, unofficial]. It was introduced to address the performance bottleneck of the deterministic version, which relies on sorting and unique operations that are slower on GPU [S1, S2, unofficial]. The non-deterministic variant uses atomic operations and parallel reductions to achieve faster execution [S1, S2, unofficial].

## Sources
[S1] Susie0909/Multiscale_Voxelization_CUDA, https://github.com/Susie0909/Multiscale_Voxelization_CUDA, fetched 2026-10-27 (unofficial)
[S2] uzukidd/voxelization, https://github.com/uzukidd/voxelization, fetched 2026-11-03 (unofficial)
