# Fast Deterministic GPU Voxelization (Sort-Scatter)

Also called: fast GPU voxelizer, parallel sort + unique + scatter PyTorch path

## Overview
Fast Deterministic GPU Voxelization is a PyTorch-based method for converting 3D point clouds into a fixed-size voxel grid that produces bit-identical output to a reference C++/CUDA implementation while delivering a ~100× speedup [S1, unofficial]. It replaces an $O(N^2)$ sequential CUDA kernel with a parallel pipeline of filtering, coordinate computation, stable sorting, and scattering [S1, unofficial]. Unlike the standard `deterministic=False` path which relies on non-reproducible atomic operations, this method guarantees reproducibility by preserving original point order within voxels via stable sorting [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `points` tensor of shape $(N, D)$, where $N$ is the number of points and $D \ge 3$ [S1, unofficial]. `rmin` and `rmax` define the bounding box [S1, unofficial]. `voxel_size` defines the grid resolution [S1, unofficial]. `max_voxels` is the global limit on occupied voxels [S1, unofficial]. `max_num_points` is the limit on points per voxel [S1, unofficial].
*   **Outputs:** `voxels` tensor, `coors` tensor, and `num_points_per_voxel` tensor [S1, unofficial].

**Data Structures:**
*   `points`: Float tensor on GPU [S1, unofficial].
*   `in_range`: Boolean mask of length $N$ [S1, unofficial].
*   `voxel_coords`: Integer tensor of shape $(N', 3)$, where $N'$ is the number of points within the range and valid grid bounds [S1, unofficial].

**Parameters:**
*   `voxel_size`: Float tensor or scalar defining grid resolution [S1, unofficial].
*   `rmin`, `rmax`: Float vectors $(x_{min}, y_{min}, z_{min})$ and $(x_{max}, y_{max}, z_{max})$ [S1, unofficial].
*   `max_voxels`: Integer. If the number of occupied voxels exceeds `max_voxels`, the method falls back to the existing C++ op to preserve bit-identity [S1, unofficial].
*   `max_num_points`: Integer. Maximum points retained per voxel [S1, unofficial].

**Formulas:**
*   Voxel coordinate for dimension $d \in \{x, y, z\}$:
    $$ c_d = \left\lfloor \frac{p_d - r_{min,d}}{v_d} + 0.5 \right\rfloor $$
    This formula mirrors the C++ `round()` behavior exactly [S1, unofficial].
*   Linear sort key (z-major):
    $$ \text{key} = z \cdot (W \cdot H) + y \cdot W + x $$
    This key is an internal sort/group key only and does not appear in the final output [S1, unofficial].

**Algorithm Steps:**
1.  **Range Filtering:** Compute a boolean mask for points inside the bounding box using inclusive lower and exclusive upper bounds: $p_i \in [r_{min}, r_{max})$ for all dimensions [S1, unofficial].
2.  **Coordinate Computation:** For each filtered point, compute its voxel coordinate $c$ using the formula above [S1, unofficial].
3.  **Grid Boundary Validation:** Compute the grid dimensions $G_d$ from the configuration [S1, unofficial]. Filter out points where any coordinate $c_d < 0$ or $c_d \ge G_d$ [S1, unofficial].
4.  **Linearization:** Compute a unique linear key for each valid voxel coordinate to enable sorting [S1, unofficial].
5.  **Stable Sorting:** Sort the points and their associated data by the linear key using a stable sort algorithm [S1, unofficial]. This preserves the original relative order of points that map to the same voxel [S1, unofficial].
6.  **Grouping and Truncation:** Stable sort groups points by voxel key [S1, unofficial]. Keep only the first `max_num_points` points per voxel, preserving original point order [S1, unofficial]. Points beyond this limit are discarded [S1, unofficial].
7.  **Scattering:** Scatter the selected points into the output `voxels` tensor, populate `coors` with the voxel coordinates, and record the count of points per voxel in `num_points_per_voxel` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Grid Boundary Mismatch:** A raw range filter ($\ge r_{min}$ and $< r_{max}$) admits points that round up to $c == \text{grid}$ when `range / voxel_size` is non-integer or points sit at the upper bound [S1, unofficial]. The CUDA `dynamic_voxelize_kernel` drops these points ($c < 0$ or $c \ge \text{grid}$) [S1, unofficial]. The fix is to compute coordinates first and keep only $0 \le c_d < G_d$, exactly matching the C++ kernel [S1, unofficial].
*   **Voxel Capacity Exceeded:** If the number of occupied voxels exceeds `max_voxels`, the fast path cannot guarantee bit-identity [S1, unofficial]. The method must fall back to the existing C++ op [S1, unofficial].
*   **Determinism vs Performance:** Using `deterministic=False` is faster but not reproducible because atomic ordering changes which points are kept when a voxel is full [S1, unofficial]. This method maintains determinism without sacrificing parallel speed [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def voxelize_fast_gpu(points, rmin, rmax, voxel_size, max_voxels, max_num_points, grid_dims):
    """
    points: (N, D) float tensor
    rmin: (3,) float tensor
    rmax: (3,) float tensor
    voxel_size: (3,) float tensor or scalar
    max_voxels: int
    max_num_points: int
    grid_dims: (3,) int tensor (W, H, D)
    """
    # 1. Range Filter: inclusive min, exclusive max
    in_range = torch.all((points[:, :3] >= rmin) & (points[:, :3] < rmax), dim=1)
    pts = points[in_range]
    if pts.shape[0] == 0:
        return torch.empty((0, max_num_points, pts.shape[1]), device=pts.device), \
               torch.empty((0, 3), dtype=torch.long, device=pts.device), \
               torch.empty((0,), dtype=torch.long, device=pts.device)

    # 2. Compute Voxel Coordinates: floor((p - rmin) / voxel_size + 0.5)
    coords = torch.floor((pts[:, :3] - rmin) / voxel_size + 0.5).long()

    # 3. Grid Boundary Validation: keep only 0 <= coord < grid_dim
    valid = torch.all((coords >= 0) & (coords < grid_dims), dim=1)
    pts = pts[valid]
    coords = coords[valid]
    if pts.shape[0] == 0:
        return torch.empty((0, max_num_points, pts.shape[1]), device=pts.device), \
               torch.empty((0, 3), dtype=torch.long, device=pts.device), \
               torch.empty((0,), dtype=torch.long, device=pts.device)

    # 4. Linearize Coordinates for Sorting: z * (W * H) + y * W + x
    W, H, D = grid_dims
    keys = coords[:, 2] * (W * H) + coords[:, 1] * W + coords[:, 0]

    # 5. Stable Sort
    sorted_indices = torch.argsort(keys, stable=True)
    sorted_pts = pts[sorted_indices]
    sorted_coords = coords[sorted_indices]
    sorted_keys = keys[sorted_indices]

    # 6. Group and Truncate
    unique_keys, counts = torch.unique_consecutive(sorted_keys, return_counts=True)
    num_voxels = counts.numel()

    # Fallback to C++ op when num_voxels > max_voxels [S1, unofficial]
    if num_voxels > max_voxels:
        raise NotImplementedError("Fallback to C++ op required when num_voxels > max_voxels")

    # Compute rank of each point within its voxel group
    start_indices = torch.cat([torch.tensor([0], device=counts.device), counts[:-1]])
    ranks = torch.arange(pts.shape[0], device=pts.device) - start_indices[torch.searchsorted(unique_keys, sorted_keys)]
    keep_mask = ranks < max_num_points

    final_pts = sorted_pts[keep_mask]
    final_coords = sorted_coords[keep_mask]

    # 7. Scatter Output
    voxels = torch.zeros((num_voxels, max_num_points, final_pts.shape[1]), device=pts.device)
    coors = torch.zeros((num_voxels, 3), dtype=torch.long, device=pts.device)
    num_points_per_voxel = torch.zeros((num_voxels,), dtype=torch.long, device=pts.device)

    # De-linearize unique keys to get x, y, z coordinates
    coors[:, 2] = unique_keys // (W * H)
    coors[:, 1] = (unique_keys % (W * H)) // W
    coors[:, 0] = unique_keys % W

    # Map kept points to voxel IDs and local ranks
    kept_voxel_ids = torch.searchsorted(unique_keys, sorted_keys[keep_mask])
    kept_ranks = ranks[keep_mask]
    dest_indices = kept_voxel_ids * max_num_points + kept_ranks

    # Scatter features
    voxels_flat = voxels.view(-1, final_pts.shape[1])
    voxels_flat[dest_indices] = final_pts

    # Compute actual point counts per voxel
    num_points_per_voxel = torch.bincount(kept_voxel_ids, minlength=num_voxels).long()

    return voxels, coors, num_points_per_voxel
```

## Subtopics

### Grid Pooling (Max Pooling over Points)
Aggregates features within voxels using max pooling rather than truncation [G]. Chosen when feature preservation is prioritized over strict point count limits [G]. [Link](4327-grid-pooling-max-pooling-over-points.md)

### Grid-based Scene Cropping with KNN Precomputation
Focuses on spatial cropping and neighbor search precomputation rather than the voxelization step itself [G]. Chosen for downstream neighbor queries [G]. [Link](4462-grid-based-scene-cropping-with-knn-precomputation.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** $O(N)$ for storing intermediate tensors (masks, coordinates, keys) [G].
*   **Performance:** On an NVIDIA H100 with PyTorch 2.12 and cu130, the method achieves 0.69–0.70 ms per frame for 250k points, compared to 69.8–70.1 ms for the C++ deterministic version, a ~100× speedup [S1, unofficial]. In a full end-to-end training loop, this reduces per-step time from 2.61 s to 0.38 s (~6.9× faster) [S1, unofficial].
*   **Strengths:** Bit-identical output to the reference implementation; highly parallelizable; reproducible [S1, unofficial].
*   **Limitations:** Falls back to the slower C++ implementation if the number of occupied voxels exceeds `max_voxels` [S1, unofficial]. Requires PyTorch and CUDA [G].
*   **When to use:** BEVFusion training where deterministic, reproducible voxelization is required and performance is critical [S1, unofficial].
*   **When not to use:** Deployment scenarios like Autoware which use different voxelizers (e.g., spconv hash voxelizer) [S1, unofficial].

## Background
The method was introduced in a pull request to the Tier4 AWML repository in June 2026 by Max-Bin [S1, unofficial]. It was developed to address a bottleneck in BEVFusion training, where the existing deterministic CUDA voxelizer was too slow due to its sequential nature [S1, unofficial]. The method leverages PyTorch's built-in sorting and scattering operations to achieve parallelism while maintaining the strict determinism required for reproducible research and training [S1, unofficial].

## Sources
[S1] perf(BEVFusion): faster bit-identical GPU voxelizer (training), https://github.com/tier4/AWML/pull/212, fetched 2026-10-26 (unofficial)
