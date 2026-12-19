# Error-Driven Point Resampling & Grid Aggregation
## Overview
This method refines a point cloud for tetrahedral grid rendering by accumulating per-pixel rendering errors from multiple camera views into a 3D voxel grid to compute mean error density [S1, unofficial]. It guides point resampling by spawning new points directly within error-weighted voxels, avoiding the aggressive thresholding or cleaning that typically degrades quality or inflates memory usage in naive point-growing strategies [S1, unofficial]. It builds on [Point Resampling with Neighbor Masking](2710-point-resampling-with-neighbor-masking.md) by providing the error metric that drives the resampling decisions [S1, unofficial].

## How it works
**Inputs:**
- `voxel_resolution`: Integer, default 32. Grid resolution in each dimension [S1, unofficial].
- `resolution`: List of integers, default `[1024, 1024]`. Camera image resolution [S1, unofficial].
- `aggregation_method`: String, default `'interpolation'`. Method for aggregating sampled points [S1, unofficial].
- `resampled_points_method`: String, default `'partial'`. Strategy for point resampling [S1, unofficial].
- `device`: String, default `'cuda'`. Compute device [S1, unofficial].
- A set of camera views, each providing rendered positions and masks [S1, unofficial].

**Outputs:**
- A refined point cloud with points spawned in high-error regions [S1, unofficial].
- A voxel grid containing mean error density values [S1, unofficial].

**Data Structures:**
- `Grid`: A 3D voxel grid structure.
  - `voxel_resolution`: The resolution of the grid.
  - `density`: A 3D tensor storing the accumulated mean error density.
  - `point_voxel_idx`: A method to convert 3D world positions to voxel indices.
  - `sample_points`: A method to generate new points based on the grid's density/error distribution.

**Steps:**
1. Initialize the voxel grid with `Grid(voxel_resolution, -1.0, 2.0)` [S1, unofficial].
2. For each camera view in the set:
   a. Render positions and masks using `render_pos_mask` [S1, unofficial].
   b. Filter pixels where `current_mask.squeeze(-1) > 0.5` to identify active pixels [S1, unofficial].
   c. Convert the filtered 3D positions to voxel indices using `grid.point_voxel_idx` [S1, unofficial].
   d. Validate the indices against the grid bounds to ensure they are within `[0, voxel_resolution-1]` for all dimensions [S1, unofficial].
   e. Flatten the valid voxel indices into a 1D tensor `flattened_voxel_indices` [S1, unofficial].
   f. Compute the per-pixel rendering error for the filtered pixels [S1, unofficial].
   g. Scatter-add the errors and counts to 1D tensors using `flattened_voxel_indices` as indices [S1, unofficial].
3. Reshape the 1D error and count tensors back to 3D grids corresponding to the voxel resolution [S1, unofficial].
4. Accumulate the error and count grids across all camera views [S1, unofficial].
5. Compute the mean error density for each voxel:
   $$ \text{grid\_point\_errors} = \begin{cases} \frac{\text{grid\_point\_errors}}{\text{grid\_point\_counts}} & \text{if } \text{grid\_point\_counts} > 0 \\ \text{grid\_point\_errors} & \text{otherwise} \end{cases} $$
   This is implemented as `grid_point_errors = torch.where(grid_point_counts > 0, grid_point_errors / grid_point_counts, grid_point_errors)` [S1, unofficial].
6. Assign the computed mean error to `grid.density` [S1, unofficial].
7. Sample new points from the grid using `grid.sample_points`, guided by the error density [S1, unofficial]. The specific sampling strategy is determined by the `aggregation_method` and `resampled_points_method` parameters [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def error_driven_resampling(cameras, voxel_resolution=32, resolution=(1024, 1024),
                            aggregation_method='interpolation',
                            resampled_points_method='partial', device='cpu'):
    grid_size = voxel_resolution ** 3
    grid_point_errors = [0.0] * grid_size
    grid_point_counts = [0] * grid_size

    for camera in cameras:
        positions, masks = render_pos_mask(camera, resolution)
        active_mask = [m > 0.5 for m in masks]
        filtered_positions = [p for p, m in zip(positions, active_mask) if m]
        masked_error = compute_error(camera, filtered_positions)

        voxel_indices = point_to_voxel_idx(filtered_positions, voxel_resolution, -1.0, 2.0)
        valid_indices = [idx for idx in voxel_indices if all(0 <= i < voxel_resolution for i in idx)]
        valid_errors = [err for idx, err in zip(voxel_indices, masked_error) if idx in valid_indices]

        for idx_3d, err in zip(valid_indices, valid_errors):
            flat_idx = idx_3d[0] * (voxel_resolution ** 2) + idx_3d[1] * voxel_resolution + idx_3d[2]
            grid_point_errors[flat_idx] += err
            grid_point_counts[flat_idx] += 1

    for i in range(grid_size):
        if grid_point_counts[i] > 0:
            grid_point_errors[i] /= grid_point_counts[i]

    grid_density = grid_point_errors
    new_points = sample_points_from_grid(grid_density, voxel_resolution, aggregation_method, resampled_points_method)
    return new_points

def render_pos_mask(camera, resolution):
    # Renders positions and masks for the given camera and resolution [S1, unofficial]
    return [], []

def compute_error(camera, positions):
    # Computes per-pixel rendering error; formula not detailed in sources [G]
    return [0.0] * len(positions)

def point_to_voxel_idx(positions, voxel_resolution, min_val, max_val):
    # Converts 3D world positions to voxel indices [S1, unofficial]
    indices = []
    for p in positions:
        idx = [int((p[i] - min_val) / (max_val - min_val) * voxel_resolution) for i in range(3)]
        indices.append(idx)
    return indices

def sample_points_from_grid(density, voxel_resolution, aggregation_method, resampled_points_method):
    # Samples new points based on density and resampling strategy [S1, unofficial]
    return []
```

**Edge Cases and Pitfalls:**
- **Zero Counts:** Voxels with no active pixels have a count of 0. The mean error calculation handles this by leaving the error value unchanged [S1, unofficial].
- **Index Out of Bounds:** Voxel indices must be validated against the grid bounds to prevent memory access errors during scatter operations [S1, unofficial].
- **Precision:** Accumulating errors across many cameras and pixels may lead to precision issues if not handled carefully. Using appropriate data types (e.g., float32 or float64) is important [G].
- **Error Metric:** The specific formula for `compute_error` is not detailed in the sources. It likely involves comparing rendered colors/depths with ground truth or previous iterations [G].

## Subtopics

### [VET Point Spawning](19093-vet-point-spawning.md)
VET Point Spawning is a process to add points to a point cloud based on a visual error volume to improve neural rendering quality. Unlike naive point-growing strategies or methods that unproject pixel errors into voxels (such as SNP), VET spawns points directly within error-weighted voxels, avoiding the need for aggressive thresholding or cleaning that typically degrades quality or inflates memory usage.

## Operating characteristics
- **Time Complexity:** Depends on the number of cameras, pixels, and voxels. The scatter-add operation is efficient on GPU. The complexity is roughly $O(N_{cameras} \times N_{pixels} + N_{voxels})$ [G].
- **Memory Complexity:** $O(N_{voxels})$ for storing the error and count grids [G].
- **Performance:** The method leverages GPU parallelism for rendering and scatter operations, making it suitable for large-scale point clouds [G].
- **Strengths:** Directly targets areas of high rendering error, leading to efficient point distribution. Avoids aggressive thresholding [S1, unofficial].
- **Limitations:** Requires multiple camera views for accurate error estimation. The quality depends on the error metric used [G].

## Background
The method is part of the TetWeave project, which focuses on tetrahedral grid refinement for neural rendering [S1, unofficial].

## Sources
[S1] AlexandreBinninger/TetWeave, https://github.com/AlexandreBinninger/TetWeave, fetched 2026-10-27 (unofficial)
