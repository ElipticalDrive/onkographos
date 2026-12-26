# Near Plane Visibility Culling

Also called: Maskout Near Camera Voxels, Near Plane Visibility Check (mark_near)

## Overview
Near Plane Visibility Culling determines if voxels are too close to the camera for visibility, returning a boolean mask to exclude them from rendering [S2, unofficial].

## How it works
**Inputs:**
- `self_grid_xyz`: Tensor of voxel grid point coordinates [S1, unofficial].
- `cam_o`: Camera origin coordinates [S1, unofficial].
- `vox_centers`: Tensor of voxel center coordinates [S2, unofficial].
- `vox_lengths`: Tensor of voxel lengths [S2, unofficial].
- `cam.lookat`: Camera look-at vector [S2, unofficial].
- `cam.position`: Camera position coordinates [S2, unofficial].
- `near_plane`: Threshold for near-plane culling (float, default 0.2) [S2, unofficial].
- `near_clip`: Distance threshold for masking voxels near the camera [S1, unofficial].
- `n_duplicates`: Count of duplicates per voxel [S2, unofficial].
- `octree_paths`: List or tensor of octree paths [S2, unofficial].
- `density.grid`: Density values tensor to be masked [S1, unofficial].

**Outputs:**
- `is_near`: Boolean tensor of size `len(octree_paths)` indicating if each voxel is too near [S2, unofficial].
- `density.grid`: Updated density values with near voxels masked to -100 [S1, unofficial].

**Data Structures:**
- `self_grid_xyz`: Tensor generated via `torch.meshgrid` of `linspace` from `xyz_min` to `xyz_max` for each dimension, stacked at -1 [S1, unofficial].
- `is_near`: Boolean tensor initialized to `False` on CUDA [S2, unofficial].

**Steps:**
1. Generate `self_grid_xyz` using `torch.meshgrid` of `linspace` from `xyz_min` to `xyz_max` for each dimension, stacked at -1 [S1, unofficial].
2. Initialize `is_near` tensor of size `len(octree_paths)` with `False` on CUDA [S2, unofficial].
3. Calculate nearest distance from each grid point to each camera origin: `nearest_dist = amin(0) of amin(-1) of sqrt(sum((self_grid_xyz.unsqueeze(-2) - co)^2))` for `co` in `cam_o.split(100)` [S1, unofficial].
4. Identify visible voxels where `n_duplicates > 0`: `vis_idx = torch.where(n_duplicates > 0)[0]` [S2, unofficial].
5. Set `density.grid` values to -100 where `nearest_dist[None,None] <= near_clip` [S1, unofficial].
6. Calculate z-distance from voxel centers to camera position along the lookat vector: `zdist = ((vox_centers[vis_idx] - cam.position) * cam.lookat).sum(-1)` [S2, unofficial].
7. Mark voxels as near if `zdist <= near_plane + vox_lengths.squeeze(1)[vis_idx]`: `is_near[vis_idx] |= (zdist <= near_plane + vox_lengths.squeeze(1)[vis_idx])` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def mark_near(self_grid_xyz, cam_o, vox_centers, vox_lengths, cam_lookat, cam_position, near_plane, near_clip, n_duplicates, octree_paths, density_grid):
    # Step 2: Initialize is_near tensor of size len(octree_paths) with False on CUDA
    is_near = torch.zeros(len(octree_paths), dtype=torch.bool, device=self_grid_xyz.device)

    # Step 3: Calculate nearest distance from each grid point to each camera origin
    batch_mins = []
    for co in cam_o.split(100):
        # co shape: (M, 3)
        # self_grid_xyz shape: (N, 3)
        # diff shape: (N, M, 3)
        diff = self_grid_xyz.unsqueeze(-2) - co.unsqueeze(-3)
        dist = torch.sqrt(torch.sum(diff ** 2, dim=-1))  # (N, M)
        # amin(-1) computes the minimum distance over all cameras in the batch for each voxel
        batch_min = torch.amin(dist, dim=-1)  # (N,)
        batch_mins.append(batch_min)

    # amin(0) computes the minimum distance over all batches
    nearest_dist = torch.amin(torch.stack(batch_mins, dim=0), dim=0)  # (N,)

    # Step 4: Identify visible voxels where n_duplicates > 0
    vis_idx = torch.where(n_duplicates > 0)[0]

    # Step 5: Set density.grid values to -100 where nearest_dist <= near_clip
    density_grid[nearest_dist[None, None] <= near_clip] = -100.0

    # Step 6: Calculate z-distance from voxel centers to camera position along the lookat vector
    zdist = ((vox_centers[vis_idx] - cam_position) * cam_lookat).sum(-1)

    # Step 7: Mark voxels as near if zdist <= near_plane + vox_lengths
    is_near[vis_idx] |= (zdist <= near_plane + vox_lengths.squeeze(1)[vis_idx])

    return is_near
```

**Parameters:**
- `near_plane`: Default value 0.2, used as the threshold for near-plane culling [S2, unofficial].
- `near_clip`: Distance threshold for masking voxels near the camera [S1, unofficial].

**Edge Cases and Pitfalls:**
- Precision issues may arise when `zdist` is very close to `near_plane + vox_lengths` [G].
- Boundary conditions for `n_duplicates` must be handled to ensure `vis_idx` is valid [G].
- Not given in the sources.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Scaling:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial][S2, unofficial].
- **When to use:** Not given in the sources [S1, unofficial][S2, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial][S2, unofficial].

## Background
Near Plane Visibility Culling is used in 3D segmentation and rendering pipelines, such as SA3D, to handle near-plane clipping [S1, unofficial][S2, unofficial].

## Sources
[S1] Jumpat/SegmentAnythingin3D, https://github.com/Jumpat/SegmentAnythingin3D, fetched 2026-10-26 (unofficial)
[S2] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
