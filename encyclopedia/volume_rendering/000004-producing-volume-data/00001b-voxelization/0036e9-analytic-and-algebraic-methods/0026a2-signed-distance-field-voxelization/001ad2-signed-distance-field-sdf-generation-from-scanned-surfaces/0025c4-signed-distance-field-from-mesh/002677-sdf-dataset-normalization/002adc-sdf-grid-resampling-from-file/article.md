# SDF Grid Resampling from File

## Overview
This method reads a raw Signed Distance Field (SDF) text file containing an arbitrary-resolution grid, parses its metadata, and resamples it into a target cubic grid resolution using coordinate mapping and clamping [S1, unofficial]. It converts pre-computed SDF data into a standardized format suitable for downstream tasks [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A raw text file containing SDF values, grid resolution, bounding box minimum, and voxel size [S1, unofficial].
- **Input:** Target cubic grid resolution (`target_grid_res`) [S1, unofficial].
- **Input:** Target bounding box minimum (`target_bounding_box_min`) and maximum (`target_bounding_box_max`) [S1, unofficial].
- **Input:** Target voxel size (`target_voxel_size`) [S1, unofficial].
- **Output:** A 3D tensor of shape `(target_grid_res, target_grid_res, target_grid_res)` containing the resampled SDF values [S1, unofficial].

**Data Structures:**
- **Source Grid:** A 3D array of size `grid_res_x` × `grid_res_y` × `grid_res_z` [S1, unofficial]. The source file stores values in Z, Y, X order, which maps to `grid[X][Y][Z]` in memory [S1, unofficial].
- **Target Grid:** A 3D tensor of size `target_grid_res` × `target_grid_res` × `target_grid_res` [S1, unofficial].
- **Point Tensor:** A 2D tensor of shape `(N, 3)` where `N = target_grid_res^3`, representing the physical coordinates of each target voxel center [S1, unofficial].

**Parameters:**
- `target_grid_res`: Target cubic resolution. Typical value: 64 or higher [S1, unofficial].
- `target_voxel_size`: Physical voxel size for the target grid. Typical value: 0.002 [S1, unofficial].

**Steps:**
1. **Parse File Header:** Read the first line to extract `grid_res_x`, `grid_res_y`, `grid_res_z` [S1, unofficial]. Read the second line to extract `bounding_box_min_x`, `bounding_box_min_y`, `bounding_box_min_z` [S1, unofficial]. Read the third line to extract `voxel_size` [S1, unofficial].
2. **Compute Source Bounding Box:** Calculate `bounding_box_max_x = bounding_box_min_x + voxel_size * (grid_res_x - 1)`, and similarly for Y and Z [S1, unofficial].
3. **Determine Normalization Scale:** Compute `min_bounding_box_min = min(bounding_box_min_x, bounding_box_min_y, bounding_box_min_z)` and `max_bounding_box_max = max(bounding_box_max_x, bounding_box_max_y, bounding_box_max_z)` [S1, unofficial]. Calculate `max_dist = max(bounding_box_max_x - bounding_box_min_x, bounding_box_max_y - bounding_box_min_y, bounding_box_max_z - bounding_box_min_z)` [S1, unofficial].
4. **Initialize Source Grid:** Create a 3D array of size `grid_res_x` × `grid_res_y` × `grid_res_z` [S1, unofficial]. Initialize all values to 2 [S1, unofficial].
5. **Read SDF Values:** Iterate through the file in Z, Y, X order [S1, unofficial]. For each `k` in `[0, grid_res_z)`, `j` in `[0, grid_res_y)`, `i` in `[0, grid_res_x)`, read a float value and assign it to `grid[i][j][k]` [S1, unofficial].
6. **Generate Target Coordinates:** Create linear spaces for X, Y, Z: `linear_space = torch.linspace(0, target_grid_res-1, target_grid_res)` [S1, unofficial]. Create a meshgrid of these spaces and flatten them into a 2D tensor `loop` of shape `(N, 3)` representing integer indices in the target grid [S1, unofficial].
7. **Map to Physical Space:** Construct `bounding_min_matrix` by repeating `bounding_box_min` for all N points [S1, unofficial]. Construct `move_to_center_matrix` to center the source bounding box within the target scale [S1, unofficial]. The offset for each axis is `(max_dist - (bounding_box_max_axis - bounding_box_min_axis)) / 2` [S1, unofficial]. Calculate physical points:
   $$ \text{points} = \text{bounding\_min\_matrix} + \text{target\_voxel\_size} \times \frac{\text{max\_dist}}{\text{target\_bounding\_box\_max} - \text{target\_bounding\_box\_min}} \times \text{loop} - \text{move\_to\_center\_matrix} $$
   [S1, unofficial].
8. **Clamp Out-of-Bounds Points:** If any point coordinate falls outside the source bounding box `[bounding_box_min, bounding_box_max]`, clamp it to the nearest face of the bounding box to prevent out-of-bounds memory access during interpolation [S1, unofficial].
9. **Compute Voxel Indices:** For each point, compute the minimum voxel index in the source grid:
   $$ \text{voxel\_index} = \lfloor (\text{points} - \text{bounding\_min\_matrix}) / \text{voxel\_size} \rfloor $$
   Clamp the indices to `[0, grid_res - 2]` to ensure valid trilinear interpolation neighbors [S1, unofficial].
10. **Interpolate Values:** Perform trilinear interpolation using the clamped points and voxel indices [G].
11. **Reshape Output:** Reshape the resulting 1D array of interpolated values into `(target_grid_res, target_grid_res, target_grid_res)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def read_sdf(file_path, target_grid_res, target_bounding_box_min, target_bounding_box_max, target_voxel_size):
    # Step 1: Parse Header
    with open(file_path, 'r') as f:
        line = f.readline().split()
        grid_res_x, grid_res_y, grid_res_z = int(line[0]), int(line[1]), int(line[2])
        line = f.readline().split()
        bounding_box_min_x, bounding_box_min_y, bounding_box_min_z = float(line[0]), float(line[1]), float(line[2])
        voxel_size = float(f.readline())

    # Step 2: Compute Source Bounding Box
    bounding_box_max_x = bounding_box_min_x + voxel_size * (grid_res_x - 1)
    bounding_box_max_y = bounding_box_min_y + voxel_size * (grid_res_y - 1)
    bounding_box_max_z = bounding_box_min_z + voxel_size * (grid_res_z - 1)

    # Step 3: Determine Normalization Scale
    max_dist = max(
        bounding_box_max_x - bounding_box_min_x,
        bounding_box_max_y - bounding_box_min_y,
        bounding_box_max_z - bounding_box_min_z
    )

    # Step 4 & 5: Initialize and Read Source Grid
    source_grid = torch.full((grid_res_x, grid_res_y, grid_res_z), 2.0)
    with open(file_path, 'r') as f:
        f.readline(); f.readline(); f.readline() # Skip header
        for k in range(grid_res_z):
            for j in range(grid_res_y):
                for i in range(grid_res_x):
                    source_grid[i, j, k] = float(f.readline())

    # Step 6: Generate Target Coordinates
    N = target_grid_res ** 3
    linear_space = torch.linspace(0, target_grid_res - 1, target_grid_res)
    xx, yy, zz = torch.meshgrid(linear_space, linear_space, linear_space, indexing='ij')
    loop = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)

    # Step 7: Map to Physical Space
    bounding_min_tensor = torch.tensor([bounding_box_min_x, bounding_box_min_y, bounding_box_min_z]).repeat(N, 1)
    move_to_center_x = (max_dist - (bounding_box_max_x - bounding_box_min_x)) / 2
    move_to_center_y = (max_dist - (bounding_box_max_y - bounding_box_min_y)) / 2
    move_to_center_z = (max_dist - (bounding_box_max_z - bounding_box_min_z)) / 2
    move_to_center_tensor = torch.tensor([move_to_center_x, move_to_center_y, move_to_center_z]).repeat(N, 1)

    target_bbox_size = target_bounding_box_max - target_bounding_box_min
    scale_factor = target_voxel_size * max_dist / target_bbox_size
    points = bounding_min_tensor + scale_factor * loop - move_to_center_tensor

    # Step 8: Clamp Out-of-Bounds Points
    points = torch.clamp(points, 
                         torch.tensor([bounding_box_min_x, bounding_box_min_y, bounding_box_min_z]),
                         torch.tensor([bounding_box_max_x, bounding_box_max_y, bounding_box_max_z]))

    # Step 9: Compute Voxel Indices
    min_tensor = torch.tensor([bounding_box_min_x, bounding_box_min_y, bounding_box_min_z]).unsqueeze(0)
    voxel_idx = torch.floor((points - min_tensor) / voxel_size).clamp(max=torch.tensor([grid_res_x - 2, grid_res_y - 2, grid_res_z - 2]))
    ix, iy, iz = voxel_idx[:, 0].long(), voxel_idx[:, 1].long(), voxel_idx[:, 2].long()

    # Step 10: Interpolate (Trilinear) [G]
    x = (points[:, 0] - bounding_box_min_x) / voxel_size
    y = (points[:, 1] - bounding_box_min_y) / voxel_size
    z = (points[:, 2] - bounding_box_min_z) / voxel_size

    x0, y0, z0 = ix, iy, iz
    x1 = torch.clamp(x0 + 1, max=grid_res_x - 1)
    y1 = torch.clamp(y0 + 1, max=grid_res_y - 1)
    z1 = torch.clamp(z0 + 1, max=grid_res_z - 1)

    fx = x - x0.float()
    fy = y - y0.float()
    fz = z - z0.float()

    v000 = source_grid[x0, y0, z0]
    v100 = source_grid[x1, y0, z0]
    v010 = source_grid[x0, y1, z0]
    v110 = source_grid[x1, y1, z0]
    v001 = source_grid[x0, y0, z1]
    v101 = source_grid[x1, y0, z1]
    v011 = source_grid[x0, y1, z1]
    v111 = source_grid[x1, y1, z1]

    def lerp(a, b, t): return a + t * (b - a)
    ix_interp = lerp(v000, v100, fx)
    ix_interp = lerp(ix_interp, lerp(v010, v110, fx), fy)
    result = lerp(ix_interp, lerp(v001, v101, fx), fz)
    result = lerp(result, lerp(v011, v111, fx), fz)

    # Step 11: Reshape Output
    target_grid = result.reshape(target_grid_res, target_grid_res, target_grid_res)
    return target_grid
```

## Subtopics

### [GPU-accelerated SDF Voxelization via Trilinear Interpolation](17028-gpu-accelerated-sdf-voxelization-via-trilinear-interpolation.md)
This method converts pre-computed SDF data into a voxel grid suitable for Lattice Boltzmann Method (LBM) simulations, serving as an alternative to runtime STL mesh voxelization. It leverages GPU-accelerated trilinear interpolation to produce smoother solid boundaries compared to ray-casting STL triangles, and offers performance benefits for complex geometries that are reused across multiple simulations. Choose this variant when high-throughput boundary smoothing is required for repeated physics simulations.

## Operating characteristics
- **Time Complexity:** Dominated by file I/O and the interpolation step [G]. Reading the file is $O(N_{source})$ [G]. Generating target coordinates is $O(N_{target})$ [G]. Interpolation is $O(N_{target})$ with a constant factor for 8 memory accesses and arithmetic operations [G].
- **Memory Complexity:** $O(N_{source} + N_{target})$ to store the source grid and target points/values [G].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Simple to implement; handles arbitrary source resolutions; robust clamping prevents crashes [S1, unofficial].
- **Limitations:** CPU-bound in the provided implementation; clamping strategy is aggressive (pushing points to a corner) which may introduce artifacts at boundaries; `calculate_sdf_value` is not defined, requiring the implementer to write the interpolation logic [S1, unofficial].
- **When to use:** When converting pre-computed SDF data to a standard cubic resolution for LBM or neural network input [S1, unofficial].
- **When not to use:** When real-time mesh voxelization is required; when high-precision boundary representation is critical and the aggressive clamping introduces errors [G].

## Background
This method originates from the SDFDiff project, which explores differentiable rendering using Signed Distance Fields [S1, unofficial]. It is used to prepare SDF data for training neural networks or for use in physics simulations like LBM [S1, unofficial]. The approach is part of a pipeline that normalizes meshes and generates SDFs, then resamples them for consistent input dimensions [S1, unofficial].

## Sources
[S1] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
