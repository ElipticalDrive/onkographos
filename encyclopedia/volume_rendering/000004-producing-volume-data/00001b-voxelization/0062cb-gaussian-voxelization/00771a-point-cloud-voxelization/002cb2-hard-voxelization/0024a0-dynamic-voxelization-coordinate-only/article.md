# Dynamic Voxelization (Coordinate Only)
## Overview
Dynamic Voxelization (Coordinate Only) computes discrete voxel indices for each point in a point cloud without aggregating features or assigning points to a fixed-size voxel grid [S1, unofficial]. It solves the coordinate mapping step in point cloud processing pipelines, differing from [Hard Voxelization](5345-hard-voxelization.md) by skipping fixed-grid assignment and duplicate resolution, and from [Dynamic Voxelization (Coordinate and Feature)](18416-dynamic-voxelization-coordinate-and-feature.md) by omitting feature scatter-reduction [G].

## How it works
**Inputs and Outputs:**
- Input: Point coordinates tensor of shape $(N, D)$, bounding box $[x_{min}, y_{min}, z_{min}, x_{max}, y_{max}, z_{max}]$, and voxel sizes $[v_x, v_y, v_z]$ [S1, unofficial].
- Output: Tensor `coors` of shape $(N, D)$ containing integer voxel indices $(i, j, k)$ for each point [S1, unofficial].

**Data Structures:**
- `coors`: Output tensor of size $N \times D$ storing computed voxel indices [S1, unofficial].

**Steps:**
1. Calculate Grid Dimensions: Compute grid dimensions $(D_x, D_y, D_z)$ using the bounding box and voxel sizes with rounding [S1, unofficial].
2. Compute Voxel Coordinates: Map each point's continuous coordinates to discrete voxel indices using floor division relative to the bounding box origin [S1, unofficial].
3. Store Results: Write the computed indices $(i, j, k)$ into the `coors` tensor at the corresponding point index [S1, unofficial].

**Formulas:**
Grid dimensions:
$$D_x = \text{round}\left(\frac{x_{max} - x_{min}}{v_x}\right), \quad D_y = \text{round}\left(\frac{y_{max} - y_{min}}{v_y}\right), \quad D_z = \text{round}\left(\frac{z_{max} - z_{min}}{v_z}\right)$$ [S1, unofficial].
Voxel indices for a point $(x, y, z)$:
$$i = \left\lfloor \frac{x - x_{min}}{v_x} \right\rfloor, \quad j = \left\lfloor \frac{y - y_{min}}{v_y} \right\rfloor, \quad k = \left\lfloor \frac{z - z_{min}}{v_z} \right\rfloor$$ [S1, unofficial].

**Parameters:**
- `NDim`: Number of coordinate dimensions, default 3 [S1, unofficial].
- `max_points`: Set to -1 to trigger coordinate-only output mode [S1, unofficial].

**Edge cases and pitfalls:**
Points outside the bounding box yield negative indices or indices $\ge D_x, D_y, D_z$, requiring boundary checks before memory access [G]. Floating-point precision in division may cause off-by-one errors near grid boundaries; using `floor` consistently with the bounding box definition prevents index drift [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dynamic_voxelize_coordinate_only(points, coors_range, voxel_size):
    """
    points: (N, D) list/array of point coordinates
    coors_range: [x_min, y_min, z_min, x_max, y_max, z_max]
    voxel_size: [v_x, v_y, v_z]
    Returns: (N, D) list of voxel coordinates
    """
    N = len(points)
    D = len(coors_range) // 2
    
    # Calculate grid dimensions
    grid_x = round((coors_range[3] - coors_range[0]) / voxel_size[0])
    grid_y = round((coors_range[4] - coors_range[1]) / voxel_size[1])
    grid_z = round((coors_range[5] - coors_range[2]) / voxel_size[2])
    
    # Initialize output array
    coors = [[0] * D for _ in range(N)]
    
    # Compute voxel coordinates for each point
    for i in range(N):
        for d in range(D):
            coors[i][d] = math.floor((points[i][d] - coors_range[d]) / voxel_size[d])
            
    return coors
```

## Subtopics

### [Dynamic Voxelization (Coordinate and Feature)](18416-dynamic-voxelization-coordinate-and-feature.md)
Extends coordinate-only mapping by performing scatter-reduction on point features during voxelization, returning both coordinates and aggregated features [G]. Choose this when feature aggregation is required alongside coordinate mapping [G].

## Operating characteristics
- Time Complexity: $O(N)$, as each point is processed independently without grid traversal [G].
- Memory Complexity: $O(N \times D)$ for the output coordinate tensor [G].
- Strengths: Avoids fixed-grid assignment overhead and duplicate resolution when only coordinate mappings are needed [G].
- Limitations: Does not aggregate features or enforce point limits per voxel, requiring downstream processing for feature handling [G].
- When to use: When `max_points` is -1 and only coordinate mappings are required [S1, unofficial].
- When not to use: When feature aggregation or fixed-grid assignment is necessary [G].

## Background
Originates from CUDA implementations for efficient point cloud processing in 3D object detection pipelines [S1, unofficial]. It is commonly deployed in autonomous driving and robotics applications where real-time coordinate mapping is critical [G].

## Sources
[S1] Susie0909/Multiscale_Voxelization_CUDA, https://github.com/Susie0909/Multiscale_Voxelization_CUDA, fetched 2026-10-27 (unofficial)
