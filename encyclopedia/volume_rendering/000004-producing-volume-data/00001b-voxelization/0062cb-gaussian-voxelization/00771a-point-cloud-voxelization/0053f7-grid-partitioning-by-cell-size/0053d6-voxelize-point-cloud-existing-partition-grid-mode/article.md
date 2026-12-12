# Voxelize Point Cloud (Existing Partition Grid Mode)
Also called: Existing Image Geometry, Existing Partition Grid

## Overview
This method voxelizes a point cloud by mapping points into a pre-existing destination grid geometry rather than computing grid parameters from the point cloud's bounding box [S1, unofficial]. It differs from [Voxelize Point Cloud (Basic Mode)](15079-voxelize-point-cloud-basic-mode.md) and [Voxelize Point Cloud (Advanced Mode)](15082-voxelize-point-cloud-advanced-mode.md) by rejecting automatic grid generation, instead relying on an external grid specification [G]. It builds on the shared principles of [Grid Partitioning by Cell Size](15111-grid-partitioning-by-cell-size.md) [G].

## How it works
**Inputs and outputs:**
- Input: A point cloud geometry (vertices) and an existing destination grid geometry (origin, spacing, dimensions) [S1, unofficial].
- Output: A voxelized occupancy grid (or attribute data) aligned with the existing grid geometry [G].

**Data structures:**
The existing grid geometry defines the target space with the following fields [G]:
- `origin`: 3D vector $(o_x, o_y, o_z)$ representing the grid's starting corner.
- `spacing`: Scalar $s$ representing the uniform edge length of each cubic cell ($s_x = s_y = s_z = s$).
- `dimensions`: 3D vector $(D_x, D_y, D_z)$ representing the number of cells along each axis.

**Steps:**
1. Validate the existing grid geometry. Check that the spacing $s$ is strictly greater than zero. If $s \le 0$, abort with error code -45983 [S1, unofficial].
2. For each point $p = (p_x, p_y, p_z)$ in the input point cloud:
   a. Compute the voxel indices $(v_x, v_y, v_z)$ using the floor function [G]:
      $$ v_i = \lfloor (p_i - o_i) / s \rfloor $$
      for each axis $i \in \{x, y, z\}$.
   b. Clamp the indices to the valid range $[0, D_i - 1]$ for each axis [G]. Points falling outside the grid bounds are clamped to the nearest boundary voxel [G].
   c. Mark the voxel at $(v_x, v_y, v_z)$ in the output grid as occupied [G].

**Parameters:**
- Spacing $s$: Must be $> 0$ [S1, unofficial].
- Origin $(o_x, o_y, o_z)$: Defined by the existing grid geometry [S1, unofficial].
- Dimensions $(D_x, D_y, D_z)$: Defined by the existing grid geometry [S1, unofficial].

**Edge cases and pitfalls:**
- Invalid spacing: If the existing grid has spacing $\le 0$, the method fails with error -45983 [S1, unofficial].
- Out-of-bounds points: Points outside the grid are clamped, which may cause multiple distinct points to map to the same boundary voxel or distort the spatial distribution near edges [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxelize_point_cloud_existing_grid(points, grid_origin, grid_spacing, grid_dimensions):
    """
    Voxelize points into a pre-existing grid.
    
    Args:
        points: List of 3D points (x, y, z).
        grid_origin: Tuple (ox, oy, oz) of the grid's origin.
        grid_spacing: Float s > 0, the cell edge length.
        grid_dimensions: Tuple (dx, dy, dz) of the number of cells.
        
    Returns:
        A flat boolean array of size dx * dy * dz indicating occupied voxels.
    """
    if grid_spacing <= 0:
        raise ValueError("Error -45983: Grid spacing must be greater than zero.")
    
    dx, dy, dz = grid_dimensions
    ox, oy, oz = grid_origin
    
    # Initialize flat occupancy grid
    occupancy = [False] * (dx * dy * dz)
    
    for p in points:
        px, py, pz = p
        
        # Compute voxel indices using floor (handles negative offsets correctly)
        vx = math.floor((px - ox) / grid_spacing)
        vy = math.floor((py - oy) / grid_spacing)
        vz = math.floor((pz - oz) / grid_spacing)
        
        # Clamp indices to valid range [0, D_i - 1]
        vx = max(0, min(vx, dx - 1))
        vy = max(0, min(vy, dy - 1))
        vz = max(0, min(vz, dz - 1))
        
        # Mark voxel as occupied (row-major layout: x varies slowest, z fastest)
        idx = vx * (dy * dz) + vy * dz + vz
        occupancy[idx] = True
        
    return occupancy
```

## Subtopics

### Point-Cloud Splatting for Grid Initialization
A strategy to initialize the occupancy grid by treating geometry points as finite-sized entities that splat to nearby grid cells within a radius, rather than as infinitesimal points, to complete small missing regions [S2]. The radius parameter is defined as 'within a radius' but no explicit value is specified [S2]. This approach adds more empty grid cells to the occupancy grid, which is a trade-off for completing missing regions [S2]. Significant quantitative and qualitative performance improvement is observed when using splatting for initialization, although it cannot completely remove missing regions [S2].

## Operating characteristics
- **Time complexity:** Linear with respect to the number of points $N$, $O(N)$, as each point is processed independently [G].
- **Memory complexity:** Linear with respect to the grid volume $D_x \times D_y \times D_z$ for the output occupancy grid [G].
- **Strengths:** Allows integration with pre-defined coordinate systems or resolutions; avoids the need to compute bounding boxes and grid parameters from the point cloud [G].
- **Limitations:** Requires a valid pre-existing grid; points outside the grid are clamped, potentially losing spatial information at boundaries; does not handle missing regions as effectively as splatting variants [G].
- **When to use:** When the target grid geometry is already defined by other parts of the pipeline or external specifications [G].
- **When not to use:** When the point cloud's bounding box is the natural reference frame, or when missing regions in the occupancy grid are a critical issue (consider splatting variants) [G].

## Background
This method is part of the voxelization pipeline in `simplnx`, where it is implemented as `VoxelizePointCloudFilter` [S1, unofficial]. It is designed to work with chunked data stores and supports various input geometries including points, edges, triangles, quads, tetrahedra, and hexahedra [S1, unofficial].

## Sources
[S1] FILT: Voxelize Point Cloud, https://github.com/BlueQuartzSoftware/simplnx/pull/1724, fetched 2026-10-27 (unofficial)
[S2] INGeo: Accelerating Instant Neural Scene Reconstruction with Noisy Geometry Priors, https://doi.org/10.1007/978-3-031-25066-8_40, fetched 2026-10-26
