# Grid Interpolation Voxelization
Also called: PyVista UniformGrid Interpolation, Voxelization of Point Cloud via Interpolation onto Uniform Grid

## Overview
Grid Interpolation Voxelization converts an unstructured 3D point cloud with scalar attributes into a regular 3D voxel grid (UniformGrid) by spatially interpolating point values onto grid cell centers [S1, unofficial]. Unlike surface-based voxelizers that require a watertight mesh, this method handles unstructured data directly by defining a bounding volume and sampling point attributes via distance-weighted interpolation [S1, unofficial]. It is chosen when the input is a raw point cloud and the goal is to create a dense, regular volume representation for visualization or further grid-based processing, rather than a sparse set of occupied cells [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: An unstructured point cloud with coordinates $(x, y, z)$ and scalar values (e.g., field `a`) [S1, unofficial].
- Output: A `UniformGrid` object containing interpolated scalar values at each voxel center, optionally filtered to a mask of valid voxels [S1, unofficial].

**Data Structures:**
- `UniformGrid`: A regular 3D grid defined by origin, spacing, and dimensions $(n, n, n)$ [S1, unofficial].
- `Mask`: A boolean array identifying voxels where the interpolated scalar value is greater than 0 [S1, unofficial].

**Parameters:**
- `n`: Number of voxels along each axis (assumed cubic grid) [S1, unofficial]. Typical value: 300 [S1, unofficial].
- `margin`: Padding added to the bounding box to ensure point coverage [S1, unofficial]. Typical value: 100 (units match input data) [S1, unofficial].
- `radius`: Interpolation search radius [S1, unofficial]. Typical value: $2 \times \text{spacing}$ [S1, unofficial].

**Steps:**
1. **Compute Bounds:** Determine the bounding box of the input point cloud: $[x_{min}, x_{max}, y_{min}, y_{max}, z_{min}, z_{max}]$ [S1, unofficial].
2. **Define Extent:** Calculate the total diameter of the grid space by subtracting the minimum bound from the maximum bound for each axis and adding twice the margin:
   $$
   \text{diameter} = (x_{max} - x_{min}) + 2 \cdot \text{margin}
   $$
   (Assuming isotropic spacing and a cubic grid, the same diameter applies to $y$ and $z$) [S1, unofficial].
3. **Initialize Grid:** Create a `UniformGrid` with dimensions $(n, n, n)$ [S1, unofficial].
4. **Set Origin:** Set the grid origin to the minimum bound minus the margin for all three dimensions:
   $$
   \text{origin} = [x_{min} - \text{margin}, y_{min} - \text{margin}, z_{min} - \text{margin}]
   $$
   [S1, unofficial].
5. **Set Spacing:** Calculate the voxel spacing by dividing the diameter by $(n - 1)$:
   $$
   \text{spacing} = \frac{\text{diameter}}{n - 1}
   $$
   Set the grid spacing to $[\text{spacing}, \text{spacing}, \text{spacing}]$ [S1, unofficial].
6. **Interpolate:** Interpolate the point cloud's scalar values onto the uniform grid using a search radius of $2 \times \text{spacing}$ [S1, unofficial].
7. **Mask Valid Voxels:** Create a boolean mask where the interpolated scalar value (e.g., field `a`) is greater than 0 [S1, unofficial].
8. **Extract Valid Points:** Extract the voxels corresponding to the mask, ensuring adjacent cells are not included [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import pyvista as pv

def grid_interpolation_voxelization(points, n=300, margin=100, radius_factor=2.0):
    # 1. Compute bounds
    bounds = points.bounds
    x_min, x_max, y_min, y_max, z_min, z_max = bounds

    # 2. Define extent and diameter (isotropic)
    diameter = (x_max - x_min) + 2 * margin

    # 3. Initialize UniformGrid
    grid = pv.UniformGrid(dimensions=(n, n, n))

    # 4. Set origin
    grid.origin = [x_min - margin, y_min - margin, z_min - margin]

    # 5. Set spacing
    spacing = diameter / (n - 1)
    grid.spacing = [spacing, spacing, spacing]

    # 6. Interpolate
    radius = spacing * radius_factor
    vox = grid.interpolate(points, radius=radius)

    # 7. Mask valid voxels
    mask = vox['a'] > 0

    # 8. Extract valid points
    vox_valid = vox.extract_points(mask, adjacent_cells=False)

    return vox_valid
```

**Edge Cases and Pitfalls:**
- **Performance:** Directly plotting all points as glyphs breaks down with large datasets (e.g., 7 million points) [S1, unofficial]. Voxelization reduces data size significantly, making visualization feasible [S1, unofficial].
- **Surface Requirement:** Unlike `PVGeo.filters.VoxelizePoints()`, which requires a surface and fails on unstructured point clouds, this method handles unstructured data directly [S1, unofficial].

## Operating characteristics

## Background
This method is documented in the PyVista support community as a solution for voxelizing point clouds without requiring a surface mesh [S1, unofficial]. It leverages PyVista's `UniformGrid` and `interpolate` methods to achieve the conversion [S1, unofficial].

## Sources
[S1] Voxelising Point Cloud, https://github.com/pyvista/pyvista-support/issues/346, fetched 2026-11-06 (unofficial)
