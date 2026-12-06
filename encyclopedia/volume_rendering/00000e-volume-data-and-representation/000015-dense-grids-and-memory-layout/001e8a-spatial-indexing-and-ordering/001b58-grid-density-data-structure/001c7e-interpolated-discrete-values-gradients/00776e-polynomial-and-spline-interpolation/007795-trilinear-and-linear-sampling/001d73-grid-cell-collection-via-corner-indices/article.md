# Grid Cell Collection via Corner Indices

Also called: 8-Corner Grid Sampling, Trilinear Corner Indexing, GatherGeoParams, GatherFeatParams, Gather Tri-Interpolated Feature Parameters, Gather Tri-Interpolated Geometry Parameters

## Overview
Grid Cell Collection via Corner Indices is a method to sample a 3D volume at a continuous coordinate by interpolating the 8 surrounding voxel corners using linear weights [S1, unofficial]. It solves the problem of retrieving dense feature or geometry parameters from a learnable voxel grid for neural rendering, serving as the differentiable core of trilinear interpolation [S2, S3, unofficial].

## How it works
**Inputs:**
- `point`: A continuous 3D coordinate $(x, y, z)$ or a batch of such coordinates [S1, S2, unofficial].
- `grid`: A 3D tensor or array storing voxel values (density, color, SDF, etc.) with dimensions $(D, H, W)$ or $(D, H, W, C)$ [S1, S2, unofficial].
- `boundary_mode`: String specifying behavior for out-of-bounds coordinates ('fill', 'clamp', 'periodic') [S1, S2, unofficial].
- `outsideValue`: The value to return if the point is out of bounds or contains NaN/Inf [S1, unofficial].

**Outputs:**
- `result`: The interpolated scalar or vector value at `point` [S1, S2, unofficial].

**Data Structures:**
- **VoxSample** (used in brick-based implementations): A struct containing two arrays of size 8:
  - `values`: Array of 8 floats.
  - `positions`: Array of 8 `vec3` coordinates.
  - Index mapping: Indices 0–3 correspond to the lowest Z-plane corners (sw, se, ne, nw); indices 4–7 correspond to the highest Z-plane corners (sw, se, ne, nw) [S4, unofficial].

**Numbered Steps:**
1. **Boundary Check:** If `boundary_mode` is 'fill' and `point` is outside the grid bounds $[0, D-1] \times [0, H-1] \times [0, W-1]$, return `outsideValue` [S1, unofficial].
2. **Compute Floor Indices:** Calculate the floor indices for each dimension:
   $$x_0 = \lfloor x \rfloor, \quad y_0 = \lfloor y \rfloor, \quad z_0 = \lfloor z \rfloor$$
   [S1, S2, unofficial]
3. **Compute Ceiling Indices:** Calculate the ceiling indices, clamped to the maximum grid dimension minus 1:
   $$x_1 = \min(x_0 + 1, W - 1)$$
   $$y_1 = \min(y_0 + 1, H - 1)$$
   $$z_1 = \min(z_0 + 1, D - 1)$$
   [S1, unofficial]
   *Note: In periodic boundary modes, indices are wrapped using modulo arithmetic instead of clamping [S2, unofficial].*
4. **Generate Corner Indices:** Form the 8 corner index triplets by combining $x_0/x_1$, $y_0/y_1$, and $z_0/z_1$ [S2, unofficial].
5. **Fetch Values:** Retrieve the values $v_i$ at these 8 corners from the grid tensor [S1, S2, unofficial].
6. **Compute Fractional Offsets:** Calculate the interpolation weights based on the fractional part of the coordinates:
   $$f_x = x - x_0, \quad f_y = y - y_0, \quad f_z = z - z_0$$
   [S1, unofficial]
7. **Compute Weights:** Define the 1D weight vectors:
   $$w_x = [1 - f_x, f_x]$$
   $$w_y = [1 - f_y, f_y]$$
   $$w_z = [1 - f_z, f_z]$$
   [S1, unofficial]
8. **Aggregate:** Initialize `result = 0`. Iterate through all 8 corners $i \in \{0, \dots, 7\}$ [S1, unofficial]. Let $ix, iy, iz$ be the bit decomposition of $i$ (where $ix = i \& 1$, $iy = (i >> 1) \& 1$, $iz = (i >> 2) \& 1$) [G].
   $$weight = w_x[ix] \cdot w_y[iy] \cdot w_z[iz]$$
   If $weight == 0$, skip (optimization for integer coordinates) [S1, unofficial].
   If $v_i$ is NaN or Infinity, discard the entire result and return `outsideValue` [S1, unofficial].
   $$result \leftarrow result + weight \cdot v_i$$
   [S1, unofficial]
9. **Final Check:** If `result` is not finite, return `outsideValue`; otherwise, return `result` [S1, unofficial].

**Pseudocode (Python):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def grid_cell_collection_via_corner_indices(points, grid, grid_dims, boundary_mode='clamp', outside_value=0.0):
    """
    points: list of (x, y, z) tuples or list of lists.
    grid: 3D list/tensor indexed as grid[z][y][x].
    grid_dims: tuple (D, H, W).
    boundary_mode: 'clamp', 'periodic', or 'fill'.
    outside_value: Value to return for out-of-bounds or invalid samples.
    """
    D, H, W = grid_dims
    results = []
    
    for x, y, z in points:
        # 1. Boundary Check
        if boundary_mode == 'fill':
            if x < 0 or x >= W or y < 0 or y >= H or z < 0 or z >= D:
                results.append(outside_value)
                continue

        # 2. Compute Floor Indices
        x0 = math.floor(x)
        y0 = math.floor(y)
        z0 = math.floor(z)

        # 3. Compute Ceiling Indices (Clamped)
        x1 = min(x0 + 1, W - 1)
        y1 = min(y0 + 1, H - 1)
        z1 = min(z0 + 1, D - 1)

        # Periodic boundary handling
        if boundary_mode == 'periodic':
            x0 = x0 % W; x1 = x1 % W
            y0 = y0 % H; y1 = y1 % H
            z0 = z0 % D; z1 = z1 % D

        # 4 & 5. Generate Corner Indices and Fetch Values
        corners = []
        for i in range(8):
            ix = i & 1
            iy = (i >> 1) & 1
            iz = (i >> 2) & 1
            cx = x0 if ix == 0 else x1
            cy = y0 if iy == 0 else y1
            cz = z0 if iz == 0 else z1
            corners.append(grid[cz][cy][cx])

        # 6 & 7. Compute Fractional Offsets and Weights
        fx = x - x0
        fy = y - y0
        fz = z - z0
        wx = [1.0 - fx, fx]
        wy = [1.0 - fy, fy]
        wz = [1.0 - fz, fz]

        # 8. Aggregate
        result = 0.0
        for iz in range(2):
            for iy in range(2):
                for ix in range(2):
                    weight = wx[ix] * wy[iy] * wz[iz]
                    if weight == 0.0:
                        continue
                    idx = iz * 4 + iy * 2 + ix
                    v = corners[idx]
                    if not math.isfinite(v):
                        result = outside_value
                        break
                    result += weight * v
                if not math.isfinite(result):
                    break
            if not math.isfinite(result):
                break

        # 9. Final Check
        if not math.isfinite(result):
            result = outside_value
        results.append(result)
        
    return results
```

**Parameters:**
- `interpolation`: Set to "linear" to use this method [S1, unofficial].
- `cval`: Constant value to fill past edges, default 0 (used in variants like `Grid2`) [S5, unofficial].

**Edge Cases and Pitfalls:**
- **NaN/Infinity Contamination:** If any of the 8 neighbor values is NaN or Infinity, the entire interpolation result is discarded and replaced with `outsideValue` to prevent contamination [S1, unofficial].
- **Zero Weights:** If the interpolation weight is exactly 0 (e.g., at integer coordinates), the corresponding neighbor is skipped to avoid multiplying by NaN [S1, unofficial].
- **Out-of-Bounds:** Indices must be clamped or wrapped [S1, S2, unofficial]. Failure to clamp $x_1, y_1, z_1$ to $W-1, H-1, D-1$ causes out-of-bounds memory access [S1, unofficial].

## Subtopics

### [VoxelGrid](2159-voxelgrid.md)
VoxelGrid is a dense, fixed-resolution 3D data structure that stores scene properties (such as density, color, or signed distance) at grid vertices to support efficient feature queries via trilinear interpolation. It serves as a differentiable, learnable replacement for implicit neural networks (MLPs) in neural rendering, enabling direct optimization of volumetric attributes. Unlike sparse structures like octrees, which are difficult to update on the fly in learning frameworks, VoxelGrid offers fast, memory-accessible queries at the cost of high memory consumption for large volumes.

### [Curvilinear to Rectilinear Resampling](2248-curvilinear-to-rectilinear-resampling.md)
This method converts a curvilinear input grid into a rectilinear output grid by estimating function values at new sample points.

### [Voxel Trilinear Interpolation (SIMD)](2564-voxel-trilinear-interpolation-simd.md)
Voxel Trilinear Interpolation (SIMD) retrieves scalar or vector values from a 3D volume grid at arbitrary floating-point coordinates by interpolating the eight corner values of the enclosing voxel cell using Single Instruction, Multiple Data (SIMD) instructions. It builds on [Grid Cell Collection via Corner Indices](1518-grid-cell-collection-via-corner-indices.md) by fetching the eight surrounding voxel values and combining them with fractional weights.

### [3D Trilinear Interpolation](2613-3d-trilinear-interpolation.md)
3D Trilinear Interpolation estimates the value of a scalar field at an arbitrary point within a 3D grid by computing a weighted average of the values at the eight corners of the enclosing voxel cell. It solves the problem of reconstructing a continuous field from discrete grid samples, serving as the standard reconstruction filter for volume rendering and resampling. Unlike nearest-neighbor sampling, which produces blocky artifacts, trilinear interpolation provides $C^0$ continuity (continuous values) but discontinuous first derivatives. It is computationally cheaper than higher-order methods like tricubic interpolation, which uses 64 neighbors.

### [iso_corners_list_f1v4](2627-iso-corners-list-f1v4.md)
`iso_corners_list_f1v4` is a GPU kernel variant that computes the values of one function at the eight corners of the grid cells enclosing a list of input points, enabling trilinear interpolation or surface extraction. It differs from its siblings by processing 256 consecutive lattice points per thread group across 2–4 neighboring bricks, sharing shell setup overhead among all points in the group rather than per-brick, which improves occupancy and reduces redundant memory accesses.

### [Brick Volume Addressing with If-Else](3340-brick-volume-addressing-with-if-else.md)
Brick Volume Addressing with If-Else computes memory offsets for accessing neighboring samples in a brick-structured volume for resampling or gradient computation. It determines whether adjacent samples lie within the current brick or in a neighboring brick by using explicit conditional checks. Unlike sibling methods that assume a uniform linear layout, this method uses an `if-else` statement to test if needed data elements are within one brick; if true, it uses fast linear addressing, otherwise it falls back to address calculations. It differs from its sibling [Lookup Table Addressing for Resampling](3535-lookup-table-addressing-for-resampling.md) by using runtime `if-else` branches instead of precomputed lookup tables, which incurs pipeline flush penalties but avoids table memory overhead.

### [Corner Indexing and Mapping](12384-corner-indexing-and-mapping.md)
Not given in the sources. [G]

### Grid Interpolation with Boundary Handling
A linearly interpolated grid structure used for voxel interpolation (interp5) and image plane interpolation (interp4), handling boundary conditions via constant value filling [S5, unofficial]. Wraps a 2D/3D grid of values into a callable interpolation function, supporting 4th-order (bicubic) and 5th-order interpolation with a specified constant value for out-of-bounds queries [S5, unofficial].
- **Step:** `interp4`: Map coordinates $x \in [0,1]$ to grid indices: `coords = (x * grid_res) - 0.5`. Flip coords along last axis. Use `jax.scipy.ndimage.map_coordinates` with `order=1` and `cval` [S5, unofficial]. `interp5`: Map coordinates $x$ to grid indices: `coords = (x * (grid_res+1)) - 1` [S5, unofficial]. Permute x and y axes using matrix `[[0,1,0],[1,0,0],[0,0,1]]` [S5, unofficial]. Use `jax.scipy.ndimage.map_coordinates` with `order=1` and `cval` [S5, unofficial].
- **Parameter:** `grid_vals`: `jnp.ndarray`, the voxel points to interpolate between. `cval`: float, constant value to fill past edges, default 0 [S5, unofficial].

### PixelGrid2D ValueAt
Returns the scalar value stored in the internal Grid array at index `iUV` [S6, unofficial].

### VIPER Cell Sampling with Extrapolation Flag Invalidation
A cell sampling technique that uses tri-linear interpolation at ray entry and exit points to check if target values lie within the cell range, combined with vertex flags to invalidate cells containing extrapolated data [S7, unofficial].
- **Step:** Interpolate data values at the exact points where a ray enters and exits a grid cell [S7, unofficial]. Compare target values to the interpolated entry and exit values to determine if they lie within the cell [S7, unofficial]. Check the eight vertices of the cell for a flag value (positive or negative) [S7, unofficial]. If any vertex contains the flag value, ignore the cell and continue rendering [S7, unofficial]. During data placement, set a flag at each grid node that receives data [S7, unofficial]. After placement completes, assign a value equal to twice the largest data value found to all nodes with an unset flag [S7, unofficial]. Write the twice-maximum value to the data file so VIPER can read it during rendering [S7, unofficial].
- **Pitfall:** Tri-linear interpolation across cells containing extrapolated data (unset flags) may produce a range that falsely contains a target value [S7, unofficial]. A-buffering delays knowledge of the largest data value until all points are processed, whereas Z-buffering finds it during placement [S7, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** Not given in the sources. [G]
- **Scaling:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
This method is used in medical imaging viewers for multiplanar reconstruction (MPR) [S1, unofficial]. It is used in neural rendering frameworks for voxel grid interpolation [S2, S5, unofficial]. The specific CUDA kernel variants like `gather_triinterp_geo_params` are used in custom rasterizers for 3D Gaussian Splatting and voxel-based rendering [S3, unofficial]. It originates from scattered data sampling techniques that map arbitrary points onto rectangular grids for visualization [S7, unofficial].

## Sources
[S1] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
[S2] DanJbk/Plenoxels, https://github.com/DanJbk/Plenoxels, fetched 2026-10-27 (unofficial)
[S3] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
[S4] apecoraro/VoxVizThesis, https://github.com/apecoraro/VoxVizThesis, fetched 2026-10-27 (unofficial)
[S5] brandonyzhao/rtnf, https://github.com/brandonyzhao/rtnf, fetched 2026-10-27 (unofficial)
[S6] voxeltool, https://github.com/arendvw/voxeltools, fetched 2026-10-29 (unofficial)
[S7] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
