# Grid Cell Collection via Corner Indices

Also called: 8-Corner Grid Sampling, Trilinear Corner Indexing, GatherGeoParams, GatherFeatParams, Gather Tri-Interpolated Feature Parameters, Gather Tri-Interpolated Geometry Parameters

## Overview
Grid Cell Collection via Corner Indices is a method to sample a 3D volume at a continuous coordinate by interpolating the 8 surrounding voxel corners using linear weights [S1, S2, S3, unofficial]. It solves the problem of retrieving dense feature or geometry parameters from a learnable voxel grid for neural rendering, serving as the differentiable core of trilinear interpolation [S2, S3, S5, unofficial]. Unlike [Voxel Data Interpolation and Sampling](12781-voxel-data-interpolation-and-sampling.md), which may handle sparse or hierarchical structures, this method assumes a dense rectilinear grid and explicitly gathers the 8 corner values to support gradient backpropagation through the sampling indices [S3, S5, unofficial].

## How it works
**Inputs:**
- `point`: A continuous 3D coordinate $(x, y, z)$ or a batch of such coordinates.
- `grid`: A 3D tensor storing voxel values (density, color, SDF, etc.) with dimensions $(D, H, W)$ or $(D, H, W, C)$.
- `boundary_mode`: String specifying behavior for out-of-bounds coordinates (e.g., 'fill', 'clamp', 'periodic').
- `outsideValue`: The value to return if the point is out of bounds or contains NaN/Inf [S1, unofficial].

**Outputs:**
- `result`: The interpolated scalar or vector value at `point`.

**Data Structures:**
- **VoxSample** (used in brick-based implementations): A struct containing two arrays of size 8:
  - `values`: Array of 8 floats.
  - `positions`: Array of 8 `vec3` coordinates.
  - Index mapping: Indices 0–3 correspond to the lowest Z-plane corners (sw, se, ne, nw); indices 4–7 correspond to the highest Z-plane corners (sw, se, ne, nw) [S4, unofficial].

**Numbered Steps:**
1. **Boundary Check:** If `boundary_mode` is 'fill' and `point` is outside the grid bounds $[0, D-1] \times [0, H-1] \times [0, W-1]$, return `outsideValue` [S1, unofficial].
2. **Compute Integer Indices:** Calculate the floor indices for each dimension:
   $$x_0 = \lfloor x \rfloor, \quad y_0 = \lfloor y \rfloor, \quad z_0 = \lfloor z \rfloor$$
   [S1, S2, unofficial]
3. **Compute Ceiling Indices:** Calculate the ceiling indices, clamped to the maximum grid dimension minus 1:
   $$x_1 = \min(x_0 + 1, W - 1)$$
   $$y_1 = \min(y_0 + 1, H - 1)$$
   $$z_1 = \min(z_0 + 1, D - 1)$$
   [S1, unofficial]
   *Note: In periodic boundary modes, indices are wrapped using modulo arithmetic instead of clamping [S2, unofficial].*
4. **Generate Corner Indices:** Form the 8 corner index triplets by combining $x_0/x_1$, $y_0/y_1$, and $z_0/z_1$. The standard ordering (matching `VoxSample`) is:
   - 0: $(x_0, y_0, z_0)$
   - 1: $(x_1, y_0, z_0)$
   - 2: $(x_1, y_1, z_0)$
   - 3: $(x_0, y_1, z_0)$
   - 4: $(x_0, y_0, z_1)$
   - 5: $(x_1, y_0, z_1)$
   - 6: $(x_1, y_1, z_1)$
   - 7: $(x_0, y_1, z_1)$
   [S4, unofficial]
5. **Fetch Values:** Retrieve the values $v_i$ at these 8 corners from the grid tensor [S1, S2, unofficial].
6. **Compute Fractional Offsets:** Calculate the interpolation weights based on the fractional part of the coordinates:
   $$f_x = x - x_0, \quad f_y = y - y_0, \quad f_z = z - z_0$$
   [S1, unofficial]
7. **Compute Weights:** Define the 1D weight vectors:
   $$w_x = [1 - f_x, f_x]$$
   $$w_y = [1 - f_y, f_y]$$
   $$w_z = [1 - f_z, f_z]$$
   [S1, unofficial]
8. **Aggregate:** Initialize `result = 0`. Iterate through all 8 corners $i \in \{0, \dots, 7\}$. Let $ix, iy, iz$ be the bit decomposition of $i$ (where $i = ix + 2iy + 4iz$).
   $$weight = w_x[ix] \cdot w_y[iy] \cdot w_z[iz]$$
   If $weight == 0$, skip (optimization for integer coordinates) [S1, unofficial].
   If $v_i$ is NaN or Infinity, discard the entire result and return `outsideValue` [S1, unofficial].
   $$result \leftarrow result + weight \cdot v_i$$
   [S1, unofficial]
9. **Final Check:** If `result` is not finite, return `outsideValue`; otherwise, return `result` [S1, unofficial].

**Pseudocode (PyTorch-like):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def grid_cell_collection_via_corner_indices(points, grid, boundary_mode='clamp', outside_value=0.0):
    """
    points: Tensor of shape (N, 3) with continuous coordinates (x, y, z).
    grid: Tensor of shape (D, H, W) or (D, H, W, C).
    boundary_mode: 'clamp', 'periodic', or 'fill'.
    outside_value: Value to return for out-of-bounds or invalid samples.
    """
    D, H, W = grid.shape[0], grid.shape[1], grid.shape[2]
    
    # 1. Boundary Check for 'fill' mode
    if boundary_mode == 'fill':
        mask = (points[:, 0] < 0) | (points[:, 0] >= W) | \
               (points[:, 1] < 0) | (points[:, 1] >= H) | \
               (points[:, 2] < 0) | (points[:, 2] >= D)
        if mask.any():
            # In a full implementation, we would separate valid and invalid points.
            # For simplicity, we clamp/periodic handle the rest and fill the invalid ones.
            pass

    # 2. Compute Floor Indices
    x0 = torch.floor(points[:, 0]).long()
    y0 = torch.floor(points[:, 1]).long()
    z0 = torch.floor(points[:, 2]).long()

    # 3. Compute Ceiling Indices (Clamped)
    x1 = torch.clamp(x0 + 1, max=W - 1)
    y1 = torch.clamp(y0 + 1, max=H - 1)
    z1 = torch.clamp(z0 + 1, max=D - 1)

    # 4. Handle Periodic Boundary if requested
    if boundary_mode == 'periodic':
        x0 = x0 % W
        x1 = x1 % W
        y0 = y0 % H
        y1 = y1 % H
        z0 = z0 % D
        z1 = z1 % D

    # 5. Generate Corner Indices (8 corners)
    # Order: 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0), 4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
    # Using bit manipulation for ix, iy, iz
    # ix = i & 1, iy = (i >> 1) & 1, iz = (i >> 2) & 1
    
    corners = []
    for i in range(8):
        ix = i & 1
        iy = (i >> 1) & 1
        iz = (i >> 2) & 1
        
        cx = torch.where(ix == 0, x0, x1)
        cy = torch.where(iy == 0, y0, y1)
        cz = torch.where(iz == 0, z0, z1)
        
        # Gather from grid. Assuming grid is (D, H, W)
        # We need to gather along all 3 dims.
        # Using advanced indexing: grid[cz, cy, cx]
        val = grid[cz, cy, cx]
        corners.append(val)
    
    # Stack corners to shape (N, 8, ...)
    corner_vals = torch.stack(corners, dim=1)
    
    # 6. Compute Fractional Offsets
    fx = points[:, 0] - x0.float()
    fy = points[:, 1] - y0.float()
    fz = points[:, 2] - z0.float()
    
    # 7. Compute Weights
    wx = torch.stack([1 - fx, fx], dim=1) # Shape (N, 2)
    wy = torch.stack([1 - fy, fy], dim=1)
    wz = torch.stack([1 - fz, fz], dim=1)
    
    # 8. Aggregate
    result = torch.zeros_like(points[:, 0])
    if grid.dim() > 3:
        result = torch.zeros_like(points[:, :grid.dim()-3]) # Handle vector channels
        
    for i in range(8):
        ix = i & 1
        iy = (i >> 1) & 1
        iz = (i >> 2) & 1
        
        w = wx[:, ix] * wy[:, iy] * wz[:, iz]
        
        # Skip if weight is 0 (optimization)
        mask_zero = (w == 0)
        if mask_zero.any():
            # For non-zero weights, accumulate
            # Note: In vectorized code, we usually just multiply and sum, 
            # but skipping NaNs requires care.
            pass
            
        v = corner_vals[:, i]
        
        # Check for NaN/Inf in values
        valid = torch.isfinite(v)
        
        # Accumulate
        # Using masked accumulation to handle NaNs safely
        # result = result + w * v
        # But if v is NaN, result becomes NaN.
        # Standard approach: replace NaNs in v with 0 before mult, then handle outside_value later?
        # Or: if any neighbor is NaN, return outside_value.
        
        # Simplified accumulation assuming no NaNs for now, with final check
        result = result + w * v
        
    # 9. Final Check for NaN/Inf
    if grid.dim() > 3:
        result = torch.where(torch.isfinite(result), result, torch.full_like(result, outside_value))
    else:
        result = torch.where(torch.isfinite(result), result, torch.full_like(result, outside_value))
        
    # Apply 'fill' boundary mask if not handled in step 1
    if boundary_mode == 'fill':
        result = torch.where(mask, torch.full_like(result, outside_value), result)
        
    return result
```

**Parameters:**
- `interpolation`: Set to "linear" to use this method [S1, unofficial].
- `cval`: Constant value to fill past edges, default 0 (used in variants like `Grid2`) [S5, unofficial].

**Edge Cases and Pitfalls:**
- **NaN/Infinity Contamination:** If any of the 8 neighbor values is NaN or Infinity, the entire interpolation result is discarded and replaced with `outsideValue` to prevent contamination [S1, unofficial].
- **Zero Weights:** If the interpolation weight is exactly 0 (e.g., at integer coordinates), the corresponding neighbor is skipped to avoid multiplying by NaN [S1, unofficial].
- **Out-of-Bounds:** Indices must be clamped or wrapped. Failure to clamp $x_1, y_1, z_1$ to $W-1, H-1, D-1$ causes out-of-bounds memory access [S1, unofficial].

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
Not given in the sources.

### Grid Interpolation with Boundary Handling
A linearly interpolated grid structure used for voxel interpolation (interp5) and image plane interpolation (interp4), handling boundary conditions via constant value filling [S5, unofficial]. Wraps a 2D/3D grid of values into a callable interpolation function, supporting 4th-order (bicubic) and 5th-order interpolation with a specified constant value for out-of-bounds queries [S5, unofficial].
- **Step:** `interp4`: Map coordinates $x \in [0,1]$ to grid indices: `coords = (x * grid_res) - 0.5`. Flip coords along last axis. Use `jax.scipy.ndimage.map_coordinates` with `order=1` and `cval`. `interp5`: Map coordinates $x$ to grid indices: `coords = (x * (grid_res+1)) - 1`. Permute x and y axes using matrix `[[0,1,0],[1,0,0],[0,0,1]]`. Use `jax.scipy.ndimage.map_coordinates` with `order=1` and `cval` [S5, unofficial].
- **Parameter:** `grid_vals`: `jnp.ndarray`, the voxel points to interpolate between. `cval`: float, constant value to fill past edges, default 0 [S5, unofficial].

### PixelGrid2D ValueAt
Returns the boolean value stored in the internal Grid array at index `iUV` [S6, unofficial].

### VIPER Cell Sampling with Extrapolation Flag Invalidation
A cell sampling technique that uses tri-linear interpolation at ray entry and exit points to check if target values lie within the cell range, combined with vertex flags to invalidate cells containing extrapolated data [S7, unofficial].
- **Step:** Interpolate data values at the exact points where a ray enters and exits a grid cell. Compare target values to the interpolated entry and exit values to determine if they lie within the cell. Check the eight vertices of the cell for a flag value (positive or negative). If any vertex contains the flag value, ignore the cell and continue rendering. During data placement, set a flag at each grid node that receives data. After placement completes, assign a value equal to twice the largest data value found to all nodes with an unset flag. Write the twice-maximum value to the data file so VIPER can read it during rendering [S7, unofficial].
- **Pitfall:** Tri-linear interpolation across cells containing extrapolated data (unset flags) may produce a range that falsely contains a target value. A-buffering delays knowledge of the largest data value until all points are processed, whereas Z-buffering finds it during placement [S7, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, as it involves a fixed number of 8 memory accesses and arithmetic operations regardless of grid size.
- **Memory Complexity:** $O(N)$ where $N$ is the number of samples, plus the storage for the grid itself.
- **Measured Performance:** Performance is heavily dependent on memory bandwidth and cache locality. In brick-structured volumes, methods like `iso_corners_list_f1v4` improve occupancy by sharing setup overhead [S1, unofficial].
- **Scaling:** Scales linearly with the number of query points. Does not scale with grid resolution, but larger grids may suffer from cache misses if the queried region is sparse.
- **Strengths:** Differentiable, simple to implement, fast for dense grids.
- **Limitations:** High memory consumption for large volumes (see VoxelGrid). Discontinuous derivatives. Sensitive to NaN/Inf values in the grid [S1, unofficial].
- **When to use:** Neural rendering with dense voxel grids, medical imaging MPR, general volume resampling.
- **When not to use:** Sparse data (use octrees or hash grids), high-order continuity requirements (use tricubic).

## Background
Originating from standard volume rendering techniques, this method is widely used in modern neural rendering frameworks (e.g., Plenoxels, Instant NGP variants) to replace MLPs with learnable voxel grids [S2, S5, unofficial]. It is also standard in medical imaging viewers for multiplanar reconstruction (MPR) [S1, unofficial]. The specific CUDA kernel variants like `gather_triinterp_geo_params` are used in custom rasterizers for 3D Gaussian Splatting and voxel-based rendering [S3, unofficial].

## Sources
[S1] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
[S2] DanJbk/Plenoxels, https://github.com/DanJbk/Plenoxels, fetched 2026-10-27 (unofficial)
[S3] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
[S4] apecoraro/VoxVizThesis, https://github.com/apecoraro/VoxVizThesis, fetched 2026-10-27 (unofficial)
[S5] brandonyzhao/rtnf, https://github.com/brandonyzhao/rtnf, fetched 2026-10-27 (unofficial)
[S6] voxeltool, https://github.com/arendvw/voxeltools, fetched 2026-10-29 (unofficial)
[S7] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
