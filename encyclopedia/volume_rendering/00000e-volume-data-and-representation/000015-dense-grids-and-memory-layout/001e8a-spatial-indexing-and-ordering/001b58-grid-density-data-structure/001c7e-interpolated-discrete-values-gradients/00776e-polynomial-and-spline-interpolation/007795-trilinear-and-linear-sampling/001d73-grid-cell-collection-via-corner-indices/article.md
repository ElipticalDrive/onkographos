# Grid Cell Collection via Corner Indices

Also called: 8-Corner Grid Sampling, Trilinear Corner Indexing, GatherGeoParams, GatherFeatParams, Gather Tri-Interpolated Feature Parameters, Gather Tri-Interpolated Geometry Parameters

## Overview
Grid Cell Collection via Corner Indices is a method to sample a 3D volume at a continuous coordinate by interpolating the 8 surrounding voxel corners using linear weights [S1, unofficial]. It collects voxel values at the 8 corners of the grid cell enclosing each input point, serving as the foundational data-fetching step for trilinear interpolation or similar operations [S2, S3, unofficial]. Unlike [Voxel Data Interpolation and Sampling](12781-voxel-data-interpolation-and-sampling.md) which may handle sparse or hierarchical structures, this method operates on dense rectilinear grids where the spatial relationship between indices is strictly linear [S1, S4, unofficial]. It is distinct from higher-order methods like [3D Trilinear Interpolation](2613-3d-trilinear-interpolation.md) in its specific implementation of index generation and boundary handling, often optimized for GPU kernels or differentiable frameworks [S3, S5, unofficial].

## How it works
**Inputs:**
*   `points`: A list of tuples $[N, 3]$ containing $N$ query points $(x, y, z)$ in grid coordinates [G].
*   `grid`: A 3D list of shape $[D_x, D_y, D_z]$ containing the volume data [G].
*   `boundary_mode`: String specifying boundary handling ('clamp', 'periodic', 'fill') [S1, unofficial].
*   `outside_value`: Scalar value to return if boundary mode is 'fill' or if NaN/Inf is encountered [S1, unofficial].

**Outputs:**
*   `result`: A list of shape $[N]$ containing the interpolated values [G].

**Data Structures:**
*   **VoxSample**: A structure used in some implementations (e.g., [S4, unofficial]) containing two arrays of size 8: `values` (float) and `positions` (vec3). Index 0-3 correspond to the lowest Z-plane corners (sw, se, ne, nw), and index 4-7 correspond to the highest Z-plane corners (sw, se, ne, nw) [S4, unofficial].

**Steps:**

1.  **Coordinate Mapping and Index Generation:**
    For each point $\mathbf{p} = (x, y, z)$:
    *   Compute floor indices:
        $$ i = \lfloor x \rfloor, \quad j = \lfloor y \rfloor, \quad k = \lfloor z \rfloor $$
        [G]
    *   Compute ceiling indices, clamped to volume bounds $[0, D-1]$:
        $$ i_1 = \min(i + 1, D_x - 1) $$
        $$ j_1 = \min(j + 1, D_y - 1) $$
        $$ k_1 = \min(k + 1, D_z - 1) $$
        [S1, unofficial]
    *   Generate all 8 combinations of $(i, i_1) \times (j, j_1) \times (k, k_1)$ to form the corner indices. This results in a list of 8 index tuples $(x_c, y_c, z_c)$ for each point [S2, unofficial].

2.  **Boundary Handling:**
    *   If `boundary_mode` is 'clamp', the indices computed in Step 1 are already clamped [S1, unofficial].
    *   If `boundary_mode` is 'periodic', indices are wrapped: $idx = idx \mod D$ [G].
    *   If `boundary_mode` is 'fill', check if any index is out of bounds (before clamping). If so, return `outside_value` immediately [S1, unofficial].

3.  **Weight Computation:**
    Compute fractional offsets within the voxel:
    $$ t_x = x - i, \quad t_y = y - j, \quad t_z = z - k $$
    [G]
    The weights for the two corners along each axis are:
    $$ w_{x,0} = 1 - t_x, \quad w_{x,1} = t_x $$
    $$ w_{y,0} = 1 - t_y, \quad w_{y,1} = t_y $$
    $$ w_{z,0} = 1 - t_z, \quad w_{z,1} = t_z $$
    [G]
    The weight for corner $(i+\delta_x, j+\delta_y, k+\delta_z)$ is:
    $$ w_{\delta_x, \delta_y, \delta_z} = w_{x,\delta_x} \cdot w_{y,\delta_y} \cdot w_{z,\delta_z} $$
    where $\delta \in \{0, 1\}$ [G].

4.  **Gathering and Interpolation:**
    *   Initialize `result = 0` [S1, unofficial].
    *   Loop over the 8 corners defined by $\delta_x, \delta_y, \delta_z \in \{0, 1\}$:
        *   Calculate weight $w = w_{\delta_x, \delta_y, \delta_z}$ [S1, unofficial].
        *   If $w == 0$, skip this corner (optimization to avoid NaN multiplication) [S1, unofficial].
        *   Retrieve value $v = \text{grid}[i+\delta_x, j+\delta_y, k+\delta_z]$ [S1, unofficial].
        *   If $v$ is NaN or Infinity, return `outside_value` immediately to prevent contamination [S1, unofficial].
        *   Accumulate: `result += w * v` [S1, unofficial].

5.  **Final Validation:**
    *   If `result` is NaN or Infinity, return `outside_value` [S1, unofficial].
    *   Otherwise, return `result` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def grid_cell_collection_via_corner_indices(points, grid, grid_dims, boundary_mode='clamp', outside_value=0.0):
    """
    Collects voxel values at the 8 corners of the grid cell enclosing each input point.
    
    Args:
        points: List of tuples (x, y, z) with coordinates.
        grid: 3D list of lists of lists containing volume data.
        grid_dims: Tuple (Dx, Dy, Dz) with grid dimensions.
        boundary_mode: 'clamp', 'periodic', or 'fill'.
        outside_value: Value to return for out-of-bounds or invalid data.
        
    Returns:
        List of interpolated values.
    """
    Dx, Dy, Dz = grid_dims
    results = []
    
    for x, y, z in points:
        # Step 1: Floor indices
        ix = math.floor(x)
        iy = math.floor(y)
        iz = math.floor(z)
        
        # Step 2: Ceiling indices (clamped)
        ix1 = min(ix + 1, Dx - 1)
        iy1 = min(iy + 1, Dy - 1)
        iz1 = min(iz + 1, Dz - 1)
        
        # Step 3: Boundary check for 'fill' mode
        if boundary_mode == 'fill':
            if (x < 0) or (x >= Dx) or (y < 0) or (y >= Dy) or (z < 0) or (z >= Dz):
                results.append(outside_value)
                continue
                
        # Step 4: Generate 8 corner indices and compute weights
        fx = x - ix
        fy = y - iy
        fz = z - iz
        
        wx0 = 1.0 - fx
        wx1 = fx
        wy0 = 1.0 - fy
        wy1 = fy
        wz0 = 1.0 - fz
        wz1 = fz
        
        result_val = 0.0
        valid = True
        
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    cx = ix if dx == 0 else ix1
                    cy = iy if dy == 0 else iy1
                    cz = iz if dz == 0 else iz1
                    
                    # Apply boundary mode for indexing
                    if boundary_mode == 'periodic':
                        cx = cx % Dx
                        cy = cy % Dy
                        cz = cz % Dz
                    # 'clamp' is already handled by ix1, iy1, iz1 clamping
                    
                    # Calculate weight
                    w = (wx1 if dx else wx0) * (wy1 if dy else wy0) * (wz1 if dz else wz0)
                    
                    if w == 0.0:
                        continue
                        
                    # Gather value
                    val = grid[int(cx)][int(cy)][int(cz)]
                    
                    if not math.isfinite(val):
                        valid = False
                        break
                        
                    result_val += w * val
                
                if not valid:
                    break
            if not valid:
                break
                
        if not valid:
            results.append(outside_value)
        else:
            if not math.isfinite(result_val):
                results.append(outside_value)
            else:
                results.append(result_val)
                
    return results
```

**Parameters:**
*   `interpolation`: Set to "linear" to use this method [S1, unofficial].
*   `grid_vals`: The voxel points to interpolate between [S5, unofficial].
*   `cval`: Constant value to fill past edges, default 0 [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **NaN/Infinity Contamination:** If a neighbor value is NaN or Infinity, the entire interpolation result is discarded and replaced with `outside_value` to prevent contamination [S1, unofficial].
*   **Zero Weight:** If the interpolation weight is exactly 0 (e.g., at integer coordinates), the corresponding neighbor is skipped to avoid multiplying by NaN [S1, unofficial].
*   **Boundary Conditions:** Indices outside the grid bounds $[0, D-1]$ must be handled via clamping, periodic wrapping, or returning a default value to prevent out-of-bounds memory access [S1, unofficial].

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
*   **Steps:**
    *   `interp4`: Map coordinates $x$ in $[0,1]$ to grid indices: $\text{coords} = (x \cdot \text{grid\_res}) - 0.5$. Flip coords along last axis. Use `jax.scipy.ndimage.map_coordinates` with order=1 and `cval` [S5, unofficial].
    *   `interp5`: Map coordinates $x$ to grid indices: $\text{coords} = (x \cdot (\text{grid\_res}+1)) - 1$. Permute x and y axes using matrix $\begin{bmatrix} 0 & 1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}$ [S5, unofficial]. Use `jax.scipy.ndimage.map_coordinates` with order=1 and `cval` [S5, unofficial].
    *   Initialize `Grid2` with `grid_vals` and `cval` [S5, unofficial]. Return lambda $x$: `grid_obj.interp4(x)` or `grid_obj.interp5(x)` depending on the requested order [S5, unofficial].
*   **Parameters:** `grid_vals`: `jnp.ndarray`, the voxel points to interpolate between [S5, unofficial]. `cval`: float, constant value to fill past edges, default 0 [S5, unofficial].
*   **Code:**
    ```python
    grid_obj = Grid2(grid_vals = grid, cval=cval)
    predict_interp = lambda x: grid_obj.interp5(x)
    return predict_interp
    ```

### PixelGrid2D ValueAt
*   **Steps:** Return the boolean value stored in the internal Grid array at index iUV [S6, unofficial].

### VIPER Cell Sampling with Extrapolation Flag Invalidation
A cell sampling technique that uses tri-linear interpolation at ray entry and exit points to check if target values lie within the cell range, combined with vertex flags to invalidate cells containing extrapolated data [S7, unofficial].
*   **Steps:**
    *   Interpolate data values at the exact points where a ray enters and exits a grid cell [S7, unofficial].
    *   Compare target values to the interpolated entry and exit values to determine if they lie within the cell [S7, unofficial].
    *   Check the eight vertices of the cell for a flag value (positive or negative) [S7, unofficial].
    *   If any vertex contains the flag value, ignore the cell and continue rendering [S7, unofficial].
    *   During data placement, set a flag at each grid node that receives data [S7, unofficial].
    *   After placement completes, assign a value equal to twice the largest data value found to all nodes with an unset flag [S7, unofficial].
    *   Write the twice-maximum value to the data file so VIPER can read it during rendering [S7, unofficial].
*   **Pitfalls:**
    *   Tri-linear interpolation across cells containing extrapolated data (unset flags) may produce a range that falsely contains a target value [S7, unofficial].
    *   A-buffering delays knowledge of the largest data value until all points are processed, whereas Z-buffering finds it during placement [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ for $N$ query points, with a constant factor of 8 memory accesses and 8 multiplications per point [G].
*   **Memory Complexity:** $O(D_x D_y D_z)$ for the grid storage [G].
*   **Performance:** Highly efficient on GPUs due to coalesced memory access patterns when points are sorted or batched [S3, S4, unofficial].
*   **Strengths:** Simple implementation, differentiable (suitable for gradient-based optimization in neural rendering [S2, S5, unofficial]), and $C^0$ continuous [G].
*   **Limitations:** Memory intensive for large volumes. Discontinuous first derivatives may cause artifacts in high-frequency details compared to higher-order interpolation [G].
*   **When to Use:** When $C^0$ continuity is sufficient, and memory bandwidth is not the primary bottleneck [G]. Ideal for neural rendering frameworks where gradients are needed [S2, S5, unofficial].
*   **When Not to Use:** When high-frequency detail preservation is critical (use higher-order interpolation) or when memory is severely constrained (use sparse structures like octrees [S1, unofficial]).

## Background
The method is based on standard volume rendering techniques where trilinear interpolation serves as a common reconstruction filter [G]. It is widely used in medical imaging viewers for multiplanar reconstruction (MPR) [S1, unofficial], neural rendering frameworks like Plenoxels [S2, unofficial] and RTNF [S5, unofficial], and GPU-based volume visualization libraries [S4, unofficial]. The specific implementation details, such as the `VoxSample` structure and brick-based addressing, are found in thesis work on voxel visualization [S4, unofficial] and various open-source repositories [S1, S2, S3, S5, S6, S7, unofficial].

## Sources
[S1] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
[S2] DanJbk/Plenoxels, https://github.com/DanJbk/Plenoxels, fetched 2026-10-27 (unofficial)
[S3] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
[S4] apecoraro/VoxVizThesis, https://github.com/apecoraro/VoxVizThesis, fetched 2026-10-27 (unofficial)
[S5] brandonyzhao/rtnf, https://github.com/brandonyzhao/rtnf, fetched 2026-10-27 (unofficial)
[S6] voxeltool, https://github.com/arendvw/voxeltools, fetched 2026-10-29 (unofficial)
[S7] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
