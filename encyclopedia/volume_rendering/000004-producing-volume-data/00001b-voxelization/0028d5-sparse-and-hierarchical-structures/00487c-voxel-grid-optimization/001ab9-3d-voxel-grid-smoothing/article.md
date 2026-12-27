# 3D Voxel Grid Smoothing

Also called: 3D Box Filter, Voxel Grid Smoothing

## Overview
3D Voxel Grid Smoothing is a preprocessing technique applied to 3D voxel grids to reduce noise or aliasing artifacts before isosurface extraction [S1, unofficial].

## How it works
The method applies a 3D convolution using a 1D triangular kernel across the voxel grid [S1, unofficial]. It iteratively processes the grid, accumulating weighted neighbor values and normalizing by the sum of weights to handle boundaries implicitly [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** `voxelValues`: A 1D array of floating-point values representing the 3D voxel grid [S1, unofficial].
*   **Input:** `Resolution`: A 3D vector defining the grid dimensions $(R_x, R_y, R_z)$ [S1, unofficial].
*   **Input:** `SmoothIterations`: An integer specifying the number of sequential filter passes [S1, unofficial].
*   **Input:** `stencil`: A 1D array of weights $\{0.5, 1.0, 0.5\}$ [S1, unofficial].
*   **Output:** `voxelValues`: The smoothed voxel grid, updated in place [S1, unofficial].

**Data Structures:**
The voxel grid is stored in a 1D linear buffer using row-major ordering [S1, unofficial]. The index for a voxel at coordinates $(x, y, z)$ is calculated as:
$$ \text{INDEX}(x, y, z) = x + y \cdot R_x + z \cdot R_x \cdot R_z $$
[S1, unofficial].

**Algorithm Steps:**
1.  If `SmoothIterations` is 0, terminate immediately [S1, unofficial].
2.  Allocate a temporary float buffer `_voxelValues` of the same size as `voxelValues` [S1, unofficial].
3.  Loop `iteration` from 0 to `SmoothIterations - 1`:
    a.  Initialize `_voxelValues` to zero [S1, unofficial].
    b.  For each voxel $(x, y, z)$ in the grid:
        i.  Initialize `sum = 0.0` and `weightSum = 0.0` [S1, unofficial].
        ii. For each offset `xx` in $\{-1, 0, 1\}$:
            1.  If $x + xx$ is within bounds $[0, R_x - 1]$:
                a.  For each offset `yy` in $\{-1, 0, 1\}$:
                    1.  If $y + yy$ is within bounds $[0, R_y - 1]$:
                        i.  For each offset `zz` in $\{-1, 0, 1\}$:
                            1.  If $z + zz$ is within bounds $[0, R_z - 1]$:
                                *   Calculate neighbor index: $idx_{neighbor} = \text{INDEX}(x+xx, y+yy, z+zz)$ [S1, unofficial].
                                *   Calculate weight: $w = \text{stencil}[xx+1] \cdot \text{stencil}[yy+1] \cdot \text{stencil}[zz+1]$ [S1, unofficial].
                                *   Update sum: $sum \leftarrow sum + \text{voxelValues}[idx_{neighbor}] \cdot w$ [S1, unofficial].
                                *   Update weight sum: $weightSum \leftarrow weightSum + w$ [S1, unofficial].
        iii. Normalize the result: $\text{_voxelValues}[\text{INDEX}(x, y, z)] = sum / weightSum$ [S1, unofficial].
    c.  Copy `_voxelValues` back to `voxelValues` using `memcpy` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smooth_voxel_grid(voxel_values, resolution, smooth_iterations, stencil):
    """
    Applies 3D voxel grid smoothing using a 1D kernel applied across dimensions.
    
    Args:
        voxel_values: List[float] or 1D array of size Rx*Ry*Rz
        resolution: Tuple[int, int, int] (Rx, Ry, Rz)
        smooth_iterations: int
        stencil: List[float] of length 3, e.g., [0.5, 1.0, 0.5]
    """
    if smooth_iterations <= 0:
        return

    Rx, Ry, Rz = resolution
    size = Rx * Ry * Rz
    _voxel_values = [0.0] * size

    for _ in range(smooth_iterations):
        # Reset temporary buffer
        for i in range(size):
            _voxel_values[i] = 0.0

        for z in range(Rz):
            for y in range(Ry):
                for x in range(Rx):
                    current_idx = x + y * Rx + z * Rx * Ry
                    sum_val = 0.0
                    weight_sum = 0.0

                    # Iterate over 3x3x3 neighborhood
                    for xx in (-1, 0, 1):
                        nx = x + xx
                        if 0 <= nx < Rx:
                            w_x = stencil[xx + 1]
                            for yy in (-1, 0, 1):
                                ny = y + yy
                                if 0 <= ny < Ry:
                                    w_y = w_x * stencil[yy + 1]
                                    for zz in (-1, 0, 1):
                                        nz = z + zz
                                        if 0 <= nz < Rz:
                                            w_z = w_y * stencil[zz + 1]
                                            neighbor_idx = nx + ny * Rx + nz * Rx * Ry
                                            sum_val += voxel_values[neighbor_idx] * w_z
                                            weight_sum += w_z
                    
                    _voxel_values[current_idx] = sum_val / weight_sum

        # Copy back
        for i in range(size):
            voxel_values[i] = _voxel_values[i]
```

**Parameters:**
*   `stencil`: The 1D convolution kernel weights, defined as $\{0.5, 1.0, 0.5\}$ [S1, unofficial].
*   `SmoothIterations`: The number of times the smoothing filter is applied sequentially [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Handling:** Neighbors outside the grid bounds are excluded from the sum and weight calculation, effectively using zero-padding or clamping implicitly by only summing valid neighbors [S1, unofficial]. The normalization by `weightSum` handles varying numbers of neighbors at edges and corners [S1, unofficial].

## Subtopics

### [NxNxN Cube Filter for Gradient Smoothing](864-nxnxn-cube-filter-for-gradient-smoothing.md)
Smooths gradient vectors in a 3D voxel grid by averaging the gradients of neighboring voxels within a cubic neighborhood. It solves the problem of high-frequency irregularities and noise in gradient fields, which can cause artifacts during isosurface extraction or volume rendering. It differs from its sibling [3D Box Filter for Voxel Averaging](1513-3d-box-filter-for-voxel-averaging.md) by operating on vector-valued gradient data rather than scalar voxel intensities, and from [Iterative Convolution and Thresholding for Noise Removal](1516-iterative-convolution-and-thresholding-for-noise-removal.md) by using a single-pass box filter without iterative refinement or thresholding [G].

### [3D Box Filter for Voxel Averaging](1513-3d-box-filter-for-voxel-averaging.md)
The 3D Box Filter for Voxel Averaging is a local smoothing operation that replaces each voxel's value with the arithmetic mean of its neighbors within a cubic neighborhood. It solves the problem of high-frequency noise and aliasing artifacts in voxel datasets by low-pass filtering the data. Unlike its sibling [NxNxN Cube Filter for Gradient Smoothing](864-nxnxn-cube-filter-for-gradient-smoothing.md), which computes gradients, or [Iterative Convolution and Thresholding for Noise Removal](1516-iterative-convolution-and-thresholding-for-noise-removal.md), which combines smoothing with thresholding, this method applies a uniform weight to all voxels in the receptive field. It is distinct from [1D Box Smoothing](21378-1d-box-smoothing.md) by operating on a full 3D spatial neighborhood rather than restricting averaging to a single dimension.

### [Iterative Convolution and Thresholding for Noise Removal](1516-iterative-convolution-and-thresholding-for-noise-removal.md)
This method removes scattered noise voxels from a 3D voxel grid by iteratively applying a convolution with a filled circle kernel and zeroing out voxels whose convolved output falls below a specified threshold. It is designed to clean up sparse representations where isolated, erroneous voxels degrade rendering quality. Unlike [3D Box Filter for Voxel Averaging](1513-3d-box-filter-for-voxel-averaging.md), which averages values, this method acts as a binary masker, preserving the original values of voxels that survive the threshold while eliminating outliers. It differs from [NxNxN Cube Filter for Gradient Smoothing](864-nxnxn-cube-filter-for-gradient-smoothing.md) by using a circular kernel and a thresholding step rather than a gradient-based smoothing pass.

## Operating characteristics
*   **Time Complexity:** $O(I \cdot N \cdot 27)$, where $I$ is `SmoothIterations`, $N$ is the total number of voxels, and 27 is the fixed size of the 3x3x3 neighborhood [G].
*   **Memory Complexity:** $O(N)$ for the temporary buffer `_voxel_values` [G].

## Background
The method is implemented in the IsoSurfaceExtraction toolkit [S1, unofficial].

## Sources
[S1] mkazhdan/IsoSurfaceExtraction, https://github.com/mkazhdan/IsoSurfaceExtraction, fetched 2026-10-27 (unofficial)
