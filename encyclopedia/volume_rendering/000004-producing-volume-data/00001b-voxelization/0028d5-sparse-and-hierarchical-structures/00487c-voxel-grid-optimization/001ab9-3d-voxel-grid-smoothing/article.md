# 3D Voxel Grid Smoothing

Also called: 3D Box Filter, Voxel Grid Smoothing

## Overview
3D Voxel Grid Smoothing is a preprocessing step applied to 3D voxel grids to reduce high-frequency noise and aliasing artifacts prior to isosurface extraction or volume rendering [S1, unofficial]. It distinguishes itself from sibling methods like [Binary Voxel RLE Encoding](1071-binary-voxel-rle-encoding.md) or [Occupancy Voxel Creation](2628-occupancy-voxel-creation.md) by operating as a low-pass spatial filter on scalar values rather than a structural compression or binary classification technique. Unlike [3D Box Filter for Voxel Averaging](1513-3d-box-filter-for-voxel-averaging.md) which may imply uniform weighting, this specific implementation uses a separable triangular kernel to weight neighbors based on their distance in the grid, providing a smoother transition than a simple box average [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A 3D voxel grid of scalar values `voxelValues` with dimensions `Resolution.values[0]` (width), `Resolution.values[1]` (height), and `Resolution.values[2]` (depth).
- **Output:** The same `voxelValues` array, modified in-place after smoothing iterations.

**Data Structures:**
- `voxelValues`: A 1D array of floats representing the 3D grid in row-major order.
- `_voxelValues`: A temporary 1D float buffer of identical size to `voxelValues`, used to store intermediate results for each iteration to ensure simultaneous updates.
- `stencil`: A 1D array of 3 floats representing the kernel weights: `[0.5, 1.0, 0.5]`.
- `SmoothIterations`: An integer specifying the number of sequential passes.

**Indexing Formula:**
The linear index for a voxel at coordinates $(x, y, z)$ is calculated as:
$$ \text{INDEX}(x, y, z) = x + y \cdot W + z \cdot W \cdot H $$
where $W = \text{Resolution.values}[0]$ and $H = \text{Resolution.values}[1]$.

**Parameters:**
- `stencil`: The 1D convolution kernel weights are fixed at $\{0.5, 1.0, 0.5\}$ [S1, unofficial]. This corresponds to a triangular filter in 1D.
- `SmoothIterations`: The number of times the filter is applied. If 0, the operation is skipped [S1, unofficial].

**Algorithm Steps:**
1. Allocate a temporary buffer `_voxelValues` of the same size as `voxelValues`.
2. Loop `i` from 0 to `SmoothIterations - 1`:
   a. Initialize `_voxelValues` to zero.
   b. Initialize `weightSum` to 0.0 for the current voxel (reset per voxel).
   c. Iterate through every voxel $(x, y, z)$ in the grid bounds:
      i. Set `sum = 0.0` and `weightSum = 0.0`.
      ii. Iterate through neighbor offsets `xx`, `yy`, `zz` in $\{-1, 0, 1\}$.
      iii. Check boundary conditions: if $0 \le x+xx < W$, $0 \le y+yy < H$, and $0 \le z+zz < D$ (where $D$ is depth).
      iv. If valid, accumulate the weighted value:
          $$ \text{sum} \leftarrow \text{sum} + \text{voxelValues}[\text{INDEX}(x+xx, y+yy, z+zz)] \cdot \text{stencil}[xx+1] \cdot \text{stencil}[yy+1] \cdot \text{stencil}[zz+1] $$
      v. Accumulate the weight:
          $$ \text{weightSum} \leftarrow \text{weightSum} + \text{stencil}[xx+1] \cdot \text{stencil}[yy+1] \cdot \text{stencil}[zz+1] $$
      vi. Normalize and store:
          $$ \text{_voxelValues}[\text{INDEX}(x, y, z)] = \frac{\text{sum}}{\text{weightSum}} $$
   d. Copy `_voxelValues` back to `voxelValues` using a memory copy operation (e.g., `memcpy`) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def smooth_voxel_grid(voxel_values, resolution, smooth_iterations):
    """
    Smoothes a 3D voxel grid using a separable triangular kernel.
    
    Args:
        voxel_values: List[float] or array of size W*H*D
        resolution: tuple (W, H, D)
        smooth_iterations: int
    """
    if smooth_iterations == 0:
        return voxel_values

    W, H, D = resolution
    size = W * H * D
    stencil = [0.5, 1.0, 0.5]
    
    # Allocate temporary buffer
    temp_values = [0.0] * size

    for _ in range(smooth_iterations):
        # Process each voxel
        for z in range(D):
            for y in range(H):
                for x in range(W):
                    current_index = x + y * W + z * W * H
                    sum_val = 0.0
                    weight_sum = 0.0
                    
                    # Iterate over 3x3x3 neighborhood
                    for xx in [-1, 0, 1]:
                        for yy in [-1, 0, 1]:
                            for zz in [-1, 0, 1]:
                                nx = x + xx
                                ny = y + yy
                                nz = z + zz
                                
                                # Boundary check
                                if 0 <= nx < W and 0 <= ny < H and 0 <= nz < D:
                                    neighbor_index = nx + ny * W + nz * W * H
                                    w = stencil[xx + 1] * stencil[yy + 1] * stencil[zz + 1]
                                    sum_val += voxel_values[neighbor_index] * w
                                    weight_sum += w
                    
                    # Normalize and store
                    if weight_sum > 0:
                        temp_values[current_index] = sum_val / weight_sum
                    else:
                        temp_values[current_index] = 0.0 # Fallback for empty grid

        # Copy temp back to voxel_values
        voxel_values = list(temp_values) # In Python, reassign or copy elements
        
    return voxel_values
```

**Edge Cases and Pitfalls:**
- **Boundary Handling:** Neighbors outside the grid bounds are excluded from the sum and weight calculation. This effectively implements zero-padding or clamping by only summing valid neighbors. The normalization by `weightSum` ensures that edge and corner voxels are correctly scaled down relative to their fewer neighbors [S1, unofficial].
- **Precision:** Using floating-point arithmetic for accumulation is standard. Ensure `weightSum` is not zero to avoid division by zero, though in a valid grid with at least one voxel, this is unlikely unless the grid is empty.
- **Memory:** The method requires $O(N)$ extra memory for the temporary buffer, where $N$ is the total number of voxels.

## Subtopics

### [NxNxN Cube Filter for Gradient Smoothing](864-nxnxn-cube-filter-for-gradient-smoothing.md)
Smooths gradient vectors in a 3D voxel grid by averaging neighbors within a cubic neighborhood. Chosen when dealing with vector-valued gradient data rather than scalar intensities.

### [3D Box Filter for Voxel Averaging](1513-3d-box-filter-for-voxel-averaging.md)
Replaces each voxel's value with the arithmetic mean of its neighbors. Chosen when uniform weighting is preferred over the triangular weighting of the primary method.

### [Iterative Convolution and Thresholding for Noise Removal](1516-iterative-convolution-and-thresholding-for-noise-removal.md)
Removes scattered noise voxels by iteratively convolving and thresholding. Chosen for cleaning sparse representations with isolated erroneous voxels.

## Operating characteristics
- **Time Complexity:** $O(I \cdot N \cdot K^3)$, where $I$ is `SmoothIterations`, $N$ is the total number of voxels, and $K=3$ is the kernel size (3x3x3 neighborhood).
- **Memory Complexity:** $O(N)$ for the temporary buffer `_voxelValues`.
- **Performance:** The separable nature of the kernel (product of 1D stencils) allows for optimization, but the provided implementation computes the 3D convolution directly. The use of a temporary buffer prevents update artifacts but doubles memory usage.
- **Strengths:** Simple to implement; effectively reduces high-frequency noise; handles boundaries gracefully via dynamic normalization.
- **Limitations:** Blurs sharp features; requires $O(N)$ auxiliary memory; not suitable for real-time applications with very large grids without optimization (e.g., separable passes).

## Background
The method originates from the `IsoSurfaceExtraction` repository by Michael Kazhdan [S1, unofficial]. It is used as a preprocessing step to improve the quality of isosurfaces extracted from noisy voxel data, such as that generated from 3D scans or volumetric simulations. The triangular kernel $\{0.5, 1.0, 0.5\}$ is a common choice for smoothing as it provides a balance between noise reduction and feature preservation compared to wider box filters.

## Sources
[S1] mkazhdan/IsoSurfaceExtraction, https://github.com/mkazhdan/IsoSurfaceExtraction, fetched 2026-10-27 (unofficial)
