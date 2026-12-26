# Voxelize Point Cloud (Advanced Mode)
Also called: Advanced partitioning mode
## Overview
Voxelize Point Cloud (Advanced Mode) partitions 3D space into a regular grid using a user-defined cell length parameter [S1, unofficial]. Unlike the [Voxelize Point Cloud (Existing Partition Grid Mode)](15084-voxelize-point-cloud-existing-partition-grid-mode.md) which rejects zero spacing with error -45983, this mode allows zero spacing, resulting in a silent failure where all points are skipped and the output mask is all zeros [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** Point cloud geometry and a `cell_length` parameter [S1, unofficial].
*   **Output:** Voxel mask image geometry indicating which cells contain points [G].

**Data Structures:**
The grid is defined by:
1.  **Origin** $(o_x, o_y, o_z)$: The 3D coordinates of the grid's starting corner [G].
2.  **Spacing** $s$: The uniform edge length of each cell, set directly to the `cell_length` parameter [S1, unofficial].
3.  **Dimensions** $(D_x, D_y, D_z)$: The number of cells along each axis, derived from the spatial extent of the data and the spacing [G].

**Steps:**
1.  **Validation:** Check the `cell_length` parameter; the implementation only rejects negative values [S1, unofficial].
2.  **Spacing Calculation:** Set $s = \text{cell\_length}$ [S1, unofficial].
3.  **Index Calculation:** For each point $p = (p_x, p_y, p_z)$, compute voxel indices:
    $$ v_i = \lfloor (p_i - o_i) / s \rfloor $$
    for each axis $i \in \{x, y, z\}$ [G].
4.  **Clamping:** Clamp indices to the valid range $[0, D_i - 1]$ [G].
5.  **Mask Update:** Mark the corresponding voxel in the output mask as occupied [G].

**Pitfalls and Edge Cases:**
*   **Zero Spacing:** If `cell_length` is 0, $s=0$. The calculation $1.0f / 0$ results in infinity or NaN coordinates, causing every point to be skipped [S1, unofficial]. The filter completes with an all-zero mask and only a warning, rather than raising an error [S1, unofficial].
*   **Bounding Box Variant:** If min equals max on any axis in the bounding box variant, the spacing becomes zero, causing the same silent failure [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxelize_point_cloud_advanced(points, origin, cell_length):
    """
    Voxelize points using a fixed cell length.
    points: List of (x, y, z) tuples.
    origin: (ox, oy, oz) tuple.
    cell_length: Float. Must be >= 0.
    Returns: 3D boolean array (mask) with shape [D_z, D_y, D_x].
    """
    if cell_length < 0:
        raise ValueError("Cell length must be non-negative")

    # In C++, 1.0f / 0.0f yields inf, causing indices to become inf/NaN and skipping points [S1, unofficial]
    inv_spacing = 1.0 / cell_length if cell_length > 0 else float('inf')

    # Compute bounding box and dimensions [G]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    # Exact dimension calculation formula is not given in the sources [G]
    dims_x = int((max_x - min_x) * inv_spacing) + 1
    dims_y = int((max_y - min_y) * inv_spacing) + 1
    dims_z = int((max_z - min_z) * inv_spacing) + 1

    # Initialize mask [G]
    mask = [[[False for _ in range(dims_x)] for _ in range(dims_y)] for _ in range(dims_z)]

    for p in points:
        # Calculate voxel indices: v_i = floor((p_i - o_i) / s) [G]
        vx = math.floor((p[0] - origin[0]) * inv_spacing)
        vy = math.floor((p[1] - origin[1]) * inv_spacing)
        vz = math.floor((p[2] - origin[2]) * inv_spacing)

        # Skip if indices are inf or NaN (matches C++ division-by-zero pitfall) [S1, unofficial]
        if math.isinf(vx) or math.isnan(vx) or \
           math.isinf(vy) or math.isnan(vy) or \
           math.isinf(vz) or math.isnan(vz):
            continue

        # Clamp indices to valid range [0, D_i - 1] [G]
        vx = max(0, min(vx, dims_x - 1))
        vy = max(0, min(vy, dims_y - 1))
        vz = max(0, min(vz, dims_z - 1))

        mask[vz][vy][vx] = True

    return mask
```
## Subtopics

### Voxelize Point Cloud (Bounding Box Mode)
A variant that accepts min/max bounding box coordinates instead of a cell length [S1, unofficial]. If min equals max on any axis, the spacing becomes zero, causing all points to be skipped due to division by zero (inf/NaN coordinates) [S1, unofficial]. The implementation only rejects cases where min > max; it does not reject min == max, leading to a silent failure with an all-zero mask and only a warning [S1, unofficial].

## Operating characteristics
*   **Complexity:** Linear with respect to the number of points $N$, $O(N)$, as each point is processed once to compute its voxel index [G].
*   **Memory:** Proportional to the volume of the grid $D_x \times D_y \times D_z$ for the output mask [G].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Simple parameterization via a single cell length [G].
*   **Limitations:** Silent failure on zero spacing [S1, unofficial]. Requires careful handling of grid dimensions and origin to avoid transposition errors in the output mask shape [S1, unofficial].
## Background
This mode is implemented in the `VoxelizePointCloudFilter` [S1, unofficial]. It is primarily validated with `VertexGeom`, though the parameter accepts other geometry types such as `TriangleGeom` [S1, unofficial]. The source notes test coverage gaps and suggests additional test cases for origin padding, anisotropic spacing, and higher-dimensional geometry types [S1, unofficial].
## Sources
[S1] FILT: Voxelize Point Cloud, https://github.com/BlueQuartzSoftware/simplnx/pull/1724, fetched 2026-10-27 (unofficial)
