# Voxel Center Computation from Indices

Also called: Voxel Center Coordinate Generation, Voxel-to-World Coordinate Mapping for Crosshair

## Overview
This method computes the 3D world-space coordinates of voxel centers given their discrete integer indices and spatial parameters [S1, unofficial][S2, unofficial]. It maps discrete grid positions to continuous physical space for rendering operations [S2, unofficial]. It differs from [Voxel Center Precomputation](10731-voxel-center-precomputation.md) by explicitly computing coordinates on-the-fly from indices rather than relying solely on precomputed lookup tables [S2, unofficial].

## How it works
**Inputs:**
*   `voxel_indices`: Array of shape `[N, 3]` containing integer voxel coordinates $(i, j, k)$ [S2, unofficial].
*   `spacing`: Scalar or array representing the voxel dimensions $(s_x, s_y, s_z)$ [S1, unofficial].
*   `bb_mins`: Optional array of per-voxel bounding box minimum coordinates for batched variants [S3, unofficial].
*   `shift`: Boolean flag controlling the half-voxel offset application in batched variants [S3, unofficial].

**Outputs:**
*   `centers`: Array of shape `[N, 3]`, dtype `float32`, containing the world-space coordinates of the voxel centers [S2, unofficial].

**Data Structures:**
*   `coords_grid`: Intermediate array of shape `[N, 3]`, dtype `float32`, where $N = \text{dims}[0] \times \text{dims}[1] \times \text{dims}[2]$ [S2, unofficial].

**Steps:**
1.  Generate discrete voxel indices $(i, j, k)$ for the target grid dimensions `[x, y, z]` using `np.arange` and `np.meshgrid`, then flatten and transpose to shape `[N, 3]` [S2, unofficial].
2.  Cast the indices to `float32` to prevent truncation during scaling [S2, unofficial].
3.  Scale the indices by the voxel spacing $(s_x, s_y, s_z)$ to map them to physical units [S1, unofficial].
4.  Add a half-voxel offset to align the coordinates with the geometric center of each voxel: $\text{centers} = (\text{indices} \times \text{spacing}) + 0.5 \times \text{spacing}$ [S2, unofficial].
5.  For batched inputs with concatenated batch IDs, retrieve per-voxel bounding box minimums `bb_mins` and apply the shift parameter: if `shift` is true, compute $\text{centers} = \text{voxel\_indices}[:, 1:] \times \text{voxel\_size\_b} + \text{bb\_mins}$; if false, add $0.5 \times \text{voxel\_size\_b}$ [S3, unofficial].
6.  Swap the x and y axes if required by the rendering pipeline: $\text{temp}[:, 0] = \text{centers}[:, 1]; \text{temp}[:, 1] = \text{centers}[:, 0]$ [S2, unofficial].

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
*   Standard 1-based indexing causes rotation pivots to be relative to a corner of the image rather than the center; non-standard indexing (e.g., negative ranges) should be used to define the spatial origin correctly [S4, unofficial].
*   If the input voxel array is empty, the centroid calculation variant raises a `ValueError` [S5, unofficial].
*   Batched inputs without concatenated batch IDs (`cat_batch_ids` is false) raise a `NotImplementedError`, as only concatenated batch ID cases are supported [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_voxel_centers(indices, spacing, swap_xy=False, bb_mins=None, shift=True):
    # indices: array of shape [N, 3] with integer voxel coordinates
    # spacing: scalar or array of shape [3] with voxel dimensions (sx, sy, sz)
    centers = indices.astype(np.float32) * spacing
    centers = centers + 0.5 * spacing
    if bb_mins is not None:
        # Batched variant with concatenated batch IDs (column 0)
        centers = centers[:, 1:] * spacing + bb_mins
        if not shift:
            centers = centers + 0.5 * spacing
    if swap_xy:
        temp = centers.copy()
        temp[:, 0] = centers[:, 1]
        temp[:, 1] = centers[:, 0]
        centers = temp
    return centers
```

## Subtopics

### [Voxel Grid Coordinate Mapping](15198-voxel-grid-coordinate-mapping.md)
Voxel Grid Coordinate Mapping provides the transformations between discrete voxel indices, linear buffer positions, and continuous world-space coordinates. It handles the row-major flattening of a cubic grid into a 1D buffer and maps grid indices to world-space vertex coordinates for geometry-based volume rendering. It is distinguished from [Voxel Center Computation from Indices](11239-voxel-center-computation-from-indices.md) by explicitly computing vertex positions for rendering primitives rather than just center points.

### [Voxel Center Generation from Bounding Box](23482-voxel-center-generation-from-bounding-box.md)
This method generates a list of 3D coordinates representing the centers of voxels that fill a specified axis-aligned bounding box at a given resolution. It differs from [Voxel Center Computation from Indices](11239-voxel-center-computation-from-indices.md) by accepting a bounding box and voxel size directly rather than pre-computed indices.

### Non-1 Indexing for Volume Centering
Uses non-standard array indexing (e.g., negative ranges) to define the spatial origin and center of a volume, ensuring camera rotation pivots around the true geometric center [S4, unofficial]. Standard 1-based indexing causes rotation pivots to be relative to a corner of the image rather than the center [S4, unofficial]. It can be implemented using functions like `ImageFiltering.centered` to create arrays with indices centered around zero [S4, unofficial].

### Centroid Calculation
Returns the center of mass of unique voxels, scaled by spacing if provided [S5, unofficial]. It validates the input voxel array, gets unique voxel rows using `unique_rows` with `sort=False`, converts unique rows to float and computes the mean along axis 0, converts spacing to array `s` using `as_spacing`, and multiplies the centroid `c` by `s` if spacing is not None [S5, unofficial]. If the voxel array is empty, it raises a `ValueError` [S5, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is used in volume rendering pipelines for mapping discrete grid positions to continuous physical space [S1, unofficial]. Specific implementations, repository origins, and batched variant configurations are not given in the sources. [G] It is commonly applied in medical imaging viewers and 3D Gaussian splatting frameworks.

## Sources
[S1] caitlin-leonard/medviewer, https://github.com/caitlin-leonard/medviewer, fetched 2026-10-27 (unofficial)
[S2] ZZY816/VoxelSplat, https://github.com/ZZY816/VoxelSplat, fetched 2026-10-27 (unofficial)
[S3] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
[S4] volume.nii, https://github.com/SimonDanisch/GLPlot.jl/issues/40, fetched 2026-10-27 (unofficial)
[S5] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
