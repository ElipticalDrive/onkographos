# Voxel Center Computation from Indices

Also called: Voxel Center Coordinate Generation, Voxel-to-World Coordinate Mapping for Crosshair

## Overview
This method computes the 3D world-space coordinates of voxel centers given their discrete integer indices, bounding box coordinates, and voxel dimensions [S3, unofficial]. It solves the problem of mapping discrete grid positions to continuous physical space for operations such as crosshair placement [S1, unofficial]. It differs from [Voxel Center Precomputation](10731-voxel-center-precomputation.md) by explicitly supporting batched inputs with per-voxel bounding box offsets and shift parameters, rather than relying solely on a single global origin and size [S3, unofficial].

## How it works
**Inputs:**
*   `voxel_indices`: Array containing integer voxel coordinates $(i, j, k)$, optionally with a concatenated batch ID column [S3, unofficial].
*   `voxel_size`: Scalar or array representing the voxel dimensions $(s_x, s_y, s_z)$ [S3, unofficial].
*   `bounding_boxes`: Array containing the minimum corner coordinates of the bounding box for each voxel or batch [S3, unofficial].
*   `shift`: Boolean flag indicating whether to offset the center by half a voxel size [S3, unofficial].
*   `cat_batch_ids`: Boolean flag indicating if the first column of `voxel_indices` is a batch ID [S3, unofficial].

**Outputs:**
*   `centers`: Array containing the world-space coordinates of the voxel centers [S3, unofficial].

**Data Structures:**
*   `bb_mins`: Extracted minimum coordinates from `bounding_boxes` using batch ID indexing [S3, unofficial].
*   `voxel_size_b`: The voxel size tensor, handled similarly to index computation to support scalar or tensor inputs [S3, unofficial].

**Steps:**
1.  **Validate Input:** If `cat_batch_ids` is false, raise `NotImplementedError`, as only cases with batch IDs concatenated are supported [S3, unofficial].
2.  **Extract Indices:** If `cat_batch_ids` is true, extract the spatial indices from `voxel_indices[:, 1:]` [S3, unofficial].
3.  **Extract Bounding Box Minima:** Retrieve `bb_mins` from `bounding_boxes` using `bb_mins = bounding_boxes[batch_ids][:, 0]` [S3, unofficial].
4.  **Compute Centers:** Calculate the center coordinates based on the `shift` parameter:
    *   If `shift` is true:
        $$ \text{centers} = \text{voxel\_indices}[:, 1:] \times \text{voxel\_size\_b} + \text{bb\_mins} $$
    *   If `shift` is false:
        $$ \text{centers} = \text{voxel\_indices}[:, 1:] \times \text{voxel\_size\_b} + \text{bb\_mins} + 0.5 \times \text{voxel\_size\_b} $$
    [S3, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_voxel_centers(voxel_indices, voxel_size, bounding_boxes, shift, cat_batch_ids):
    # Step 1: Validate Input
    if not cat_batch_ids:
        raise NotImplementedError("Only cases with batch IDs concatenated are supported.")

    # Step 2: Extract Indices and Batch IDs
    batch_ids = voxel_indices[:, 0]
    spatial_indices = voxel_indices[:, 1:]

    # Step 3: Extract Bounding Box Minima
    bb_mins = bounding_boxes[batch_ids][:, 0]

    # Step 4: Compute Centers
    voxel_size_b = voxel_size
    if shift:
        centers = spatial_indices * voxel_size_b + bb_mins
    else:
        centers = spatial_indices * voxel_size_b + bb_mins + 0.5 * voxel_size_b

    return centers
```

**Edge Cases and Pitfalls:**
*   The function raises `NotImplementedError` if `cat_batch_ids` is false [S3, unofficial].

## Subtopics

### [Voxel Grid Coordinate Mapping](15198-voxel-grid-coordinate-mapping.md)
Voxel Grid Coordinate Mapping provides the transformations between discrete voxel indices, linear buffer positions, and continuous world-space coordinates. It handles the row-major flattening of a cubic grid into a 1D buffer and maps grid indices to world-space vertex coordinates for geometry-based volume rendering. It is distinguished from [Voxel Center Computation from Indices](11239-voxel-center-computation-from-indices.md) by explicitly computing vertex positions for rendering primitives rather than just center points. It generates ranges `g_xx = np.arange(0, dims[0] + 1)`, creates a meshgrid of voxel indices, flattens and transposes to shape `[N, 3]`, casts to `float32`, scales by resolution using `coords_grid = (coords_grid * resolution) + resolution / 2`, and swaps the x and y axes.

### [Voxel Center Generation from Bounding Box](23482-voxel-center-generation-from-bounding-box.md)
This method generates a list of 3D coordinates representing the centers of voxels that fill a specified axis-aligned bounding box at a given resolution. It differs from [Voxel Center Computation from Indices](11239-voxel-center-computation-from-indices.md) by accepting a bounding box and voxel size directly rather than pre-computed indices.

### Non-1 Indexing for Volume Centering
Uses non-standard array indexing (e.g., negative ranges) to define the spatial origin and center of a volume, ensuring camera rotation pivots around the true geometric center [S4, unofficial]. Standard 1-based indexing causes rotation pivots to be relative to a corner of the image rather than the center [S4, unofficial]. It can be implemented using functions like `ImageFiltering.centered` to create arrays with indices centered around zero [S4, unofficial].

### Centroid Calculation
Returns the center of mass of unique voxels, scaled by spacing if provided [S5, unofficial]. It validates the input voxel array, gets unique voxel rows using `unique_rows` with `sort=False`, converts unique rows to float and computes the mean along axis 0, converts spacing to array `s` using `as_spacing`, and multiplies the centroid `c` by `s` if spacing is not None [S5, unofficial]. If the voxel array is empty, it raises a `ValueError` [S5, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is implemented in the VGVGGT repository, which is based on the VGGT model for depth estimation and Gaussian splatting [S3, unofficial]. It is used in the context of training and inference for 3D Gaussian Splatting (3DGS) and other Gaussian rendering techniques [S3, unofficial].

## Sources
[S1] caitlin-leonard/medviewer, https://github.com/caitlin-leonard/medviewer, fetched 2026-10-27 (unofficial)
[S2] ZZY816/VoxelSplat, https://github.com/ZZY816/VoxelSplat, fetched 2026-10-27 (unofficial)
[S3] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
[S4] volume.nii, https://github.com/SimonDanisch/GLPlot.jl/issues/40, fetched 2026-10-27 (unofficial)
[S5] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
