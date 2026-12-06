# PixelGrid2D CloneEmpty


## Overview
`PixelGrid2D CloneEmpty` creates a fresh, empty grid instance that inherits the spatial configuration (bounding box and pixel dimensions) of an existing grid [S1, unofficial]. It solves the need for a clean slate with identical geometry without copying data or updating semantic counters [G]. It differs from `Grid Reinitialization` by preserving the existing grid topology and memory layout without reallocating segmentation tensors or modifying object counts [S2, unofficial].

## How it works
**Inputs:** Source grid instance containing `BBox` (bounding box) and `PixelSize` (pixel dimensions) [S1, unofficial].
**Outputs:** A new `PixelGrid2D` object [S1, unofficial].
**Data structures:** The grid stores a 1D array of floats sized to the total voxel count ($Size_{UVW} = W \times H \times D$), where $W, H, D$ are the grid dimensions derived from the bounding box and pixel size [S1, unofficial].
**Steps:**
1. Extract the current bounding box (`BBox`) and pixel dimensions (`PixelSize`) from the source grid [S1, unofficial].
2. Instantiate a new `PixelGrid2D` object using the extracted `BBox` and `PixelSize` [S1, unofficial].
3. Initialize the internal data array with a size equal to the product of the grid dimensions ($Size_{UVW}$) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clone_empty(source_grid):
    # Extract geometry parameters from source
    bbox = source_grid.bounding_box
    pixel_dims = source_grid.pixel_dimensions
    
    # Create new instance with identical spatial configuration
    new_grid = PixelGrid2D(bbox, pixel_dims)
    
    # Compute total voxel count from dimensions
    total_voxels = new_grid.size_u * new_grid.size_v * new_grid.size_w
    
    # Allocate and initialize internal storage
    new_grid.grid = [0.0] * total_voxels
    
    return new_grid
```

**Parameters:**
- `bbox`: Spatial extent defining the grid's physical boundaries [S1, unofficial].
- `pixel_dims`: Physical size of a single voxel/pixel along each axis [S1, unofficial].

**Edge Cases:**
- If `source_grid` is null, the method fails [G].
- Precision loss may occur if `pixel_dims` are extremely small or large relative to floating-point limits [G].
- Degenerate bounding boxes (zero volume) result in a zero-length array [G].

## Subtopics

### Grid Reinitialization
Updates the internal segmentation masks to match a new number of objects (`num_obj`) [S2, unofficial]. It retrieves the device from the existing grid, recreates the dense grids (`seg_mask_grid` and `dual_seg_mask_grid`) using `grid.create_grid` with `channels=num_obj`, the current `world_size` (`xyz_min`, `xyz_max`), and `config=density_config`, then moves both grids to the correct device [S2, unofficial]. Choose this when the number of semantic classes changes, rather than when creating a fresh empty structure [G].

## Operating characteristics
- Time and memory complexity are not specified in the sources [G].
- Measured performance, scaling behavior, strengths, limitations, and usage recommendations are not specified in the sources [G].

## Background
The `CloneEmpty` operation is documented in voxel geometry processing contexts [S1, unofficial]. The `Grid Reinitialization` variant appears in 3D segmentation pipelines [S2, unofficial].

## Sources
[S1] voxeltool, https://github.com/arendvw/voxeltools, fetched 2026-10-29 (unofficial)
[S2] Jumpat/SegmentAnythingin3D, https://github.com/Jumpat/SegmentAnythingin3D, fetched 2026-10-26 (unofficial)
