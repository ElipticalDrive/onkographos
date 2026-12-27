# General Grid Resample

Also called: Grid Transformer, resampleToMatch

## Overview
General Grid Resample is a method that resamples a non-level-set grid or a grid where level-set reconstruction failed to match the spatial transform of a reference grid [S1, unofficial]. It solves the alignment problem by applying a specified sampler order to map source data onto the reference coordinate system [S1, unofficial]. It differs from sibling methods like [Cubic Upsampling via Tiling](2342-cubic-upsampling-via-tiling.md) by prioritizing arbitrary affine transform matching over pure resolution enhancement, and from [3D Image Resize and Crop](2703-3d-image-resize-and-crop.md) by handling full 3D coordinate transformations rather than axis-aligned operations [S1, unofficial].

## How it works
The method operates by creating a new grid structure and populating it with data interpolated from the source, aligned to the reference transform [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** Source grid (data and transform), Reference grid (transform only, or full grid if metadata is needed), Sampler order parameter ($O$) [S1, unofficial].
*   **Output:** Destination grid with the reference transform and resampled data [S1, unofficial].

**Data Structures:**
The implementation relies on a grid structure containing a tree of nodes [G]. Each node stores voxel data [G]. The transform is typically an affine matrix or a set of origin/direction/voxel-size vectors [G]. The sampler order $O$ determines the interpolation kernel:
*   $O=0$: PointSampler (nearest neighbor) [S1, unofficial].
*   $O=1$: BoxSampler (linear/trilinear) [S1, unofficial].
*   $O=2$: QuadraticSampler (higher-order interpolation) [S1, unofficial].

**Steps:**
1.  **Initialize Destination:** Create a copy of the source grid structure but with a new, empty tree [S1, unofficial].
2.  **Set Transform:** Copy the reference grid's transform to the destination grid [S1, unofficial].
3.  **Resample:** Iterate through the destination grid's active voxels. For each voxel center, map the coordinate back to the source grid's space. Sample the value from the source grid using the specified sampler order $O$ [G].
4.  **Store:** Write the sampled value into the corresponding node in the destination tree [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def general_grid_resample(source_grid, reference_grid, sampler_order):
    # Step 1: Create a copy of the source grid with a new tree
    destination_grid = source_grid.copy()
    destination_grid.clear_tree()

    # Step 2: Set the destination grid's transform to a copy of the reference transform
    destination_grid.set_transform(reference_grid.get_transform())

    # Step 3 & 4: Resample active voxels using the specified sampler order
    for voxel_idx in destination_grid.active_voxels():
        # Map destination voxel center to source grid space
        dest_world = destination_grid.index_to_world(voxel_idx)
        src_world = destination_grid.get_transform().inverse().transform_point(dest_world)

        # Sample based on order
        if sampler_order == 0:
            value = sample_point(source_grid, src_world)
        elif sampler_order == 1:
            value = sample_box(source_grid, src_world)
        elif sampler_order == 2:
            # QuadraticSampler implementation not provided in sources [G]
            value = sample_point(source_grid, src_world)
        else:
            raise ValueError("Sampler order must be 0, 1, or 2")

        # Store value in destination tree
        destination_grid.set_value(voxel_idx, value)

    return destination_grid

def sample_point(grid, pos):
    idx = grid.world_to_grid_index(pos)
    return grid.get_value(idx)

def sample_box(grid, pos):
    # Trilinear interpolation using 8 neighbors [G]
    idx = grid.world_to_grid_index(pos)
    fx, fy, fz = pos - grid.index_to_world(idx)
    v000 = grid.get_value(idx)
    v100 = grid.get_value(idx + (1,0,0))
    v010 = grid.get_value(idx + (0,1,0))
    v110 = grid.get_value(idx + (1,1,0))
    v001 = grid.get_value(idx + (0,0,1))
    v101 = grid.get_value(idx + (1,0,1))
    v011 = grid.get_value(idx + (0,1,1))
    v111 = grid.get_value(idx + (1,1,1))
    v00 = v000 * (1-fx) + v100 * fx
    v01 = v010 * (1-fx) + v110 * fx
    v10 = v001 * (1-fx) + v101 * fx
    v11 = v011 * (1-fx) + v111 * fx
    v0 = v00 * (1-fy) + v01 * fy
    v1 = v10 * (1-fy) + v11 * fy
    return v0 * (1-fz) + v1 * fz
```

**Parameters:**
*   `sampler_order`: Integer. 0 for Point, 1 for Box, 2 for Quadratic [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Out-of-Bounds:** If the source grid does not cover the entire volume of the reference grid, sampling may access undefined memory. A guard must check if the mapped source position is within the source grid's bounding box [G].
*   **Precision:** Mapping coordinates between transforms can introduce floating-point errors. Using double precision for coordinate calculations is recommended [G].
*   **Degenerate Input:** If the reference transform is singular or invalid, the inverse transform calculation will fail [G].

## Subtopics

### Grid Normalization via Linear Interpolation
A preprocessing variant used to normalize grid data from numerical simulations (e.g., MMIC) by dividing larger cells into smaller 'basic cells' using linear interpolation [S2, unofficial]. It ensures a uniform grid for visualization [S2, unofficial]. To choose this, use it when the source data has irregular cell sizes and a uniform output is required for rendering [S2, unofficial].

**Steps:**
1.  Find the smallest cell in the dataset and use it as the basic cell size [S2, unofficial].
2.  Redivide the whole region by the basic cell, meaning a big cell is divided into one or more basic cells [S2, unofficial].
3.  Calculate values of new grid points using linear interpolation from surrounding points [S2, unofficial]. For a cell ABCD divided into 4 smaller cells, add 5 new points: $T_{AB}, T_{BC}, T_{CD}, T_{AD}$, and $T_O$ [S2, unofficial].
4.  Handle cases where a cell is divided into two using similar linear interpolation methods [S2, unofficial].

**Formula:**
Calculate edge midpoints: $T_{AB} = (A + B)/2$, $T_{BC} = (C + B)/2$, $T_{CD} = (C + D)/2$, $T_{AD} = (A + D)/2$. Calculate center point: $T_O = (T_{AB} + T_{BC} + T_{CD} + T_{AD})/2$. Where A, B, C, D are corner values [S2, unofficial].

### Resample Selection Logic
A decision logic variant that determines which grid (A or B) to resample based on the resample mode and voxel volumes [S1, unofficial]. To choose this, use it when comparing two grids and deciding the direction of resampling to minimize data loss or computational cost [S1, unofficial].

**Steps:**
1.  Calculate voxel volume for A and B: $aVoxVol = aVoxSize[0] \times aVoxSize[1] \times aVoxSize[2]$, $bVoxVol = bVoxSize[0] \times bVoxSize[1] \times bVoxSize[2]$ [S1, unofficial].
2.  If resample is RESAMPLE_HI_RES, resample the grid with the larger volume (lower resolution) to match the smaller volume grid [S1, unofficial].
3.  If resample is RESAMPLE_LO_RES, resample the grid with the smaller volume (higher resolution) to match the larger volume grid [S1, unofficial].
4.  If resample is RESAMPLE_OFF or other, use the explicit resample setting [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the number of voxels in the destination grid [G].
*   **Memory Complexity:** $O(N)$ for the destination grid storage [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Strengths:** Flexible transform matching; supports multiple interpolation orders [S1, unofficial].
*   **Limitations:** May introduce artifacts if the sampler order is too low for the data frequency [G]. Performance depends on the efficiency of the underlying sampling kernel [G].
*   **When to use:** When aligning volumes with different origins, orientations, or scales [G].
*   **When not to use:** When only axis-aligned resizing is needed; use [3D Image Resize and Crop](2703-3d-image-resize-and-crop.md) instead [G].

## Background
The method originates from the OpenVDB library, specifically the `tools::resampleToMatch` functionality [S1, unofficial]. The variant of Grid Normalization via Linear Interpolation was developed for visualizing explosion simulation data from the MMIC program [S2, unofficial].

## Sources
[S1] NVIDIA-Omniverse/ext-openvdb, https://github.com/NVIDIA-Omniverse/ext-openvdb, fetched 2026-10-27 (unofficial)
[S2] PDF A09-65-A-_중국-지불됨-Accepted_ 1125-Visualization_Technique_of_Explosion ..., http://paper.ijcsns.org/07_book/200611/200611A09.pdf, fetched 2026-10-29 (unofficial)
