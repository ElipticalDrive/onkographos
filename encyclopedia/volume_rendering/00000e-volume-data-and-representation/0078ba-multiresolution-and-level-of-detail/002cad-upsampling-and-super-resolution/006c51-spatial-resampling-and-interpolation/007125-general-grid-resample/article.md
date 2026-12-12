# General Grid Resample

Also called: Grid Transformer, resampleToMatch

## Overview
Resamples a non-level-set grid (or a level-set grid that failed standard resampling) to match the spatial transform of a reference grid using a specified interpolation order [S1, unofficial].

## How it works
**Inputs:**
- `source_grid`: The input volume grid to be resampled [S1, unofficial].
- `reference_grid`: The target grid whose transform defines the output geometry [S1, unofficial].
- `order`: Integer specifying the sampler type (0, 1, or 2) [S1, unofficial].

**Outputs:**
- `destination_grid`: A new grid instance containing the resampled data, aligned to `reference_grid`'s transform [S1, unofficial].

**Data Structures:**
The source grid contains a tree of voxels [S1, unofficial]. The destination grid is initialized with a new, empty tree [S1, unofficial]. The transform defines the coordinate mapping [G].

**Steps:**
1. **Initialize Destination:** Create a copy of the source grid with a new tree [S1, unofficial].
2. **Set Transform:** Set the destination grid's transform to a copy of the reference transform [S1, unofficial].
3. **Execute Resampling:** Call `tools::resampleToMatch` with the appropriate sampler based on the order parameter: 0=PointSampler, 1=BoxSampler, 2=QuadraticSampler [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def general_grid_resample(source_grid, reference_grid, order):
    # Step 1: Create a copy of the source grid with a new tree
    destination_grid = source_grid.copy()
    destination_grid.tree = Tree()
    
    # Step 2: Set the destination grid's transform to a copy of the reference transform
    destination_grid.transform = reference_grid.transform.copy()
    
    # Step 3: Select sampler based on order parameter
    if order == 0:
        sampler = PointSampler()
    elif order == 1:
        sampler = BoxSampler()
    elif order == 2:
        sampler = QuadraticSampler()
    else:
        raise ValueError("Order must be 0, 1, or 2")
        
    # Step 4: Execute resampling
    # The source specifies calling tools::resampleToMatch with the selected sampler [S1, unofficial]
    resample_to_match(source_grid, destination_grid, sampler)
    
    return destination_grid

class Tree: pass
class PointSampler: pass
class BoxSampler: pass
class QuadraticSampler: pass
def resample_to_match(src_grid, dst_grid, sampler):
    # Implementation details for sampling are not provided in the sources [G]
    pass
```

**Parameters:**
- `order`: Integer. 0 for PointSampler, 1 for BoxSampler, 2 for QuadraticSampler [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Level Set Failure:** The method handles grids where standard level-set resampling fails or is not applicable [S1, unofficial].
- **Precision:** Interpolation accuracy depends on the sampler order [G].
- **Boundaries:** Out-of-bounds queries are handled by the sampler implementation [G].

## Subtopics

### Grid Normalization via Linear Interpolation
A preprocessing step to normalize grid data from numerical simulations (e.g., MMIC) by dividing larger cells into smaller "basic cells" using linear interpolation, ensuring a uniform grid for visualization [S2, unofficial]. It is chosen when the source data has irregular cell sizes and a uniform output grid is required [S2, unofficial].

**Definition:**
Find the smallest cell in the dataset and use it as the basic cell size [S2, unofficial]. Redivide the whole region by the basic cell, meaning a big cell is divided into one or more basic cells [S2, unofficial]. Calculate values of new grid points using linear interpolation from surrounding points [S2, unofficial].

**Steps:**
1. Identify the smallest cell dimension in the dataset; this defines the "basic cell" size [S2, unofficial].
2. Redivide the entire region such that every original cell is composed of an integer number of basic cells [S2, unofficial].
3. For a cell with corners $A, B, C, D$ divided into 4 smaller cells, add 5 new points: $T_{AB}, T_{BC}, T_{CD}, T_{AD}$ (edge midpoints) and $T_O$ (center) [S2, unofficial].
4. For cells divided into two, use similar linear interpolation methods [S2, unofficial].

**Formula:**
For a cell with corner values $A, B, C, D$:
$$T_{AB} = (A + B)/2$$
$$T_{BC} = (C + B)/2$$
$$T_{CD} = (C + D)/2$$
$$T_{AD} = (A + D)/2$$
$$T_O = (T_{AB} + T_{BC} + T_{CD} + T_{AD})/2$$
[S2, unofficial]

### Resample Selection Logic
Determines which grid (A or B) to resample based on the resample mode (`RESAMPLE_HI_RES`, `RESAMPLE_LO_RES`, or `RESAMPLE_OFF`) and voxel volumes [S1, unofficial].

**Steps:**
1. Calculate voxel volume for A and B: `aVoxVol = aVoxSize[0]*aVoxSize[1]*aVoxSize[2]`, `bVoxVol = bVoxSize[0]*bVoxSize[1]*bVoxSize[2]` [S1, unofficial].
2. If mode is `RESAMPLE_HI_RES`, resample the grid with the larger volume (lower resolution) to match the smaller volume grid [S1, unofficial].
3. If mode is `RESAMPLE_LO_RES`, resample the grid with the smaller volume (higher resolution) to match the larger volume grid [S1, unofficial].
4. If mode is `RESAMPLE_OFF` or other, use the explicit resample setting [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** Handles non-level-set grids and failed level-set resampling cases [S1, unofficial]. Provides flexible interpolation orders [S1, unofficial].
- **Limitations:** Requires a reference grid with a valid transform [S1, unofficial].

**When to Use:**
Use when you need to align a volume grid to a specific reference transform and the standard level-set resampling is not applicable or has failed [S1, unofficial]. Use [Grid Normalization via Linear Interpolation](#grid-normalization-via-linear-interpolation) if the goal is specifically to uniformize irregular simulation grids for visualization [S2, unofficial].

## Background
The concept of normalizing irregular grids via linear interpolation for visualization purposes was described in the context of the MMIC numerical simulation program in 2006 [S2, unofficial].

## Sources
[S1] NVIDIA-Omniverse/ext-openvdb, https://github.com/NVIDIA-Omniverse/ext-openvdb, fetched 2026-10-27 (unofficial)
[S2] Visualization Technique of Explosion ..., http://paper.ijcsns.org/07_book/200611/200611A09.pdf, fetched 2026-10-29 (unofficial)
