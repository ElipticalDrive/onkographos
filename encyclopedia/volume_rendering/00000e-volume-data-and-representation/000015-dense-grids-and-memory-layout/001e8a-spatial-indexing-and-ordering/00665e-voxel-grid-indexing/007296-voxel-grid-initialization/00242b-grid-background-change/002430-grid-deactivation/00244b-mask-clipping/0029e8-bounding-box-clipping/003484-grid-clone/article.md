# Grid Clone
Also called: PixelGrid2D Clone
## Overview
`Grid Clone` creates a deep copy of an existing voxel grid, duplicating both its spatial configuration and its active voxel data [S1, unofficial]. It solves the problem of needing an independent replica of a grid for modification or storage without affecting the source [G]. Unlike [Bounding Box Clipping](4643-bounding-box-clipping.md), which filters voxels by spatial bounds, `Grid Clone` preserves all active voxels from the source [G]. It differs from [Voxel Body Copying with Sub-Voxel Clipping](7181-voxel-body-copying-with-sub-voxel-clipping.md) by performing a direct value assignment rather than handling geometric sub-voxel intersections [G].
## How it works
**Inputs and Outputs:**
- Input: Source grid object containing bounding box, pixel size, and voxel data array [S1, unofficial].
- Output: New grid instance with identical geometry and copied voxel values [S1, unofficial].

**Data Structures:**
The source grid contains:
- `_BBox`: Bounding box defining the spatial extent [S1, unofficial].
- `_PixelSize`: Dimensions of a single voxel [S1, unofficial].
- `Count`: Total number of active voxels [S1, unofficial].
- Voxel data: Array of values indexed by integer index $i$ [S1, unofficial].

**Steps:**
1. Initialize a new `PixelGrid2D` instance with `_BBox` and `_PixelSize` from the source [S1, unofficial].
2. Iterate from index $i = 0$ to `Count` (exclusive) [S1, unofficial].
3. Assign the value at index $i$ from the source grid to the new grid [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def grid_clone(source_grid):
    new_grid = PixelGrid2D()
    new_grid._BBox = source_grid._BBox
    new_grid._PixelSize = source_grid._PixelSize
    count = source_grid.Count
    new_grid.Count = count
    for i in range(count):
        new_grid.values[i] = source_grid.values[i]
    return new_grid
```

**Parameters:**
- None explicitly defined in sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- If `Count` is zero, the loop does not execute, resulting in an empty grid with valid geometry [G].
- Precision issues are not explicitly mentioned, but floating-point values in `_PixelSize` and voxel data are copied directly [G].
- The method assumes the source grid's data array is contiguous and accessible by index [G].

## Subtopics

### [PixelGrid2D CloneEmpty](7356-pixelgrid2d-cloneempty.md)
`PixelGrid2D CloneEmpty` creates a fresh, empty grid instance that inherits the spatial configuration (bounding box and pixel dimensions) of an existing grid. It solves the need for a clean slate with identical geometry without copying data or updating semantic counters [G]. It differs from `Grid Reinitialization` by preserving the existing grid topology and memory layout without reallocating segmentation tensors or modifying object counts [G].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(N)$, where $N$ is the number of active voxels (`Count`), as each voxel is copied once [S1, unofficial].
- Memory: $O(N)$, as a new data array of size $N$ is allocated [G].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Linear scaling with the number of active voxels [S1, unofficial].

**Strengths and Limitations:**
- Strength: Simple, direct copy preserves all data and geometry [G].
- Limitation: Does not filter or compress data; copies all active voxels [G].

**When to Use:**
- When an independent copy of the entire grid is required [G].
- When spatial filtering is not needed [G].

**When Not to Use:**
- When only a subset of voxels is needed (use [Bounding Box Clipping](4643-bounding-box-clipping.md)) [G].
- When an empty grid with same geometry is needed (use [PixelGrid2D CloneEmpty](7356-pixelgrid2d-cloneempty.md)) [S1, unofficial].

## Background
Origin: Unofficial implementation in the `voxeltools` repository by arendvw [S1, unofficial].
History: Part of a set of voxel grid manipulation utilities [S1, unofficial].
Usage: Used in voxel-based modeling and rendering pipelines where grid duplication is necessary [G].

## Sources
[S1] voxeltool, https://github.com/arendvw/voxeltools, fetched 2026-10-29 (unofficial)
