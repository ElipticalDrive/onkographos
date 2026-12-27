# Bounding Box Clipping
Also called: clip (bbox)

## Overview
Bounding Box Clipping returns a new grid containing only the active voxels of a source grid that lie within a specified world-space bounding box [S1, unofficial]. It differs from its parent [Mask Clipping](3229-mask-clipping.md) by using geometric spatial bounds rather than a secondary mask grid to determine voxel inclusion, and from [Mask-based Density Filtering](15562-mask-based-density-filtering.md) by operating on coordinate containment rather than scalar density thresholds [G].

## How it works
**Inputs:**
- `source_grid`: The input voxel grid containing active and inactive voxels [G].
- `bbox`: A world-space bounding box, typically defined by minimum and maximum coordinates $(x_{min}, y_{min}, z_{min})$ and $(x_{max}, y_{max}, z_{max})$ [G].

**Outputs:**
- `clipped_grid`: A new voxel grid containing only the active voxels from `source_grid` that lie within `bbox` [S1, unofficial].

**Data Structures:**
- The source grid is indexed by voxel coordinates [G].
- The output grid dimensions are determined by the intersection of `bbox` and the source grid's spatial extent [G].

**Steps:**
1. Initialize an empty data structure for `clipped_grid` [G].
2. Iterate through all active voxels in `source_grid` [S1, unofficial]. Let $c$ be the coordinate of the current active voxel [G].
3. For each active voxel $c$, check if it is contained within `bbox` [S1, unofficial].
   - The containment test is defined as:
     $$ x_{min} \le c_x \le x_{max} \land y_{min} \le c_y \le y_{max} \land z_{min} \le c_z \le z_{max} $$
   - Standard practice for "voxels within a box" usually implies center containment or AABB intersection [G].
4. If `contains(bbox, c)` is true, add the voxel data (value, coordinate) to `clipped_grid` [S1, unofficial].
5. Return `clipped_grid`.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bounding_box_clip(source_grid, bbox_min, bbox_max):
    """
    Clips a voxel grid to a world-space bounding box.
    
    Args:
        source_grid: An iterable of active voxels, where each voxel is a tuple (coord, value).
                     coord is a tuple (x, y, z).
        bbox_min: Tuple (x_min, y_min, z_min) defining the lower bound.
        bbox_max: Tuple (x_max, y_max, z_max) defining the upper bound.
        
    Returns:
        A new list of active voxels (coord, value) contained within the bbox.
    """
    clipped_voxels = []
    
    for coord, value in source_grid:
        x, y, z = coord
        
        # Check if voxel coordinate is within the bounding box
        if (bbox_min[0] <= x <= bbox_max[0] and
            bbox_min[1] <= y <= bbox_max[1] and
            bbox_min[2] <= z <= bbox_max[2]):
            
            clipped_voxels.append((coord, value))
            
    return clipped_voxels
```

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point comparisons for boundary inclusion should be handled consistently (e.g., inclusive vs. exclusive bounds) [G].
- **Empty Result:** If no active voxels fall within the box, the result is an empty grid [G].
- **Coordinate System:** The method assumes `bbox` and voxel coordinates are in the same space [G].

## Subtopics

### [Voxel Body Copying with Sub-Voxel Clipping](7181-voxel-body-copying-with-sub-voxel-clipping.md)
This variant extracts a subset of a voxel grid by retaining only the active solid blocks that intersect a specified world-space bounding box, while preserving the internal structure of those blocks. Unlike [Grid Clone](7232-grid-clone.md), which duplicates the entire grid, this method creates a new `VoxelBody` containing only the relevant data. It differs from [Bounding Box Clipping](4643-bounding-box-clipping.md) in that it operates on discrete solid blocks rather than individual voxels, clipping blocks that partially overlap the boundary to maintain structural integrity.

### [Grid Clone](7232-grid-clone.md)
`Grid Clone` creates a deep copy of an existing voxel grid, duplicating both its spatial configuration and its active voxel data. It solves the problem of needing an independent replica of a grid for modification or storage without affecting the source. Unlike [Bounding Box Clipping](4643-bounding-box-clipping.md), which filters voxels by spatial bounds, `Grid Clone` preserves all active voxels from the source. It differs from [Voxel Body Copying with Sub-Voxel Clipping](7181-voxel-body-copying-with-sub-voxel-clipping.md) by performing a direct value assignment rather than handling geometric sub-voxel intersections.

### Grid Copy with Bounding Box Fallback
A technique to copy parts of a scene into a new voxel grid, handling the undefined SDF region outside the grid bounds by returning the distance to a slightly shrunk bounding box [S2].
**Steps:**
1. Fill a voxel grid of the selection box size with signed distance values using `querySDF` [S2].
2. Set negative values at border voxels to zero to avoid "leaking" at cut borders [S2].
3. For points outside the bounding box, return the distance to a slightly shrunk bounding box to prevent rays from stopping at the box boundary during sphere tracing [S2].
**Pitfall:** Without the bounding box fallback, copied parts return the distance to their bounding box for points outside it, causing invisible bounding boxes to result in unwanted shadows and shadowing artifacts [S2].

## Operating characteristics
**Time Complexity:** Linear with respect to the number of active voxels in the source grid, $O(N)$, where $N$ is the count of active voxels [G].
**Memory Complexity:** Linear with respect to the number of voxels retained in the clipped grid [G].
**Performance:** Not given in the sources.
**Strengths:** Not given in the sources.
**Limitations:** Not given in the sources.

## Background
The concept of bounding box clipping is fundamental in spatial indexing and volume rendering to cull irrelevant data [G].

## Sources
[S1] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] PDF Interactive Editing of Voxel-Based Signed Distance Fields, http://wscg.zcu.cz/WSCG2022/journal/B97-full.pdf, fetched 2026-10-30
