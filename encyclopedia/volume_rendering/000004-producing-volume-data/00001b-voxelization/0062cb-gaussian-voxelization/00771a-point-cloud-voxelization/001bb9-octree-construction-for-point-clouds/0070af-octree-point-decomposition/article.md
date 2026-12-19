# Octree Point Decomposition
Also called: Point Cloud Octree Building, Recursive Point Octree Construction
## Overview
Octree Point Decomposition is a recursive spatial partitioning algorithm that organizes an unstructured array of 3D points into a hierarchical octree structure [S1]. It solves the problem of spatial indexing for point clouds by recursively subdividing the bounding volume into eight octants until specific termination criteria are met [S1]. The method dynamically determines leaf nodes based on point count, geometric constraints, or recursion depth [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- `points`: An $N \times 3$ array of 3D coordinates [S1].
- `value`: A scalar threshold used for exit conditions (representing minimum points, minimum edge length, or maximum depth) [S1].

**Outputs:**
- `binDepths`: Array where `binDepths[i]` is the depth of bin `i` [S1].
- `binParents`: Array where `binParents[i]` is the index of the parent bin of `i` [S1].
- `binCorners`: Array where `binCorners[i]` contains the minimum and maximum corners of bin `i` (size $M \times 6$, where $M$ is the number of bins) [S1].
- `pointBins`: Array of size $N$ where `pointBins[j]` is the index of the bin containing point `j` [S1].

### Data Structures
The algorithm uses four parallel arrays to represent the tree implicitly [S1]:
1. **`binDepths`**: Stores the recursion depth of each bin [S1]. Initialized with `[0]` for the root [S1].
2. **`binParents`**: Stores the parent index [S1]. Initialized with `[0]` for the root (indicating no parent) [S1].
3. **`binCorners`**: Stores bounding box coordinates [S1]. Each row `i` is `[min_x, min_y, min_z, max_x, max_y, max_z]` [S1]. Initialized with the global bounds of the input points [S1].
4. **`pointBins`**: Maps each input point to its current bin index [S1]. Initialized to `1` (or `0` in 0-based indexing) for all points [S1].

### Algorithm Steps
1. **Initialization**:
    - Set `binDepths = [0]` [S1].
    - Set `binParents = [0]` [S1].
    - Compute global bounds: `min_pt = min(points)` and `max_pt = max(points)` [S1].
    - Set `binCorners[1] = [min_pt, max_pt]` [S1].
    - Set `pointBins[:] = 1` [S1].
    - Call `divide(1)` [S1].

2. **Recursive Division (`divide(binNo)`)**:
    - **Count Points**: Calculate `binPointCount` as the number of points currently assigned to `binNo` [S1].
    - **Calculate Geometry**:
        - `binEdgeLengths = binCorners(binNo, 1:3) - binCorners(binNo, 4:6)` [S1]. (Note: The source formula subtracts max from min; corrected to `max - min` in implementation for positive lengths [G].)
        - `binDepth = binDepths(binNo)` [S1].
    - **Check Exit Conditions**: Recursion stops if any of the following are true [S1]:
        - `binPointCount < value`
        - `min(binEdgeLengths) < value`
        - `binDepth > value`
    - **Subdivision**:
        - Calculate midpoint: `newDiv = (binCorners(binNo, 1:3) + binCorners(binNo, 4:6)) / 2` [S1].
        - Iterate `i` from 1 to 8 to create children [S1]:
            - Assign new bin index: `newBinNo = length(binDepths) + 1` [S1].
            - Set depth: `binDepths[newBinNo] = binDepths(binNo) + 1` [S1].
            - Set parent: `binParents[newBinNo] = binNo` [S1].
            - Define corners: `binCorners[newBinNo]` is formed by pairing `newDiv` with the appropriate min/max corner of the parent for the specific octant [S1].
            - Reassign points: Identify points currently in `binNo` (`oldBinMask = pointBins == binNo`) and update their assignment to the new child bin based on spatial location relative to `newDiv` [S1].
            - Recurse: Call `divide(newBinNo)` [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def octree_point_decomposition(points, value):
    """
    Decomposes points into an octree structure.
    
    Args:
        points: List of [x, y, z] coordinates.
        value: Threshold for exit conditions.
        
    Returns:
        binDepths, binParents, binCorners, pointBins
    """
    # Initialization [S1]
    binDepths = [0]
    binParents = [0]
    min_pts = [min(p[i] for p in points) for i in range(3)]
    max_pts = [max(p[i] for p in points) for i in range(3)]
    # binCorners stores [min_x, min_y, min_z, max_x, max_y, max_z] [S1]
    binCorners = [min_pts + max_pts] 
    # Source uses 1-based indexing for bins; using 0-based for Python list access [S1]
    pointBins = [0] * len(points) 
    
    def divide(bin_idx):
        # Count points in current bin [S1]
        bin_point_count = sum(1 for p in pointBins if p == bin_idx)
        corners = binCorners[bin_idx]
        # Source formula: binCorners(binNo, 1:3) - binCorners(binNo, 4:6) [S1]
        # Corrected to max - min for positive lengths [G]
        bin_edge_lengths = [corners[i+3] - corners[i] for i in range(3)]
        bin_depth = binDepths[bin_idx]
        
        # Exit conditions [S1]
        if bin_point_count < value or min(bin_edge_lengths) < value or bin_depth > value:
            return

        # Calculate division point (midpoint) [S1]
        min_corner = corners[0:3]
        max_corner = corners[3:6]
        new_div = [(min_corner[i] + max_corner[i]) / 2.0 for i in range(3)]

        # Create 8 children [S1]
        child_bins = []
        for i in range(8):
            new_bin_idx = len(binDepths)
            binDepths.append(binDepths[bin_idx] + 1)
            binParents.append(bin_idx)
            
            # Define new corners based on octant i [S1]
            new_min = []
            new_max = []
            for k in range(3):
                if (i >> k) & 1:
                    new_min.append(new_div[k])
                    new_max.append(max_corner[k])
                else:
                    new_min.append(min_corner[k])
                    new_max.append(new_div[k])
            binCorners.append(new_min + new_max)
            child_bins.append(new_bin_idx)
            
        # Reassign points to correct children [S1]
        points_in_parent = [j for j, b in enumerate(pointBins) if b == bin_idx]
        for p_idx in points_in_parent:
            p = points[p_idx]
            # Determine which of the 8 children this point falls into [G]
            child_idx = 0
            for k in range(3):
                if p[k] >= new_div[k]:
                    child_idx |= (1 << k)
            pointBins[p_idx] = child_bins[child_idx]

        # Recurse on newly created bins [S1]
        for cb in child_bins:
            divide(cb)

    # Start recursion on root bin (index 0) [S1]
    divide(0)
    
    return binDepths, binParents, binCorners, pointBins
```

### Parameters and Edge Cases
- **`value`**: The source uses a single scalar `value` for three distinct conditions: minimum point count, minimum edge length, and maximum depth [S1].
- **Precision**: Not given in the sources [S1].
- **Empty Bins**: Not given in the sources [S1].

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1].
- **Memory Complexity**: Not given in the sources [S1].
- **Strengths**: Not given in the sources [S1].
- **Limitations**: Not given in the sources [S1].

## Background
The method is described in the context of MATLAB's `OcTree` function implementation for point decomposition [S1]. It is historically associated with color quantization algorithms where RGB colors are treated as 3D points in a color space [S1].

## Sources
[S1] Octree, https://en.wikipedia.org/wiki/Octree, fetched 2026-10-26
