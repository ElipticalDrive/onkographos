# Voxel Child Address Calculation

Also called: Voxel Index Calculation (getIdx), Voxel address_of, getIdx

## Overview
Voxel Child Address Calculation determines the storage index of a child voxel within a parent's child array, given a query point and the parent's spatial bounds [S1, unofficial]. It solves the problem of mapping a 3D geometric position to a specific slot in a potentially sparse or compacted child payload array [S2, unofficial]. Unlike [Point Location](2076-point-location.md), which finds the leaf node containing a point, this method operates at the internal node level to identify which of the 8 octants contains the sample point [S1, unofficial]. It differs from [Ordered Child Traversal](3008-ordered-child-traversal.md) by focusing on the arithmetic mapping of coordinates to indices rather than the traversal sequence [S1, unofficial].

## How it works
The method computes a logical octant index from the query point's coordinates, remaps it to a traversal-friendly order, and finally converts it to a compact storage offset using a validity bitmask [S1, unofficial][S2, unofficial].

### Inputs and Outputs
- **Inputs**:
  - `point`: A 3D vector $(x, y, z)$ representing the query location [S1, unofficial].
  - `parent_pos`: A 3D vector representing the minimum corner (origin) of the parent voxel [S1, unofficial].
  - `parent_size`: A scalar representing the full side length of the parent voxel [S1, unofficial].
  - `valid_mask`: An 8-bit integer bitmask where bit $k$ is set if child octant $k$ exists [S2, unofficial].
  - `child`: An integer base index pointing to the start of the child payload array [S2, unofficial].
- **Outputs**:
  - `final_index`: The integer index into the child payload array [S2, unofficial]. Returns $-1$ if the point is outside the parent voxel [S1, unofficial].

### Data Structures
- **`convertIndex`**: A lookup table of 8 integers mapping the internal bit-based octant index to the traversal order index [S1, unofficial].
  - Layout: `convertIndex = [0, 1, 3, 2, 4, 5, 7, 6]` [S1, unofficial].
- **`valid_mask`**: An 8-bit unsigned integer where bit $k$ corresponds to octant $k$ [S2, unofficial].

### Steps
1. **Boundary Check**: Verify the point lies within the parent voxel's bounds, which span `[parent_pos, parent_pos + parent_size)` [S1, unofficial]. If outside, return $-1$ [S1, unofficial].
2. **Logical Octant Index**: Initialize `idx = 0` [S1, unofficial]. Compute the half-length `half = parent_size / 2` [G]. Determine which half of the voxel the point occupies along each axis [S1, unofficial]. If `point.x > parent_pos.x + half`, add 2 to `idx` and advance `parent_pos.x` by `half` [S1, unofficial]. If `point.y > parent_pos.y + half`, add 4 to `idx` and advance `parent_pos.y` by `half` [S1, unofficial]. If `point.z > parent_pos.z + half`, add 1 to `idx` and advance `parent_pos.z` by `half` [S1, unofficial].
3. **Traversal Mapping**: Apply the `convertIndex` lookup table to remap the logical bit-index to the target traversal order index [S1, unofficial].
4. **Compact Address Calculation**: Create a bitmask isolating all octants preceding the target index using `mask = ~(0xFF << traversal_idx) & 0xFF` [S2, unofficial]. Compute the final storage offset by counting the number of valid children preceding the target octant: `final_index = child + popcount(mask & valid_mask)` [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_child_address_calculation(point, parent_pos, parent_size, valid_mask, child):
    # 1. Boundary Check
    min_x, min_y, min_z = parent_pos
    max_x = min_x + parent_size
    max_y = min_y + parent_size
    max_z = min_z + parent_size
    
    if not (min_x <= point[0] < max_x and 
            min_y <= point[1] < max_y and 
            min_z <= point[2] < max_z):
        return -1
    
    # 2. Logical Octant Index Calculation
    half = parent_size / 2.0
    pos_x, pos_y, pos_z = min_x, min_y, min_z
    idx = 0
    
    if (pos_x + half - point[0]) < 0:
        idx += 2
        pos_x += half
    if (pos_y + half - point[1]) < 0:
        idx += 4
        pos_y += half
    if (pos_z + half - point[2]) < 0:
        idx += 1
        pos_z += half
        
    # 3. Map to Traversal Order
    convertIndex = [0, 1, 3, 2, 4, 5, 7, 6]
    traversal_idx = convertIndex[idx]
    
    # 4. Compact Address Calculation
    preceding_mask = ~(0xFF << traversal_idx) & 0xFF
    preceding_valid_count = bin(valid_mask & preceding_mask).count("1")
    
    return child + preceding_valid_count
```

### Parameters
- `convertIndex`: Fixed array `[0, 1, 3, 2, 4, 5, 7, 6]` [S1, unofficial].

### Edge Cases and Pitfalls
- **Boundary Precision**: Floating-point comparisons at voxel boundaries can cause inconsistent parent/child assignments; consistent half-open intervals $[min, max)$ are required [G].
- **Invalid Mask**: If `valid_mask` does not have the bit at `traversal_idx` set, the point does not lie in a valid child and the method should return $-1$ [G].
- **Coordinate System Assumptions**: The bit weights (Z=1, X=2, Y=4) and the `convertIndex` permutation are specific to the source implementation [S1, unofficial].

## Subtopics

### [Prefix Rank for Compact Child Indexing](5129-prefix-rank-for-compact-child-indexing.md)
Prefix Rank maps a logical child octant index to a compact payload index by counting the number of active children preceding the target in a bitmask. It solves the dense-to-sparse index translation problem in sparse voxel octrees by eliminating gaps from inactive children. It sets itself apart from its siblings by relying on a single bitwise AND and population count operation. Choose it when traversing sparse voxel grids requires skipping empty octants without allocating storage for them.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Dean904/Senior-Project-Volumetric-Rendering, https://github.com/Dean904/Senior-Project-Volumetric-Rendering, fetched 2026-10-26 (unofficial)
[S2] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
