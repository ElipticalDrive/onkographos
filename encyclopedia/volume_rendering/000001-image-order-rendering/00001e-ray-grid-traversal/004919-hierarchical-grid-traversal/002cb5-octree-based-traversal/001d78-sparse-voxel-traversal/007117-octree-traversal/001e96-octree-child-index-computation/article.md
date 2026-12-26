# Octree Child Index Computation


## Overview
Octree Child Index Computation determines the 0–7 octant offset of a child node relative to its parent, yielding the specific index required to access that child in a flat or hierarchical data structure [S1, unofficial]. It solves the problem of mapping a 3D spatial query (such as a ray's destination coordinate) to a discrete child slot without relying on expensive arbitrary bit shifts or branching logic [S1, unofficial]. Unlike [Point Location](2076-point-location.md), which performs a full top-down traversal to find a leaf, this method yields only the local offset of a single child relative to the current node [S1, unofficial]. It differs from [Voxel Child Address Calculation](2495-voxel-child-address-calculation.md) by operating on precomputed depth masks rather than raw coordinate-to-array mapping, and from [Ordered Child Traversal](3008-ordered-child-traversal.md) by focusing on spatial indexing rather than visitation sequence [S1, unofficial].

## How it works
**Inputs:**
- `destination`: 3D coordinate vector $(x_d, y_d, z_d)$, typically the ray destination or query point [S1, unofficial].
- `depth`: The current integer depth level of the octree node being evaluated [S1, unofficial].
- `max_depth`: The maximum depth of the octree [S1, unofficial].
- `child_bit_depth`: Precomputed array where `child_bit_depth[d] = 1 << (max_depth - d - 1)` for each depth $d$ [S1, unofficial].

**Outputs:**
- `child_index`: An integer in the range $[0, 7]$ representing the octant offset of the child containing the destination coordinate [S1, unofficial].

**Data Structures:**
- `child_bit_depth`: An array or lookup table of integers storing the precomputed mask value $2^{max\_depth - d - 1}$ for each depth $d$ [S1, unofficial].

**Steps:**
1. **Precompute Depth Masks:** Calculate `child_bit_depth[d]` for all relevant depths $d$ using the formula $1 \ll (max\_depth - d - 1)$ [S1, unofficial].
2. **Mask Coordinates:** Apply the depth mask to the destination coordinates: $x_m = x_d \ \& \ child\_bit\_depth[depth]$, $y_m = y_d \ \& \ child\_bit\_depth[depth]$, $z_m = z_d \ \& \ child\_bit\_depth[depth]$ [S1, unofficial].
3. **Compute Octant Bits:** Extract the bit for each axis by shifting the masked coordinates right by constants corresponding to the X, Y, and Z components [S1, unofficial]. The shift amount is $max\_depth - depth - 1$ [S1, unofficial]. This effectively extracts the highest bit of the masked coordinate for each axis [S1, unofficial]. The standard approach uses integer inequality against the midpoint or simply checks the bit position [S3, unofficial].
4. **Combine Bits:** Shift the bits into their respective positions to form the index. Standard implementations use `(bit_x << 2) | (bit_y << 1) | bit_z` [S3, unofficial], though some conventions map bit 0 to X and bit 2 to Z [S2, unofficial].
5. **Return:** Return `child_index` [S1, unofficial]. If the current node is a leaf, return the scalar value or voxel data directly [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_child_index(destination, depth, max_depth, child_bit_depth):
    """
    Computes the 0-7 octant index of the child containing the destination.
    
    Args:
        destination: (x, y, z) tuple, query point.
        depth: Current integer depth of the node.
        max_depth: Maximum integer depth of the octree.
        child_bit_depth: Precomputed array where child_bit_depth[d] = 1 << (max_depth - d - 1).
        
    Returns:
        int: Child index 0-7.
    """
    mask = child_bit_depth[depth]
    shift = max_depth - depth - 1
    bit_x = (destination[0] & mask) >> shift
    bit_y = (destination[1] & mask) >> shift
    bit_z = (destination[2] & mask) >> shift
    return (bit_x << 2) | (bit_y << 1) | bit_z
```

**Parameters:**
- `max_depth`: The maximum depth of the octree [S1, unofficial].
- `child_bit_depth`: Precomputed at initialization [S1, unofficial].

**Edge Cases and Pitfalls:**
- Points exactly on the midpoint boundary are assigned to the "high" octant (using `>=`) in comparison-based implementations [S3, unofficial].
- Not given in the sources.

## Subtopics

### [Point Location](2076-point-location.md)
Point Location is an accelerated hashing scheme that maps a 3D integer coordinate to a specific leaf node in a canonical sparse voxel octree defined on the interval $[0, 2^{d_{max}}]$. It solves the problem of finding the octree cell containing a given point without traversing parent pointers or performing expensive arbitrary bit shifts. Unlike sibling methods that may rely on Morton codes or spatial partitioning bounds, Point Location uses precomputed depth masks to determine the child octant index (0–7) directly from the destination coordinates using constant bitwise operations. It is distinct from [Octree Child Index Computation](1807-octree-child-index-computation.md) in that it performs the full top-down traversal to the leaf, whereas the sibling method yields only the offset of a child relative to a current node.

### [Fast Projection for Octree Nodes](2178-fast-projection-for-octree-nodes.md)
Fast Projection for Octree Nodes computes the 2D screen-space projected center of an octree node from its parent's projected center using a simple 2D translation. It solves the problem of efficiently mapping hierarchical 3D nodes to 2D pixel grids by replacing expensive perspective division with precomputed translation vectors and 32-bit integer arithmetic.

### [Voxel Child Address Calculation](2495-voxel-child-address-calculation.md)
Voxel Child Address Calculation determines the storage index of a child voxel within a parent's child array, given a query point and the parent's spatial bounds. It solves the problem of mapping a 3D geometric position to a specific slot in a potentially sparse or compacted child payload array. Unlike [Point Location](2076-point-location.md), which finds the leaf node containing a point, this method operates at the internal node level to identify which of the 8 octants contains the sample point. It differs from [Ordered Child Traversal](3008-ordered-child-traversal.md) by focusing on the arithmetic mapping of coordinates to indices rather than the traversal sequence.

### [Direction-dependent Morton Order Mapping](2662-direction-dependent-morton-order-mapping.md)
Direction-dependent Morton Order Mapping is a remapping function that converts a standard Octree Morton code into a sorting order aligned with the near-to-far rendering direction of a specific ray. It solves the problem that standard Morton codes provide a fixed spatial traversal order, which does not guarantee correct alpha blending (back-to-front) for arbitrary viewing angles. It sets itself apart from [Ordered Child Traversal](3008-ordered-child-traversal.md) by operating on pre-computed global Morton codes via bitwise permutation rather than dynamic tree traversal, and from [Voxel Child Address Calculation](2495-voxel-child-address-calculation.md) by focusing on global sorting keys rather than local child indexing.

### [Ordered Child Traversal](3008-ordered-child-traversal.md)
Ordered Child Traversal determines the visitation sequence of a node's eight children during ray traversal, ensuring they are processed in front-to-back order relative to the ray origin. It differs from [Point Location](2076-point-location.md) by focusing on traversal order rather than spatial indexing, and from [Fast Projection for Octree Nodes](2178-fast-projection-for-octree-nodes.md) by explicitly handling the depth-sorting logic required for correct compositing [G].

### [Direct Access Offset Calculation](22349-direct-access-offset-calculation.md)
Direct Access Offset Calculation computes the index of a child node within a parent node's data structure based on global 3D grid coordinates $(x, y, z)$. It solves the problem of mapping spatial positions to hierarchical tree indices without using division, multiplication, or modulus operations.

### Octree Child Bounding Box Computation
Octree Child Bounding Box Computation computes the AABB of a child node given its parent bounds and child index (0-7 for octree, 0-63 for wide) [S2, unofficial]. It uses Morton/Z-order bit packing for child indexing [S2, unofficial]. The child index bit packing is defined as: bit 0 = x, bit 1 = y, bit 2 = z [S2, unofficial]. This supports standard 8-way octree (indices 0-7) and extends to 4x4x4 wide nodes (indices 0-63) by reusing the same bit logic for the first 3 dimensions [S2, unofficial]. The steps are:
1. Compute `mid = (min + max) * 0.5` [S2, unofficial].
2. Extract bits from `child_index`: `high_x = (child_index & 1) != 0`, `high_y = (child_index & 2) != 0`, `high_z = (child_index & 4) != 0` [S2, unofficial].
3. Compute `Child min = (high_x ? mid.x : min.x, high_y ? mid.y : min.y, high_z ? mid.z : min.z)` [S2, unofficial].
4. Compute `Child max = (high_x ? max.x : mid.x, high_y ? max.y : mid.y, high_z ? max.z : mid.z)` [S2, unofficial].

### Octree Traversal Optimization
Octree Traversal Optimization compares methods for determining the child octant [S3, unofficial].
- **Naive Approach:** Uses eight different if-conditions to check into which of the eight octants a value falls, assigning `node = node.child[0..7]` [S3, unofficial].
- **Bit Shift Approach:** Uses bit shift operators to calculate index: `lastElementPos = (x >= midX) << 2 | (y >= midY) << 1 | (z >= midZ); node = node.child[lastElementPos]` [S3, unofficial]. This has fewer lines of code but did not measure a significant performance gain compared to eight if-conditions [S3, unofficial].
- **Optimized Approach:** Moves one conjunct (e.g., `x < midX`) out of the eight conditions to provide best performance. Nested if-statements for y and z conditions inside the x branch [S3, unofficial].

## Operating characteristics
- Time complexity: Not given in the sources.
- Memory complexity: Not given in the sources.
- Performance: Precomputing `child_bit_depth` avoids expensive arbitrary bit shifts, resulting in noticeably better performance than runtime shift calculations [S1, unofficial]. The optimized nested if-statement approach provides the best performance in practice, outperforming both the naive eight-if approach and the bit-shift approach [S3, unofficial].
- Strengths: Fast execution due to bitwise operations and precomputed masks [S1, unofficial]. The optimized nested if-statement approach minimizes branch mispredictions compared to the naive eight-condition approach [S3, unofficial].
- Limitations: The naive approach using eight different if-conditions is verbose and slower [S3, unofficial]. The bit-shift alternative offers no significant performance gain over the naive approach [S3, unofficial]. Arbitrary bit shifts are expensive and must be replaced with precomputed constants [S1, unofficial].

## Background
The algorithm for precomputing depth masks and using binary operations to find octant indices is described in [S1, unofficial]. Comparisons of traversal optimization techniques (naive vs. bit-shift vs. nested ifs) are documented in [S3, unofficial]. Bounding box computation using Morton bit packing is detailed in [S2, unofficial].

## Sources
[S1] Interactive Isosurface Ray Tracing of Large Octree Volumes, https://www.researchgate.net/publication/261082346_Interactive_Isosurface_Ray_Tracing_of_Large_Octree_Volumes, fetched 2026-10-29 (unofficial)
[S2] hectorpiteau/sparse-voxels, https://github.com/hectorpiteau/sparse-voxels, fetched 2026-10-24 (unofficial)
[S3] Eine adaptive, hybride Datenstruktur für Volumen Datensätze auf der GPU, https://doi.org/10.34726/hss.2016.26562, fetched 2026-10-26 (unofficial)
