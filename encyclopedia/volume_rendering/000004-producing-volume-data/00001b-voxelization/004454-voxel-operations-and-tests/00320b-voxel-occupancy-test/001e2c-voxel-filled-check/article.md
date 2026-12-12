# Voxel Filled Check

Also called: Filled, Intersection Detection, Voxel Occupancy Check

## Overview
Voxel Filled Check determines whether a specific voxel, brick, or chunk within a structured grid is occupied by geometry or data [S1, unofficial]. It performs a direct lookup against a precomputed bitmask to verify existence [S1, unofficial].

## How it works
**Inputs:**
- `coord`: A 3D coordinate $(x, y, z)$ representing the voxel to test.
- `mask`: A memory buffer or texture containing the occupancy bitmask for the current brick or chunk.
- `voxel_metas`: An optional array of voxel metadata objects.
- `output_lb_`, `output_ub_`: Lower and upper bounds defining the valid output region [S2, unofficial].
- `kBatchSize`: The number of voxels packed into a single bit in the mask.
- `VX_MASK_EXT`: The extent (side length) of the mask block in voxels.
- `option_.WithMeta()`: A boolean flag indicating if voxel metadata is used [S2, unofficial].

**Outputs:**
- A boolean value or integer (0/1) indicating if the voxel is occupied [S2, unofficial].

**Data Structures:**
- **Bitmask**: A compact representation where each bit corresponds to a batch of voxels. The size is determined by the total number of voxels in the brick divided by `kBatchSize` [S1, unofficial].
- **Voxel Meta**: An object containing metadata for a voxel, accessed via an index [S2, unofficial].

**Parameters:**
- `VX_MASK_EXT`: The extent of the mask block.
- `kBatchSize`: The packing factor (e.g., 32 or 64).
- `option_.WithMeta()`: Boolean flag for metadata routing [S2, unofficial].

**Steps:**
1. **Calculate Local Coordinate**: Determine the position of the voxel within the current mask block using bitwise operations [S1, unofficial]. The formula is $\text{local} = \text{coord} \ \& \ (\text{VX\_MASK\_EXT} - 1)$ [S1, unofficial]. This assumes `VX_MASK_EXT` is a power of two [G].
2. **Calculate Linear Index**: Compute the linear index within the mask block [S1, unofficial]. The formula is $\text{mask\_linear\_idx} = \text{local}.x + \text{local}.y \times \text{VX\_MASK\_EXT} + \text{local}.z \times \text{VX\_MASK\_EXT} \times \text{VX\_MASK\_EXT}$ [S1, unofficial].
3. **Metadata Check**: If `option_.WithMeta()` is true, return the result of the `Filled()` function on the voxel metadata at `mask_linear_idx` [S2, unofficial].
4. **Bounds Check**: Otherwise, convert `mask_linear_idx` back to $(x, y, z)$ [S2, unofficial]. Check if $(x, y, z)$ is within the valid output bounds defined by `output_lb_` and `output_ub_` [S2, unofficial]. If outside, return 0 [S2, unofficial].
5. **Bit Test**: Calculate `batch_idx = mask_linear_idx / kBatchSize` [S2, unofficial]. Retrieve the bit at position `mask_linear_idx % kBatchSize` from the bitmask at `batch_idx` [S2, unofficial]. Return 1 if the bit is set, 0 otherwise [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_filled_check(coord, mask, voxel_metas, output_lb, output_ub, k_batch_size, vx_mask_ext, with_meta):
    x, y, z = coord
    
    # Step 1: Calculate local coordinate within the mask block
    mask_ext_minus_1 = vx_mask_ext - 1
    local_x = x & mask_ext_minus_1
    local_y = y & mask_ext_minus_1
    local_z = z & mask_ext_minus_1

    # Step 2: Calculate linear index within the mask block
    mask_linear_idx = local_x + local_y * vx_mask_ext + local_z * vx_mask_ext * vx_mask_ext

    # Step 3: Metadata check
    if with_meta:
        return voxel_metas[mask_linear_idx].filled()

    # Step 4: Bounds check (unwrap index to coordinates per source notes)
    z_unwrapped = mask_linear_idx // (vx_mask_ext * vx_mask_ext)
    y_unwrapped = (mask_linear_idx // vx_mask_ext) % vx_mask_ext
    x_unwrapped = mask_linear_idx % vx_mask_ext
    
    if not (output_lb[0] <= x_unwrapped <= output_ub[0] and
            output_lb[1] <= y_unwrapped <= output_ub[1] and
            output_lb[2] <= z_unwrapped <= output_ub[2]):
        return 0

    # Step 5: Bit test
    batch_idx = mask_linear_idx // k_batch_size
    bit_offset = mask_linear_idx % k_batch_size
    mask_value = mask[batch_idx]
    return (mask_value >> bit_offset) & 1
```

**Edge Cases and Pitfalls:**
- **Precision**: Bitwise operations assume integer coordinates. Floating-point coordinates must be converted to integer voxel indices before testing [G].
- **Boundary Conditions**: The bounds check (`output_lb_` to `output_ub_`) is critical to prevent accessing invalid memory or returning false positives for voxels outside the active region [S2, unofficial].
- **Batch Size Alignment**: `kBatchSize` must match the data type width of the mask (e.g., 32 for `uint32`, 64 for `uint64`) [G].
- **Power of Two Extent**: The local coordinate calculation relies on `VX_MASK_EXT` being a power of two [G].

## Subtopics

### [Voxel Material Classification](3645-voxel-material-classification.md)
Determines physical properties (air, solid, liquid) to guide traversal. Unlike this method, it interprets material IDs rather than just checking occupancy.

### [Voxel Solidity Check](3758-voxel-solidity-check.md)
A post-sampling validation step to verify if a sampled voxel contributes to opacity. It reduces artifacts in raycasting pipelines.

### [Voxel Filtering](4035-voxel-filtering.md)
Iterates over the grid to return linear indices of voxels satisfying a predicate. It isolates relevant data by discarding voxels that do not meet specific criteria.

### [Voxel Value Counting](10358-voxel-value-counting.md)
Tallies occurrences of unique voxel values (fragment IDs). It explicitly ignores empty and free voxels.

## Operating characteristics
**Time Complexity:** $O(1)$ per voxel. The operation involves a constant number of arithmetic and bitwise operations [G].
**Memory Complexity:** $O(1)$ auxiliary space. The bitmask is accessed directly from memory [G].
**Measured Performance:** Not given in the sources [G].
**Scaling:** Not given in the sources [G].
**Strengths:** Fast occupancy testing and low memory overhead make it suitable for large sparse volumes [G].
**Limitations:** Requires precomputed bitmasks and does not provide information about the content of the voxel beyond occupancy [G].

## Background
Not given in the sources.

## Sources
[S1] Nelarius/vxray, https://github.com/Nelarius/vxray, fetched 2026-10-24 (unofficial)
[S2] topskychen/voxelizer, https://github.com/topskychen/voxelizer, fetched 2026-10-27 (unofficial)
[S3] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
