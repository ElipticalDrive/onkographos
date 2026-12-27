# Sparse Voxel Chunk Indexing

Also called: Bitmask Chunk Indexing, Chunk-based Voxel Indexing

## Overview
Sparse Voxel Chunk Indexing stores and queries sparse 3D voxel data by partitioning the global integer space into fixed-size $8 \times 8 \times 8$ chunks, each managed by a compact bitmask and cumulative count structure [S1, unofficial]. It enables efficient random access to sparse volumetric data by mapping global coordinates to linear buffer offsets using bit-counting and precomputed partial counts, distinguishing itself from hash-based sparse grids by preserving spatial coherence and from dense grids by skipping empty regions entirely [S1, unofficial].

## How it works
**Inputs:** A set of active voxel coordinates $(x, y, z)$ and their associated values [S1, unofficial].
**Outputs:** A linear voxel buffer containing values for active voxels, and an index structure (Chunk Handles) mapping chunk indices to chunk metadata [S1, unofficial].

**Data Structures:**
1.  **Chunk:** A struct representing an $8 \times 8 \times 8$ block of voxel space [S1, unofficial].
    *   `bitMask[16]`: An array of 16 unsigned integers (64 bytes total) representing the occupancy of the 512 voxels in the chunk [S1, unofficial]. Each bit corresponds to a single voxel [S1, unofficial].
    *   `partialCounts[3]`: An array of 3 integers storing cumulative voxel counts at the 1/4, 1/2, and 3/4 points of the chunk's linearized bit order to accelerate bit counting [S1, unofficial].
    *   `voxelIndex`: An integer offset pointing to the start of this chunk's active voxels in the global linear voxel buffer [S1, unofficial].
2.  **Linear Voxel Buffer:** A contiguous array storing the actual data (e.g., density, color) for all active voxels, ordered by their global spatial position [S1, unofficial].
3.  **Chunk Handle/Index:** A mapping from a global chunk coordinate to a `Chunk` object or index in a chunk array [S1, unofficial].

**Coordinate Mapping:**
Global integer coordinates $(x, y, z)$ are mapped to chunk coordinates $(cx, cy, cz)$ and local coordinates $(lx, ly, lz)$ via:
$$ cx = \lfloor x / 8 \rfloor, \quad cy = \lfloor y / 8 \rfloor, \quad cz = \lfloor z / 8 \rfloor $$
$$ lx = x \bmod 8, \quad ly = y \bmod 8, \quad lz = z \bmod 8 $$
The local linear index within the chunk is calculated as:
$$ localIndex = lx + 8 \cdot ly + 64 \cdot lz $$

**Algorithm Steps:**

1.  **Insertion/Construction:**
    *   For each active voxel $(x, y, z)$, calculate chunk coordinates $(cx, cy, cz)$ and local index $localIndex$ [S1, unofficial].
    *   Set the corresponding bit in the chunk's `bitMask` using `bitMaskIndex = localIndex >> 5` and bit offset `localIndex & 31` [S1, unofficial].
    *   Update `partialCounts` if the new voxel affects the cumulative counts at the 1/4, 1/2, or 3/4 thresholds [S1, unofficial].
    *   Append the voxel's value to the end of the Linear Voxel Buffer and store the current buffer length as `voxelIndex` in the `Chunk` handle [S1, unofficial].

2.  **Lookup (Global Coordinate to Linear Index):**
    *   Given $(x, y, z)$, calculate chunk coordinates $(cx, cy, cz)$ and local index $localIndex$ [S1, unofficial].
    *   Retrieve the `Chunk` for $(cx, cy, cz)$ and check if the bit at $localIndex$ is set in `bitMask` [S1, unofficial].
    *   If set, calculate the number of active voxels preceding this one within the chunk to determine the offset within the chunk's segment of the linear buffer [S1, unofficial].
    *   The final linear index is: `map[map_index].voxel_index + vox_num`, where `vox_num` is the count of active bits in the chunk with index less than $localIndex$ [S1, unofficial].

    **Calculating `vox_num` (Count of active bits < localIndex):**
    ```python
    def get_voxel_index(map_index, chunk_pos, local_index, bit_mask, partial_counts, map):
        bit_mask_index = local_index >> 5
        # Initialize vox_num using partialCounts if bitMaskIndex > 3
        vox_num = partial_counts[bit_mask_index - 4] if bit_mask_index > 3 else 0
        # Loop from bitMaskIndex & ~3 to bitMaskIndex
        for i in range(bit_mask_index & ~3, bit_mask_index + 1):
            if i < bit_mask_index:
                vox_num += bit_mask[i].bit_count()
            else:
                # Mask out bits at and after the target voxel
                mask = (1 << (local_index & 31)) - 1
                vox_num += (bit_mask[i] & mask).bit_count()
        return map[map_index].voxel_index + vox_num
    ```

3.  **Reverse Lookup (Linear Index to Global Coordinate):**
    *   Given a linear index in the voxel buffer, find the chunk and local position [S1, unofficial].
    *   Calculate `vox_num` = target index - `chunk.voxel_index` [S1, unofficial].
    *   Determine the chunk position from `vox_num` using `partialCounts` and bit scanning [S1, unofficial].
    *   Convert local position to global coordinates [S1, unofficial].

    **Calculating Chunk Position from `vox_num`:**
    ```python
    def get_chunk_pos(chunk, vox_num):
        count = 0
        pos = 0
        start_index = 0
        # Loop i from 0 to 2
        for i in range(3):
            if chunk.partial_counts[i] < vox_num:
                count = chunk.partial_counts[i]
                pos += 128
                start_index += 4
            else:
                break
        # Adjust vox_num to be relative to the found quarter [G]
        vox_num -= count
        # Loop i from startIndex to 15
        for i in range(start_index, 16):
            if count == vox_num:
                break
            bit_count = chunk.bit_mask[i].bit_count()
            if count + bit_count >= vox_num:
                # Step bit-by-bit
                bit_num = 0
                while count < vox_num:
                    count += (chunk.bit_mask[i] >> bit_num) & 1
                    bit_num += 1
                    pos += 1
            else:
                count += bit_count
                pos += 32
        pos -= 1
        if count < vox_num:
            return (-1, -1, -1)
        return (pos % 8, (pos // 8) % 8, pos // 64)
    ```

**Parameters:**
*   Chunk size: $8 \times 8 \times 8$ voxels [S1, unofficial].
*   Bitmask size: 16 unsigned integers (64 bytes) to cover 512 bits [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Total Internal Reflection:** In refraction calculations using this structure, if the ray direction becomes zero (`rayDir == vec3(0.0)`), it indicates an infinite loop or stagnation [S1, unofficial]. The implementation must check for this and revert to the previous ray direction [S1, unofficial].
*   **Precision:** Bit manipulation must handle 32-bit integer widths correctly to avoid off-by-one errors in `bit_count` and bit shifting [G].
*   **Empty Chunks:** Chunks with no active voxels should be skipped or marked invalid to save memory and processing time [G].

## Subtopics

### [GPU Accelerated Sparse Grid Construction](9812-gpu-accelerated-sparse-grid-construction.md)
This method constructs the **IndexGrid** acceleration structure on the GPU from a set of signed voxel coordinates, enabling the handling of large-scale inputs with a competitive memory footprint. Unlike standard NanoVDB which assumes a fixed topology, this algorithm supports dynamic sparsity patterns, such as those required for Level-of-Detail (LOD) hierarchies. It builds on [Sparse Voxel Chunk Indexing](8606-sparse-voxel-chunk-indexing.md) and implements the core construction logic for the [IndexGrid](9819-indexgrid.md) data structure.

### [IndexGrid](9819-indexgrid.md)
IndexGrid is a sparse data structure derived from NanoVDB that separates topology (sparsity pattern) from values (features) to aggressively accelerate stencil-centric operations like convolution while serving as an effective acceleration structure for ray marching. Unlike standard VDB implementations where data and topology are mixed, IndexGrid stores an integer index into an auxiliary linear storage ("sidecar") for each active voxel, allowing a single topology grid to be reused with multiple data types and reducing memory footprint by excluding inactive background values from leaf nodes. It sets itself apart from hash-table-based sparse grids by preserving spatial coherence for efficient sampling and ray tracing, and from block-hash allocators (like nvblox) by allocating exactly the observed active voxels rather than fixed blocks, avoiding fixed per-block overhead.

### [Multi-Grid Voxel Space Management](21933-multi-grid-voxel-space-management.md)
Multi-Grid Voxel Space Management is a data structure that manages a large voxel world by partitioning it into fixed-size sub-grids (VoxelGrid) indexed by a 3D integer coordinate (Vector3i). It provides lookup, insertion, and removal of grids, and maps global voxel coordinates to the correct sub-grid and local voxel index.

### Slice-Based Binary Shell (SBS) Conversion
**Definition:** Converts a dense 3D volume into a sparse Slice-Based Binary Shell structure containing only non-empty voxels, organized by slice with cumulative offsets for fast GPU traversal [S2, unofficial].

**Steps:**
1.  Initialize `current_offset = 0` and iterate over each z-slice [S2, unofficial].
2.  For each slice, find non-empty voxel coordinates where `slice_data > 0` [S2, unofficial].
3.  Stack 2D indices into `[y, x]` format and append to `index_array` [S2, unofficial].
4.  Extract corresponding voxel values and append to `attribute_list` [S2, unofficial].
5.  Update `slice_offsets[z] = current_offset` and increment `current_offset += len(indices)` [S2, unofficial].
6.  Convert lists to numpy arrays: `index_array` to int32, `attribute_list` to uint8 [S2, unofficial].

**Layout:**
Dictionary `sbs_data` with three fields: `index_array` (N×2 int32, stores [y, x] coordinates), `attribute_list` (N uint8, stores voxel values), `slice_offsets` (Z int32, stores cumulative start index per z-slice) [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Efficient for sparse data with high occupancy within active regions [G]. Less efficient for extremely sparse data where the overhead of chunk metadata dominates [G].
*   **Strengths:** Fast random access, spatial coherence, low memory overhead for sparse data [G].
*   **Limitations:** Fixed chunk size may lead to fragmentation or wasted space if sparsity patterns are irregular [G]. Bit manipulation can be complex to implement correctly [G].

## Background
Sparse Voxel Chunk Indexing is a technique used in modern volume rendering and sparse voxel octree (SVO) implementations to manage large-scale 3D data efficiently [S1, unofficial]. It is a foundational component in structures like NanoVDB and IndexGrid, which aim to optimize memory usage and access patterns for volumetric data in graphics and scientific visualization [S1, unofficial]. The method leverages the efficiency of bitmasks for occupancy testing and cumulative counts for fast indexing, balancing the trade-off between memory overhead and access speed [S1, unofficial].

## Sources
[S1] frozein/DoonEngine, https://github.com/frozein/DoonEngine, fetched 2026-10-26 (unofficial)
[S2] GitHub - priscilla100/medical_volume_renderer, https://github.com/priscilla100/medical_volume_renderer/, fetched 2026-10-29 (unofficial)
