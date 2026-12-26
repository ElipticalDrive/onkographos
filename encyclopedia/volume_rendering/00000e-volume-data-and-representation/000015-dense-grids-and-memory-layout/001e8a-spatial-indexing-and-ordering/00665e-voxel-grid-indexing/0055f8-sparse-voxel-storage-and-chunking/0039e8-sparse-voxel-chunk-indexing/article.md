# Sparse Voxel Chunk Indexing

Also called: Bitmask Chunk Indexing, Chunk-based Voxel Indexing

## Overview
Sparse Voxel Chunk Indexing partitions a 3D voxel grid into fixed-size blocks to store and query sparse volumetric data [S1, unofficial]. It solves the memory overhead of dense grids by using a flat array of chunk descriptors, each containing a bitmask for occupancy tracking and cumulative counts for fast local indexing [S1, unofficial].

## How it works
**Inputs:** Active voxel coordinates $(x, y, z)$ and associated attributes [S1, unofficial].
**Outputs:** A linear buffer of chunks, a linear buffer of voxel attributes, and a mapping structure to locate voxels [S1, unofficial].

**Data Structures:**
1. **Chunk:** A struct representing an $8 \times 8 \times 8$ block of space [S1, unofficial].
   - `bitMask[16]`: An array of 16 unsigned integers (64 bytes total), representing the $8 \times 8 \times 8$ voxel grid (512 bits) [S1, unofficial]. Each bit corresponds to a voxel in the chunk [S1, unofficial]. Bit $k$ is set if the voxel at local index $k$ is active [S1, unofficial]. The mapping from local 3D coordinate $(lx, ly, lz)$ to bit index $k$ is:
     $$ k = (lz \cdot 8 + ly) \cdot 8 + lx $$
     where $lx, ly, lz \in [0, 7]$ [S1, unofficial].
   - `partialCounts[3]`: An array of 3 cumulative voxel counts storing the number of active voxels in the first 1/4, 1/2, and 3/4 of the chunk's linear bit order [S1, unofficial].
   - `voxelIndex`: An integer offset into the global linear voxel attribute buffer, indicating where the data for the first active voxel in this chunk is stored [S1, unofficial].
2. **Voxel Buffer:** A contiguous linear array storing the actual data for all active voxels, ordered by their appearance in the chunk bitmasks [S1, unofficial].
3. **Chunk Array:** A linear array of `Chunk` structs, indexed by chunk ID [S1, unofficial].

**Coordinate Mapping:**
Global integer coordinates $(x, y, z)$ are mapped to chunk coordinates $(cx, cy, cz)$ and local offsets:
$$ cx = \lfloor x / 8 \rfloor, \quad cy = \lfloor y / 8 \rfloor, \quad cz = \lfloor z / 8 \rfloor $$
$$ lx = x \bmod 8, \quad ly = y \bmod 8, \quad lz = z \bmod 8 $$
The local linear index within the chunk is:
$$ localIndex = (lz \cdot 8 + ly) \cdot 8 + lx $$

**Algorithm: Lookup Voxel Index from Global Coordinates** [S1, unofficial]
To find the index in the linear voxel buffer for a global coordinate $(x, y, z)$:
1. Calculate chunk coordinates $(cx, cy, cz)$ and map to `ChunkIndex` [S1, unofficial].
2. Calculate `localIndex` from $(lx, ly, lz)$ [S1, unofficial].
3. Determine `bitMaskIndex = localIndex >> 5` [S1, unofficial].
4. Initialize `voxNum = 0`. If `bitMaskIndex > 3`, add `partialCounts[3]` to `voxNum` [S1, unofficial].
5. Loop `i` from `bitMaskIndex & ~3` to `bitMaskIndex`:
   - If `i == bitMaskIndex`, compute `target_mask = (1 << (localIndex & 31)) - 1` [S1, unofficial].
   - `voxNum += bitCount(chunk.bitMask[i] & target_mask)` [S1, unofficial].
   - Else, `voxNum += bitCount(chunk.bitMask[i])` [S1, unofficial].
6. Return `chunk.voxelIndex + voxNum` as the index into the Voxel Buffer [S1, unofficial].

**Algorithm: Reverse Lookup (Voxel Index to Global Coordinates)** [S1, unofficial]
To find the global coordinates $(x, y, z)$ from a linear voxel buffer index `voxelIdx`:
1. Determine the chunk containing `voxelIdx` and calculate relative index `voxNum = voxelIdx - chunk.voxelIndex` [S1, unofficial].
2. Initialize `count = 0`, `pos = 0`, `startIndex = 0` [S1, unofficial].
3. Loop `i` from 0 to 2:
   - If `chunk.partialCounts[i] < voxNum`:
     - `count = chunk.partialCounts[i]`
     - `pos += 128`
     - `startIndex += 4`
     - `voxNum -= count` [S1, unofficial]
   - Else: break
4. Loop `i` from `startIndex` to 15:
   - If `count == voxNum`: break
   - `bc = bitCount(chunk.bitMask[i])`
   - If `count + bc >= voxNum`:
     - Loop `bitNum` from 0:
       - `count += (chunk.bitMask[i] >> bitNum) & 1` [S1, unofficial]
       - `pos += 1`
       - `bitNum += 1`
       - If `count == voxNum`: break
   - Else:
     - `count += bc`
     - `pos += 32`
5. `pos -= 1` [S1, unofficial].
6. If `count < voxNum`: return `(-1, -1, -1)` [S1, unofficial].
7. Else: return `ivec3(pos % 8, (pos / 8) % 8, pos / 64)` [S1, unofficial].

**Parameters:**
- Chunk size: $8 \times 8 \times 8$ voxels [S1, unofficial].
- Bitmask type: 16 unsigned integers (64 bits each) to cover 512 bits [S1, unofficial].

**Edge Cases and Pitfalls:**
- Total internal reflection in refraction can cause infinite loops. Handled by checking if `rayDir == vec3(0.0)` after refraction calculation; if so, revert to `oldRayDir` [S1, unofficial].
- Precision: Bitwise operations require careful handling of signed vs unsigned integers to avoid undefined behavior in shifts [G].
- Empty chunks: Chunks with no active voxels should be skipped or marked with a null pointer/flag to save memory and traversal time [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_lookup(chunk, local_index):
    bit_mask_index = local_index >> 5
    vox_num = 0
    if bit_mask_index > 3:
        vox_num = chunk.partial_counts[3]
    start_i = bit_mask_index & ~3
    for i in range(start_i, bit_mask_index + 1):
        if i == bit_mask_index:
            target_mask = (1 << (local_index & 31)) - 1
            vox_num += int.bit_count(chunk.bit_mask[i] & target_mask)
        else:
            vox_num += int.bit_count(chunk.bit_mask[i])
    return chunk.voxel_index + vox_num

def reverse_lookup(chunk, voxel_idx):
    vox_num = voxel_idx - chunk.voxel_index
    count = 0
    pos = 0
    start_index = 0
    for i in range(3):
        if chunk.partial_counts[i] < vox_num:
            count = chunk.partial_counts[i]
            pos += 128
            start_index += 4
            vox_num -= count
        else:
            break
    for i in range(start_index, 16):
        if count == vox_num:
            break
        bc = int.bit_count(chunk.bit_mask[i])
        if count + bc >= vox_num:
            bit_num = 0
            while True:
                count += (chunk.bit_mask[i] >> bit_num) & 1
                pos += 1
                bit_num += 1
                if count == vox_num:
                    break
        else:
            count += bc
            pos += 32
    pos -= 1
    if count < vox_num:
        return (-1, -1, -1)
    return (pos % 8, (pos // 8) % 8, pos // 64)
```

## Subtopics

### [GPU Accelerated Sparse Grid Construction](9812-gpu-accelerated-sparse-grid-construction.md)
This method constructs the **IndexGrid** acceleration structure on the GPU from a set of signed voxel coordinates, enabling the handling of large-scale inputs with a competitive memory footprint. Unlike standard NanoVDB which assumes a fixed topology, this algorithm supports dynamic sparsity patterns, such as those required for Level-of-Detail (LOD) hierarchies. It builds on [Sparse Voxel Chunk Indexing](8606-sparse-voxel-chunk-indexing.md) and implements the core construction logic for the [IndexGrid](9819-indexgrid.md) data structure.

### [IndexGrid](9819-indexgrid.md)
IndexGrid is a sparse data structure derived from NanoVDB that separates topology (sparsity pattern) from values (features) to aggressively accelerate stencil-centric operations like convolution while serving as an effective acceleration structure for ray marching. Unlike standard VDB implementations where data and topology are mixed, IndexGrid stores an integer index into an auxiliary linear storage ("sidecar") for each active voxel, allowing a single topology grid to be reused with multiple data types and reducing memory footprint by excluding inactive background values from leaf nodes. It sets itself apart from hash-table-based sparse grids by preserving spatial coherence for efficient sampling and ray tracing, and from block-hash allocators (like nvblox) by allocating exactly the observed active voxels rather than fixed blocks, avoiding fixed per-block overhead.

### [Multi-Grid Voxel Space Management](21933-multi-grid-voxel-space-management.md)
Multi-Grid Voxel Space Management is a data structure that manages a large voxel world by partitioning it into fixed-size sub-grids (VoxelGrid) indexed by a 3D integer coordinate (Vector3i). It provides lookup, insertion, and removal of grids, and maps global voxel coordinates to the correct sub-grid and local voxel index.

### [OccupancyBitmap (1-bit)](24544-occupancybitmap-1-bit.md)
The 1-bit OccupancyBitmap is a compact spatial indexing structure used in sparse voxel rendering to determine if a specific voxel coordinate contains data. It solves the problem of efficiently skipping empty space during raymarching by providing an $O(1)$ check that avoids fetching the heavier, multi-byte main-atlas texture for empty voxels. It provides direct coordinate addressing with memory costs near sparse hash tables, avoiding hierarchical traversal or indirection.

### Slice-Based Binary Shell (SBS) Conversion
**Definition:** Converts a dense 3D volume into a sparse Slice-Based Binary Shell structure containing only non-empty voxels, organized by slice with cumulative offsets for fast GPU traversal [S2, unofficial].

**Steps:**
1. Initialize `current_offset = 0` and iterate over each z-slice [S2, unofficial].
2. For each slice, find non-empty voxel coordinates where `slice_data > 0` [S2, unofficial].
3. Stack 2D indices into `[y, x]` format and append to `index_array` [S2, unofficial].
4. Extract corresponding voxel values and append to `attribute_list` [S2, unofficial].
5. Update `slice_offsets[z] = current_offset` and increment `current_offset += len(indices)` [S2, unofficial].
6. Convert lists to numpy arrays: `index_array` to int32, `attribute_list` to uint8 [S2, unofficial].

**Layout:**
Dictionary `sbs_data` with three fields: `index_array` (N×2 int32, stores [y, x] coordinates), `attribute_list` (N uint8, stores voxel values), `slice_offsets` (Z int32, stores cumulative start index per z-slice) [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Lookup is $O(1)$ per chunk due to fixed size and bitmask operations [S1, unofficial]. Reverse lookup iterates up to 16 masks [S1, unofficial].
- **Memory Complexity:** Each chunk uses 64 bytes for the bitmask, 12 bytes for partial counts, and 4 bytes for the voxel index offset, totaling 80 bytes per $8^3$ block [S1, unofficial].
- **Performance:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] frozein/DoonEngine, https://github.com/frozein/DoonEngine, fetched 2026-10-26 (unofficial)
[S2] GitHub - priscilla100/medical_volume_renderer, https://github.com/priscilla100/medical_volume_renderer/, fetched 2026-10-29 (unofficial)
