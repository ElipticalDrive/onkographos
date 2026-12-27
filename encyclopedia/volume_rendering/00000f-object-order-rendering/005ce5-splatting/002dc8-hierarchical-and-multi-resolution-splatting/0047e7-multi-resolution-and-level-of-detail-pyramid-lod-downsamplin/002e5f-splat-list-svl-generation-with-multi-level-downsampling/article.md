# Splat List (SVL) Generation with Multi-Level Downsampling

Also called: LOD Splatting, Sparse Voxel List

## Overview
This method generates a Sparse Voxel List (SVL) of splat geometry across multiple levels of detail (LOD) by iteratively downsampling a voxel occupancy mask and extracting representative splat primitives for each level [S1, unofficial]. It differs from standard single-resolution splatting by maintaining a hierarchy of geometric approximations, allowing the renderer to select the appropriate LOD based on distance or error metrics defined in the parent [Multi-Resolution and Level of Detail](12128-multi-resolution-and-level-of-detail-pyramid-lod-downsamplin.md) [G].

## How it works
**Inputs:** A voxel chunk containing an occupancy mask (stored as `Voxel*`, where `Voxel` is `uint8_t`) and metadata defining the chunk's spatial bounds and size [S1, unofficial].
**Outputs:** A contiguous SVL buffer (`uint16_t*`) containing geometry items for all LOD levels, and a `GeometrySVL` structure describing the buffer's layout [S1, unofficial].

**Data Structures:**
The implementation relies on specific structures to manage chunk state and geometry [S1, unofficial]:
1.  `struct ChunkMD`: Represents a single voxel chunk. Key fields include:
    *   `voxels`: Pointer to uncompressed voxel data (`Voxel*`).
    *   `rle`: Pointer to RLE-compressed voxel data (`Voxel*`).
    *   `count`: Number of voxels in the chunk (`uint32_t`).
    *   `svl`: Pointer to the generated SVL buffer (`uint16_t*`).
    *   `svl_items[MAX_LOD_LEVEL]`: Array of item counts per LOD level (`uint32_t`).
    *   `svl_items_total`: Total number of SVL items (`uint32_t`).
    *   `svl_dirty`, `mesh_dirty`, `no_geometry`: Flags indicating state changes [S1, unofficial].
    *   `mutex_write`, `mutex_svl`: Mutexes for thread synchronization [S1, unofficial].
    *   `last_access`, `last_meshing`: Timestamps for access and meshing intervals [S1, unofficial].
2.  `struct GeometrySVL`: Describes the SVL buffer layout. Fields:
    *   `lod`: Level of detail index (`uint8_t`).
    *   `vao`: Vertex Array Object ID (`uint32_t`).
    *   `vbo`: Vertex Buffer Object ID (`uint32_t`).
    *   `vbo_items`: Number of items in the buffer (`uint32_t`).
3.  `struct ChunkSet`: Manages the collection of chunks. Contains `gsvl[MAX_LOD_LEVEL]` (array of `GeometrySVL*`), `gmesh` (`GeometryMesh*`), `chunks` (array of `ChunkMD*`), `null_chunk` (`ChunkMD*`), and shadow map metadata [S1, unofficial].

**Parameters:**
*   `MAX_LOD_LEVEL`: Constant defining the number of splat LOD levels. Set to 5 [S1, unofficial].
*   `Voxel`: Type alias for `uint8_t`, representing voxel data or IDs [S1, unofficial].
*   Coordinate/Iterator types: Chunk/voxel locations use `uint16_t`, worldspace vectors use `uint32_t`, iterators use `uint32_t` [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Generate the initial voxel occupancy mask for the chunk using `chunk_make_mask` [S1, unofficial].
2.  **Multi-Level Extraction & Downsampling:** Iterate through LOD levels `i` from 0 to `MAX_LOD_LEVEL - 1`. After extracting splats for level `i`, downsample the current mask into a work buffer for level `i+1` using `chunk_mask_downsample`, unless `i` is the final LOD level [S1, unofficial].
3.  **Accumulation:** Accumulate the geometry item counts across all LOD levels into a running total (`geom_items`) [S1, unofficial].
4.  **SVL Buffer Construction:** Allocate a contiguous SVL buffer of size `geom_items * sizeof(uint16_t)` and copy the accumulated geometry data from the mesher buffer into it [S1, unofficial].
5.  **Empty Chunk Handling:** If `geom_items` is zero, free any existing SVL buffer, zero out `c->svl_items`, set `c->svl_items_total` to 0, set `c->no_geometry` to 1, and mark `c->svl_dirty` to 1 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
MAX_LOD_LEVEL = 5
Voxel = uint8_t

def generate_svl(set, c, omp_id, buf_id):
    # Skip if previous geometry upload is incomplete [S1, unofficial]
    if c.svl_dirty or c.mesh_dirty:
        return

    # Ensure voxel data is available [S1, unofficial]
    if c.rle is not None:
        c.voxels = rle_decompress(c.rle)
        c.rle = None
    if c.voxels is None:
        # Null chunk initialization [G]
        c.voxels = mem_alloc(c.count * sizeof(Voxel))
        memcpy(c.voxels, set.null_chunk.voxels, c.count * sizeof(Voxel))

    # Initialize thread-local buffers and counters [S1, unofficial]
    geom_buffer = mesher[omp_id].geom[buf_id]
    mask_buffer = mesher[omp_id].mask[buf_id]
    work_buffer = mesher[omp_id].work[buf_id]
    geom_items = 0
    level_counts = [0] * MAX_LOD_LEVEL

    # Step 1: Generate initial voxel occupancy mask [S1, unofficial]
    # Sources do not specify the internal implementation of chunk_make_mask [G]
    chunk_make_mask(c, mask_buffer)

    # Step 2 & 3: Multi-Level Extraction & Downsampling [S1, unofficial]
    for i in range(MAX_LOD_LEVEL):
        # Extract splats for current level [G]
        count = extract_splats_for_level(mask_buffer, geom_buffer, level=i)
        geom_items += count
        level_counts[i] = count

        # Downsample mask for next level if not final [S1, unofficial]
        if i < MAX_LOD_LEVEL - 1:
            # Sources do not specify the internal implementation of chunk_mask_downsample [G]
            downsample_mask(mask_buffer, work_buffer)
            # Swap buffers so work_buffer becomes mask for next iteration
            mask_buffer, work_buffer = work_buffer, mask_buffer

    # Record per-level counts and total [S1, unofficial]
    for i in range(MAX_LOD_LEVEL):
        c.svl_items[i] = level_counts[i]
    c.svl_items_total = geom_items

    # Step 5: Empty Chunk Handling [S1, unofficial]
    if geom_items == 0:
        if c.svl is not None:
            mem_free(c.svl)
        c.svl = None
        c.no_geometry = 1
        c.svl_dirty = 1
        return

    # Step 4: SVL Buffer Construction [S1, unofficial]
    c.svl = mem_alloc(geom_items * sizeof(uint16_t))
    memcpy(c.svl, geom_buffer, geom_items * sizeof(uint16_t))
```

**Edge Cases and Pitfalls:**
*   **Empty Chunks:** If a chunk contains no occupied voxels, `geom_items` will be zero. The algorithm handles this by freeing the SVL buffer and setting `no_geometry` to 1 to prevent rendering artifacts [S1, unofficial].
*   **Thread Safety:** The meshing process uses mutexes (`mutex_write`) to protect chunk state during compression and access [S1, unofficial]. Concurrent reads may bypass locks in certain code paths [S1, unofficial].
*   **Buffer Management:** The number of parallel buffers (`MESHER_THREAD_BUFFERS`) must be sufficient to prevent thread starvation. If all buffers are busy, the thread skips the chunk [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] kosshi-net/voxplat, https://github.com/kosshi-net/voxplat, fetched 2026-10-27 (unofficial)
