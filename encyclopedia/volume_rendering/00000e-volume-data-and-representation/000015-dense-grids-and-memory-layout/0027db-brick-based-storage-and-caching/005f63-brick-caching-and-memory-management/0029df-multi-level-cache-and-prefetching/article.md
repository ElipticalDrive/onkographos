# Multi-Level Cache and Prefetching

Also called: HTTP Range Request Caching, Luxar Viewer Cache Architecture

## Overview
Multi-Level Cache and Prefetching is a memory management strategy for dense volume data that utilizes a hierarchical cache structure combined with proactive data loading to hide high-latency remote fetches [S1, unofficial]. It distinguishes itself from sibling methods like [Brick Caching with LRU Replacement](879-brick-caching-with-lru-replacement.md) by explicitly separating compressed and decompressed storage tiers and integrating an idle-time prefetcher to warm adjacent slices during user interaction, rather than relying solely on reactive replacement policies [S1, unofficial].

## How it works
The method manages data access through a four-level cache hierarchy and two prefetching mechanisms: an immediate prefetcher triggered after an on-disk hit or a remote fetch, and an idle-time prefetcher triggered during user inactivity [S1, unofficial].

**Inputs and Outputs**
*   **Input:** Volume data stored in Zarr archives, accessed via HTTP range requests [S1, unofficial].
*   **Output:** Decoded voxel/splat data ready for rendering, with minimal latency during orbit or slider playback [S1, unofficial].

**Data Structures and Layout**
The cache consists of four levels, ordered from persistent storage to active rendering memory [S1, unofficial]:
1.  **L2 (Browser OPFS):** Origin Private File System storage. Fixed size of 2 GB. Survives browser restarts. Stores compressed chunks [S1, unofficial].
2.  **L1 (Compressed In-Memory):** Stores compressed chunks in RAM. Ceiling of 100 MB [S1, unofficial].
3.  **L0 (Decompressed In-Memory):** Stores decompressed chunks in RAM. Ceiling of 200 MB [S1, unofficial].
4.  **S-cache (Slice Ladder):** Stores fully decoded slice ladders. Allows revisited slices to skip the chunk path. Default size 128 MB, grows up to 2 GB [S1, unofficial].

The three in-memory tiers (L0, L1, S-cache) are heap-aware [S1, unofficial]. When system memory is tight, L0 and L1 shrink from their configured ceilings [S1, unofficial]. The S-cache grows with available heap space [S1, unofficial].

**Numbered Steps**
1.  **Fetch Request:** The renderer requests a data chunk [S1, unofficial].
2.  **L0 Check:** Check if the decompressed chunk exists in L0. If yes, return it [S1, unofficial].
3.  **L1 Check:** Check if the compressed chunk exists in L1. If yes, decompress it (using WebAssembly codecs) and store in L0. Return the decompressed data [S1, unofficial].
4.  **L2 Check:** Check if the compressed chunk exists in L2 (OPFS). If yes, load into L1, then decompress to L0. Return the decompressed data [S1, unofficial].
5.  **Remote Fetch:** If not found in L2, issue an HTTP range request to fetch the chunk. Load into L1, decompress to L0. Return the decompressed data [S1, unofficial].
6.  **Immediate Prefetch:** After an on-disk hit or a remote fetch, request the chunk on either side in the data ordering [S1, unofficial].
7.  **Idle Prefetch:** During user orbit or slider playback, detect idle time. Warm the adjacent slice to hide remote-fetch latency (order of 100 ms) [S1, unofficial].

**Parameters**
*   **L2 Size:** 2 GB (fixed) [S1, unofficial].
*   **L1 Ceiling:** 100 MB [S1, unofficial].
*   **L0 Ceiling:** 200 MB [S1, unofficial].
*   **S-cache Default:** 128 MB [S1, unofficial].
*   **S-cache Max:** 2 GB [S1, unofficial].
*   **Remote Fetch Latency:** Order of 100 ms [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class MultiLevelCache:
    def __init__(self):
        # L2: Browser OPFS, fixed 2 GB, stores compressed chunks [S1, unofficial]
        self.l2_opfs = {}
        # L1: Compressed in-memory, 100 MB ceiling [S1, unofficial]
        self.l1_compressed = {}
        # L0: Decompressed in-memory, 200 MB ceiling [S1, unofficial]
        self.l0_decompressed = {}
        # S-cache: Fully decoded slice ladders, 128 MB default up to 2 GB [S1, unofficial]
        self.s_cache_slice_ladders = {}

    def get_chunk(self, chunk_id):
        # Step 2: L0 Check
        if chunk_id in self.l0_decompressed:
            return self.l0_decompressed[chunk_id]
        # Step 3: L1 Check
        if chunk_id in self.l1_compressed:
            decompressed = decompress_wasm(self.l1_compressed[chunk_id])
            self.l0_decompressed[chunk_id] = decompressed
            return decompressed
        # Step 4: L2 Check
        if chunk_id in self.l2_opfs:
            compressed = self.l2_opfs[chunk_id]
            self.l1_compressed[chunk_id] = compressed
            decompressed = decompress_wasm(compressed)
            self.l0_decompressed[chunk_id] = decompressed
            return decompressed
        # Step 5: Remote Fetch
        compressed = fetch_http_range(chunk_id)
        self.l1_compressed[chunk_id] = compressed
        decompressed = decompress_wasm(compressed)
        self.l0_decompressed[chunk_id] = decompressed
        # Step 6: Immediate Prefetch
        request_adjacent_chunks(chunk_id)
        return decompressed

    def on_user_idle(self):
        # Step 7: Idle Prefetch
        warm_adjacent_slice()

def decompress_wasm(compressed_data):
    # Uses Zarr client's WebAssembly codec (Blosc/zstd) [S1, unofficial]
    # Apply byte shuffle for multi-byte integers, no shuffle for single-byte/floats [S1, unofficial]
    return decompress(compressed_data)

def fetch_http_range(chunk_id):
    # Issues HTTP range request to Zarr archive [S1, unofficial]
    return download_from_url(chunk_id)

def request_adjacent_chunks(chunk_id):
    # Requests the chunk on either side in the data ordering [S1, unofficial]
    # Implementation details not given in sources.
    pass

def warm_adjacent_slice():
    # Warms the adjacent slice to hide remote-fetch latency [S1, unofficial]
    # Implementation details not given in sources.
    pass

def decompress(compressed_data):
    # Standard decompression routine
    return compressed_data

def download_from_url(chunk_id):
    # Standard network I/O routine
    return b""
```

**Edge Cases and Pitfalls**
*   **Heap Tightness:** L0 and L1 must dynamically shrink when memory pressure increases [S1, unofficial].
*   **Latency Hiding:** The idle prefetcher is critical because remote fetch latency is ~100 ms, which is perceptible during interaction [S1, unofficial].

## Subtopics

### [VxlSlabColumn Priority Cache](4742-vxlslabcolumn-priority-cache.md)
The VxlSlabColumn Priority Cache is a memory management mechanism for voxel volume data that loads and recompiles slab columns based on priority levels to ensure spatial neighbors are available for surface operations. It differs from sibling caches like the Rolling 3-Row Slab Cache by explicitly managing dirty/clean states via a priority enum (`Edit`, `Neighbor`, `Support`) and triggering recompilation only when necessary, rather than relying solely on spatial sliding windows.

### [Rolling 3-Row Slab Cache](4747-rolling-3-row-slab-cache.md)
The Rolling 3-Row Slab Cache is a memory structure that stores voxel column data across a rolling window of three Y-rows to support incremental updates and neighbor-dependent recompilation in dense voxel grids. It sets itself apart from sibling caches like the [VxlSlabColumn Priority Cache](4742-vxlslabcolumn-priority-cache.md) by maintaining a fixed-size sliding window of Y-indices rather than priority-based or full-grid storage, optimizing for locality during column-wise edits. It builds on the principles of [Multi-Level Cache and Prefetching](4631-multi-level-cache-and-prefetching.md) by restricting active memory to a narrow spatial band.

### [Dataset Prefetching](14225-dataset-prefetching.md)
Dataset Prefetching runs a background thread to prefetch batches into a queue for asynchronous data loading. It decouples data retrieval from the rendering loop, differing from sibling methods that focus on spatial caching hierarchies (e.g., [VxlSlabColumn Priority Cache](4742-vxlslabcolumn-priority-cache.md) or [Rolling 3-Row Slab Cache](4747-rolling-3-row-slab-cache.md)) by focusing on temporal overlap of I/O and computation.

### Page Table and Cache Management
Management of the multi-resolution page directory, page table cache, and block cache using LRU/MRU schemes, where updates are initiated by cache misses reported by the ray-caster [S2]. On a cache miss, the CPU first checks if the required block is resident in the CPU block cache (a larger version in CPU memory of the GPU block cache) [S2]. If the block is in the CPU block cache, it is downloaded into the GPU block cache, and the page directory and page table cache are updated accordingly [S2]. If the block is not in the CPU block cache, a request for the 3D volume data block is issued asynchronously to the volume data construction stage [S2]. The download of block data and page table updates are deferred until the constructed block arrives [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** L2 is fixed at 2 GB; L1 has a 100 MB ceiling; L0 has a 200 MB ceiling; S-cache defaults to 128 MB and grows up to 2 GB [S1, unofficial].
*   **Performance:** Hides remote-fetch latency during user orbit or slider playback by warming adjacent slices [S1, unofficial].
*   **Strengths:** Effective for web-based visualization where data is large and network latency is significant. Supports multi-dimensional data via sliders [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to Use:** Interactive web visualization of large, multi-dimensional scientific data [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
The method originates from the Luxar viewer, designed for scalable interactive web visualization of multidimensional scientific data [S1, unofficial]. It addresses the challenge of loading large volumes over HTTP with range requests while maintaining interactivity [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
[S2] PDF Interactive Volume Exploration of Petascale Microscopy Data Streams ..., https://vccvisualization.org/publications/2012_hadwiger_petascale.pdf, fetched 2026-10-28
