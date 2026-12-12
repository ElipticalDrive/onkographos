# Multi-Level Cache and Prefetching

Also called: HTTP Range Request Caching, Luxar Viewer Cache Architecture

## Overview
Multi-Level Cache and Prefetching is a memory management strategy for dense volume data that organizes cached resources into distinct tiers (compressed, decompressed, and fully decoded) to minimize remote fetch latency and disk I/O overhead [S1, unofficial]. It distinguishes itself from sibling methods like [Brick Caching with LRU Replacement](879-brick-caching-with-lru-replacement.md) by explicitly separating storage formats (compressed vs. decompressed) and managing heap-aware dynamic resizing, while differing from [Raymarching with LOD-based Brick Caching](5776-raymarching-with-lod-based-brick-caching.md) by focusing on data loading efficiency rather than geometric simplification [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of volume data chunks (e.g., Zarr archives), user navigation events (orbit, slider playback), and system memory status [S1, unofficial].
*   **Output:** Populated cache tiers (L0, L1, L2, S-cache) and prefetched data ready for rendering [S1, unofficial].

**Data Structures and Layout:**
The method employs a four-level cache hierarchy [S1, unofficial]:
1.  **L2 (Browser OPFS):** Persistent storage in the browser’s Origin Private File System. Fixed size of 2 GB [S1, unofficial].
2.  **L1 (Compressed In-Memory):** In-memory storage for compressed chunks. Ceiling of 100 MB [S1, unofficial].
3.  **L0 (Decompressed In-Memory):** In-memory storage for decompressed chunks. Ceiling of 200 MB [S1, unofficial].
4.  **S-cache (Fully Decoded Slice Ladders):** Stores fully decoded slice data. Default size 128 MB, scalable up to 2 GB [S1, unofficial]. It allows a revisited slice to skip the chunk decoding path entirely [S1, unofficial].

**Heap-Aware Management:**
The three in-memory tiers (L0, L1, S-cache) are heap-aware [S1, unofficial]:
*   L0 and L1 shrink from their configured ceilings when system heap memory is tight [S1, unofficial].
*   S-cache grows with available heap memory from its 128 MB default up to 2 GB [S1, unofficial].

**Numbered Steps:**
1.  **Fetch Request:** When a volume region is requested, the system checks the cache hierarchy [S1, unofficial].
2.  **S-cache Optimization:** If the requested data corresponds to a fully decoded slice ladder present in the S-cache, the chunk decoding path is skipped entirely [S1, unofficial].
3.  **L0 Hit:** If the decompressed chunk exists in L0, it is used for rendering [S1, unofficial].
4.  **L1 Hit:** If the compressed chunk exists in L1, it is decompressed (using Blosc/zstd in WebAssembly) and stored in L0 [S1, unofficial].
5.  **L2 Hit:** If the compressed chunk exists in L2 (OPFS), it is loaded into L1, then decompressed and stored in L0 [S1, unofficial].
6.  **Remote Fetch:** If the data is not in L2, an HTTP range request is issued to fetch the chunk [S1, unofficial].
7.  **Prefetching (On-Disk/Remote Hit):** After an on-disk hit or a remote fetch, a prefetcher requests the chunk on either side in the ordering [S1, unofficial].
8.  **Idle-Time Prefetching:** During user orbit or slider playback, an idle-time prefetcher warms the adjacent slice to hide remote-fetch latency (order of 100 ms) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_volume_data(chunk_id, heap_status, ordering):
    # Check S-cache first for fully decoded slice ladders
    if chunk_id in S_cache:
        return S_cache[chunk_id]

    # Check L0 (Decompressed In-Memory)
    if chunk_id in L0:
        return L0[chunk_id]

    # Check L1 (Compressed In-Memory)
    if chunk_id in L1:
        decompressed_data = decompress_blosc_zstd(L1[chunk_id])
        L0[chunk_id] = decompressed_data
        manage_heap_limits(L0, L1, S_cache, heap_status)
        return decompressed_data

    # Check L2 (Browser OPFS)
    if chunk_id in L2:
        compressed_data = read_opfs_file(chunk_id)
        L1[chunk_id] = compressed_data
        manage_heap_limits(L0, L1, S_cache, heap_status)
        decompressed_data = decompress_blosc_zstd(compressed_data)
        L0[chunk_id] = decompressed_data
        return decompressed_data

    # Remote Fetch
    compressed_data = fetch_http_range(chunk_id)
    L2[chunk_id] = compressed_data
    L1[chunk_id] = compressed_data
    decompressed_data = decompress_blosc_zstd(compressed_data)
    L0[chunk_id] = decompressed_data
    
    # Trigger prefetching
    prefetch_adjacent_chunks(chunk_id, ordering)
    
    return decompressed_data

def manage_heap_limits(L0, L1, S_cache, heap_status):
    # Eviction policy to shrink L0 and L1 from ceilings when heap is tight [S1, unofficial]
    # Grow S-cache with heap from 128 MB default up to 2 GB [S1, unofficial]
    pass  # Implementation details not provided in sources

def prefetch_adjacent_chunks(current_chunk_id, ordering):
    # Request chunk on either side in the ordering [S1, unofficial]
    try:
        idx = ordering.index(current_chunk_id)
        if idx > 0: fetch_http_range(ordering[idx - 1])
        if idx < len(ordering) - 1: fetch_http_range(ordering[idx + 1])
    except ValueError:
        pass

def decompress_blosc_zstd(data):
    """Apply Blosc/zstd level9 decoding policy [S1, unofficial]."""
    return data  # Actual WASM codec call

def read_opfs_file(chunk_id):
    """Read a file from the browser's Origin Private File System [G]."""
    return b""  # Actual OPFS read call

def fetch_http_range(chunk_id):
    """Issue an HTTP range request to fetch the chunk [S1, unofficial]."""
    return b""  # Actual HTTP fetch call
```

**Parameters:**
*   **L2 Size:** 2 GB (Fixed) [S1, unofficial].
*   **L1 Ceiling:** 100 MB [S1, unofficial].
*   **L0 Ceiling:** 200 MB [S1, unofficial].
*   **S-cache Default:** 128 MB [S1, unofficial].
*   **S-cache Max:** 2 GB [S1, unofficial].
*   **Remote Fetch Latency:** Order of 100 ms [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Heap Pressure:** If system heap memory is tight, L0 and L1 must shrink, potentially causing cache misses for previously decompressed data [S1, unofficial][G].
*   **Latency Hiding:** Remote fetch latency is significant (~100 ms) [S1, unofficial]. Idle-time prefetching is critical to hide this latency during user interaction [S1, unofficial].
*   **Data Encoding:** Data is encoded using Zarr archives with semantic encoding (8 semantic types) and a width-aware Blosc-zstd level9 policy [S1, unofficial]. Byte shuffle is used for multi-byte integer codes, and no shuffle for single-byte codes and floating-point arrays [S1, unofficial].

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
*   **Time Complexity:** Cache hits are O(1) [G]. Remote fetches are O(1) but with high constant latency (~100 ms) [S1, unofficial]. Prefetching aims to hide this latency [S1, unofficial].
*   **Memory Complexity:** Total cache size is bounded by L2 (2 GB) + L1 (100 MB) + L0 (200 MB) + S-cache (up to 2 GB) [S1, unofficial]. The in-memory tiers (L0, L1, S-cache) are dynamic based on heap availability [S1, unofficial].
*   **Measured Performance:** The architecture is designed to hide remote-fetch latency (order of 100 ms) during user orbit or slider playback [S1, unofficial].
*   **Strengths:** Efficient use of persistent storage (OPFS), dynamic memory management, and effective latency hiding through prefetching [S1, unofficial].
*   **Limitations:** Complexity of managing multiple cache tiers and heap-aware resizing. Dependency on browser capabilities (OPFS, WebAssembly) [G].
*   **When to Use:** Interactive web-based visualization of large multidimensional scientific data where network latency is a bottleneck [S1, unofficial].
*   **When Not to Use:** Applications with strict memory constraints that cannot accommodate the multi-tier cache overhead, or environments without WebAssembly support [G].

## Background
The Multi-Level Cache and Prefetching method was introduced in the Luxar viewer for Gaussian splatting and scalable interactive web visualization of multidimensional scientific data [S1, unofficial]. It addresses the challenges of loading and rendering large volumes of splat data in a web browser environment, leveraging HTTP range requests and browser-native storage APIs [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
[S2] PDF Interactive Volume Exploration of Petascale Microscopy Data Streams ..., https://vccvisualization.org/publications/2012_hadwiger_petascale.pdf, fetched 2026-10-28
