# Brick Caching with LRU Replacement

Also called: Block Memory Management Unit (MMU) with LRU Eviction, Brick Pool Manager, Dynamic Brick Cache, Volume Block Cache

## Overview
Brick Caching with LRU Replacement manages a fixed-size pool of volume data blocks, mapping brick coordinates to pool indices and evicting least-recently-used blocks when the pool is full [S2, unofficial]. It solves the problem of limited GPU memory capacity and transfer bandwidth by ensuring that the most spatially or temporally relevant bricks remain resident, while less relevant ones are evicted to main memory or disk [S1][S3, unofficial]. It builds on adaptive texture map concepts by maintaining a dynamic low-resolution reference texture that maps volume coordinates to cache offsets [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume dimensions (`dims`), brick dimensions (`brick_size`), memory pool ratio (`_brick_num_ratio`), optional 1D transfer function (`tf1d`) for isovalue filtering [S2, unofficial].
*   **Output:** Pointer to brick data or `nullptr` if out of bounds or empty [S2, unofficial].

**Data Structures:**
The method uses a Block Memory Management Unit (MMU) structure [S2, unofficial]:
1.  `dims`: Vector3i, total volume dimensions.
2.  `brick_dims`: Vector3i, `ceil(dims / brick_size)`.
3.  `brick_size`: Vector3i, voxel dimensions per brick.
4.  `entries`: Array of `Entry` structs, size `brick_dims.x * brick_dims.y * brick_dims.z`. Layout: `{ bool valid; int blk_idx; int entry_idx; }` [S2, unofficial].
5.  `blocks`: Array of `Block` structs, size `blk_nums`. Layout: `{ int entry_idx; }` [S2, unofficial].
6.  `blk_nums`: Integer, pool capacity: `brick_dims.x * brick_dims.y * brick_dims.z * _brick_num_ratio` [S2, unofficial].
7.  `clock_pos`: Integer, LRU eviction pointer [S2, unofficial].
8.  `blk_used`: Integer, current pool usage count [S2, unofficial].
9.  `data`: `uchar*`, contiguous buffer. Size: `blk_nums * (brick_size.x+1) * (brick_size.y+1) * (brick_size.z+1)` [S2, unofficial].
10. `cnt_buf`: `int*`, precomputed count buffer. Size: `brick_dims.x * brick_dims.y * brick_dims.z * 256` [S2, unofficial].
11. `fin`: File handle for brick loading [S2, unofficial].

**Initialization:**
1.  Compute `brick_dims = ceil(dims / brick_size)` [S2, unofficial].
2.  Allocate `entries` array of size `brick_dims.x * brick_dims.y * brick_dims.z` [S2, unofficial].
3.  Compute `blk_nums = brick_dims.x * brick_dims.y * brick_dims.z * _brick_num_ratio` and allocate `blocks` array [S2, unofficial].
4.  Allocate `data` buffer of size `blk_nums * (brick_size.x+1) * (brick_size.y+1) * (brick_size.z+1)` [S2, unofficial].
5.  Load `cnt_buf` from disk [S2, unofficial].
6.  Initialize `clock_pos = 0`, `blk_used = 0`, and all `entries` as invalid [G].

**Algorithm (getBlock):**
To retrieve a brick at coordinates $(x, y, z)$:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_block(x, y, z, tf1d=None):
    # 1. Boundary Check
    if x >= brick_dims.x or y >= brick_dims.y or z >= brick_dims.z:
        return None

    # 2. Empty Brick Check (if tf1d provided)
    if tf1d is not None:
        cnt_base = (x * brick_dims.y * brick_dims.z + y * brick_dims.z + z) * 256
        for idx in range(256):
            if cnt_buf[cnt_base + idx] != 0 and tf1d.sample_simple(idx).w != 0:
                break
        else:
            return None  # idx reached 256, brick is empty for current isovalue

    # 3. Cache Hit Check
    entry_idx = x * brick_dims.y * brick_dims.z + y * brick_dims.z + z
    entry = entries[entry_idx]
    if entry.valid:
        mark_used(entry.blk_idx)  # Update LRU order [G]
        brick_volume = (brick_size.x + 1) * (brick_size.y + 1) * (brick_size.z + 1)
        return data[entry.blk_idx * brick_volume : (entry.blk_idx + 1) * brick_volume]

    # 4. Cache Miss / Eviction
    lock(mutex)
    if blk_used < blk_nums:
        blk_idx = blk_used
        blk_used += 1
    else:
        blk_idx = clock_pos
        clock_pos = (clock_pos + 1) % blk_nums  # Wrap to prevent OOB [G]
        old_entry_idx = blocks[blk_idx].entry_idx
        entries[old_entry_idx].valid = False

    # Load block data from fin into allocated slot [G]
    load_block_from_file(blk_idx, x, y, z)

    entries[entry_idx].valid = True
    entries[entry_idx].blk_idx = blk_idx
    blocks[blk_idx].entry_idx = entry_idx
    unlock(mutex)
    return data[blk_idx * brick_volume : (blk_idx + 1) * brick_volume]
```

**Parameters:**
*   `_brick_num_ratio`: Fraction of total bricks to keep in memory (e.g., 0.5) [S2, unofficial].
*   `brick_size`: Dimensions of each brick in voxels. Bricks are stored as $(n+1)^3$ for $n^3$ resolution to include neighbor samples for filtering; overhead is inversely proportional to brick size [S1].
*   GPU Resolution Limit: Example 512^3 on NVIDIA GeForce 6 [S1].
*   Memory Limit: Example 256MB [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Empty brick check depends on `cnt_buf` and `tf1d`. If `tf1d` is absent, the optimization is skipped [S2, unofficial].
*   **Boundaries:** Coordinates exceeding `brick_dims` must return `nullptr` to prevent out-of-bounds access [S2, unofficial].
*   **LRU Pointer Wrap:** `clock_pos` must wrap modulo `blk_nums` to avoid out-of-bounds access during eviction [G].

## Subtopics

### [Block-based Ray Cache](2260-block-based-ray-cache.md)
The Block-based Ray Cache is a memory management technique for volume rendering that reduces reconstruction overhead by caching reconstructed voxel blocks in memory for reuse by adjacent rays. It solves the problem of redundant computation in high-resolution volume rendering where data exceeds physical memory, by maintaining a sequence of blocks along completed rays and retrieving them for subsequent ray traces. It uses a sorted auxiliary list structure to ensure cache hits for spatially coherent rays.

### [LRU Cache Eviction with Residency Update](3115-lru-cache-eviction-with-residency-update.md)
This method couples LRU brick cache eviction with hierarchical residency octree updates. When the cache lacks a free slot, it evicts the least recently accessed brick and resets bitmask entries in affected leaf and non-leaf nodes to reflect the loss of resident data. It differs from standard LRU caches by synchronizing cache state with octree metadata after each eviction.

### [Brick Cache Implementation](3222-brick-cache-implementation.md)
The Brick Cache is a single-channel 3D texture cache that stores bricks from a multi-resolution multi-volume hierarchy. It is agnostic to the number of data channels in the underlying dataset. It differs from general-purpose CPU caches by being implemented as a GPU-resident texture managed via LRU replacement using WebGPU compute passes.

### [GPU-Steered LRU Cache Management](3654-gpu-steered-lru-cache-management.md)
This method unifies the rendering and visibility update phases by having the GPU steer data loading for both the brick pool and the node pool using an LRU (Least Recently Used) scheme. It solves the problem of CPU overhead and latency associated with separate visibility passes and occlusion queries by exploiting spatial and temporal coherence to determine which nodes and bricks are needed. Unlike sibling methods that may rely on CPU-driven tree traversal or separate occlusion queries, this approach allows the GPU to output supplementary usage information during ray termination, effectively treating volume data as a rendering primitive.

### [LRU Cache Management for Voxel Bricks](4571-lru-cache-management-for-voxel-bricks.md)
LRU Cache Management for Voxel Bricks is a memory management strategy that prioritizes the reuse of voxel brick data that has not been accessed for the longest time, optimizing memory reuse while retaining useful data in the cache. It solves the problem of limited GPU memory capacity and transfer bandwidth by ensuring that the most spatially or temporally relevant bricks remain resident, while less relevant ones are evicted to main memory or disk. Unlike sibling methods that may use residency updates or GPU-steered logic, this specific implementation often relies on CPU-side management or specific GPU buffer synchronization to track access recency, distinguishing it by its reliance on explicit timestamping and buffer rearrangement rather than implicit hardware caching.

### [CPU Cache with Write-Back](10163-cpu-cache-with-write-back.md)
CPU DRAM serves as a warm cache between SSD storage and GPU VRAM, maintaining an LRU cache over volume blocks with per-block dirty bits. It decouples GPU residency from SSD write latency by staging evicted blocks in CPU memory before persisting them, turning frequent small updates into batched sequential appends. This method builds on Brick Caching with LRU Replacement by adding a write-back policy that distinguishes between clean and dirty blocks, preventing unnecessary SSD writes for blocks that are still being actively reused.

## Operating characteristics
*   **Time Complexity:** O(1) average for cache hit, O(1) for eviction search (amortized), O(256) worst-case for empty brick check [S2, unofficial].
*   **Memory Complexity:** O(blk_nums × brick_volume + brick_count × 256 × sizeof(int)) [S2, unofficial].
*   **Measured Performance:** Example GPU resolution limit of 512^3 on NVIDIA GeForce 6 with a memory limit of 256MB [S1].
*   **Strengths:** Decouples volume size from GPU memory restrictions; reduces effective memory footprint by skipping empty blocks based on isovalue range queries [S1].
*   **Limitations:** Requires precomputed count buffers [S2, unofficial].
*   **When to Use:** When volume data exceeds physical GPU memory and spatial coherence allows for effective LRU replacement [S1].
*   **When Not to Use:** When isovalue changes frequently and range queries become expensive [S1].

## Background
Brick Caching with LRU Replacement originated in real-time ray-casting of discrete isosurfaces, where large volumes needed to be rendered on GPUs with limited memory [S1]. The method was developed to overcome resolution and memory restrictions imposed by hardware (e.g., NVIDIA GeForce 6) by using a re-arranged brick structure and a dynamic reference texture [S1]. It builds on adaptive texture map concepts but maintains the cache dynamically rather than pre-generating it [S1].

## Sources
[S1] Real-Time Ray-Casting and Advanced Shading of Discrete Isosurfaces, https://cgl.ethz.ch/people/archive/siggc/publications/eg05.pdf, fetched 2026-10-26
[S2] hopexn/VolumeRenderingParallel, https://github.com/hopexn/VolumeRenderingParallel, fetched 2026-10-27 (unofficial)
[S3] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S4] TideGS: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization, https://doi.org/10.48550/arxiv.2605.20150, fetched 2026-10-26 (unofficial)
