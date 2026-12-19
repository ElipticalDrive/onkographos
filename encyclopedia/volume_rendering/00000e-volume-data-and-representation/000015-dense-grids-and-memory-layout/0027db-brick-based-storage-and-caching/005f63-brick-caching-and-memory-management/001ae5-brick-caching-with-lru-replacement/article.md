# Brick Caching with LRU Replacement

Also called: Block Memory Management Unit (MMU) with LRU Eviction, Brick Pool Manager, Dynamic Brick Cache, Volume Block Cache

## Overview
Brick Caching with LRU Replacement manages a fixed-size pool of volume data blocks, mapping brick coordinates to pool indices and evicting least-recently-used blocks when the pool is full [S2, unofficial]. It solves the problem of limited GPU memory and high-resolution volume data by decoupling the logical volume size from physical memory constraints, allowing ray-casting on re-arranged brick structures [S1]. It differs from its siblings by using a precomputed count buffer to skip empty bricks and a specific MMU-like structure for coordinate-to-index mapping [S2, unofficial].

## How it works
**Inputs:**
- Volume dimensions (`dims`), brick dimensions (`brick_size`), and a ratio of bricks to keep in memory (`_brick_num_ratio`) [S2, unofficial].
- A file handle or stream to the volume data [S2, unofficial].
- An optional 1D transfer function (`tf1d`) for isovalue-based active brick determination [S1][S2, unofficial].

**Outputs:**
- A pointer to the voxel data of a requested brick, or `None` if the brick is not resident or empty [S2, unofficial].

**Data Structures:**
The method uses a Block Memory Management Unit (MMU) structure containing the following fields [S2, unofficial]:
1. `dims`: `Vector3i`, total volume dimensions [S2, unofficial].
2. `brick_dims`: `Vector3i`, calculated as `ceil(dims / brick_size)` [S2, unofficial].
3. `brick_size`: `Vector3i`, dimensions of a single brick in voxels [S2, unofficial].
4. `entries`: Array of `Entry` structures, size `brick_dims.x * brick_dims.y * brick_dims.z` [S2, unofficial].
    - `Entry` layout: `{ bool valid; int blk_idx; }` [S2, unofficial].
    - `valid`: Indicates if the entry maps to a valid block in the pool [S2, unofficial].
    - `blk_idx`: Index into the `blocks` array [S2, unofficial].
5. `blocks`: Array of `Block` structures, size `blk_nums` [S2, unofficial].
    - `blk_nums`: Total number of blocks in the pool, calculated as `brick_dims.x * brick_dims.y * brick_dims.z * _brick_num_ratio` [S2, unofficial].
6. `data`: `uchar*`, a contiguous memory pool of size `blk_nums * (brick_size.x+1) * (brick_size.y+1) * (brick_size.z+1)` [S2, unofficial]. Bricks are stored with size $(n+1)^3$ to include neighbor samples for filtering [S1].
7. `cnt_buf`: `int*`, a count buffer of size `brick_dims.x * brick_dims.y * brick_dims.z * 256` [S2, unofficial]. Used to quickly determine if a brick contains non-zero data [S2, unofficial].
8. `blk_used`: `int`, current number of used blocks in the pool [S2, unofficial].
9. `clock_pos`: `int`, current position in the LRU clock algorithm [S2, unofficial].
10. `mutex`: `pthread_mutex_t`, for thread-safe access [S2, unofficial].
11. `fin`: `ifstream`, file input stream [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_pool(dims, brick_size, _brick_num_ratio, cnt_buf_path):
    brick_dims = Vector3i(ceil(dims.x / brick_size.x), ceil(dims.y / brick_size.y), ceil(dims.z / brick_size.z))
    entries = [Entry(valid=False, blk_idx=-1) for _ in range(brick_dims.x * brick_dims.y * brick_dims.z)]
    blk_nums = int(brick_dims.x * brick_dims.y * brick_dims.z * _brick_num_ratio)
    brick_volume = (brick_size.x + 1) * (brick_size.y + 1) * (brick_size.z + 1)
    data = bytearray(blk_nums * brick_volume)
    cnt_buf = load_from_disk(cnt_buf_path, size=brick_dims.x * brick_dims.y * brick_dims.z * 256)
    blk_used = 0
    clock_pos = 0
    block_valid = [False] * blk_nums
    return brick_dims, entries, blk_nums, data, cnt_buf, blk_used, clock_pos, block_valid

def get_block(x, y, z, brick_dims, entries, blk_nums, data, cnt_buf, blk_used, clock_pos, tf1d, fin, block_valid):
    if x >= brick_dims.x or y >= brick_dims.y or z >= brick_dims.z:
        return None
    
    if tf1d is not None:
        cnt_base = (x * brick_dims.y + y) * brick_dims.z * 256 + z * 256
        found = False
        for idx in range(256):
            if cnt_buf[cnt_base + idx] != 0 and tf1d.sample_simple(idx).w != 0:
                found = True
                break
        if not found:
            return None
            
    entry_idx = x * brick_dims.y * brick_dims.z + y * brick_dims.z + z
    entry = entries[entry_idx]
    
    if entry.valid:
        # [G] Update LRU recency for entry.blk_idx (e.g., mark bit or advance clock)
        return data[entry.blk_idx * brick_volume : entry.blk_idx * brick_volume + brick_volume]
        
    # [G] Acquire mutex for thread-safe pool modification
    if blk_used < blk_nums:
        entry.blk_idx = blk_used
        blk_used += 1
    else:
        while block_valid[clock_pos]:
            block_valid[clock_pos] = False
            for e_idx, e in enumerate(entries):
                if e.blk_idx == clock_pos:
                    e.valid = False
                    break
            clock_pos = (clock_pos + 1) % blk_nums
        entry.blk_idx = clock_pos
        block_valid[clock_pos] = True
        clock_pos = (clock_pos + 1) % blk_nums
        
    # [G] Load brick data from fin into data slice at entry.blk_idx * brick_volume
    entry.valid = True
    # [G] Release mutex
    return data[entry.blk_idx * brick_volume : entry.blk_idx * brick_volume + brick_volume]
```

**Parameters:**
- `brick_size`: Dimensions of each brick in voxels. Typical values allow for neighbor samples (e.g., $32^3$ bricks stored as $33^3$) [S1][S2, unofficial].
- `_brick_num_ratio`: Fraction of total bricks to keep in memory. Example: 0.5 for 50% [S2, unofficial].
- GPU Resolution Limit: Example $512^3$ on NVIDIA GeForce 6 [S1].
- Memory Limit: Example 256MB [S1].

**Edge Cases and Pitfalls:**
- **Precision:** The count buffer uses 256 entries per brick, corresponding to the 256 possible intensity values of an 8-bit volume [S2, unofficial]. If the volume has higher bit-depth, the mapping or sampling of `cnt_buf` must be adjusted.
- **Boundaries:** The method explicitly checks if brick coordinates exceed `brick_dims` to prevent out-of-bounds access [S2, unofficial].
- **Concurrency:** The use of a mutex indicates this implementation is not lock-free. For high-performance GPU-steered variants, this CPU-side locking is replaced by GPU-managed LRU buffers [S3, unofficial].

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
LRU Cache Management for Voxel Bricks is a memory management strategy that prioritizes the reuse of voxel brick data that has not been accessed for the longest time, optimizing memory reuse while retaining useful data in the cache. It manages a finite cache of voxel bricks using a Least Recently Used (LRU) replacement policy. The core challenge is tracking access recency efficiently, often requiring a separation between the data storage (GPU) and the metadata management (CPU or synchronized GPU buffers). Unlike sibling methods that may use residency updates or GPU-steered logic, this specific implementation relies on explicit timestamping and buffer rearrangement rather than implicit hardware caching.

### [CPU Cache with Write-Back](10163-cpu-cache-with-write-back.md)
CPU DRAM serves as a warm cache between SSD storage and GPU VRAM, maintaining an LRU cache over volume blocks with per-block dirty bits. It decouples GPU residency from SSD write latency by staging evicted blocks in CPU memory before persisting them, turning frequent small updates into batched sequential appends. This method builds on [Brick Caching with LRU Replacement](879-brick-caching-with-lru-replacement.md) by adding a write-back policy that distinguishes between clean and dirty blocks, preventing unnecessary SSD writes for blocks that are still being actively reused.

## Operating characteristics
- **Time Complexity:** $O(1)$ average for cache hit. $O(1)$ for eviction search (amortized using the clock algorithm). $O(256)$ worst-case for empty brick check if the transfer function requires scanning the count buffer [S2, unofficial].
- **Memory Complexity:** $O(\text{blk\_nums} \times \text{brick\_volume} + \text{brick\_count} \times 256 \times \text{sizeof(int)})$. The memory footprint includes the data pool, the entries array, and the count buffer [S2, unofficial].
- **Strengths:** Efficiently handles large volumes that exceed GPU memory by using a fixed-size pool. The precomputed count buffer allows for fast rejection of empty bricks, reducing unnecessary memory transfers and rendering work [S2, unofficial]. The $(n+1)^3$ storage format simplifies filtering at brick boundaries [S1].
- **Limitations:** The CPU-based mutex locking in the basic implementation can become a bottleneck in highly concurrent scenarios [S2, unofficial]. The fixed pool size requires careful tuning of `_brick_num_ratio` to balance between cache hit rate and memory usage [S2, unofficial].
- **When to use:** Suitable for real-time ray-casting of large static volumes where memory is constrained and spatial coherence is high [S1].
- **When not to use:** Not suitable for highly dynamic volumes requiring frequent full-cache updates without careful invalidation, or for scenarios requiring lock-free GPU-only execution without additional GPU-steered mechanisms [S3, unofficial][S4, unofficial].

## Background
The method originates from real-time ray-casting techniques for discrete isosurfaces, specifically addressing the limitations of GPU memory resolution and capacity [S1]. It builds on the concept of adaptive texture maps and brick-based subdivision to manage memory efficiently [S1]. The specific MMU implementation with LRU eviction and count buffers is detailed in parallel volume rendering implementations [S2, unofficial]. Variants have been extended to web-based rendering with multi-channel page-table hierarchies [S3, unofficial] and out-of-core optimization for large-scale 3D Gaussian Splatting [S4, unofficial].

## Sources
[S1] Real-Time Ray-Casting and Advanced Shading of Discrete Isosurfaces, https://cgl.ethz.ch/people/archive/siggc/publications/eg05.pdf, fetched 2026-10-26
[S2] hopexn/VolumeRenderingParallel, https://github.com/hopexn/VolumeRenderingParallel, fetched 2026-10-27 (unofficial)
[S3] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S4] TideGS: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization, https://doi.org/10.48550/arxiv.2605.20150, fetched 2026-10-26 (unofficial)
