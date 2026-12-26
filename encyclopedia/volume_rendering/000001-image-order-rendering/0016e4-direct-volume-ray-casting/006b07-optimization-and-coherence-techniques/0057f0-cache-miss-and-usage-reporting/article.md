# Cache Miss and Usage Reporting

Also called: Cache Miss Reporting, Cache Usage Reporting

## Overview
Cache Miss and Usage Reporting is a feedback mechanism in direct volume ray casting that informs the CPU-side memory manager about missing data blocks and active cache usage, enabling efficient out-of-core data loading and eviction [S1]. It distinguishes itself from sibling techniques like [Illumination Caching](7548-illumination-caching.md) by focusing on the *availability* of voxel data rather than the *computation* of shading, and from [Cutting Plane Integration](8414-cutting-plane-integration.md) by providing explicit miss notifications rather than implicit occlusion culling. It solves the problem of latency and bandwidth bottlenecks when accessing petascale or exascale volumes by distributing data requests over multiple frames [S1].

## How it works
**Inputs:**
- Ray-casting state on the GPU (current ray positions, block cache status).
- Screen resolution and tile configuration.

**Outputs:**
- A list of cache miss block IDs (to be loaded).
- A bitmap of cache block usage (for LRU eviction).

**Data Structures:**
1.  **Block ID:** A 32-bit or 64-bit integer uniquely identifying a voxel block.
    -   32-bit: Addresses up to $128$ teravoxels for small blocks of $32^3$ voxels [S1].
    -   64-bit: Enables scaling to exascale resolutions [S1].
2.  **Cache Miss Hash Table:** One table allocated per pixel tile of size $N \times N$ in screen space (e.g., $N=64$) [S1].
    -   Layout: An array with a fixed maximum number of entries per row [S1].
    -   Access: Rays store miss block IDs into this table using atomic writes [S1].
3.  **Cache Usage Bitmap:** A bit array where each bit corresponds to a block in the block cache [S1].
    -   Size: Equal to the number of available blocks in the block cache [S1].
    -   State: An "in-use" bit is set for every block currently accessed by the ray-caster [S1].

**Parameters:**
-   $M$: Maximum number of cache misses tracked per ray from front to back (e.g., $M=4$) [S1].
-   $N$: Tile size in screen space (e.g., $N=64$) [S1].

**Steps:**
1.  **Initialization:** Clear the cache miss hash tables and usage bitmap before every frame to prevent stale data requests [S1].
2.  **Ray Casting & Miss Detection:** As rays traverse the volume, they check page table entries for block mappings [S1].
    -   If an entry is unmapped, the block ID is recorded as a cache miss [S1].
    -   The ray-caster tracks an "in-use" bit for the block in the cache usage bitmap [S1].
3.  **Reporting Misses:**
    -   For each ray, collect up to $M$ cache misses encountered from front to back [S1].
    -   Misses beyond the $M$-th position are not reported in the current frame [S1].
    -   Write the block ID of each miss into the hash table corresponding to the ray's pixel tile using atomic operations [S1].
    -   If the target row in the hash table is full, the miss is dropped [S1]. Dropped misses are reported in a later frame if the block remains visible [S1].
4.  **Frame Completion:** Once all rays are processed, the GPU holds the updated hash tables and usage bitmap [S1].
5.  **Read-back:** Transfer the cache miss hash tables and cache usage bitmap from GPU to CPU once per frame [S1].
6.  **CPU Processing:** The CPU processes the read-back data to load missing blocks and update the LRU cache policy based on the usage bits [S1].

**Edge Cases and Pitfalls:**
-   **Hash Table Overflow:** If a hash table row is full, misses are dropped. This is intentional to distribute load over frames but may delay data availability [S1].
-   **Stale Requests:** If the visibility of blocks changes rapidly, old misses might be irrelevant. Clearing tables per frame mitigates this [S1].
-   **Precision:** Block ID size must match the volume scale (32-bit vs 64-bit) to avoid address space exhaustion [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# GPU Side (per frame)
def process_frame_gpu(rays, block_cache, page_tables, tile_size=64):
    # 1. Clear structures
    clear_hash_tables(tile_size)
    clear_usage_bitmap(block_cache.num_blocks)

    # 2. Ray casting loop
    for ray in rays:
        current_pos = ray.origin
        step = ray.direction * ray.step_size
        misses_count = 0
        max_misses = 4  # M

        while not ray_terminated(ray):
            # Determine current block ID
            block_id = get_block_id(current_pos)
            
            # Check if block is in cache/mapped
            if not is_mapped(block_id, page_tables):
                # Record miss if under limit
                if misses_count < max_misses:
                    tile_id = get_tile_id(ray.screen_pos, tile_size)
                    # Atomic write to hash table
                    if not hash_table_full(tile_id):
                        atomic_push(hash_tables[tile_id], block_id)
                    misses_count += 1
            else:
                # Mark block as in use for LRU
                set_usage_bit(block_cache, block_id, True)
            
            # Advance ray
            current_pos += step
            update_ray_state(ray, current_pos)

    # 3. Read-back to CPU
    return hash_tables, usage_bitmap

# CPU Side (per frame)
def process_frame_cpu(hash_tables, usage_bitmap, block_cache):
    # 1. Load missing blocks
    all_misses = []
    for tile_id, table in hash_tables.items():
        for block_id in table:
            all_misses.append(block_id)
    
    # Request data for all_misses from storage
    load_blocks(all_misses)

    # 2. Update LRU based on usage bitmap
    for block_id in block_cache.blocks:
        if is_usage_bit_set(usage_bitmap, block_id):
            mark_as_recently_used(block_cache, block_id)
        else:
            mark_as_unused(block_cache, block_id)
    
    # Evict unused blocks if cache is full
    evict_unused_blocks(block_cache)
```

## Subtopics

### Unified Cache Miss Reporting
A simplified implementation variant where the GPU ray-caster reports a single unified miss type (brick ID) to the CPU, rather than distinguishing between occupancy and data misses [S2, unofficial]. The CPU resolves the miss type based on the semantic context defined by the SparseLeap logic [S2, unofficial]. This reduces GPU-side complexity while maintaining correct data loading behavior, as the miss type is implicitly determined by the block's state [S2, unofficial].

## Operating characteristics
-   **Time Complexity:** The GPU overhead is minimal, as atomic writes and bit setting are fast operations. The read-back time is small; for a $1024 \times 1024$ resolution and 1GB block cache, reading back 300 KB of state takes less than 1ms [S1].
-   **Memory Complexity:** The hash table size scales with the number of tiles ($N \times N$) and the maximum misses per tile. The usage bitmap scales with the block cache size, independent of volume resolution [S1].
-   **Performance:** Distributes cache misses over multiple frames, smoothing frame rates and reducing latency perception [S1].
-   **Strengths:** Scalable to exascale volumes; low CPU/GPU communication overhead; effective for out-of-core rendering [S1].
-   **Limitations:** Misses may be dropped if hash tables fill up, delaying data availability; requires careful tuning of $M$ and tile size [S1].
-   **When to use:** Large-scale volume rendering where data cannot fit in GPU memory and smooth frame rates are critical [S1].
-   **When not to use:** Small volumes fitting entirely in memory; real-time applications requiring immediate data availability for every frame without delay [S1].

## Background
Originating in the context of petascale microscopy data streams, this method was introduced by Hadwiger et al. in 2012 [S1]. It addresses the challenges of interactive exploration of massive volume datasets that exceed available GPU memory [S1]. The technique was further refined in the SparseLeap algorithm for efficient empty space skipping [S2, unofficial]. It is primarily used in scientific visualization systems handling teravoxel-scale data [S1].

## Sources
[S1] PDF Interactive Volume Exploration of Petascale Microscopy Data Streams ..., https://vccvisualization.org/publications/2012_hadwiger_petascale.pdf, fetched 2026-10-28
[S2] PDF SparseLeap: Efficient Empty Space Skipping for Large-Scale Volume Rendering, https://www.sci-hub.box/storage/zero/6681/482449ab92bcc66c68577f58130a1037/hadwiger2018.pdf, fetched 2026-11-05 (unofficial)
