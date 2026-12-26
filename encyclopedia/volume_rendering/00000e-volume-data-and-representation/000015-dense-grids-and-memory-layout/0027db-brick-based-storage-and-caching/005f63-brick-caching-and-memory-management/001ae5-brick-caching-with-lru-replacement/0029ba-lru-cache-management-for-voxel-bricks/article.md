# LRU Cache Management for Voxel Bricks

Also called: LRU Brick Cache, LRU Cache Management, Gestion du cache de briques, Stratégie LRU, Last Recently Used cache strategy

## Overview
LRU Cache Management for Voxel Bricks is a memory management strategy that prioritizes reusing brick data that has not been accessed for the longest time to optimize memory reuse while retaining useful data [S1, unofficial]. It manages a finite cache of voxel bricks using a Least Recently Used (LRU) replacement policy [S1, unofficial]. The implementation tracks access recency using explicit timestamps and buffer rearrangement, typically separating data storage on the GPU from metadata management on the CPU or via synchronized GPU buffers [S1, S2, unofficial]. Unlike sibling methods that may use residency updates or GPU-steered logic, this specific implementation relies on explicit timestamping and buffer rearrangement rather than implicit hardware caching [S1, S2, unofficial].

## How it works
The implementation requires specific structures to track bricks and their access history [S1, S2, unofficial].

### Inputs and Outputs
*   **Input:** A stream of brick requests (identified by brick ID and LOD level); current cache state; access timestamps [S1, S2, unofficial].
*   **Output:** A populated brick cache containing the most recently used bricks; updated cache metadata (LRU order) [S1, S2, unofficial].

### Data Structures
1.  **Brick Cache:**
    *   **Layout:** A single-channel 3D texture in `r8unorm` format [S2, unofficial].
    *   **Content:** Each entry corresponds to a single voxel brick [S2, unofficial].
    *   **Size:** $C_{size}$ entries, where $C_{size}$ is the user-defined cache capacity, rounded up to be a multiple of the brick size $B_{size}$ [S2, unofficial].

2.  **LRU Buffer:**
    *   **Layout:** An array of linear indices into the Brick Cache [S2, unofficial].
    *   **Content:** Stores indices sorted by last access time, from most recent to least recent [S2, unofficial].
    *   **Storage:** Can be resident in GPU memory (as a storage buffer) or CPU memory [S1, S2, unofficial].

3.  **Usage Buffer:**
    *   **Layout:** A 3D texture in `r32uint` format [S2, unofficial].
    *   **Content:** Stores the last access timestamp for each entry in the Brick Cache [S2, unofficial].
    *   **Size:** $U_{size} = (\frac{C_{size_x}}{B_{size_x}}, \frac{C_{size_y}}{B_{size_y}}, \frac{C_{size_z}}{B_{size_z}})$ [S2, unofficial].

4.  **CPU-Side Metadata (if CPU-managed):**
    *   **Usage Flag:** A flag maintained for each loaded brick at each LOD level, storing the last time of use to determine LRU priority [S1, unofficial].
    *   **Ordered List:** A list sorted by last usage time to quickly find the next free cache slot or the victim [S1, unofficial].
    *   **Indirection Copy:** A parallel copy of the hierarchical structure (e.g., N3-tree) in central memory to manage ownership and invalidation [S1, unofficial].

### Numbered Steps
1.  **Request Handling:** When a new brick or brick resolution is needed, check if the cache is full [S1, unofficial]. If not full, transfer the brick to the next free slot in the Brick Cache [S1, unofficial]. If full, identify the slot containing the brick that has not been used for the longest time (the victim) and mark it for reuse [S1, unofficial].
2.  **Access Recording (GPU-side):** When a brick is accessed on the GPU during rendering, write the current global timestamp (e.g., frame number) to the corresponding entry in the Usage Buffer [S2, unofficial].
3.  **LRU Buffer Update:** To update the LRU Buffer for the current timestamp $t$, generate a mask $M$ from the Usage Buffer marking indices accessed at $t$ [S2, unofficial]. Identify $L_u^+$, the set of indices in the old LRU buffer ($L_o$) that are marked in $M$ [S2, unofficial]. Identify $L_u^-$, the set of indices in $L_o$ not marked in $M$ [S2, unofficial]. Construct the updated LRU buffer as $L_u^+$ concatenated with $L_u^-$ [S2, unofficial]. This moves recently accessed bricks to the front while preserving the relative order of all other elements [S2, unofficial].
4.  **Invalidation and Hierarchy Update:** If the reused brick is still referenced by the storage structure (e.g., an octree node), update the hierarchical structure to invalidate the corresponding LOD level in the leaf containing the brick [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global state / Data Structures
cache_capacity = C_size
cache = [None] * cache_capacity          # Stores brick data or None for free slots
lru_buffer = []                          # List of linear indices into cache, sorted most-recent to least-recent
usage_buffer = [0] * cache_capacity      # Array of timestamps, indexed by cache index
timestamp = 0                            # Global frame counter

def request_brick(brick_id, lod_level):
    # Check if brick is already in cache
    for idx in range(len(cache)):
        if cache[idx] is not None and cache[idx].id == brick_id and cache[idx].lod == lod_level:
            usage_buffer[idx] = timestamp
            update_lru_buffer(timestamp)
            return idx

    # Brick is not present: load it
    if len(lru_buffer) == cache_capacity:
        # Cache is full: evict the least recently used brick (last element)
        victim_idx = lru_buffer.pop()
        # [G] Standard memory allocation and data transfer from host to device or disk
        cache[victim_idx] = transfer_brick_to_cache(brick_id, lod_level)
    else:
        # Cache is not full: find a free slot
        victim_idx = cache.index(None)
        # [G] Standard memory allocation and data transfer from host to device or disk
        cache[victim_idx] = transfer_brick_to_cache(brick_id, lod_level)

    # Add new brick to LRU buffer and update metadata
    usage_buffer[victim_idx] = timestamp
    lru_buffer.append(victim_idx)
    update_lru_buffer(timestamp)
    return victim_idx

def update_lru_buffer(current_timestamp):
    # 1. Generate mask M from usage buffer for current_timestamp
    mask = [usage_buffer[i] == current_timestamp for i in range(len(cache))]

    # 2. Split old LRU buffer
    # Lu+ = indices in old LRU (lru_buffer) marked in mask
    # Lu- = indices in old LRU not marked in mask
    lu_plus = [idx for idx in lru_buffer if mask[idx]]
    lu_minus = [idx for idx in lru_buffer if not mask[idx]]

    # 3. Update LRU buffer: Lu+ (recent) then Lu- (older)
    lru_buffer[:] = lu_plus + lu_minus

def advance_frame():
    global timestamp
    timestamp += 1
```

### Parameters
*   **$C_{size}$:** Cache size (number of bricks). Chosen by user at initialization, rounded up to be a multiple of brick size $B_{size}$ [S2, unofficial].
*   **$B_{size}$:** Brick size in voxels (e.g., $16^3$, $32^3$) [S2, unofficial].
*   **$U_{size}$:** Usage buffer dimensions, calculated as $(\frac{C_{size_x}}{B_{size_x}}, \frac{C_{size_y}}{B_{size_y}}, \frac{C_{size_z}}{B_{size_z}})$ [S2, unofficial].
*   **Usage Flag:** Maintained on CPU for each loaded brick at each LOD level, storing the last time of use [S1, unofficial].

### Edge Cases and Pitfalls
*   **GPU Random Writes:** Standard shaders do not allow random memory writes, making pure GPU-side LRU management difficult; the standard solution is to manage the cache on the CPU [S1, unofficial].
*   **Visibility Stalls:** Caching alone may not deliver smooth frame rates; small changes in visibility can cause stalls due to bursts of disk activity [S3, unofficial].
*   **Thrashing:** If the working set changes rapidly, LRU may cause cache thrashing. Hybrid strategies (LRU/MRU) may be needed [S5].
*   **Hierarchy Invalidation:** If a brick is evicted while still referenced by the hierarchical structure (e.g., an octree node), the structure must be updated to invalidate the corresponding LOD level to prevent rendering artifacts [S1, unofficial].

## Subtopics

### [LRU Cache Management for Octree Nodes](11658-lru-cache-management-for-octree-nodes.md)
LRU Cache Management for Octree Nodes is a demand-based page replacement algorithm used to manage the caching of octree nodes in volume rendering. It operates by evicting the node that has not been accessed for the longest period, providing a good approximation to the optimal algorithm without requiring pre-paging or knowledge of future access patterns. It is distinguished from its siblings by its simplicity and lack of application-specific logic, serving as a generic baseline for evaluating more complex prefetching strategies.

### Editable Voxel Lifecycle with Regenerable Cache
A lifecycle management strategy where unedited bricks are treated as a regenerable cache that can be evicted, while edited bricks are persisted as full-resolution snapshots [S4, unofficial]. This approach allows for efficient memory usage in interactive editing scenarios where only a small fraction of the volume is modified [S4, unofficial].

### Hybrid LRU/MRU Cache Management
Strategies for updating cache textures and replacing bricks to avoid cache thrashing when the working set changes [S5]. Standard LRU replaces the least recently used brick [S5]. However, if the cache is too small for the current working set, the scheme switches to MRU (Most Recently Used) to reduce cache thrashing [S5]. This is particularly useful during rapid viewport changes or camera movements [S5].

### GPU-driven LRU Block Cache
A cache mechanism that produces a list of new blocks needing decompression and caching for the current pass by marking active blocks and using an LRU policy to manage cache slots [S6]. This reduces decompression cost by reusing data from recent passes and neighbor rays, leveraging GPU parallelism to identify active blocks efficiently [S6].

## Operating characteristics
*   **Time Complexity:** Cache lookup is $O(1)$ with direct indexing; LRU buffer update requires scanning the usage buffer and rearranging the index array, yielding $O(C_{size})$ per frame [S2, unofficial].
*   **Memory Complexity:** $O(C_{size})$ for the brick cache, plus $O(C_{size})$ for the LRU and Usage buffers [S2, unofficial].
*   **Performance:** Effective when there is locality of reference (small changes in visibility between frames) [S3, unofficial]. Frame rates may be low and have high variance if visibility changes are large, causing disk thrashing [S3, unofficial].
*   **Strengths:** Simple to implement; effective for static or slowly changing scenes; optimizes memory reuse [S1, unofficial].
*   **Limitations:** Caching alone may not deliver smooth frame rates; small visibility changes cause stalls from disk bursts [S3, unofficial]. Rapid working set changes can cause cache thrashing, requiring hybrid LRU/MRU strategies [S5]. GPU-side management requires compute shaders or CUDA due to shader stream processing limitations [S1, unofficial].

## Background
The LRU policy for geometry caching was introduced as a simple and effective approach for out-of-core visualization of large datasets [S3, unofficial]. It was later adapted for voxel brick caching in volume rendering to manage limited GPU memory transfer speeds and capacity [S1, unofficial]. The specific GPU-based implementation using usage buffers and LRU buffers was detailed in works on multi-channel page-table hierarchies [S2, unofficial].

## Sources
[S1] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
[S2] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S3] New Techniques for Out-Of-Core Visualization of Large Datasets, https://ctsilva.github.io/thesis/wagner-correa-thesis.pdf, fetched 2026-10-30 (unofficial)
[S4] Choose voxel data structure & LOD scheme #9, https://github.com/theHimanshuShekhar/bhayanakvoxel/issues/9, fetched 2026-10-28 (unofficial)
[S5] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S6] Speculative Progressive Raycasting for Memory Constrained Isosurface Visualization of Massive Volumes, https://doi.org/10.48550/arxiv.2309.10212, fetched 2026-10-26
