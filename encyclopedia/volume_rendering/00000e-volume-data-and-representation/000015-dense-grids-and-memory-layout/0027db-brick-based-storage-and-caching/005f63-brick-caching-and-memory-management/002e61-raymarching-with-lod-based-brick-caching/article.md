# Raymarching with LOD-based Brick Caching

Also called: Brick Caching and Decoding, Compressed Segmentation Volume (CSV) Visualization

## Overview
This method renders Compressed Segmentation Volumes (CSVs) by raymarching bricks at the required Level of Detail (LOD) on demand, storing decompressed data in a GPU cache to exploit temporal coherency [S1]. It distinguishes itself from sibling methods like [Brick Caching with LRU Replacement](879-brick-caching-with-lru-replacement.md) by using a stack-based cache allocation with atomic counters and omitting superblock concepts, while differing from [Multi-Level Cache and Prefetching](4631-multi-level-cache-and-prefetching.md) by integrating empty-space skipping via palettes before cache requests and performing decompression during cache assignment [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Compressed Segmentation Volume (CSV) data, Transfer Function (TF), camera position/orientation [S1].
*   **Output:** Rendered image with opacity and color [S1].

**Data Structures:**
1.  **CSV Data:** Stored in GPU memory for coarse LODs; fine LOD data may reside in CPU memory (Detail Separation) [S1].
2.  **Cache Pool:** A pool of base elements, each containing $2^3$ voxels [S1].
3.  **Blocks:** Formed from contiguous base elements [S1]. A block of size $2^{3l}$ (where $l=1..N$) stores one decompressed brick of LOD $l$ [S1].
4.  **Stacks ($S_l$):** One stack per LOD level $l$, storing indices of free blocks [S1].
5.  **Cache Top Pointer:** A shared atomic pointer to the next available base element in the pool [S1].
6.  **Request Buffer:** Stores brick indices requiring fine detail data for CPU-to-GPU transfer [S1].

**Parameters:**
*   **Upload Buffer Size:** 8 MB for transferring requested detail level data to GPU [S1].
*   **Opacity Threshold:** User-defined threshold for triggering shadow rays [S1].
*   **LOD Selection:** Based on the distance of the brick's center to the camera, targeting approximately one voxel per pixel on screen [S1].

**Algorithm Steps:**

1.  **Raymarching and LOD Determination:** For each pixel, cast a ray. For every intersected brick, determine the required LOD $l$ based on the distance from the brick's center to the camera [S1].
2.  **Empty-Space Skipping:** Check the brick's palette. If no palette entry is mapped to an opacity $> 0$ by the current TF, skip the brick entirely (do not request cache or decompress) [S1].
3.  **Cache Request and Lag Handling:** If the required LOD $l$ is not in the cache, request it for the *next* frame [S1]. Allow a one-frame lag. If the LOD is not yet decompressed during the current frame, fall back to the coarsest LOD (stored as the first palette entry, directly accessible) [S1].
4.  **Shadow Rays:** For hit voxels with opacity above the user-defined threshold, cast an additional shadow ray [S1]. Optionally, approximate ambient occlusion by accumulating shadow rays over time [S1].
5.  **Cache Assignment (Post-Frame):** After rendering the current frame, determine bricks/LODs required for the next frame:
    a.  Test visibility against the TF. Mark visible bricks with ascending indices [S1].
    b.  Count bricks per LOD level [S1].
    c.  Evict invisible bricks from the cache. Push their block indices onto the respective stacks $S_l$ [S1].
    d.  For each level $l$, check if stacks $S_l$ have enough free blocks for the requests [S1].
    e.  If insufficient, allocate new blocks by atomically advancing the cache top pointer by $l$ base elements [S1].
    f.  If no free base elements exist, rebuild the cache: clear all blocks/stacks and re-decompress all visible bricks [S1].
6.  **Decompression and Detail Separation:**
    a.  Decompress requested bricks in parallel on the GPU and store results in assigned cache locations [S1].
    b.  If fine detail levels are needed (Detail Separation), add brick indices to the request buffer [S1].
    c.  Transfer the request buffer to CPU memory [S1].
    d.  Generate a buffer of requested detail levels in parallel to rendering the next frame and asynchronously upload to GPU memory [S1].
    e.  If the upload lags, decompress only up to the finest available level in GPU memory, or predictively upload data for bricks close to the camera [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global State
cache_top = 0  # Atomic pointer to next base element
stacks = [[] for _ in range(N)]  # One stack per LOD level l=0..N
cache_pool = [None] * MAX_BASE_ELEMENTS  # Pool of base elements
compressed_csv_gpu = allocate_gpu_memory()  # Coarse LOD data on GPU [G]
compressed_csv_cpu = allocate_cpu_memory()  # Fine LOD data on CPU [G]
upload_buffer = []  # Brick indices needing fine detail

def render_frame(camera, tf):
    # 1. Raymarching and LOD Determination
    for pixel in pixels:
        ray = cast_ray(camera, pixel)
        for brick in intersected_bricks(ray):
            lod = determine_lod(brick.center, camera)  # Targets ~1 voxel/pixel

            # 2. Empty-Space Skipping
            if not any(tf.opacity(entry) > 0 for entry in brick.palette):
                continue

            # 3. Cache Request and Lag Handling
            if lod not in cache[brick.id]:
                request_buffer.append((brick.id, lod))

            current_lod = cache[brick.id].get(lod, 0)  # Fallback to coarsest LOD (0)
            sample = raymarch_brick(ray, brick, current_lod)

            # 4. Shadow Rays
            if sample.opacity > opacity_threshold:
                shadow_ray = cast_shadow_ray(ray, sample.position)
                sample.ao += accumulate_ao(shadow_ray)

            image[pixel] = sample

    # 5. Cache Assignment (Post-Frame)
    next_frame_requests = get_required_bricks_for_next_frame(camera, tf)

    # Evict invisible bricks
    for brick_id, lod in list(cache.items()):
        if not is_visible_in_next_frame(brick_id, next_frame_requests):
            evict_from_cache(brick_id, lod)
            stacks[lod].append(brick.block_index)

    # Allocate new blocks if needed
    for lod, count in count_requests(next_frame_requests):
        needed = count - len(stacks[lod])
        if needed > 0:
            allocated = allocate_blocks(lod, needed)
            if allocated < needed:
                rebuild_cache()
                for brick in visible_bricks:
                    decompress_and_store(brick)
                return

    # 6. Decompression and Detail Separation
    for brick_id, lod in next_frame_requests:
        if lod > 0:  # Coarsest is 0
            if not has_fine_detail_on_gpu(brick_id, lod):
                upload_buffer.append(brick_id)
            else:
                decompress_brick_on_gpu(brick_id, lod)

    transfer_to_cpu(upload_buffer)
    upload_fine_detail_to_gpu(upload_buffer)

def allocate_blocks(lod, count):
    # Evidence: allocate new blocks of size 2^(3*l) by atomically advancing cache top by l
    base_elements_needed = count * lod  # Following evidence [S1]
    current_top = atomic_add(cache_top, base_elements_needed)

    if current_top + base_elements_needed > len(cache_pool):
        return 0

    for i in range(count):
        block_start = current_top + i * lod
        block = Block(base_elements=cache_pool[block_start:block_start + lod])
        stacks[lod].append(block.index)

    return count
```

## Operating characteristics
*   **Time Complexity:** Decompression is performed in parallel on the GPU [S1]. Cache assignment is $O(B)$ where $B$ is the number of bricks, involving atomic operations [S1].
*   **Memory Complexity:** Depends on cache size and LOD levels [S1]. For the CORTEX dataset (6144x9216x4096), L0 (finest) consumes 9.2 GB, while all other levels take 4.3 GB [S1].
*   **Performance:** The 8 MB upload buffer is sufficient in most frames; if insufficient, uploads are distributed across frames, trading LOD adaptation for responsivity [S1].
*   **Strengths:** Exploits temporal coherency; efficient empty-space skipping; handles very large volumes via Detail Separation [S1].
*   **Limitations:** One-frame lag for LOD updates may cause artifacts if frame rate is low; cache rebuilds are expensive but rare [S1].
*   **When to use:** Large CSVs where temporal coherence is high and fine detail is only needed for close-up views [S1].
*   **When not to use:** Scenes with rapid, non-coherent camera movement or frequent TF changes that invalidate cache assumptions [S1].

## Background
The method was introduced in the context of Fast Compressed Segmentation Volumes for Scientific Visualization [S1]. It builds on the Shading Atlas Streaming (SAS) architecture but simplifies it by removing superblock/column concepts and integrating empty-space skipping via palettes [S1]. The CORTEX dataset was used to demonstrate its effectiveness with large-scale data [S1].

## Sources
[S1] Fast Compressed Segmentation Volumes for Scientific Visualization., https://doi.org/10.1109/tvcg.2023.3326573, fetched 2026-10-26
