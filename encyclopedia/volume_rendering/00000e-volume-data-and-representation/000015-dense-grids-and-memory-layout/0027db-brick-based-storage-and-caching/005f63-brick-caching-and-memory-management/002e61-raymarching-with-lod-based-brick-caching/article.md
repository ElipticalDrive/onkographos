# Raymarching with LOD-based Brick Caching

Also called: Brick Caching and Decoding, Compressed Segmentation Volume (CSV) Visualization

## Overview
This method renders Compressed Segmentation Volumes (CSVs) by raymarching one ray per pixel, decompressing bricks on-demand at the required Level of Detail (LOD), and storing them in a GPU cache to exploit temporal coherency [S1]. It distinguishes itself from siblings like [Brick Caching with LRU Replacement](879-brick-caching-with-lru-replacement.md) by using a stack-based cache allocation with atomic counters and omitting superblock concepts, and from [Multi-Level Cache and Prefetching](4631-multi-level-cache-and-prefetching.md) by explicitly supporting a one-frame decompression lag and detail separation between CPU and GPU memory [S1].

## How it works
**Inputs:** Compressed CSV data (palette and compressed voxel data), Transfer Function (TF), camera position and orientation, current frame index [S1].
**Outputs:** Rendered image with opacity and color [S1].

**Data Structures:**
1. **Cache Pool:** A pool of base elements, each representing $2^3$ voxels [S1].
2. **Blocks:** Formed from contiguous base elements [S1].
3. **Stacks ($S_l$):** One stack per LOD level $l \in \{1, \dots, N\}$ storing indices of free blocks [S1].
4. **Cache Top Pointer:** A shared atomic pointer indicating the next available base element in the pool [S1].
5. **Request Buffer:** A list of brick indices requiring fine detail data [S1].
6. **Visibility Flags:** Per-brick flags indicating if the brick is visible for the current TF [S1].

**Parameters:**
* **LOD Selection:** Target approximately one voxel per pixel on screen, determined by the distance from the brick's center to the camera [S1].
* **Opacity Threshold:** User-defined threshold for sending shadow rays [S1].
* **Upload Buffer Size:** 8 MB for streaming fine detail data from CPU to GPU [S1].
* **Frame Lag:** One frame allowed for decompression requests [S1].

**Steps:**

1. **Raymarching and LOD Determination:** For each pixel, cast a ray [S1]. For each intersected brick, determine the required LOD $l$ based on the distance from the brick's center to the camera, targeting approximately one voxel per pixel on screen [S1].
2. **Empty-Space Skipping:** Check the brick's palette [S1]. If no palette entry maps to an opacity $> 0$ according to the TF, skip the brick entirely (do not request cache or decompress) [S1].
3. **Cache Request (One-Frame Lag):** If the required LOD $l$ is not in the cache, request it for the *next* frame [S1]. If the brick is not yet decompressed in the next frame, fall back to the coarsest LOD (stored as the first palette entry, directly accessible) [S1]. Flag the brick as "requested" for the next frame [S1]. Threads write requested LODs in parallel [S1]. Since LOD depends only on the brick's center, these values are identical between threads and no race conditions occur [S1].
4. **Shading:** March through the decompressed brick at the available LOD [S1]. For hit voxels with opacity above the user-defined threshold, send an additional shadow ray [S1]. Optionally approximate ambient occlusion by accumulating shadow rays over time [S1].
5. **Cache Assignment (Post-Frame):** After rendering the current frame, prepare for the next [S1]:
   a. **Visibility Test:** Test requested bricks against the TF [S1]. Mark visible bricks with ascending indices (one sequence per block size) [S1].
   b. **Eviction:** Bricks already in the cache that became invisible (due to TF or ray miss) are evicted [S1]. Their blocks are pushed onto the respective stack $S_l$ [S1].
   c. **Allocation Check:** For each level $l$, check if stack $S_l$ has enough free blocks for all visible requests [S1].
   d. **New Allocation:** If $S_l$ is insufficient, atomically advance the shared cache top pointer by $l$ to allocate new base elements, forming new blocks of size $2^{3l}$ [S1].
   e. **Cache Rebuild:** If no free base elements are available (fragmentation), rebuild the cache: clear all blocks and stacks, and re-decompress all visible bricks [S1].
   f. **Detail Separation Check:** Determine if fine detail levels (stored in CPU memory) are needed [S1]. Add brick indices to the request buffer [S1].
6. **Decompression:** Decompress requested bricks in parallel on the GPU and store results in the assigned cache locations [S1].
7. **Data Streaming (Detail Separation):** Transfer the request buffer to CPU memory [S1]. Generate a buffer of requested detail levels in parallel to rendering the next frame [S1]. Asynchronously upload to GPU memory [S1]. If upload is incomplete for the next frame, decompress only up to the finest available level in GPU memory, or predictively upload for bricks close to the camera [S1]. Discard fine detail data once the brick is decompressed and cached [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global State
cache_pool = []  # List of base elements, each 2^3 voxels
cache_top = 0    # Atomic pointer to next available base element
stacks = {l: [] for l in range(1, N + 1)}  # Stacks of free block indices per LOD
brick_info = {}  # Map: brick_id -> {visible: bool, lod: int, cache_block_idx: int, requested_next_frame: bool}
request_buffer = []  # List of brick IDs needing fine detail data

def render_frame(camera, tf, current_frame_idx):
    # 1. Raymarching and LOD Determination
    for pixel in screen_pixels:
        ray = cast_ray(pixel, camera)  # Standard ray generation
        for brick in intersected_bricks(ray):  # Standard grid traversal
            # 2. Empty-Space Skipping
            if not is_visible_in_tf(brick.palette, tf):
                continue

            # 3. LOD Determination
            lod = determine_lod(brick.center, camera)  # Based on distance for ~1 voxel/pixel [S1]

            # 4. Cache Request (One-Frame Lag)
            if brick.id not in brick_info or brick_info[brick.id].cache_block_idx is None:
                brick_info[brick.id] = {
                    'visible': True, 'lod': lod,
                    'cache_block_idx': None, 'requested_next_frame': True
                }
            else:
                brick_info[brick.id]['requested_next_frame'] = True

            # Use available LOD (fallback to coarsest LOD 0 if not decompressed)
            available_lod = get_available_lod(brick.id)
            brick_data = decompress_cached_or_palette(brick, available_lod)

            # 5. Shading
            for voxel in march_ray(ray, brick_data):  # Standard volume marching
                if voxel.opacity > opacity_threshold:
                    shadow_ray = cast_shadow_ray(voxel)  # Standard shadow ray
                    accumulate_ao(shadow_ray)  # Standard AO accumulation

    # 6. Cache Assignment for Next Frame
    assign_cache_for_next_frame(tf)

def assign_cache_for_next_frame(tf):
    global cache_top

    # Identify visible bricks for next frame and evict invisible ones
    visible_bricks = []
    for brick_id, info in brick_info.items():
        if info.get('requested_next_frame', False):
            if is_visible_in_tf(get_brick_palette(brick_id), tf):
                visible_bricks.append(brick_id)
            else:
                # Eviction: push block back to stack
                if info['cache_block_idx'] is not None:
                    push_to_stack(info['lod'], info['cache_block_idx'])
                info['visible'] = False

    # Count bricks per LOD
    lod_counts = {l: 0 for l in range(1, N + 1)}
    for brick_id in visible_bricks:
        lod_counts[brick_info[brick_id]['lod']] += 1

    # Allocation Check & New Allocation
    for lod, count in lod_counts.items():
        free_blocks = len(stacks[lod])
        needed = count - free_blocks

        if needed > 0:
            new_blocks = allocate_blocks_from_pool(lod, needed)
            if new_blocks < needed:
                # Rebuild cache if insufficient base elements
                rebuild_cache(visible_bricks)
                return

            for _ in range(new_blocks):
                stacks[lod].append(new_block_index())

        # Assign blocks to bricks
        assign_blocks_to_bricks(visible_bricks, lod)

    # 7. Decompression
    decompress_requested_bricks(visible_bricks)

    # 8. Detail Separation Streaming
    stream_fine_details(visible_bricks)

def allocate_blocks_from_pool(lod, count):
    global cache_top
    allocated = 0
    for _ in range(count):
        if cache_top + lod > len(cache_pool):
            break
        block_idx = cache_top
        cache_top += lod  # Advance pointer by l as per source specification
        allocated += 1
    return allocated

def rebuild_cache(visible_bricks):
    global cache_top, stacks, cache_pool
    cache_pool = []
    cache_top = 0
    stacks = {l: [] for l in range(1, N + 1)}
    for brick_id in visible_bricks:
        lod = brick_info[brick_id]['lod']
        decompress_and_cache(brick_id, lod)

# Helper definitions (standard graphics operations or explicit implementations)
def cast_ray(pixel, camera): return standard_ray_generation(pixel, camera)  # Not specified in sources
def intersected_bricks(ray): return standard_grid_traversal(ray)  # Not specified in sources
def is_visible_in_tf(palette, tf): return any(tf[label] > 0 for label in palette)
def determine_lod(center, camera): return max(0, min(N, int(log2(distance(center, camera)))))  # Approximation for ~1 voxel/pixel [G]
def get_available_lod(brick_id): return brick_info[brick_id]['lod'] if brick_info[brick_id]['cache_block_idx'] is not None else 0
def decompress_cached_or_palette(brick, lod): return decompress(brick, lod)  # Not specified in sources
def march_ray(ray, brick_data): return standard_volume_marching(ray, brick_data)  # Not specified in sources
def cast_shadow_ray(voxel): return standard_shadow_ray(voxel)  # Not specified in sources
def accumulate_ao(shadow_ray): standard_ao_accumulation(shadow_ray)  # Not specified in sources
def push_to_stack(lod, block_idx): stacks[lod].append(block_idx)
def new_block_index(): return len(cache_pool)
def assign_blocks_to_bricks(visible_bricks, lod): standard_block_assignment(visible_bricks, lod, stacks[lod])  # Not specified in sources
def decompress_requested_bricks(visible_bricks): standard_parallel_decompression(visible_bricks)  # Not specified in sources
def stream_fine_details(visible_bricks): standard_async_upload(request_buffer)  # Not specified in sources
def get_brick_palette(brick_id): return brick_data[brick_id].palette
```

## Operating characteristics
* **Time Complexity:** Not given in the sources. Decompression is parallelized on the GPU [S1].
* **Memory Complexity:** Not given in the sources. Cache size depends on visible bricks [S1].
* **Performance:** On the CORTEX dataset (6144x9216x4096), L0 (finest) memory consumption is 9.2 GB, while all other levels take 4.3 GB [S1]. The 8 MB upload buffer is sufficient in most frames [S1].
* **Strengths:** Exploits temporal coherency; handles very large CSVs via detail separation; efficient empty-space skipping via palettes [S1].
* **Limitations:** One-frame lag may cause artifacts if frame rate is low; cache rebuild is expensive but rare [S1].
* **When to use:** Large segmentation volumes with temporal coherence in camera movement [S1].
* **When not to use:** Scenes with rapid, non-coherent camera changes or static scenes where all data fits in GPU memory without streaming overhead [G].

## Background
The method was introduced in the context of Compressed Segmentation Volumes (CSVs) for scientific visualization [S1]. It builds on the Shading Atlas Streaming (SAS) architecture but modifies cache assignment and omits superblock concepts [S1]. The work references Jönsson et al. for basic raymarching techniques [S1].

## Sources
[S1] Fast Compressed Segmentation Volumes for Scientific Visualization., https://doi.org/10.1109/tvcg.2023.3326573, fetched 2026-10-26
