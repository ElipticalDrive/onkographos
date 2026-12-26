# Speculative Progressive Raycasting

Also called: Progressive Wavefront Isosurface Raycasting, implicit isosurface rendering algorithm, progressive algorithm for implicit isosurface raycasting, progressive wavefront traversal with ray-block speculation

## Overview
Speculative Progressive Raycasting is a GPU-based algorithm for interactive, memory-constrained visualization of massive implicit isosurfaces [S1]. It solves the problem of rendering large volumes on lightweight devices (e.g., web browsers) by progressively traversing a wavefront of rays through a block-compressed volume, decompressing data on-demand to minimize memory footprint [S1]. It differs from static block-caching methods like BCMC by eliminating explicit triangle mesh storage and processing blocks in a view-dependent wavefront, tying compute costs primarily to image size rather than dataset size [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Volume data compressed using ZFP's fixed-rate compression mode [S1]. Camera position and isovalue $\tau$ [S1].
*   **Output:** Progressive image of the isosurface. Rendering completes when all rays have terminated [S1].

**Data Structures:**
The algorithm maintains several image-sized buffers (width $W$, height $H$) and a GPU-driven LRU cache for decompressed blocks [S1].

1.  **Ray Data Buffer:** Size 16 bytes per-ray [S1].
    *   Fields: Ray direction $\mathbf{d}$ (3 floats), entry $t$ value $t_{entry}$ (1 float) [S1].
2.  **Iterator State Buffer:** Size 32 bytes per-ray [S1].
    *   Fields: $t_{max}$ and current cell IDs for coarse and fine grids [S1].
3.  **RBID Buffer:** Image-sized buffer.
    *   Type: UINT.
    *   Value: Block ID each ray intersects, or `UINT_MAX` if none [S1].
4.  **Macrocell Grid:** Two-level grid constructed on the GPU [S1].
    *   **Fine Grid:** Uses ZFP's $4^3$ block decomposition [S1].
    *   **Coarse Grid:** Groups $4^3$ regions of ZFP blocks to form coarse cells containing $16^3$ voxels [S1].
    *   **Value Range:** Each coarse cell stores the value range $[v_{min}, v_{max}]$ [S1]. This range is computed by combining the range of the cell's blocks with those of its neighbors in the $+x, +y, +z$ directions to prevent cracks from missing values in the dual grid [S1].

**Algorithm Steps:**

1.  **Initialization:**
    *   Upload ZFP-compressed volume data to the GPU [S1].
    *   Construct the two-level macrocell grid on the GPU [S1]. Compute value ranges for coarse cells by combining neighbor ranges in $+x, +y, +z$ to ensure no isovalue is missed due to dual grid boundaries [S1].
    *   Initialize the LRU cache for decompressed blocks [S1].

2.  **Ray Setup (per camera/isovalue change):**
    *   Rasterize the backfaces of the volume's bounding box [S1].
    *   In the fragment shader, compute ray directions $\mathbf{d}$ and entry $t$ values $t_{entry}$ for each pixel [S1].
    *   Write $\mathbf{d}$ and $t_{entry}$ to the Ray Data Buffer (16 bytes/ray) [S1].
    *   Mark rays that miss the volume as terminated [S1].

3.  **Progressive Wavefront Loop:**
    Repeat the following steps until all rays are terminated:

    3.1. **Macrocell Grid Traversal:**
    *   Traverse the two-level macrocell grids using a standard slab-based traversal algorithm [S1].
    *   Skip coarse cells where $\tau \notin [v_{min}, v_{max}]$ [S1].
    *   Upon entering a coarse cell containing $\tau$, traverse the $4^3$ fine grid blocks within it [S1].
    *   Skip fine blocks where $\tau \notin [v_{min}, v_{max}]$ [S1].
    *   If a block containing $\tau$ is found:
        *   Save the current coarse and fine grid iterator states ($t_{max}$ and cell IDs) to the Iterator State Buffer. This prevents precision issues from skipping cells between passes [S1].
        *   Write the block ID to the RBID buffer for this ray [S1].
        *   Mark the ray as having found a block (or terminated if it exits the volume) [S1].

    3.2. **Mark Visible and Active Blocks:**
    *   Identify all blocks referenced in the RBID buffer as **visible** [S1].
    *   Identify all $+x, +y, +z$ neighbors of visible blocks as **active**. Active blocks are required to provide data for the visible block's dual grid to avoid cracks [S1].
    *   Mark all visible and active blocks for decompression [S1].

    3.3. **On-Demand Decompression and Caching:**
    *   For each marked block:
        *   If the block is not in the LRU cache, decompress it using a WebGPU port of ZFP's CUDA decompressor [S1].
        *   Insert the decompressed block into the LRU cache [S1].
        *   If the cache exceeds capacity, evict the least recently used block [S1].

    3.4. **Block Raycasting Kernel Setup:**
    *   Perform stream compaction and parallel sorts to construct arrays of:
        *   Visible block IDs.
        *   Number of rays intersecting each block [S1].
        *   Ray IDs sorted by their block ID [S1].

    3.5. **Block Raycasting and Speculation:**
    *   Launch the block raycasting kernel. Each block processes its assigned rays to find ray-isosurface intersections [S1].
    *   **Speculation:** To fill open compute slots left by terminated rays, traverse additional blocks speculatively along active rays [S1]. A global speculation count determines how many extra blocks to test per active ray [S1]. This increases GPU utilization and accelerates rendering completion [S1].
    *   If a ray intersects the isosurface within the block, mark it as terminated [S1]. Refine the intersection position using linear interpolation or binary search to reduce discretization artifacts [G].

    3.6. **Completion Check:**
    *   Compute the remaining number of active rays [S1].
    *   If zero, rendering is complete.
    *   Display the current image to the user [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global State
zfp_data = None  # ZFP compressed volume buffer
macrocell_grid = None  # Two-level grid with value ranges
lru_cache = {}  # GPU-driven LRU cache for decompressed 4^3 blocks
ray_data = []  # List of dicts: {'direction': (x,y,z), 't_entry': float}
iterator_state = []  # List of dicts: {'t_max': float, 'coarse_id': int, 'fine_id': int}
rbid_buffer = []  # UINT array, block ID or UINT_MAX
is_terminated = []  # Boolean array, per ray
W, H = 0, 0  # Image dimensions
UINT_MAX = 2**32 - 1

def init(volume_data, camera):
    global zfp_data, macrocell_grid, lru_cache, ray_data, iterator_state, rbid_buffer, is_terminated, W, H
    zfp_data = upload_volume_to_gpu(volume_data)  # [G] Standard GPU memory upload
    macrocell_grid = build_two_level_grid(zfp_data)  # [G] Construct coarse (16^3) and fine (4^3) grids
    lru_cache = {}
    ray_data = compute_initial_rays(camera)
    W, H = len(ray_data), len(ray_data[0]) if ray_data else (0, 0)
    num_rays = W * H
    ray_data = ray_data[:num_rays]
    iterator_state = [{'t_max': 0.0, 'coarse_id': 0, 'fine_id': 0} for _ in range(num_rays)]
    rbid_buffer = [UINT_MAX] * num_rays
    is_terminated = [False] * num_rays
    for i in range(num_rays):
        iterator_state[i]['t_max'] = ray_data[i]['t_entry']

def compute_initial_rays(camera):
    rays = []
    for pixel_id in range(W * H):
        ray = compute_ray_from_pixel(camera, pixel_id)  # [G] Rasterize backfaces, compute direction and t_entry
        if ray.intersects_volume():
            rays.append({'direction': ray.direction, 't_entry': ray.t_min})
        else:
            is_terminated[pixel_id] = True
            rays.append(None)
    return rays

def progressive_render(isovalue, speculation_count=1):
    while not all(is_terminated):
        traverse_grid(isovalue)
        
        visible_blocks = set()
        active_blocks = set()
        for i in range(W * H):
            if not is_terminated[i]:
                bid = rbid_buffer[i]
                if bid != UINT_MAX:
                    visible_blocks.add(bid)
                    # [G] Standard neighbor lookup for +x, +y, +z directions
                    active_blocks.add(bid + 1)
                    active_blocks.add(bid + W_block)
                    active_blocks.add(bid + W_block * H_block)
        
        all_blocks = visible_blocks.union(active_blocks)
        
        for bid in all_blocks:
            if bid not in lru_cache:
                decompressed = decompress_zfp(zfp_data, bid)  # [G] WebGPU port of ZFP decompressor
                lru_cache[bid] = decompressed
        
        block_rays = {}
        for i in range(W * H):
            if not is_terminated[i]:
                bid = rbid_buffer[i]
                if bid not in block_rays:
                    block_rays[bid] = []
                block_rays[bid].append(i)
        
        execute_block_raycasting_kernel(block_rays, speculation_count, isovalue)
        
        is_terminated = [ray is None or ray.get('intersected', False) for ray in ray_data]
        display_image()  # [G] Display current image

def traverse_grid(isovalue):
    for i in range(W * H):
        if is_terminated[i]:
            continue
        
        state = iterator_state[i]
        ray_dir = ray_data[i]['direction']
        t_current = state['t_max']
        
        coarse_id = state['coarse_id']
        while coarse_id is not None:
            coarse_cell = macrocell_grid.coarse[coarse_id]
            if isovalue not in coarse_cell.value_range:
                coarse_id = next_coarse_cell(coarse_id, ray_dir, t_current)  # [G] Amanatides & Woo step
                continue
            
            fine_id = state['fine_id']
            while fine_id is not None:
                fine_block = macrocell_grid.fine[fine_id]
                if isovalue not in fine_block.value_range:
                    fine_id = next_fine_cell(fine_id, ray_dir, t_current)  # [G] Amanatides & Woo step
                    continue
                
                rbid_buffer[i] = fine_block.id
                state['t_max'] = t_current
                state['coarse_id'] = coarse_id
                state['fine_id'] = fine_id
                break 
            
            if rbid_buffer[i] != UINT_MAX:
                break 
            
            coarse_id = next_coarse_cell(coarse_id, ray_dir, t_current)
        
        if rbid_buffer[i] == UINT_MAX:
            is_terminated[i] = True

def execute_block_raycasting_kernel(block_rays, speculation_count, isovalue):
    for block_id, rays in block_rays.items():
        decompressed_block = lru_cache.get(block_id)
        for ray_idx in rays:
            if is_terminated[ray_idx]:
                continue
            
            hit_t = intersect_isosurface(ray_data[ray_idx], decompressed_block, isovalue)  # [G] Ray-isosurface intersection
            
            if hit_t is not None:
                is_terminated[ray_idx] = True
            else:
                for _ in range(speculation_count):
                    next_block_id = get_next_block_along_ray(ray_data[ray_idx])  # [G] Speculative traversal
                    if next_block_id is not None:
                        next_decompressed = lru_cache.get(next_block_id) or decompress_zfp(zfp_data, next_block_id)
                        hit_t = intersect_isosurface(ray_data[ray_idx], next_decompressed, isovalue)
                        if hit_t is not None:
                            is_terminated[ray_idx] = True
                            break
```

## Operating characteristics
*   **Time Complexity:** Tied to image size ($W \times H$) and number of passes, not dataset size. Each pass processes active rays and visible blocks [S1].
*   **Memory Complexity:** Proportional to the number of active blocks in the LRU cache, which is significantly smaller than the total dataset. Achieves up to 5.7× reduction in overall memory use and 8.4× reduction in data decompressed compared to BCMC [S1].
*   **Performance:** On an RTX 3080 at 1280×720, the Richtmyer-Meshkov dataset averages 264ms per-pass and 1.2s total render time [S1].
*   **Strengths:**
    *   Enables interactive visualization of massive volumes (up to 8.05B voxels) on lightweight devices (XPS 13, M1 Mac Mini) [S1].
    *   Runs entirely on the GPU (WebGPU), eliminating CPU communication bottlenecks [S1].
    *   Progressive rendering improves interactivity by displaying the surface after each pass [S1].
*   **Limitations:**
    *   Does not scale down well to small datasets; overhead may make it slower than BCMC on small volumes like Plasma or Chameleon [S1].
    *   Uses a global speculation count for all rays, which is restrictive; tracking a per-ray speculation count might increase utilization but adds complexity and overhead [S1].
    *   Precision issues in tracking $t$ values can cause cells to be skipped if iterator states are not saved/restored [S1].

## Background
The algorithm was introduced in 2023 [S1]. It addresses the memory constraints of lightweight end-user devices when visualizing massive datasets produced by modern simulations [S1]. It builds on prior work in ray-guided large volume rendering and implicit isosurface extraction, specifically improving upon the Brick Cache Memory Constrained (BCMC) algorithm by eliminating explicit triangle mesh storage and using a view-dependent wavefront traversal [S1]. The implementation targets WebGPU/WebAssembly environments for browser-based visualization [S1].

## Sources
[S1] Speculative Progressive Raycasting for Memory Constrained Isosurface Visualization of Massive Volumes, https://doi.org/10.48550/arxiv.2309.10212, fetched 2026-10-26
