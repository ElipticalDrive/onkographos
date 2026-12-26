# Tile-Based Rasterization
Also called: CUDA tile rasterization
## Overview
Tile-Based Rasterization is a GPU rendering primitive that processes screen tiles in parallel by launching one CUDA thread block per tile to blend splats in front-to-back order [S1]. It partitions the rasterization workload across independent thread blocks, each responsible for a fixed grid of pixels [S1].
## How it works
**Inputs and Outputs:**
- Input: A list of splats (e.g., 3D Gaussians) pre-sorted or binned by tile ID [G].
- Output: The final color and opacity for each pixel within the tile [G].

**Data Structures:**
- **Shared Memory:** A buffer sized to hold 128 splats for the current batch [S1].
- **Thread Block:** Configured with 256 threads arranged in a $16 \times 16$ grid, corresponding to a $16 \times 16$ pixel tile [S1].

**Steps:**
1. **Tile Assignment:** Each thread block is assigned a unique tile ID and the corresponding range of splats [G].
2. **Ping-Pong Blending Loop:** The thread block executes a loop to process all splats assigned to the tile, alternating between two phases [S1]:
   - **Phase 1 (Load):** 128 threads load the next batch of 128 splats from global memory into shared memory [S1].
   - **Phase 2 (Blend):** All 256 threads iterate through the 128 loaded splats to blend them together in front-to-back order [S1].
3. **Repeat:** Steps 2.1 and 2.2 repeat until all splats for the tile are processed [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard operations used:
# sync_threads(): Blocks until all threads in the block reach this point [G].
# compute_alpha(splat, pixel_idx): Returns the projected alpha contribution of the splat to the pixel [G].

def tile_rasterization(splat_data, tile_splat_indices, output_buffer, tile_size=16):
    num_threads = tile_size * tile_size  # 256
    load_threads = 128
    batch_size = 128
    start_idx, end_idx = tile_splat_indices
    current_idx = start_idx

    # Local pixel buffers for the tile
    pixel_color = [0.0] * num_threads
    pixel_opacity = [0.0] * num_threads
    shared_batch = [None] * batch_size

    while current_idx < end_idx:
        # Phase 1: Load batch into shared memory
        for i in range(load_threads):
            if current_idx + i < end_idx:
                shared_batch[i] = splat_data[current_idx + i]
            else:
                shared_batch[i] = None
        sync_threads()

        # Phase 2: All threads iterate and blend
        for i in range(batch_size):
            splat = shared_batch[i]
            if splat is None:
                break
            # Standard front-to-back alpha blending for each pixel in the tile [G]
            for p in range(num_threads):
                alpha = compute_alpha(splat, p)
                if alpha > 0.0:
                    pixel_color[p] = pixel_color[p] * (1.0 - alpha) + splat.color * alpha
                    pixel_opacity[p] = pixel_opacity[p] * (1.0 - alpha) + alpha
        sync_threads()
        current_idx += batch_size

    # Write results to global memory
    for p in range(num_threads):
        output_buffer[...] = pixel_color[p] / max(pixel_opacity[p], 1e-6)
```

**Parameters:**
- Tile size: $16 \times 16$ pixels (256 threads) [S1].
- Batch size for loading: 128 splats [S1].

**Edge Cases:**
- **Fewer than 128 splats remaining:** The load phase checks bounds and stores `None` for missing splats, which the blend phase skips [G].
- **No splats for a tile:** The loop condition `current_idx < end_idx` handles this, skipping processing [G].

## Subtopics

### [Binned Raster Traversal](10295-binned-raster-traversal.md)
Binned Raster Traversal is a GPU-accelerated rasterization method for Gaussian splatting that replaces the global depth-sorted scan of the baseline with a tile-local, bin-based linear scan. It solves the performance bottleneck of global sorting by partitioning the pair stream into coarse bins per tile, allowing each CUDA thread block to process a contiguous interval of pre-ordered data without per-bin branching. Unlike the baseline which scans a single globally depth-sorted range, this method scans the concatenation of $K$ coarse bins laid out back to back in front-to-back bin order.

### [RasterizeTile](23035-rasterizetile.md)
RasterizeTile is the core kernel for processing a single screen tile in tiled parallel compositing architectures, specifically designed to decouple variable-rate mask compaction from fixed-rate blending. Unlike sibling methods that process gaussians in a fixed order or without explicit buffering, RasterizeTile ensures that blending always consumes a fixed batch size $B_d$ from local shared memory, stabilizing performance across varying scene densities.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of splats assigned to the tile, $O(N_{tile})$ [G].
- **Memory Complexity:** $O(1)$ per thread block, dominated by the shared memory buffer for 128 splats and the tile's pixel buffers [G].
- **Performance:** High throughput on GPUs due to coalesced memory access and parallel blending [G]. Performance is sensitive to tile size and splat density [G].
- **Strengths:** Efficient parallelism, reduced global memory traffic via shared memory, simple synchronization model [G].
- **Limitations:** Requires pre-sorting or binning of splats by tile [G]. Performance may degrade if splat distribution is highly uneven across tiles [G].

## Background
Tile-Based Rasterization adapts the original 3D Gaussian Splatting rasterization approach for tiled parallel execution on GPUs [S1]. It is implemented in systems such as Splatshop to efficiently edit and render large Gaussian splat models [S1].
## Sources
[S1] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
