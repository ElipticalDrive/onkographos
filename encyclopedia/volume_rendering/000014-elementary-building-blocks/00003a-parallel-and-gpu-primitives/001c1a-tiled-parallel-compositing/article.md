# Tiled Parallel Compositing

Also called: Image-space tiling, Tile-based rendering

## Overview
Tiled Parallel Compositing is a memory layout and processing strategy that divides an image into smaller, disjoint subrects (tiles) to improve cache hit rates during traversal and to enable lock-free parallel processing [S1, unofficial][S2, unofficial]. It solves the problem of cache thrashing in linear memory layouts by grouping spatially adjacent pixels into fixed-size blocks [S1, unofficial], and enables lock-free parallel processing on CPUs by partitioning the framebuffer into disjoint tiles that eliminate write conflicts [S2, unofficial]. It is distinguished from [Parallel Direct Compositing](3201-parallel-direct-compositing.md) by its explicit spatial decomposition into fixed-size blocks that guarantee no write conflicts between threads, whereas direct compositing often relies on atomic operations or more complex synchronization primitives [G].

## How it works
**Inputs:**
- Image width $W$ and height $H$ in pixels. [G]
- Tile width $tileW$ and tile height $tileH$ in pixels. [S1, unofficial]
- Pointer to the image data buffer (linear memory). [G]
- List of primitives (e.g., splats) with projected bounding boxes and attributes. [S2, unofficial]
- Bin offsets mapping tile indices to primitive ranges. [S2, unofficial]

**Outputs:**
- Modified image buffer with composited results. [G]

**Data Structures:**
- **Image Buffer:** A linear array of pixel values. The layout is tiled, not linear row-major. [S1, unofficial]
- **Tile Bins:** A structure containing offset arrays (e.g., `bins.offsets`) where `bins.offsets[tile_idx]` and `bins.offsets[tile_idx + 1]` define the range of primitive indices belonging to tile `tile_idx`. [S2, unofficial]
- **Scratch Buffers:** Temporary storage for intermediate data, such as sorted projected primitives (`sort_aux`) or tile-specific metadata (`tiles`) [S2, unofficial].

**Parameters:**
- $tileW$: Width of a tile in pixels. Must be a power of 2. Typical value: 4 [S1, unofficial].
- $tileH$: Height of a tile in pixels. Must be a power of 2. Typical value: 4 [S1, unofficial].
- Note: Images must be padded so that $W$ and $H$ are multiples of $tileW$ and $tileH$ respectively [S1, unofficial].

**Steps:**

1. **Calculate Tile Grid Dimensions:**
   Compute the number of tiles along the width:
   $$ widthInTiles = \frac{W + tileW - 1}{tileW} $$
   (Integer division with ceiling) [S1, unofficial].

2. **Parallel Tile Iteration:**
   Iterate over all tile indices in parallel using a thread pool or parallel iterator [S2, unofficial].

3. **Tile Coordinate and Bounds Calculation:**
   For each tile index $t$:
   - Calculate tile coordinates $(tileX, tileY)$:
     $$ tileX = t \pmod{widthInTiles} $$
     $$ tileY = \lfloor t / widthInTiles \rfloor $$
   - Calculate pixel bounds for the tile within the image:
     $$ px0 = tileX \times tileW $$
     $$ py0 = tileY \times tileH $$
     $$ px1 = \min(px0 + tileW - 1, W - 1) $$
     $$ py1 = \min(py0 + tileH - 1, H - 1) $$
   - If $px0 > px1$ or $py0 > py1$, the tile is invalid; return immediately [S2, unofficial].

4. **Primitive Range Retrieval:**
   - Retrieve the start and end indices for primitives assigned to this tile from the bin offsets:
     $$ start = bins.offsets[t] $$
     $$ end = bins.offsets[t + 1] $$
   - If $start == end$, the tile has no primitives; return immediately [S2, unofficial].

5. **Primitive Processing:**
   For each primitive index $sid$ from $start$ to $end - 1$:
   - Retrieve the projected primitive $p$ using an unchecked access method [S2, unofficial].
   - Get the primitive's bounding box $[bx0, by0, bx1, by1]$ [S2, unofficial].
   - Calculate the intersection of the primitive's bounding box with the tile's pixel bounds $[px0, py0, px1, py1]$:
     $$ x0 = \max(bx0, px0) $$
     $$ y0 = \max(by0, py0) $$
     $$ x1 = \min(bx1, px1) $$
     $$ y1 = \min(by1, py1) $$
   - If $x0 > x1$ or $y0 > y1$, the primitive does not intersect the tile; continue to the next primitive [S2, unofficial].
   - Call the compositing function for the region defined by $[x0, y0, x1, y1]$ using the primitive $p$ [S2, unofficial].

6. **Pixel Addressing (Internal to Compositing Function):**
   When writing to a specific pixel $(x, y)$ within the tile:
   - Calculate intra-tile coordinates:
     $$ inTileX = x \pmod{tileW} $$
     $$ inTileY = y \pmod{tileH} $$
   - Compute the linear index in the tiled memory layout:
     $$ index = (tileY \times widthInTiles + tileX) \times (tileW \times tileH) + inTileY \times tileW + inTileX $$
   - Access the pixel at `image[index]` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tiled_parallel_compositing(image, width, height, tile_w, tile_h, bins, projected_primitives):
    """
    image: mutable buffer of pixel values, tiled layout.
    width, height: dimensions of the image.
    tile_w, tile_h: dimensions of tiles (powers of 2).
    bins: object with offsets array. bins.offsets[t] is start, bins.offsets[t+1] is end.
    projected_primitives: list of projected primitive data.
    """
    # 1. Calculate tile grid dimensions
    width_in_tiles = (width + tile_w - 1) // tile_w
    height_in_tiles = (height + tile_h - 1) // tile_h
    total_tiles = width_in_tiles * height_in_tiles

    # 2. Parallel iteration over tiles
    # In a real implementation, this loop is parallelized (e.g., using rayon, OpenMP, CUDA threads)
    for tile_idx in range(total_tiles):
        # 3. Tile coordinates
        tile_x = tile_idx % width_in_tiles
        tile_y = tile_idx // width_in_tiles

        # Pixel bounds for this tile
        px0 = tile_x * tile_w
        py0 = tile_y * tile_h
        px1 = min(px0 + tile_w - 1, width - 1)
        py1 = min(py0 + tile_h - 1, height - 1)

        # Check validity
        if px0 > px1 or py0 > py1:
            continue

        # 4. Retrieve primitive range
        start_idx = bins.offsets[tile_idx]
        end_idx = bins.offsets[tile_idx + 1]

        if start_idx == end_idx:
            continue

        # 5. Process primitives
        for sid in range(start_idx, end_idx):
            p = projected_primitives[sid]
            bx0, by0, bx1, by1 = p.bounding_box

            # Intersection with tile bounds
            x0 = max(bx0, px0)
            y0 = max(by0, py0)
            x1 = min(bx1, px1)
            y1 = min(by1, py1)

            if x0 > x1 or y0 > y1:
                continue

            # Composite splat into the tile region
            composite_splat_region(image, p, width, tile_w, tile_h, width_in_tiles, x0, y0, x1, y1)

def composite_splat_region(image, splat, width, tile_w, tile_h, width_in_tiles, x0, y0, x1, y1):
    """
    Composites a single splat into the specified pixel range [x0, x1] x [y0, y1].
    Assumes the caller has already verified the range is within the tile bounds.
    """
    # Determine tile coordinates for the region (all pixels in this call belong to the same tile)
    tile_x = x0 // tile_w
    tile_y = y0 // tile_h
    
    # Precompute tile base index
    tile_base_idx = (tile_y * width_in_tiles + tile_x) * (tile_w * tile_h)

    for y in range(y0, y1 + 1):
        in_tile_y = y % tile_h
        row_offset = tile_base_idx + in_tile_y * tile_w
        
        for x in range(x0, x1 + 1):
            in_tile_x = x % tile_w
            pixel_idx = row_offset + in_tile_x
            
            # [G] Standard front-to-back alpha compositing logic goes here
            # e.g., image[pixel_idx] = blend(image[pixel_idx], splat.color, splat.alpha)
            pass
```

**Edge Cases and Pitfalls:**
- **Padding:** Images must be padded so that widths and heights are multiples of tile dimensions (e.g., 4 for 4x4 tiles) [S1, unofficial].
- **Concurrency Safety:** In languages with strict borrowing rules (e.g., Rust), multiple threads cannot hold mutable references to the same buffer. This is handled by wrapping the raw pointer in a `Send + Sync` newtype (e.g., `FbPtr(*mut (Vec3, f32))`) and relying on the geometric guarantee that tile $(tx, ty)$ only writes to pixels $[tx \times 16 .. (tx+1) \times 16, ty \times 16 .. (ty+1) \times 16]$ [S2, unofficial].
- **Precision:** Division and modulo operations for tile addressing are computationally more expensive than linear indexing but are optimized in hardware [S1, unofficial].

## Subtopics

### [Tile-Based Alpha Compositing](1215-tile-based-alpha-compositing.md)
Processes semi-transparent primitives in depth order within disjoint tiles, allowing independent processing without synchronization.

### [Dynamic Load Balancing via Tile Queue](1763-dynamic-load-balancing-via-tile-queue.md)
Dynamically distributes tiles to idle processors to handle varying isosurface complexity, unlike static partitioning.

### [Adaptive Tile Sizing](1805-adaptive-tile-sizing.md)
Selects tile dimensions based on pixel count to balance memory access and computational load, treating size as a tunable parameter.

### [Tile Boundary Computation Setup](2678-tile-boundary-computation-setup.md)
Initializes data structures and computes spatial extents for each tile using compute shaders.

### [Parallel Image Assembly](3271-parallel-image-assembly.md)
Combines sub-images rendered by independent threads into a final image using spatial compositing.

### [Multi-Threaded Tile-Based Rendering](3784-multi-threaded-tile-based-rendering.md)
Divides screen height into tiles processed by separate threads on multi-core CPUs.

### [Tile-Based Wave Synchronization](5069-tile-based-wave-synchronization.md)
Manages tile assignment using wave indices and tokens to enforce synchronization barriers.

### [Tile-Grouping Architecture](7327-tile-grouping-architecture.md)
Merges adjacent tiles to reduce sorting overhead in 3D Gaussian Splatting rasterization.

### [Parallel Binary-Swap Compositing](10844-parallel-binary-swap-compositing.md)
Iteratively pairs processors to exchange and composite subimages without global synchronization.

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of pixels, plus overhead for binning and tile management. [G]
- **Memory Complexity:** $O(W \times H)$ for the image buffer, plus $O(T)$ for tile metadata and $O(P)$ for primitive bins, where $T$ is the number of tiles and $P$ is the number of primitives. [G]
- **Performance:** Improves cache hit rates for traversals in both directions by ensuring that spatially adjacent pixels are stored in contiguous cache lines (e.g., 4x4 tiles fit 64-byte cache lines for 32bpp textures) [S1, unofficial]. Enables lock-free parallel processing on CPUs by eliminating write conflicts between tiles [S2, unofficial].
- **Strengths:** Zero synchronization overhead between tiles, no atomics required, high cache efficiency, scalable to large images. [S2, unofficial]
- **Limitations:** Requires padding for non-multiple dimensions, potential load imbalance if primitives are unevenly distributed across tiles, overhead of calculating tile indices. [S1, unofficial]
- **When to use:** High-performance volume rendering or splatting where cache efficiency and parallel scalability are critical, and primitives can be efficiently binned into tiles. [G]
- **When not to use:** Scenes with extremely uneven primitive distribution that cannot be rebinned efficiently, or when memory overhead for padding and metadata is prohibitive. [G]

## Background
Tiling was introduced as a memory layout technique to optimize hardware cache usage, with specific details depending on the memory subsystem internals [S1, unofficial]. The concept of dividing images into tiles for parallel processing has been widely adopted in GPU rendering pipelines and CPU-based parallel rendering systems to avoid synchronization bottlenecks [S2, unofficial]. The technique has been applied to modern rendering workloads such as Gaussian Splatting to optimize memory access patterns [S2, unofficial].

## Sources
[S1] Texture tiling and swizzling | The ryg blog, https://fgiesen.wordpress.com/2011/01/17/texture-tiling-and-swizzling/, fetched 2026-10-26 (unofficial)
[S2] Tsplat – Run Gaussian splatting in your terminal, https://github.com/darshanmakwana412/tsplat, fetched 2026-10-26 (unofficial)
