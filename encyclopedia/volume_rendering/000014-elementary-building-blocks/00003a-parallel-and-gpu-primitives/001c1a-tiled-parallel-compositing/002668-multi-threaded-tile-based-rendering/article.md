# Multi-Threaded Tile-Based Rendering

Also called: threaded rasterization

## Overview
Multi-Threaded Tile-Based Rendering is a rendering strategy that divides the screen height into tiles and processes each tile in a separate thread to parallelize the rasterization workload [S1, unofficial]. It solves the problem of rendering large scenes or high-resolution images by exploiting parallelism in screen space, assigning tasks associated with specific screen regions to different processors [S1, unofficial]. It builds on [Tiled Parallel Compositing](1192-tiled-parallel-compositing.md) by applying the tile decomposition specifically to the rasterization stage on multi-core CPUs [G].

## How it works
**Inputs:**
- Image height in pixels ($H$) [S1, unofficial].
- Available hardware concurrency ($N_{hw}$) [S1, unofficial].
- Rasterization function capable of processing a rectangular screen region [G].

**Outputs:**
- Final composited image buffer.

**Data Structures:**
- `Tile`: A struct defining the rectangular region of the screen to render.
  - Fields: `x_min`, `x_max`, `y_min`, `y_max` (integers) [S1, unofficial].
  - Layout: Four integer fields representing the boundaries of the tile [S1, unofficial].

**Algorithm Steps:**
1. **Determine Thread Count:**
   Calculate the number of threads to use.
   $$ N_{threads} = \max(1, N_{hw}) $$
   Where $N_{hw}$ is the result of `std::thread::hardware_concurrency()` [S1, unofficial]. If $N_{hw}$ returns 0, $N_{threads}$ is set to 1 to avoid division by zero or empty thread vectors [S1, unofficial].

2. **Calculate Tile Height:**
   Divide the image height by the number of threads.
   $$ H_{tile} = \lfloor H / N_{threads} \rfloor $$
   The sources imply integer division for the base height [S1, unofficial].

3. **Create and Launch Threads:**
   For each thread index $i$ from $0$ to $N_{threads} - 1$:
   - Define the vertical range $[y_{min}, y_{max}]$ [S1, unofficial].
   - $y_{min} = i \times H_{tile}$
   - If $i == N_{threads} - 1$ (the last thread):
     - $y_{max} = H - 1$ (inclusive upper bound) [S1, unofficial].
   - Else:
     - $y_{max} = (i + 1) \times H_{tile} - 1$ (inclusive upper bound) [S1, unofficial].
   - Define horizontal range $[x_{min}, x_{max}]$ covering the full width of the image (e.g., $0$ to $W-1$) [S1, unofficial].
   - Construct a `Tile` struct with these coordinates [S1, unofficial].
   - Launch the `renderTile` function in a new thread, passing the `Tile` struct [S1, unofficial].

4. **Join Threads:**
   Wait for all worker threads to complete execution [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import threading

def render_tile(tile):
    # [G] Rasterization logic for the tile region is not detailed in the sources.
    pass

def multi_threaded_tile_rendering(image_height, image_width):
    # 1. Determine thread count
    hw_concurrency = __import__('os').cpu_count() or 1
    num_threads = max(1, hw_concurrency)
    
    # 2. Calculate tile height
    tile_height = image_height // num_threads
    
    threads = []
    
    # 3. Create and launch threads
    for i in range(num_threads):
        y_min = i * tile_height
        
        if i == num_threads - 1:
            y_max = image_height - 1
        else:
            y_max = (i + 1) * tile_height - 1
            
        x_min = 0
        x_max = image_width - 1
        
        tile = {
            'x_min': x_min,
            'x_max': x_max,
            'y_min': y_min,
            'y_max': y_max
        }
        
        thread = threading.Thread(target=render_tile, args=(tile,))
        threads.append(thread)
        thread.start()
        
    # 4. Join all worker threads
    for thread in threads:
        thread.join()
```

**Parameters:**
- `image_height`: Resolution of the output buffer.
- `num_threads`: Typically equal to `std::thread::hardware_concurrency()` [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Concurrency:** If `hardware_concurrency()` returns 0, the thread count must be clamped to 1 to prevent division by zero or empty thread vectors [S1, unofficial].
- **Boundary Precision:** The last tile must explicitly handle the remainder of the image height to ensure the entire image is covered, especially if $H$ is not evenly divisible by $N_{threads}$ [S1, unofficial].

## Subtopics

### [Screen Parallel Rendering](5725-screen-parallel-rendering.md)
Screen Parallel Rendering is a parallelization strategy that splits the output image plane (viewport) into independent regions, rendering each region separately before assembling the final image. It solves the problem of rendering large scenes or high-resolution images by exploiting parallelism in screen space, assigning tasks associated with specific screen regions to different processors. Unlike its sibling [Tile-Based Rasterization](5910-tile-based-rasterization.md), which focuses on the rasterization stage, Screen Parallel Rendering is a broader architectural pattern often implemented as a "sort-first" approach where primitives are distributed to processors based on their projected screen location.

### [Tile-Based Rasterization](5910-tile-based-rasterization.md)
Tile-Based Rasterization is a GPU rendering primitive that processes screen tiles in parallel by launching one CUDA thread block per tile to blend splats in front-to-back order. It partitions the rasterization workload across independent thread blocks, each responsible for a fixed grid of pixels.

### Tile-based Parallel Rendering
Tile-based Parallel Rendering is a rendering optimization technique that splits the image into 16x16 tiles to enable parallel alpha blending across GPU processes [S2, unofficial]. It performs a global sort of the Gaussians once, splits the image into 16x16 tiles, and dispatches them to different GPU processes [S2, unofficial]. If a Gaussian overlaps multiple tiles, it is instantiated in all overlapping tiles [S2, unofficial]. This approach achieves 100+ FPS, a significant increase from the initial 5 FPS [S2, unofficial].

### Multithreading with Separate Grids and CSG Merge
Multithreading with Separate Grids and CSG Merge assigns a separate grid to each computational thread and merges grids as threads terminate [S3, unofficial]. It addresses worst-case overlap by fast bucketing of particles into the LeafNodes, leading to optimal spatial partitioning [S3, unofficial]. The merge operation is typically a CSG union, which operates directly on the branches of a VDB tree [S3, unofficial]. Memory overhead is negligible as long as the spatial domains over which the threads operate have little or no overlap [S3, unofficial]. It is implemented using `tbb::parallel_reduce` [S3, unofficial]. Random insertion and deletion are not thread safe in VDB10 because multiple threads might attempt to allocate the same node or even modify the same byte in a bit mask [S3, unofficial].

## Operating characteristics
**Time Complexity:**
- Not given in the sources.

**Memory Complexity:**
- Not given in the sources.

**Measured Performance:**
- In 3D Gaussian Splatting, splitting the image into 16x16 tiles and parallelizing alpha blending increased performance from 5 FPS to 100+ FPS [S2, unofficial].

**Strengths:**
- Effective on CPUs for rasterization tasks [S1, unofficial].
- Simple implementation using standard threading primitives [S1, unofficial].

**Limitations:**
- VDB operations require separate grids per thread to avoid race conditions on node allocation [S3, unofficial].

**When to Use:**
- CPU-based rasterization of large scenes [S1, unofficial].
- When primitives can be efficiently sorted or bucketed into screen regions [S1, unofficial].
- When using VDB trees for level set applications with mesh scan conversion or particle rasterization [S3, unofficial].

**When Not to Use:**
- Not given in the sources.

## Background
Multi-Threaded Tile-Based Rendering originated as a strategy to parallelize CPU rasterization by dividing the screen height into tiles and processing each tile in a separate thread [S1, unofficial]. It is commonly implemented using standard C++ threading libraries like `std::thread` [S1, unofficial]. In the context of sparse volumes, it is often combined with separate grids per thread and CSG merge operations using libraries like Intel TBB (`tbb::parallel_reduce`) to handle dynamic topology in VDB trees [S3, unofficial]. The technique has been adapted in modern rendering pipelines, such as 3D Gaussian Splatting, where tile-based parallel rendering on the GPU (dispatching to different processes) significantly boosted performance [S2, unofficial].

## Sources
[S1] whudsontosh/CPU-Rasterizer, https://github.com/whudsontosh/CPU-Rasterizer, fetched 2026-10-27 (unofficial)
[S2] 3D Gaussian Splatting | Guest Lecture for "Computer Graphics in the AI Era", https://www.youtube.com/watch?v=MBVmQSA24Yk, fetched 2026-10-27 (unofficial)
[S3] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
