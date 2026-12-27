# Parallel Partitioning and Tiling
## Overview
Parallel Partitioning and Tiling decomposes volume rendering workloads into smaller units distributed across processing threads or cores [G]. It addresses uneven computational load and memory bandwidth bottlenecks by mapping data elements or screen regions to parallel execution units [G]. It differs from sibling methods like [Tiled Parallel Compositing](1192-tiled-parallel-compositing.md) by focusing on initial decomposition and load-balancing mechanisms rather than the final compositing stage, and from [Multipass Partitioning (MPP)](9704-multipass-partitioning-mpp.md) by typically employing static or semi-static partitioning schemes [G].

## Shared principles
See [Parallel and GPU primitives](771-parallel-and-gpu-primitives.md) for the family's shared principles.

## Subtopics

### [Y-Bucket Parallelization](2108-y-bucket-parallelization.md)
A two-pass parallel algorithm for direct volume rendering that groups polygons representing isosurfaces or volume slices into scanline-based "y-buckets" to maximize coherence and avoid the difficulties of ray-casting intersecting cells. It solves the problem of rendering irregular and multiple grids efficiently in software by parallelizing on a scanline basis to limit duplication compared to tile-based methods that break scanlines and lose coherence. Choose this when rendering polygonal representations of volume data where front-to-back visibility order is critical and data is irregular.

### [Multi-core BONO Tree Traversal and Ray Casting with Dynamic Tile Grouping](2801-multi-core-bono-tree-traversal-and-ray-casting-with-dynamic-.md)
A multi-core parallel rendering technique for isosurface visualization that decouples data structure traversal from ray casting to optimize cache performance and load balancing. It solves the problem of uneven computational load and poor spatial locality in parallel volume rendering by dividing the screen into contiguous regions for initial block list generation (Phase I) and then dynamically assigning Z-ordered, weight-balanced groups of image tiles to threads for ray casting (Phase II/III). It differs from standard static tiling approaches by using a space-filling curve (Z-order) to group tiles based on their estimated complexity (weight), ensuring that threads with heavier workloads are processed in spatially coherent batches, thereby reducing synchronization overhead and improving cache hit rates. Choose this for high-performance CPU-based ray casting of hierarchical volume data where load imbalance is significant.

### [Object Parallel Rendering](5728-object-parallel-rendering.md)
A parallelization strategy for volume rendering that exploits parallelism in object space by dividing the volume dataset into subvolumes and assigning them to independent processors. Unlike image-space methods that decompose the screen, this approach distributes the data itself, making it suitable for large-scale datasets where loading the entire volume into every processor's memory is infeasible. It generates distributed subimages that must be merged via image compositing to form the final result. Choose this for distributed memory systems or large datasets that exceed single-node memory capacity.

### Parallel Volume Partitioning (X-axis split)
A simple CPU-based parallelization strategy that divides a 3D volume rendering task among multiple threads by splitting the X-axis range into contiguous sections [S1, unofficial]. It calculates the thread count from system processors using `int threads = max(1, sysinfo.dwNumberOfProcessors - 1);` [S1, unofficial], computes an X-section width via `float x_section = (2.0f * vw.aspx) / threads;` [S1, unofficial], and assigns start/end bounds to each thread with `thread_args[i].start = -vw.aspx + i * x_section; thread_args[i].end = thread_args[i].start + x_section;` [S1, unofficial]. Threads are launched with `_beginthreadex` and waited on with `WaitForMultipleObjects` [S1, unofficial]. Each thread iterates X from start to end, Y from `-vw.aspy` to `vw.aspy`, and Z from `-vw.aspz` to `vw.aspz`, stepping by `voxel_size` [S1, unofficial]. The thread argument structure `iter_3d_thread_args` contains `float start`, `float end`, `voxie_frame_t *vf`, `point3d voxel_size`, and `int func_idx` [S1, unofficial]. Suitable for straightforward, uniform volume traversal where load balancing is not critical and data is accessed sequentially along one axis [G].

### Coarse-grained Workload Partitioning
Adjusts task dispatch granularity so a single thread handles multiple groups of tasks to facilitate data sharing and utilize fast memory [S2]. It provides a group of tasks as a unit to the compiler to expose potential sharing opportunities [S2], specifically enabling common subexpression elimination (CSE) to reduce FLOPs and improve computational performance [S2]. The buffer size must not be too small (e.g., only buffering a very small amount of data for a single item) to fully utilize fast memory units like registers [S2].

## Background
The concept of parallel partitioning in volume rendering encompasses both object-space data distribution and image-space screen partitioning [G]. Simple multi-threaded approaches, such as splitting the X-axis range for uniform volume traversal, are demonstrated in hobbyist implementations for holographic fractal rendering on CPU platforms [S1, unofficial]. More complex strategies adjust task dispatch granularity to expose compiler optimization opportunities like common subexpression elimination, improving computational performance for large-scale rendering workloads [S2].

## Sources
[S1] jtomori/holographic_fractals, https://github.com/jtomori/holographic_fractals, fetched 2026-10-26 (unofficial)
[S2] FlashGS: Efficient 3D Gaussian Splatting for Large-scale and High-resolution Rendering, https://doi.org/10.1109/cvpr52734.2025.02482, fetched 2026-10-26
