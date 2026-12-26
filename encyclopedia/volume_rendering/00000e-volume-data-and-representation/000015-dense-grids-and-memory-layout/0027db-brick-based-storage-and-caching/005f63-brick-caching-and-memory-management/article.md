# Brick Caching and Memory Management


## Overview
Brick Caching and Memory Management addresses the bottleneck of limited on-board or fast memory capacity when rendering volumetric datasets by decoupling the logical volume size from physical memory constraints [S1][S2, unofficial]. It enables rendering of arbitrarily large datasets by maintaining a fixed-size cache pool of volume data blocks and evicting blocks based on access patterns or configuration limits [S1][S2, unofficial]. This family differs from sibling methods like [Bricking](914-bricking.md) (which splits rendering into separate passes) and [Chunk-based Voxel Data Structure](1818-chunk-based-voxel-data-structure.md) (which focuses on storage layout) by explicitly managing cache residency and eviction policies to handle memory pressure [S1][S2, unofficial].

## Shared principles
Not given in the sources.

## Subtopics

### [Brick Caching with LRU Replacement](879-brick-caching-with-lru-replacement.md)
Brick Caching with LRU Replacement manages a fixed-size pool of volume data blocks in fast memory (VRAM or RAM), mapping global brick coordinates to pool indices and evicting least-recently-used blocks when the pool is full. It solves the problem of limited GPU memory capacity for high-resolution volumes by decoupling the logical volume size from physical memory constraints, allowing ray-casting on arbitrarily large datasets. It differs from its siblings by relying on a simple, explicit LRU eviction policy on a flat brick pool, whereas [Multi-Level Cache and Prefetching](4631-multi-level-cache-and-prefetching.md) uses hierarchical prefetching and [Raymarching with LOD-based Brick Caching](5776-raymarching-with-lod-based-brick-caching.md) adapts cache resolution based on view distance [G].

### [Multi-Level Cache and Prefetching](4631-multi-level-cache-and-prefetching.md)
Multi-Level Cache and Prefetching organizes volume data into hierarchical memory tiers and anticipates access patterns to hide high-latency remote fetches. It differs from sibling methods like [Brick Caching with LRU Replacement](879-brick-caching-with-lru-replacement.md) by managing distinct data states (compressed, decompressed, decoded slices) across multiple tiers, and from [Raymarching with LOD-based Brick Caching](5776-raymarching-with-lod-based-brick-caching.md) by focusing on the I/O pipeline and cache hierarchy rather than geometric level-of-detail selection.

### [Raymarching with LOD-based Brick Caching](5776-raymarching-with-lod-based-brick-caching.md)
This method renders Compressed Segmentation Volumes (CSVs) by raymarching with one ray per pixel, decompressing bricks on-demand at the required Level of Detail (LOD) and storing them in a GPU cache to exploit temporal coherency. It distinguishes itself from siblings like [Brick Caching with LRU Replacement](879-brick-caching-with-lru-replacement.md) by using a stack-based allocation of contiguous base elements rather than superblocks, and from [Multi-Level Cache and Prefetching](4631-multi-level-cache-and-prefetching.md) by explicitly allowing a one-frame decompression lag and utilizing empty-space skipping via palettes before cache allocation.

### Brick Cache Configuration
- **Definition:** A shared cache between brick map geometric primitives and brick map textures, as they use the same underlying data structure [S1].
- **Step:** Change the brick cache size using the Option "limits" "brickmemory" command in the RIB file [S1]. Alternatively, specify the brick cache size in the rendermn.ini file using the syntax `/prman/brickmemory` [S1].
- **Parameter:** `brickmemory` specifies the brick cache size in kilobytes. The default is 10 MB per thread (e.g., 10240 KB) [S1].
- **Comparison:** The RIB Option overrides the rendermn.ini setting if both are specified [S1].

### Bricking (Large Volume Handling)
- **Step:** Cut arbitrarily large volumes into bricks which are rendered separately [S2, unofficial]. Composite the resulting brick images together in image space in the correct order [S2, unofficial]. Optionally, restrict volume traversal to a cuboid subvolume to render a subset of a larger volume [S2, unofficial].
- **Parameter:** Hardware supports 128 MB of volume storage for 8-bit voxels [S2, unofficial].

## Background
The concept of brick caching originated with the Brick Map Geometric Primitive in PRMan, where bricks serve as a shared data structure for both geometry and textures [S1]. Early implementations managed cache sizes via configuration files like `rendermn.ini` or RIB options, with defaults around 10 MB per thread [S1]. In parallel, hardware-based volume rendering systems utilized limited on-board memory (128 MB) and driver-level swapping to handle arbitrarily large volumes by cutting them into bricks and compositing results in image space [S2, unofficial].

## Sources
[S1] The Brick Map Geometric Primitive, https://smartcg.com/tech/cg/refs/man/RMS_1.0/rman/prman_technical_rendering/AppNotes/brickmapgprim.html, fetched 2026-10-28
[S2] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
