# Brick-based Hierarchical Storage


## Overview
Not given in the sources.

## Shared principles
Not given in the sources.

## Subtopics

### [Brick Maps](2163-brick-maps.md)
Brick maps are a multi-resolution storage structure for 3D volume caches, analogous to 2D mipmaps, used to reduce aliasing (jiggle/noise) when rendering distant objects. They provide an automatic level-of-detail representation that avoids the memory overhead of explicit LOD methods requiring objects to be modeled multiple times.

### [ExaBricks Hierarchy](2182-exabricks-hierarchy.md)
ExaBricks is a rendering method for Block-Structured Adaptive Mesh Refinement (BS-AMR) data that reorganizes input cells into compact, non-overlapping bricks and builds a spatial partitioning structure called Active Brick Regions (ABRs) to support high-quality smooth interpolation across level boundaries. It solves the problem of efficient ray marching through AMR data by avoiding costly per-sample cell location kernels required by previous basis-method approaches, instead using hardware-accelerated ray tracing (RTX BVH) over ABRs for space skipping and adaptive sampling. Unlike [Brick Maps](2163-brick-maps.md) which typically use hierarchical downsampling for LOD selection, ExaBricks preserves the original AMR hierarchy's cell locations within bricks to enable continuous reconstruction filters that span level boundaries.

### [Sparse Page Table and Brick Pool](2550-sparse-page-table-and-brick-pool.md)
Sparse Page Table and Brick Pool is a sparse volume representation that avoids materializing a dense 3D grid by using a two-level structure: a page table mapping logical $8^3$-texel regions to resident bricks, and a pool of apron-padded bricks. This allows full source resolution (up to 2048 cells per axis) while bounding memory usage and enabling empty-space skipping. It represents a trade-off between rendering speed and data compression by storing only non-empty 3D tiles. Unlike dense voxel grids, it significantly reduces memory footprint by collapsing fully-buried terrain into uniform entries and storing only mixed (surface) bricks in a compact pool.

### [Brick ID Page Table Layout](3192-brick-id-page-table-layout.md)
The Brick ID Page Table Layout is a memory management scheme that maps virtual volume coordinates to physical memory locations using a page table and cache. It solves the problem of sparse data residency by allowing only active bricks to be loaded into GPU memory while maintaining a consistent logical address space. It differs from tree-based traversal methods by using uniform or multi-level page tables instead of dynamic pointer-based nodes, and explicitly structures the brick ID to encode spatial offsets and page table identifiers for efficient translation.

### [Compressed Segmentation Volume](4985-compressed-segmentation-volume.md)
Compressed Segmentation Volume (CSV) is a lossless compression technique for voxel-based segmentation data that encodes individual bricks using a multi-resolution label pyramid and entropy-coded operation sequences. It solves the problem of high memory bandwidth and storage requirements for large-scale segmentation volumes by exploiting local label homogeneity through parent and neighbor reuse, distinguishing it from general-purpose compressors like [Brick Maps](2163-brick-maps.md) or [ExaBricks Hierarchy](2182-exabricks-hierarchy.md) which do not natively support semantic label reuse. The method enables fast decompression and GPU-based rendering with adaptive level-of-detail (LOD).

### SGGX Storage Format
- [S1] Stores the main indices of the SGGX matrix $S$ in leaf nodes (LoD 0) using a compact linear space representation allowing 1 byte per parameter, totaling 6 bytes per distribution.

## Background
Not given in the sources.

## Sources
[S1] Fast Voxelization and Level of Detail for Microgeometry Rendering, https://doi.org/10.48550/arxiv.2604.13191, fetched 2026-10-26
