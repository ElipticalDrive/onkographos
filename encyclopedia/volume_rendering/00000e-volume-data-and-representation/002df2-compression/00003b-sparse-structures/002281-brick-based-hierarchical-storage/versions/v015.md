# Brick-based Hierarchical Storage

Also called: Brick Maps, Sparse Page Table and Brick Pool, Brick ID Page Table Layout, Compressed Segmentation Volume, ExaBricks Hierarchy, SGGX Storage Format

## Overview
Brick-based Hierarchical Storage partitions volumetric data into fixed-size cubic blocks (bricks) to optimize memory locality and enable multi-resolution rendering [G]. It differs from sibling sparse structures like [Octree](18524-octree.md) or [Hash Grids](936-hash-grids.md) by decoupling logical coordinate mapping from physical storage layout, allowing efficient GPU caching and adaptive level-of-detail (LOD) without explicit tree traversal overhead in the rendering loop [G].

## Shared principles

## Subtopics

### [Brick Maps](2163-brick-maps.md)
Brick maps are a multi-resolution storage structure analogous to 2D mipmaps, used to reduce aliasing when rendering distant objects. They differ from explicit LOD methods by providing automatic resolution selection based on screen coverage. The hierarchy is built by averaging 8 voxels from the previous level to generate the next coarser level. It requires power-of-two resolutions and ignores levels 2 and 4 for stability [G].

### [ExaBricks Hierarchy](2182-exabricks-hierarchy.md)
ExaBricks reorganizes Block-Structured Adaptive Mesh Refinement (BS-AMR) data into compact, non-overlapping bricks and uses Active Brick Regions (ABRs) to enable smooth interpolation across level boundaries. It differs from siblings by decoupling storage (bricks) from traversal (ABRs + BVH), allowing hardware-accelerated ray marching on RTX hardware while maintaining $C^0$ continuity. Unlike [Brick Maps](2163-brick-maps.md), it explicitly handles overlapping support regions of smooth basis functions via ABRs [G].

### [Sparse Page Table and Brick Pool](2550-sparse-page-table-and-brick-pool.md)
This representation avoids materializing a dense 3D grid by using a two-level structure: a page table mapping logical $8^3$-texel regions to resident bricks, and a pool of apron-padded bricks. It allows full source resolution (up to 2048 cells per axis) while bounding memory usage and enabling empty-space skipping. It builds on [Brick-based Hierarchical Storage](2793-brick-based-hierarchical-storage.md) by partitioning the volume into cubic bricks and storing them in a multi-resolution hierarchy [G].

### [Brick ID Page Table Layout](3192-brick-id-page-table-layout.md)
This layout maps virtual volume coordinates to physical storage addresses using a page table and cache mechanism. It resolves brick locations via a multi-channel page table hierarchy. Unlike [Brick Maps](2163-brick-maps.md) which may use direct mapping, this method explicitly decouples the logical coordinate space from physical memory via an intermediate page table entry, supporting multi-resolution hierarchies [G].

### [Compressed Segmentation Volume](4985-compressed-segmentation-volume.md)
CSV is a lossless compression technique for voxel-based segmentation volumes that encodes individual bricks using a multi-resolution label pyramid and entropy-coded operation sequences. It solves the problem of high storage and memory bandwidth requirements for large-scale segmentation data by exploiting local label homogeneity through parent, neighbor, and palette references. Unlike sibling methods like [Brick Maps](2163-brick-maps.md) or [ExaBricks Hierarchy](2182-exabricks-hierarchy.md) which focus on spatial indexing or general data compression, CSV specifically targets the structural redundancy of label boundaries using an iterative refinement scheme with rANS entropy coding, enabling fast GPU-based rendering with adaptive level-of-detail [G].

### SGGX Storage Format
Stores the main indices of the SGGX matrix $S$ in leaf nodes (LoD 0) using a compact linear space representation allowing 1 byte per parameter, totaling 6 bytes per distribution [S1].

## Background
Brick-based storage originated as a solution to the memory bandwidth and caching inefficiencies of dense volumetric grids [G]. The SGGX storage format was developed for microgeometry rendering, optimizing the storage of orientation distributions [S1].

## Sources
[S1] Fast Voxelization and Level of Detail for Microgeometry Rendering, https://doi.org/10.48550/arxiv.2604.13191, fetched 2026-10-26
