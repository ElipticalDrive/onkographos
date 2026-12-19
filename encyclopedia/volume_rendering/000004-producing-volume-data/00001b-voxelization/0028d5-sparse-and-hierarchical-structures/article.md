# Sparse and Hierarchical Structures


## Overview
Sparse and Hierarchical Structures address the prohibitive memory and computational costs of dense uniform voxel grids by storing only occupied regions and varying resolution based on local complexity [G]. This family sets itself apart from dense voxelization methods (e.g., [Voxel Grid Data Generation Pipeline](1208-voxel-grid-data-generation-pipeline.md)) by prioritizing sparsity and hierarchical organization, distinguishing it from [Voxel Grid Optimization](4131-voxel-grid-optimization.md) by encompassing the fundamental structural representation rather than just post-hoc compression techniques [G].

## Shared principles
All methods in this family rely on recursive spatial partitioning to manage volumetric data [G]. The core mechanism involves:
1. **Hierarchical Partitioning**: The 3D domain is recursively subdivided (typically into 8 octants per node, forming an octree) [G].
2. **Sparsity**: Only nodes containing geometric or data complexity are allocated memory; empty regions are represented by null pointers or compact metadata, reducing storage from $O(N^3)$ to $O(K)$ where $K$ is the number of occupied voxels [G].
3. **Adaptive Resolution**: Subdivision depth is determined by local criteria such as geometric detail, error metrics, or rendering requirements, allowing high resolution where needed and low resolution elsewhere [G].
4. **Traversal/Access**: Data access and rendering utilize the hierarchy to skip empty space, often leveraging space-filling curves (e.g., Morton/Z-order) for cache-friendly memory layout and efficient streaming [G].

## Subtopics

### [Out-of-Core Sparse Voxel Octree Construction](1689-out-of-core-sparse-voxel-octree-construction.md)
Constructs a Sparse Voxel Octree (SVO) from a triangle mesh in a streaming fashion, ensuring memory usage remains logarithmic relative to the SVO size by processing subgrids that fit in RAM. It differs from in-core methods by explicitly managing intermediate voxel grids via disk-based partitioning. Choose it when processing datasets larger than available main memory.

### [Voxel Grid Optimization](4131-voxel-grid-optimization.md)
Encompasses techniques for compressing and structuring voxel data to reduce memory footprint and improve traversal performance. It focuses on the optimization of the grid representation itself rather than the initial construction pipeline. Choose it when memory or traversal speed is the primary bottleneck.

### [Sparse Sampling / Sparse Voxel Grid Generation](4588-sparse-sampling-sparse-voxel-grid-generation.md)
Produces a sparse voxel grid by marking every 5th voxel along each axis as occupied. It serves as a placeholder method for testing traversal algorithms. Choose it for benchmarking or placeholder testing.

### [Solid Voxelization via Octree](6830-solid-voxelization-via-octree.md)
Converts 3D line segments into a solid voxel representation using an octree, explicitly computing solid occupancy rather than just surface presence. It distinguishes itself by using hierarchical subdivision to store only occupied regions for efficient ray intersection testing. Choose it when solid volume representation and ray intersection are required.

### [Neural Sparse Voxel Fields (NSVF)](7144-neural-sparse-voxel-fields-nsvf.md)
A hybrid neural representation that partitions space into voxels, each containing a local implicit function. Unlike monolithic NeRF, NSVF skips sampling in empty space, offering approximately 10 times faster inference while supporting high-quality free-viewpoint rendering. Choose it for neural rendering pipelines requiring speed and quality.

### [Sparse Voxel Octree Construction](9181-sparse-voxel-octree-construction.md)
Builds an SVO directly from triangle meshes on the GPU, avoiding intermediate dense grids. It leverages OpenGL 4.0+ draw indirect and 4.2 atomic counters for synchronization-free, real-time construction on dynamic objects. Choose it for real-time GPU-based SVO generation.

### [Sparse Solid Voxelization](9768-sparse-solid-voxelization.md)
Converts triangular meshes into a solid hierarchical voxel representation by determining active nodes based on coarse surface voxelization and building the hierarchy bottom-up. It ensures uniform regions are represented by single nodes without further refinement. Choose it for efficient solid voxelization of meshes.

### [Hierarchical Adaptive Voxelization](19514-hierarchical-adaptive-voxelization.md)
Converts complex geometric inputs into a sparse, multi-resolution voxel structure by dynamically partitioning space based on error metrics or geometric features. It differs from binary occupancy methods by focusing on adaptive data density and from neural methods by using explicit geometric primitives. Choose it when resolution must adapt to geometric complexity.

### Terrain Voxelization into Octants
A geometry stage that voxelizes terrain into a $128^3$ volume composed of half-block octants, used for local light propagation [S1, unofficial]. Voxel resolution is defined as half-block octants, where each voxel represents half a block [S1, unofficial]. Iris provides `MC_RENDER_STAGE_*` identifiers as preprocessor macros; redeclaring them as `const int` causes invalid GLSL expansion (e.g., `const int 0 = 0`), so the solution is to use Iris's predefined macros directly [S1, unofficial].

### GigaVoxels Voxelizer
A tool to voxelize a 3D scene into GigaVoxels format, generating 'unsigned char' data with 4 components (e.g., RGBA). Voxelization is performed as a pre-processing step [S2, unofficial]. Output consists of node files and brick files. The first version supports a single channel, with data type `unsigned char` [S2, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Hearthlight: sun/moon shadows, voxel local lights, hand fixed, https://github.com/MeYashverma/Hearthlight/pull/1, fetched 2026-10-26 (unofficial)
[S2] GigaVoxels, librairie et kit de développement sur GPU pour l'exploration temps-réel et visuellement réaliste d'immenses scènes détaillées à base de SVO, https://hal.science/hal-00766682v1, fetched 2026-10-26 (unofficial)
