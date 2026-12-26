# Tile-based Rasterization with Radix Sort


## Overview
Tile-based Rasterization with Radix Sort is a GPU-parallel rendering algorithm for 3D Gaussian Splatting that resolves the depth ordering of projected splats by sorting them globally using a single radix sort operation [G]. It solves the problem of efficiently managing variable-length lists of overlapping Gaussians per pixel without sequential processing bottlenecks [G]. It sets itself apart from sibling methods like [Non-Tiled 2D Gaussian Splatting with Transmittance Culling](2067-non-tiled-2d-gaussian-splatting-with-transmittance-culling.md) by enforcing consistent depth ordering within local tile regions rather than per-ray, and differs from [Spirula Renderer](6909-spirula-renderer.md) by using a global sort rather than hierarchical spatial structures [G].

## Shared principles
The method relies on the following mechanism, terms, and math common to all child implementations:

1. **Tile Grid**: The image of width $W$ and height $H$ is divided into tiles of size $T \times T$ pixels (typically 16×16 or 32×32) [G]. The grid dimensions are $N_x = \lceil W/T \rceil$ and $N_y = \lceil H/T \rceil$ [G]. A tile is identified by a 1D index $id = y \cdot N_x + x$ [G].
2. **Splat Instance Generation**: Each 3D Gaussian $g$ is projected to 2D screen space [G]. If its projected axis-aligned bounding box (AABB) intersects a tile $t$, a "splat instance" is created for that (Gaussian, Tile) pair [G].
3. **Sort Key Construction**: Each splat instance is assigned a 64-bit integer key $K$:
   $$ K = (tile\_id \ll 32) \mid (uint32\_t)Z_c $$
   where $tile\_id$ occupies the upper 32 bits and $Z_c$ (camera-space depth) occupies the lower 32 bits, cast to an unsigned integer to preserve monotonicity [G].
4. **Global Radix Sort**: A single parallel radix sort is performed on all splat instances using the 64-bit keys [G]. This simultaneously bins instances by tile ID (ensuring contiguity) and sorts them by depth within each tile [G].
5. **Tile Range Identification**: After sorting, the start and end indices for each tile's contiguous block in the sorted array are identified by comparing the upper 32 bits of adjacent keys [G].
6. **Tile-Based Compositing**: For each tile, a GPU thread block processes the contiguous list of sorted splats, iterating through them to perform front-to-back alpha compositing for each pixel in the tile [G].

## Subtopics

### [Opacity-Thresholded Tile Intersection Filtering](2109-opacity-thresholded-tile-intersection-filtering.md)
Filters out Gaussians with low opacity during tile intersection to reduce redundant computation. Choose when large, transparent Gaussians cause excessive overhead.

### [Tile-Based Culling](2819-tile-based-culling.md)
Computes precise Gaussian-to-tile mappings by iteratively examining tiles within a tight bounding box. Choose when accurate overlap detection is critical to avoid overestimation.

### [Tile-based Rasteriser](2846-tile-based-rasteriser.md)
The core component that sorts splats once per frame for both forward rendering and backpropagation. Choose as the standard baseline for real-time 3DGS.

### [Gaussian Rasterization Key Generation](5133-gaussian-rasterization-key-generation.md)
Preprocessing step mapping Gaussians to tiles and generating raw key-value pairs. Choose when implementing the initial data structure preparation for the sort.

### [Tile Range Identification](5135-tile-range-identification.md)
CUDA kernel determining contiguous start/end indices of each tile's splats in the sorted list. Choose to enable fast lookup of splat ranges for the rasterizer.

### [FlashGS](7331-flashgs.md)
Accelerates rendering by partitioning the screen into finer tiles and distributing them across a multi-GPU pipeline. Choose for multi-GPU setups requiring high throughput.

### [Tile-based Depth Sorting](8038-tile-based-depth-sorting.md)
Replaces per-ray sorting with tile-based sorting to mitigate "popping" artifacts during viewpoint rotation. Choose when view-dependent artifacts are unacceptable.

### [CUDA Voxelizer Pipeline](19191-cuda-voxelizer-pipeline.md)
Voxelizes Gaussians into a 3D grid before sorting. Choose when 3D volume rendering or explicit voxel-based culling is required.

## Background
The method originates from the 3D Gaussian Splatting framework [G]. It was developed to enable real-time rendering and training by replacing sequential primitive processing with parallel GPU operations [G]. The approach is widely used in modern differentiable Gaussian splatting implementations for novel view synthesis and 3D reconstruction [G].

## Sources
