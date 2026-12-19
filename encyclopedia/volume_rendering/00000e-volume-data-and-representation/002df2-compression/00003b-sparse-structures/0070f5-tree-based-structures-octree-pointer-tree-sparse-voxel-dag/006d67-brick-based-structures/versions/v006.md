# Brick-based structures
## Overview
Brick-based structures partition the 3D domain into fixed-size cubic blocks ("bricks") rather than variable-sized octree nodes [G]. They solve the trade-off between dense grid memory overhead and tree traversal complexity by using uniform granularity [G]. Unlike variable-depth octrees, they prioritize cache coherency and real-time constructibility, often enabling hardware-accelerated linear filtering [G].
## Shared principles
The family shares the following mechanism:

1.  **Fixed-Size Cubic Blocks:** The spatial domain is partitioned into uniform cubic blocks of fixed dimensions (e.g., $8^3$ or $3^3$ voxels) [G].
2.  **Sparse Indexing:** A low-resolution index structure (grid or hash map) maps spatial regions to the presence of bricks [G].
3.  **Boundary Padding for Filtering:** To enable hardware-accelerated linear texture sampling without crossing brick boundaries, bricks often include a duplicated boundary shell [G].
4.  **Hardware-Accelerated Traversal:** The uniform size and fixed layout allow for efficient traversal using standard DDA algorithms on low-resolution grids [G].
## Subtopics

### [Sparse Voxel Brick Set](11886-sparse-voxel-brick-set.md)
A sparse volume representation that groups Signed Distance Field (SDF) data into fixed-size cubic blocks. It uses uniform $8^3$ voxel blocks with duplicated boundary voxels to enable hardware-accelerated linear filtering without crossing brick boundaries. The inner $6 \times 6 \times 6$ core stores 216 distance values, while the outer shell duplicates 296 boundary voxels, resulting in 58% memory overhead for adjacency data. This approach prioritizes cache coherency and real-time constructibility, making it particularly effective for memory-constrained scenarios and user-generated content pipelines.

### [Brick Map](21177-brick-map.md)
A two-level sparse spatial data structure for ray tracing that combines a low-resolution full voxel grid with high-resolution sparse 'bricks' to store triangle indices. It avoids the traversal complexity of BVHs and SVOs while skipping free space. It is designed specifically for real-time ray tracing of secondary rays (reflections/refractions) starting from surfaces, supporting dynamic content and allowing ray bouncing with controlled execution time. Unlike SVOs which require stack-based or recursive traversal, the Brick Map allows hard-coded, branch-free traversal by always reading the low-resolution cell to determine if a brick is present, resulting in low shader divergence.

### Sparse Voxel Octree with 3x3 Bricks
A variant where small $3 \times 3$ bricks are used with values located in octree-node corners [S1, unofficial]. This allows the employment of hardware interpolation while using less than half the amount of memory compared to previous solutions [S1, unofficial]. This structure exhibits an almost scene-independent performance and is updated dynamically thanks to a fast GPU-based mesh voxelization and octree building system, handling dynamic updates of the structure for animated objects [S1, unofficial].

## Background
The provided evidence references [Crassin et al. 2009] as prior work that required off-line computation and pre-baking, which was not suitable for real-time scenes [S1, unofficial]. To adapt to real-time requirements in games and simulators, the brick-based approach uses small bricks within an octree structure to avoid costly precomputation steps [S1, unofficial]. The algorithm is not restricted to low frequency illumination and is designed to be updated dynamically on-the-fly from regular scene meshes [S1, unofficial].
## Sources
[S1] Interactive Indirect Illumination Using Voxel Cone Tracing: An Insight, https://openalex.org/W4296123939, fetched 2026-10-26 (unofficial)
