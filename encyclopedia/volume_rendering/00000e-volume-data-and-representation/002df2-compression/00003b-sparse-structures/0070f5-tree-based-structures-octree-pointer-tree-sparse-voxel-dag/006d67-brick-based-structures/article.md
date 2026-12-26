# Brick-based structures
## Overview
Brick-based structures are sparse volume representations that organize data into fixed-size cubic blocks ("bricks") rather than variable-sized tree nodes [G]. This approach balances memory efficiency and real-time constructibility [S1, unofficial].
## Shared principles
All children in this family share the following core mechanisms:
1. **Fixed-Size Bricks:** Data is grouped into uniform cubic blocks, replacing the variable node sizes of octrees [G].
2. **Sparse Indexing:** A low-resolution grid or sparse set maps spatial regions to active bricks, allowing empty space to be skipped without deep tree traversal [G].
3. **Hardware Filtering Support:** Bricks use specific data layouts (e.g., values located in octree-node corners) to support hardware interpolation [S1, unofficial].
4. **Hierarchical Organization:** The structure maintains a hierarchical voxel representation that can be updated dynamically on the GPU [S1, unofficial].
## Subtopics

### [Sparse Voxel Brick Set](11886-sparse-voxel-brick-set.md)
A sparse volume representation for Signed Distance Fields (SDF) that groups data into fixed $8^3$ bricks. It uses a $6^3$ core with a 1-voxel padding shell to support hardware linear filtering. Designed for real-time ray tracing in games like *Dreams*, it balances memory efficiency and constructibility. Choose this for SDF-based rendering where cache coherency is critical.

### [Brick Map](21177-brick-map.md)
A two-level sparse structure for ray tracing triangle geometry. It combines a low-resolution full voxel grid with high-resolution sparse bricks storing triangle indices. It avoids BVH/SVO traversal complexity and supports dynamic content. Choose this for secondary rays (reflections/refractions) where hard-coded, low-divergence traversal is needed.

### Sparse Voxel Octree with 3x3 Bricks
A variant that employs small $3 \times 3$ bricks located in octree-node corners. This allows the use of hardware interpolation while reducing memory usage to less than half of previous solutions [S1, unofficial]. It exhibits scene-independent performance and supports dynamic updates via GPU-based voxelization [S1, unofficial].

## Background
The concept of using small bricks in octree representations was introduced to adapt to real-time requirements in games and simulators, avoiding costly precomputation [S1, unofficial]. The specific $3 \times 3$ brick variant was presented in the context of interactive indirect illumination using voxel cone tracing, aiming to manage dynamic updates for animated objects [S1, unofficial].
## Sources
[S1] Interactive Indirect Illumination Using Voxel Cone Tracing: An Insight, https://openalex.org/W4296123939, fetched 2026-10-26 (unofficial)
