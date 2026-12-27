# Hierarchical Data Structures
## Overview
Hierarchical Data Structures organize volumetric data into tree-like topologies to accelerate ray traversal by skipping empty space and grouping samples [G]. They differ from flat grids by enabling non-uniform resolution and efficient empty-space culling, and from image-order methods by operating in world space rather than screen space [G]. This family solves the problem of efficiently locating and traversing non-uniform spatial data during ray marching or spatial queries [G].

## Shared principles
All methods in this family share the core mechanism of hierarchical descent and ascent [G]. The traversal begins at the root of the octree and determines which of the eight children (octants) the ray intersects [G]. This is typically done by comparing the ray's position relative to the center of the current node's bounding box [G].

1.  **Child Selection:** For a node with center $\mathbf{c}$ and half-extent $s$, the ray position $\mathbf{p}$ determines the child index $k \in \{0, \dots, 7\}$:
    $$
    k = 4 \cdot \mathbb{I}(p_x \ge c_x) + 2 \cdot \mathbb{I}(p_y \ge c_y) + 1 \cdot \mathbb{I}(p_z \ge c_z)
    $$
    where $\mathbb{I}(\cdot)$ is the indicator function [G].

2.  **Empty Space Skipping:** If the selected child is marked as empty (or uniform), the traversal skips the subtree [G]. This is achieved by advancing the ray parameter $t$ to the exit of the current node or using neighbor pointers to jump to the next potentially occupied node [G].

3.  **Leaf Handling:** Upon reaching a leaf node, the method typically switches to a fixed-step traversal (like DDA) within the leaf's voxel grid to sample the volume data [G].

4.  **Backtracking:** Because octrees are sparse and irregular, traversal often requires backtracking to the parent node when a ray exits a subtree or encounters an empty branch [G]. This is implemented using an explicit stack (on GPU) or recursion (on CPU) [G].

## Subtopics

### [Hierarchical Spatial Enumeration Optimization](1663-hierarchical-spatial-enumeration-optimization.md)
Hierarchical Spatial Enumeration Optimization is an acceleration technique for image-order volume rendering that encodes spatial coherence (empty regions) using a pyramid of binary volumes. It solves the problem of inefficient traversal through large, sparse volumetric datasets by allowing rays to skip large empty regions in logarithmic time relative to the ray length. Unlike condensed octree representations or object-order traversal methods, this method uses a complete octree structure stored as a pyramid of binary volumes, enabling efficient image-order ray tracing.

### [Jiang et al. Acceleration Structure](1673-jiang-et-al-acceleration-structure.md)
The Jiang et al. acceleration structure is a hybrid object-order and image-order method designed to efficiently locate active cells for both direct and indirect volume visualization. It differs from pure image-order ray casting by leveraging a hierarchical structure to accelerate active cell identification, while remaining dependent on rendering resolution like other hybrid approaches.

### [Silhouette Image Space Acceleration Structure (Mip Pyramid)](3731-silhouette-image-space-acceleration-structure-mip-pyramid.md)
This method accelerates voxelization queries by providing conservative bounds on silhouette coverage using a mip-map pyramid over silhouette images. It solves the problem of efficiently determining if a voxel intersects with the visual hull defined by multiple camera views without sampling every pixel. It differs from standard hierarchical z-buffering by storing min/max bounds of 4 texels per level to ensure no small features are missed or holes created in the voxelization.

### [Flex-block tree](9716-flex-block-tree.md)
The flex-block tree is a hierarchical data structure derived from a kd-tree partition, designed primarily for load balancing in distributed volume rendering (both ray casting and ray tracing). It partitions a volume into "flex-blocks," which are cells containing tightly cropped subvolumes that do not necessarily occupy the entire cell volume. Unlike traditional space subdivision methods, the flex-block partition does not restrict partition cuts to alternate between axes, allowing it to handle scenes with disproportionate dimensions effectively. It serves as a dependency graph that determines the deterministic depth order of blocks for image compositing in ray casting and accelerates ray traversal by indicating potential neighbor cells in ray tracing.

### [Data Structure and Indexing](12420-data-structure-and-indexing.md)
Data Structure and Indexing defines the memory layout and pointer topology required to navigate hierarchical volume representations, such as sparse voxel octrees and point clouds [G]. It solves the problem of efficiently locating and traversing non-uniform spatial data during ray marching or spatial queries [G]. It differs from sibling methods like [Hierarchical Spatial Enumeration Optimization](1663-hierarchical-spatial-enumeration-optimization.md) by focusing on explicit pointer-based topology rather than linearized spatial keys, and from [Jiang et al. Acceleration Structure](1673-jiang-et-al-acceleration-structure.md) by prioritizing dynamic update capabilities or direct neighbor access over static view-dependent culling [G].

### [Spatial Hierarchies](13154-spatial-hierarchies.md)
Spatial hierarchies organize volume data into a tree structure to accelerate ray traversal by skipping empty space and grouping samples [G]. They differ from flat grids by enabling non-uniform resolution and efficient empty-space culling, and from image-order methods by operating in world space rather than screen space [G].

### [Brick-of-Bricks Decomposition](13647-brick-of-bricks-decomposition.md)
Brick-of-Bricks Decomposition is a storage format where a volume is stored as a flat hierarchy of bricks of size $n^3$ to improve cache-coherence in volume traversal. It arises from not fully expanding an octree into single-voxel leaf nodes. It sets itself apart from fully expanded octrees by grouping voxels into contiguous blocks for raycasting very large volumes.

### Spatial Partitioning Tree for Unstructured Data
- [S1, unofficial] A preprocessing step that performs a parallel, synchronized partitioning of the volume data to produce a hierarchical spatial tree. This tree is used during rendering to optimize the compositing process, reduce runtime memory consumption, and speed up cell searching for zoom-in viewing [S1, unofficial].
- [S1, unofficial] Perform parallel, synchronized partitioning of the volume data.
- [S1, unofficial] Construct a hierarchical representation (spatial tree) of the data space.
- [S1, unofficial] Use the spatial tree during rendering to guide the compositing process.
- [S1, unofficial] Use the spatial tree to reduce runtime memory consumption.
- [S1, unofficial] Use the spatial tree to speed up cell searching for zoom-in viewing operations.

### HiGS
- [S2, unofficial] A hierarchical rendering architecture that achieves real-time performance through adaptive level selection and efficient GPU execution.

### Cell-tree Peeling
- [S3, unofficial] An efficient cell-processing schedule for the next frame determined using a ray dependency graph (the cell-tree). When a render-node becomes available, the cell with the longest queue is assigned to it [S3, unofficial].
- [S3, unofficial] The cell-tree represents ray dependencies between cells. Each node in the cell-tree has an associated cell ID, and more than one node may have the same cell ID [S3, unofficial].
- [S3, unofficial] The algorithm exploits frame-to-frame coherence by using the cell tree to find potential cache savings links. A schedule with any combination of non-conflicting link groups is a feasible one, and the optimal schedule for a single render-node includes a maximal group of cache savings links [S3, unofficial].
- [S3, unofficial] As long as a cell of data is in local memory, all rays on the corresponding queue are processed before it is replaced with another cell.
- [S3, unofficial] The tree is processed starting with the leaves by peeling the tree nodes with the same cell ID and adding it to the reverse schedule.
- [S3, unofficial] An interim tree is maintained by keeping a list of nodes that have not been included in the schedule.
- [S3, unofficial] Cache savings links are found by gathering leaf nodes which correspond to the same cell.
- [S3, unofficial] The cell-tree peeling algorithm performs well and has polynomial worst time.

## Background
The concept of hierarchical spatial partitioning for volume rendering has been developed to address the computational cost of traversing large, sparse datasets [G]. Early work focused on parallel cell-projection algorithms that utilized spatial trees to optimize compositing and reduce memory consumption [S1, unofficial]. More recent developments include adaptive level-of-detail frameworks like HiGS for real-time performance [S2, unofficial] and distributed rendering techniques like the flex-block tree and cell-tree peeling for load balancing and cache optimization [S3, unofficial].

## Sources
[S1] DTIC ADA329328: A Scalable Parallel Cell-Projection Volume Rendering Algorithm for Three-Dimensional Unstructured Data, https://archive.org/details/DTIC_ADA329328, fetched 2026-10-26 (unofficial)
[S2] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S3] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
