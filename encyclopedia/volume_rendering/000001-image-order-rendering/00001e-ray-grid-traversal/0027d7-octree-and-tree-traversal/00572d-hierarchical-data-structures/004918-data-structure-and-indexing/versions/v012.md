# Data Structure and Indexing


## Overview
Data Structure and Indexing defines the memory layout and pointer topology required to navigate hierarchical volume representations, such as sparse voxel octrees and point clouds [G]. It solves the problem of efficiently locating and traversing non-uniform spatial data during ray marching or spatial queries [G]. It differs from sibling methods like [Hierarchical Spatial Enumeration Optimization](1663-hierarchical-spatial-enumeration-optimization.md) by focusing on explicit pointer-based topology rather than linearized spatial keys, and from [Jiang et al. Acceleration Structure](1673-jiang-et-al-acceleration-structure.md) by prioritizing dynamic update capabilities or direct neighbor access over static view-dependent culling [G].

## Shared principles
All methods in this family share the core mechanism of hierarchical descent and ascent [G], as detailed in the parent article [Hierarchical Data Structures](15869-hierarchical-data-structures.md). The traversal begins at the root and determines which of the eight children (octants) the ray intersects [G]. This is typically done by comparing the ray's position relative to the center of the current node's bounding box [G].

1. **Child Selection:** For a node with center $\mathbf{c}$ and half-extent $s$, the ray position $\mathbf{p}$ determines the child index $k \in \{0, \dots, 7\}$:
$$
k = 4 \cdot \mathbb{I}(p_x \ge c_x) + 2 \cdot \mathbb{I}(p_y \ge c_y) + 1 \cdot \mathbb{I}(p_z \ge c_z)
$$
where $\mathbb{I}(\cdot)$ is the indicator function [G].

2. **Empty Space Skipping:** If the selected child is marked as empty (or uniform), the traversal skips the subtree [G]. This is achieved by advancing the ray parameter $t$ to the exit of the current node or using neighbor pointers to jump to the next potentially occupied node [G].

3. **Leaf Handling:** Upon reaching a leaf node, the method typically switches to a fixed-step traversal (like DDA) within the leaf's voxel grid to sample the volume data [G].

4. **Backtracking:** Because octrees are sparse and irregular, traversal often requires backtracking to the parent node when a ray exits a subtree or encounters an empty branch [G]. This is implemented using an explicit stack (on GPU) or recursion (on CPU) [G].

## Subtopics

### [Octree with Neighbor Pointers](5699-octree-with-neighbor-pointers.md)
The Octree with Neighbor Pointers is a spatial indexing structure for sparse voxel octrees that augments the hierarchical tree with direct links to adjacent nodes, known as "ropes". It solves the performance bottleneck of traditional octree traversal, which requires expensive backtracking to the parent node to find the next intersected node after exiting a leaf or empty subtree. By providing direct access to neighboring nodes, it enables $O(\log_x(n))$ traversal complexity without explicit parent pointers or stacks. It differs from siblings like the Point Octree by explicitly storing neighbor topology to accelerate ray marching. See [Octree with Neighbor Pointers](5699-octree-with-neighbor-pointers.md).

### [Point Octree](11339-point-octree.md)
A Point Octree is a recursive hierarchical data structure designed to manage a dynamic set of 3D points, supporting insertion, removal, retrieval, movement, and spatial queries such as nearest neighbor and radius search. It stores points in parallel arrays within leaf octants and dynamically subdivides nodes when capacity limits are reached. See [Point Octree](11339-point-octree.md).

### Perspective-Correct AMR Patch Traversal
A hybrid CPU-GPU traversal strategy where the CPU traverses the KD-tree of AMR patches back-to-front, and the GPU traverses cells within a patch [S1]. Sub-patches are generated to ensure perspective-correct sorting of cells relative to the observer [S1]. The CPU traverses the KD-tree hierarchy in back-to-front fashion, choosing the appropriate order at each internal node until a leaf node (patch) is found [S1]. The vertex shader modifies each index according to the current observer position to generate proper cell ordering, ensuring perspective-correct sorting [S1].

### Gradient Octree Transfer
Transfers gradient octrees computed on the server side to a rendering client to reduce network traffic and avoid the need to compute gradients on the client [S2, unofficial].

### Binary Tree Indexing
A simple binary tree indexing scheme to identify and organize patches in a breadth-first manner (coarse to fine) [S3]. Allows quick identification of cousin patches [S3]. View-dependent mesh generation uses recursive traversal over the patch hierarchy by indexing into a fixed-size 1D array of patches, accumulating patch IDs for later decompression and rendering [S3].

## Background
The family encompasses structures for sparse voxel octrees [S3], dynamic point management [S1], and adaptive mesh refinement (AMR) patches [S1]. Gradient octree transfer was introduced to reduce network traffic in client-side rendering [S2, unofficial]. Not given in the sources.

## Sources
[S1] High-Quality, Semi-Analytical Volume Rendering for AMR ..., https://people.freedesktop.org/~marcheu/vis09-amr.pdf, fetched 2026-10-26
[S2] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S3] On-the-fly decompression and rendering of multiresolution terrain, https://doi.org/10.1145/1730804.1730815, fetched 2026-11-01
