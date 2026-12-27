# Spatial Hierarchies
Also called: Spatial Tree Structures
## Overview
Spatial hierarchies organize volume data into a tree structure to accelerate ray traversal by skipping empty space and grouping samples [G]. They differ from flat grids by enabling non-uniform resolution and efficient empty-space culling, and from image-order methods by operating in world space rather than screen space [G].
## Shared principles
All methods in this family share the core mechanism of hierarchical descent and ascent [G], as detailed in the parent article [Hierarchical Data Structures](15869-hierarchical-data-structures.md). The traversal begins at the root and determines which of the eight children (octants) the ray intersects [G]. This is typically done by comparing the ray's position relative to the center of the current node's bounding box [G].

1.  **Child Selection:** For a node with center $\mathbf{c}$ and half-extent $s$, the ray position $\mathbf{p}$ determines the child index $k \in \{0, \dots, 7\}$:
    $$
    k = 4 \cdot \mathbb{I}(p_x \ge c_x) + 2 \cdot \mathbb{I}(p_y \ge c_y) + 1 \cdot \mathbb{I}(p_z \ge c_z)
    $$
    where $\mathbb{I}(\cdot)$ is the indicator function [G].

2.  **Empty Space Skipping:** If the selected child is marked as empty (or uniform), the traversal skips the subtree [G]. This is achieved by advancing the ray parameter $t$ to the exit of the current node or using neighbor pointers to jump to the next potentially occupied node [G].

3.  **Leaf Handling:** Upon reaching a leaf node, the method typically switches to a fixed-step traversal (like DDA) within the leaf's voxel grid to sample the volume data [G].

4.  **Backtracking:** Because octrees are sparse and irregular, traversal often requires backtracking to the parent node when a ray exits a subtree or encounters an empty branch [G]. This is implemented using an explicit stack (on GPU) or recursion (on CPU) [G].
## Subtopics

### [Insertion into Spatial Hierarchies](13180-insertion-into-spatial-hierarchies.md)
Handles dynamic data by incrementally adding primitives, managing node splitting and rebalancing, unlike static builders [G]. Choose when data changes frequently [G].

### Shallow Rectilinear Hierarchy
A data organization structure where a rectilinear hierarchy is imposed over the data domain (even for unstructured/curvilinear grids) to accelerate ray traversal [S2]. Within a given level of the hierarchy, use the incremental traversal method described by Amanatides and Woo [S2].

## Background
Variations include octrees, BSP trees, and KD trees [S1, unofficial]. Used in interactive volume visualization [S2].
## Sources
[S1] PPT - Ray Tracing 2: Acceleration PowerPoint Presentation, free ..., https://www.slideserve.com/chaim/ray-tracing-2-acceleration, fetched 2026-10-26 (unofficial)
[S2] Interactive Ray Tracing for Volume Visualization, https://www.ppsloan.org/publications/tvcg99.pdf, fetched 2026-10-29
