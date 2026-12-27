# Multi-Resolution and Level of Detail (Pyramid, LOD, Downsampling)

Also called: Pyramid, LOD, Downsampling

## Overview
Multi-Resolution and Level of Detail (LOD) techniques optimize volume and point rendering by decomposing data into hierarchical structures, allowing the renderer to select primitives based on spatial distance, screen footprint, or local error metrics [G]. This family sets itself apart from flat splatting by enabling adaptive refinement: coarse representations are used for distant or homogeneous regions to reduce computational cost, while fine details are preserved in the foreground or complex areas, building on [Hierarchical and Multi-Resolution Splatting](5618-hierarchical-and-multi-resolution-splatting.md) [G].

## Shared principles
The methods in this family share the mechanism of hierarchical decomposition and error-driven or distance-driven primitive selection, building on [Splatting](23-splatting.md) [G].

1. **Hierarchical Decomposition:** The input data (volume, point cloud, or Gaussian set) is organized into a tree structure or grid (e.g., octree, pyramid, or uniform grid cells) [G]. Each node or cell represents a spatial region and stores aggregate properties derived from its children or contained points [G].
2. **Error Metric Computation:** For each internal node, a local error metric $E$ is computed to quantify the approximation cost of representing the node's children with the node's aggregate properties [G]. Not given in the sources.
3. **Adaptive Traversal and Selection:** During rendering, the hierarchy is traversed from the root to the leaves or cells are traversed in front-to-back order [G]. A node or cell is selected as a leaf (and thus rendered as a single primitive) if its error $E$ is below a user-defined threshold $\epsilon$ or if its projected screen-space footprint is smaller than a pixel threshold [G]. If the error exceeds the threshold, the algorithm recurses to the children [G].
4. **Primitive Aggregation:** When a node is selected, its children are merged into a single representative primitive [G]. The primitive's attributes (position, size, color, opacity) are computed as weighted averages or sums of the children's attributes [G]. For Gaussian splats, this involves merging covariances and spherical harmonics coefficients [G].
5. **Multi-Resolution Rendering:** The final image is composed of primitives from various levels of the hierarchy, allowing for efficient culling of distant or homogeneous regions while maintaining fidelity in foreground or complex areas [G].

## Subtopics

### [Hierarchical Splatting](1168-hierarchical-splatting.md)
Hierarchical splatting is a progressive refinement algorithm for volume rendering that uses a pyramidal volume representation to store average values and estimated error, allowing an octtree to be fit to the pyramid based on user-supplied precision. The octtree is drawn using splats (footprints) scaled to match the projection of a cell, using approximate RGBA Gouraud-shaded polygons for efficiency. It sets itself apart from standard splatting by enabling interactive, real-time rendering through multi-resolution decomposition, where coarse levels are splatted first for quick previews, followed by finer details. This approach helps manage overlap ordering in dense regions and allows the renderer to skip homogeneous regions, reducing computational cost. See [Hierarchical Splatting](1168-hierarchical-splatting.md).

### [Multi-Resolution Points](4784-multi-resolution-points.md)
Multi-Resolution Points is a technique to render one large point in place of many small points to reduce rasterization cost and storage. It solves the performance bottleneck of dense point cloud rendering by organizing points into a hierarchical tree and using a local error metric to decide on point size, effectively controlling point size by volume content. It sets itself apart from siblings like [Hierarchical Splatting](1168-hierarchical-splatting.md) by explicitly using an error threshold to control tree traversal and point aggregation, rather than just distance-based LOD. See [Multi-Resolution Points](4784-multi-resolution-points.md).

### [3D Gaussian Splatting LOD methods](5439-3d-gaussian-splatting-lod-methods.md)
3D Gaussian Splatting LOD methods reduce the memory footprint and rendering cost of 3D Gaussian Splatting (3D-GS) by removing redundant primitives or compressing their attributes, addressing the scalability limits of standard 3D-GS which stores full-precision data for millions of Gaussians. Unlike sibling methods that rely on hierarchical spatial structures [1168-hierarchical-splatting.md], these methods primarily focus on attribute-level compression, structured pruning, and redundancy reduction based on spatial overlap and temporal consistency. See [3D Gaussian Splatting LOD methods](5439-3d-gaussian-splatting-lod-methods.md).

### [Splat List (SVL) Generation with Multi-Level Downsampling](5767-splat-list-svl-generation-with-multi-level-downsampling.md)
This method generates a Sparse Voxel List (SVL) of splat geometry across multiple levels of detail (LOD) by iteratively downsampling a voxel occupancy mask and extracting representative splat primitives for each level. See [Splat List (SVL) Generation with Multi-Level Downsampling](5767-splat-list-svl-generation-with-multi-level-downsampling.md).

#### Level-of-Detail (LoD) Splat Rendering
- **Definition:** A technique to manage computational budget on mobile GPUs by displaying high-resolution splats only in close proximity to the user and lower-resolution splats at increasing distances [S1].
- **Parameter:** Number of LoD levels: The implementation uses three levels of detail [S1].

#### Multi-Resolution Rasterization
- **Definition:** A rasterization technique that projects visible 3D points and their descriptors into a pyramid of down-sampled raw images to provide initial appearance information for the synthesizer, reducing holes and bleeding at low resolutions while capturing fine details at high resolutions [S2].
- **Step:** Project 3D points and associated descriptors into a series of down-sampled resolutions [S2].
- **Formula:** $S_t \in \mathbb{R}^{2^t \times 2^t \times C}$, where $t$ is the resolution level index, $T=5$ is the total number of resolutions, and $C$ is the descriptor channel count [S2].
- **Parameter:** $T$: Total number of resolution levels in the pyramid. Typical value: 5 [S2].
- **Pitfall:** Low resolution levels suffer from fewer holes and bleeding because they are densely filled; high resolution levels capture fine details [S2].

## Background
SplatXR uses LoD to manage computational budget on mobile GPUs by displaying high-resolution splats only in close proximity to the user and lower-resolution splats at increasing distances, using three levels of detail [S1]. CE-NPBG projects visible 3D points and descriptors into a pyramid of down-sampled raw images to provide initial appearance information, reducing holes and bleeding at low resolutions while capturing fine details at high resolutions [S2]. These methods are used in real-time visualization, mobile AR/VR, and novel view synthesis [S1, S2].

## Sources
[S1] SplatXR: A Toolkit for Multi-Layered Extended Reality via On-Headset 3D Gaussian Splatting, https://arxiv.org/abs/2610.26338, fetched 2026-10-26
[S2] CE-NPBG: Connectivity Enhanced Neural Point-Based Graphics for Novel View Synthesis in Autonomous Driving Scenes, https://doi.org/10.1109/cvprw67362.2025.00240, fetched 2026-10-29
