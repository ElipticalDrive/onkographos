# Octree-based Hierarchy
## Overview
This family accelerates rendering by organizing data into hierarchical tree structures, typically octrees, to cull or approximate spatial regions during splatting [S1, unofficial]. Unlike standard splatting which processes every primitive uniformly, these methods adapt resolution based on error tolerances or topological constraints, trading visual fidelity for interactive performance [G].
## Shared principles
The methods in this family share the mechanism of hierarchical decomposition and error-driven or distance-driven primitive selection, building on [Splatting](23-splatting.md) [G].
1. **Hierarchical Decomposition:** The input data is organized into a hierarchical tree structure, typically an octree, where each node represents a spatial region and stores aggregate properties derived from its children [G].
2. **Error Metric Computation:** For each internal node, a local error metric $E$ is computed to quantify the approximation cost of representing the node's children with the node's aggregate properties [G]. Not given in the sources.
3. **Adaptive Traversal and Selection:** During rendering, the hierarchy is traversed from the root to the leaves or cells are traversed in front-to-back order [G]. A node or cell is selected as a leaf (and thus rendered as a single primitive) if its error $E$ is below a user-defined threshold $\epsilon$ or if its projected screen-space footprint is smaller than a pixel threshold [G]. If the error exceeds the threshold, the algorithm recurses to the children [G].
4. **Primitive Aggregation:** When a node is selected, its children are merged into a single representative primitive [G]. The primitive's attributes (position, size, color, opacity) are computed as weighted averages or sums of the children's attributes [G]. For Gaussian splats, this involves merging covariances and spherical harmonics coefficients [G].
5. **Multi-Resolution Rendering:** The final image is composed of primitives from various levels of the hierarchy, allowing for efficient culling of distant or homogeneous regions while maintaining fidelity in foreground or complex areas [G].
## Subtopics

### [Octree-based Splatting](8067-octree-based-splatting.md)
Octree-based Splatting is an object-order interactive volume rendering technique that accelerates rendering by approximating volume contributions using an octree hierarchy and geometric splats. It solves the performance bottleneck of processing every voxel by culling homogeneous regions and distant details, allowing for real-time interaction. Unlike standard splatting, this method adapts the resolution of the rendered primitives based on a user-defined error tolerance, trading visual fidelity for speed.

### [Splatting-Based AMR Volume Rendering](10507-splatting-based-amr-volume-rendering.md)
Splatting-Based AMR Volume Rendering is a hierarchical object-order rendering technique designed for Adaptive Mesh Refinement (AMR) data. It solves the problem of efficiently rendering non-uniform, multi-resolution scalar fields by converting the irregular AMR hierarchy into a structured k-d-tree of constant-resolution blocks, augmented with octrees to manage isovalue ranges. Unlike standard splatting which treats primitives uniformly, this method uses the hierarchical structure to cull regions outside a specified isovalue range and transfer function, rendering only relevant data back-to-front. It sets itself apart from sibling methods like [Octree-based Splatting](8067-octree-based-splatting.md) by explicitly handling the conversion of AMR block structures into a k-d-tree framework for domain subdivision.

### [Octree Splatting](13649-octree-splatting.md)
Octree Splatting is a hierarchical object-order volume rendering technique that renders non-leaf octree nodes as single primitives to accelerate the visualization of dense volumetric data. It distinguishes itself from standard splatting by actively utilizing internal tree nodes as renderable kernels, rather than restricting them to occlusion culling.

### [TopoGS](17246-topogs.md)
TopoGS is a topology-aware anchor feature aggregation framework designed to address the feature isolation problem in octree-based 3D Gaussian Splatting (3DGS) representations. It solves the issue where anchor features at different octree levels are optimized in isolation, leading to high cross-level similarity and poor information flow. Unlike standard uniform mean pooling which treats all adjacent-level anchors equally, TopoGS distinguishes anchors participating in valid parent/child containment relations from isolated anchors, establishing bidirectional cross-level gradient pathways. It sets itself apart from sibling methods like [Octree-based Splatting](8067-octree-based-splatting.md) by explicitly modeling the octree's topological structure during feature aggregation rather than relying solely on spatial proximity or error metrics for primitive selection.

### [LinearMask-GS](17755-linearmask-gs.md)
LinearMask-GS is a learned-mask pruning framework for 3D Gaussian Splatting that replaces the Gumbel-Sigmoid activation with a linear increment activation to keep mask values in a mid-confidence regime, producing a stable unimodal distribution for reliable importance ranking. It solves the instability of prior learned-mask methods where mask values saturate to 0 or 1 before the importance ranking stabilizes, resulting in a bimodal distribution where the ranking reflects early optimization artifacts rather than true importance. Unlike its siblings which may use summation-based aggregation or different activation functions, LinearMask-GS combines max-pooling importance scoring with a linear activation to mitigate view-count inflation and ensure deterministic pruning decisions.

### [2^n-Tree Hierarchical Representation](23539-2-n-tree-hierarchical-representation.md)
The 2^n-tree hierarchical representation is a data structure and rendering algorithm designed for the efficient visualization of high-dimensional (n-dimensional) datasets, such as hyper-volumes. It generalizes the octree-based acceleration of 3D splatting to arbitrary dimensions by organizing data into a hierarchy where groups of $2^n$ adjacent voxels are merged. It sets itself apart from its siblings by explicitly addressing the storage and computational scaling challenges of $n > 3$ dimensions, leveraging the fact that the relative storage overhead of the full hierarchy decreases exponentially as the dimension $n$ increases.

### Hierarchical Splat Culling
- [S1, unofficial] Splats are culled prior to sorting and rendering using a custom octree to optimize performance.

## Background
The concept of hierarchical decomposition for volume rendering dates back to early work on octree-based acceleration structures [G]. The specific application of octrees to splatting for interactive performance is documented in foundational texts on the subject [G].
## Sources
[S1] mkkellogg/GaussianSplats3D, https://github.com/mkkellogg/GaussianSplats3D, fetched 2026-10-27 (unofficial)
