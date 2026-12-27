# Hierarchical and Multi-Resolution Splatting

Also called: Multi-Resolution Splatting, Hierarchical Splatting, LOD Splatting

## Overview
Hierarchical and Multi-Resolution Splatting optimizes the rendering of volumetric data and point clouds by organizing primitives into spatial hierarchies (such as octrees, pyramids, or uniform grids) to enable adaptive Level of Detail (LOD) selection [G]. Unlike flat splatting which processes every primitive uniformly, this family reduces computational cost by culling or approximating distant or homogeneous regions with coarse representations, while preserving high-fidelity details in the foreground or complex areas [G]. It sets itself apart from sibling methods like [Motion-Blurred Splats](1343-motion-blurred-splats.md) or [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) by explicitly trading visual fidelity for performance through spatial subdivision and error-driven or distance-driven primitive aggregation [G].

## Shared principles
Builds on [Splatting](23-splatting.md). The family shares the mechanism of hierarchical decomposition and error-driven or distance-driven primitive selection [G].
1. **Hierarchical Decomposition:** The input data is organized into a tree structure or grid (e.g., octree, pyramid, or uniform grid cells) [G]. Each node or cell represents a spatial region and stores aggregate properties derived from its children or contained points [G].
2. **Adaptive Traversal and Selection:** During rendering, the hierarchy is traversed from the root to the leaves or cells are traversed in front-to-back order [G]. A node or cell is selected as a leaf (and thus rendered as a single primitive) if its error $E$ is below a user-defined threshold $\epsilon$ or if its projected screen-space footprint is smaller than a pixel threshold [G]. If the error exceeds the threshold, the algorithm recurses to the children [G].
3. **Primitive Aggregation:** When a node is selected, its children are merged into a single representative primitive [G]. The primitive's attributes (position, size, color, opacity) are computed as weighted averages or sums of the children's attributes [G].
4. **Multi-Resolution Rendering:** The final image is composed of primitives from various levels of the hierarchy, allowing for efficient culling of distant or homogeneous regions while maintaining fidelity in foreground or complex areas [G].

## Subtopics

### [Multi Resolution Alpha Blending](12118-multi-resolution-alpha-blending.md)
Multi Resolution Alpha Blending is a per-pixel accumulation strategy used in hierarchical point-based volume rendering to resolve depth ambiguity and occlusion across multiple resolution levels. It solves the problem of correctly blending fragments from points at different hierarchical depths that project to the same screen pixel. Unlike global sorting approaches, it employs per-pixel sorting limited to a fixed maximum list size, which optimizes for the high volume of small point sets typical in multi-resolution splatting.

### [Multi-Resolution and Level of Detail (Pyramid, LOD, Downsampling)](12128-multi-resolution-and-level-of-detail-pyramid-lod-downsamplin.md)
Multi-Resolution and Level of Detail (LOD) techniques optimize volume and point rendering by decomposing data into hierarchical structures, allowing the renderer to select primitives based on spatial distance, screen footprint, or local error metrics [G]. This family sets itself apart from flat splatting by enabling adaptive refinement: coarse representations are used for distant or homogeneous regions to reduce computational cost, while fine details are preserved in the foreground or complex areas, building on [Hierarchical and Multi-Resolution Splatting](5618-hierarchical-and-multi-resolution-splatting.md) [G].

### [Octree-based Hierarchy](12129-octree-based-hierarchy.md)
This family accelerates rendering by organizing data into hierarchical tree structures, typically octrees, to cull or approximate spatial regions during splatting. Unlike standard splatting which processes every primitive uniformly, these methods adapt resolution based on error tolerances or topological constraints, trading visual fidelity for interactive performance [G].

### [Hierarchical Point Cloud Rendering](14076-hierarchical-point-cloud-rendering.md)
Hierarchical Point Cloud Rendering efficiently displays massive point clouds by organizing data into a spatial hierarchy (typically a uniform grid or octree) and dynamically selecting the Level of Detail (LOD) for each cell based on the viewer's distance. It solves the performance bottleneck of rendering hundreds of millions of points by allowing aggressive pruning in distant or uniform regions while maintaining high fidelity in the foreground. It distinguishes itself from [Multi Resolution Alpha Blending](12118-multi-resolution-alpha-blending.md), [Octree-based Hierarchy](12129-octree-based-hierarchy.md), and [Multi-Resolution and Level of Detail (Pyramid, LOD, Downsampling)](12128-multi-resolution-and-level-of-detail-pyramid-lod-downsamplin.md) by using distance-driven LOD selection on a uniform grid rather than error metrics or pyramid downsampling.

### [Auto Tile Refinement Calculation](20583-auto-tile-refinement-calculation.md)
Auto Tile Refinement Calculation determines the number of root tiles required to distribute splats evenly across a tiling hierarchy, preventing over-refinement by ensuring a minimum density of splats per leaf node.

### [Saliency-Guided Primitive Merging](20631-saliency-guided-primitive-merging.md)
Saliency-Guided Primitive Merging is a post-processing pipeline for Feed-Forward 3D Gaussian Splatting (FF-3DGS) that compresses per-pixel Gaussian predictions into a compact representation by grouping them into superpixels and merging them via learned encoders and decoders. It solves the problem of excessive primitive counts and memory usage in feed-forward novel view synthesis by reducing redundancy both within single views (via superpixel merging) and across multiple views (via cross-view matching), while preserving high-fidelity reconstruction quality. It sets itself apart from sibling methods like [Multi Resolution Alpha Blending](12118-multi-resolution-alpha-blending.md) or [Octree-based Hierarchy](12129-octree-based-hierarchy.md) by using a learned, content-adaptive segmentation (BASS with Shi-Tomasi seeding) and a neural encoder-decoder architecture rather than heuristic spatial partitioning or fixed-resolution grids.

### RBF Splatting with Octree and Fragment Programs
- [S1, unofficial] A splatting implementation using Rational Basis Functions (RBFs) located by an octree, evaluated via fragment programs on cache-sheets.
- [S1, unofficial] Add an octree to locate the Rational Basis Functions (RBFs) intersecting the cache-sheets.
- [S1, unofficial] For each sheet plane pixel, use a fragment program to evaluate the exponential Gaussian function of the RBFs.
- [S1, unofficial] Performance: 7 to 70 fps for Blunt-fin rendering at 400^2 resolution, caused by large variation of RBFs. Hardware: 2.8 GHz Pentium-IV, nVidia GeForce FX 5900.

### TreeSplat
- [S2, unofficial] A method that organizes deformation as a mergeable tree, where each node represents a rigid part of an articulated object, and the overall deformation is computed by traversing the kinematic chain.

### Depth-Aware Multi-Layer Splatting
- [S3] A splatting strategy that converts rasterized surface points into Gaussian splats and uses a multi-layer accumulation strategy based on depth to handle occlusion boundaries and disocclusions, producing smooth derivatives.
- [S3] Render multiple layers of G-buffers. Maintain three accumulation buffers during splatting: $S^+$ for splats occluding the target pixel, $S^-$ for occluded splats, and $S^o$ for splats at the same depth as the target pixel [S3].
- [S3] To determine splat depth relation, pair up multi-layer surface intersections at splat center $p$ with closest intersections at target pixel $q$ in depth. The $p$ layer paired with the front-most $q$ layer is assigned to $S^o$, layers in front of it to $S^+$, and the rest to $S^-$ [S3].
- [S3] After all splats are rendered, buffers are separately normalized following Eq. 3 and composited in $S^-$, $S^o$, $S^+$ order using over-compositing to produce the final result $S$.
- [S3] Single-layer splatting treats all splats at the same depth, ignoring occlusions and producing spurious derivatives for occluded objects. Multi-layer splatting corrects this by distinguishing front, back, and coincident depths [S3].

### High-Resolution Re-training
- [S5, unofficial] A training strategy where baseline feed-forward models (trained at low resolution) are re-trained with high-resolution supervision to learn correct primitive scales and serve as a geometry prior for texture learning.
- [S5, unofficial] Compared to 'Direct Render' (rendering low-res Gaussians at high res, which causes holes due to lack of anti-aliasing) and 'Render and Upsample' (rendering at training res then upsampling, which causes blurriness), High-Resolution Re-training produces the best results by supervising at the target resolution.
- [S5, unofficial] Used to build high-resolution variants of baselines like NoPoSplat and DepthSplat before applying LGTM components.

### Hyper-Volume Splatting
- [S6] A rendering technique for visualizing scalar fields in n-dimensional space by projecting directly from nD to 2D without slicing or isocontouring stages, preserving global dataset information.
- [S6] Transfer function: Highlights basic structural features of the scalar field (e.g., Red=attraction, Blue=repulsion, Green=free movement).
- [S6] Multiresolution hierarchical approach: Speeds up drawing when a user-specified bound on tolerated error is provided.
- [S6] Hardware acceleration: The splatting algorithm takes advantage of texture mapping graphics hardware.

## Background
Hierarchical and multi-resolution splatting emerged as a response to the computational demands of rendering large volumetric datasets and point clouds in real-time [G]. Early implementations focused on optimizing the splatting process itself, such as using cache-sheets and fragment programs to accelerate evaluation [S1, unofficial]. The integration of spatial hierarchies like octrees allowed for efficient culling and LOD selection, enabling interactive frame rates for complex scenes [S1, unofficial]. More recently, these techniques have been adapted for 3D Gaussian Splatting, where hierarchical structures and multi-resolution alpha blending are used to manage the massive number of primitives generated by neural rendering pipelines [S1, S2, unofficial]. The field continues to evolve with methods like saliency-guided merging [S1, unofficial] and depth-aware multi-layer accumulation [S3] to improve both performance and visual fidelity.

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S3] Differentiable Surface Rendering via Non-Differentiable Sampling, https://doi.org/10.1109/iccv48922.2021.00603, fetched 2026-10-26
[S4] wuyize25/gsplat-unity, https://github.com/wuyize25/gsplat-unity, fetched 2026-10-27 (unofficial)
[S5] Less Gaussians, Texture More: 4K Feed-Forward Textured Splatting, https://doi.org/10.48550/arXiv.2603.25745, fetched 2026-10-30 (unofficial)
[S6] Hypervolume visualization: a challenge in simplicity, https://doi.org/10.1145/288126.288173, fetched 2026-10-26
