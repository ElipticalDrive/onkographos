# Empty Space Skipping via Data Structures


## Overview
Empty Space Skipping via Data Structures accelerates volume rendering by using pre-computed secondary data structures to identify and bypass regions of the volume that contain no visible information (empty space) [G]. It solves the problem of unnecessary sampling and shading calculations in transparent or inactive regions [S1]. It differs from its siblings by relying on explicit, often CPU-constructed or pre-computed, spatial acceleration structures (such as occupancy grids, octrees, or hybrid trees) to define skip boundaries, rather than using hardware depth buffers for on-the-fly culling [1537-ray-casting-with-depth-alpha-test-for-empty-space-skipping.md] or purely analytical distance functions [Space Leaping](5863-space-leaping.md) [G].

## Shared principles
The core mechanism shared by all methods in this family involves three stages: construction of a secondary acceleration structure, definition of activity, and ray-based skipping [G].
1.  **Acceleration Structure Construction:** A secondary data structure is built to represent the volume [G]. This is typically a 3D grid (uniform or sparse) with resolution $d_{\text{occ}} = d_{\text{vol}} / B$, where $B$ is the block size [G]. Each voxel in this grid corresponds to a block of $B \times B \times B$ voxels in the original volume [G].
2.  **Active Region Definition:** A block or region is defined as "active" if it contributes to the final image [G]. For scalar fields, a block is occupied if any voxel within it has non-zero alpha according to the transfer function [G]. For isosurface rendering, a block is occupied if the isosurface threshold lies between the min and max voxel values in the block [G]. In neural rendering, occupancy is often determined by density thresholds or SDF values [G].
3.  **Ray Query and Skip:** During rendering, the algorithm queries the acceleration structure to find the entry and exit points of active regions along a ray [G]. If a queried block is empty, the ray is advanced to the exit boundary of that block, skipping all intermediate samples [G].
4.  **Coordinate Mapping:** Efficient mapping between ray positions and grid indices is required, typically via integer division by block size: $u_{\text{occ}} = \lfloor u_{\text{vol}} / B \rfloor$ [G]. This maps world or texture coordinates to the occupancy grid indices [G].

## Subtopics

### [Object-Order Empty Space Skipping](865-object-order-empty-space-skipping.md)
Combines object-order culling (bounding geometry of active blocks) with image-order per-sample checks. Choose when isovalue-based culling is sufficient and hardware rasterization is available.

### [Ray Casting with Depth/Alpha Test for Empty Space Skipping](1537-ray-casting-with-depth-alpha-test-for-empty-space-skipping.md)
Uses hardware depth/alpha tests to build Slab Silhouette Maps on the fly. Choose when avoiding CPU-side structure construction is prioritized and hardware occlusion culling is supported.

### [Semi-transparent Empty-Space Skipping](1911-semi-transparent-empty-space-skipping.md)
Uses lower bounds on distance to skip empty space outside semi-transparent volumes, handling interior integration analytically (constant density) or via marching (varying density). Choose for transparent volumes where interior opacity accumulation is critical.

### [Dynamic MLP Maps with Empty Space Skipping](3036-dynamic-mlp-maps-with-empty-space-skipping.md)
Uses a pre-computed occupancy volume and CNN-predicted MLP maps for dynamic volumetric video. Choose for real-time neural rendering of dynamic content where storage and training time are constraints.

### [Occupancy Grid and Map-Based Empty Space Skipping](3852-occupancy-grid-and-map-based-empty-space-skipping.md)
Uses a flat or sparse uniform occupancy grid to mark occupied/empty regions. Choose for simplicity and low memory overhead compared to hierarchical trees, suitable for moderately sparse data.

### [Space Leaping](5863-space-leaping.md)
Advances the ray by a pre-computed distance to the nearest non-transparent voxel. Choose for dense volumes with large empty regions where distance transforms are feasible to compute.

### [Hybrid kd-tree/Uniform Grid](6487-hybrid-kd-tree-uniform-grid.md)
Combines a kd-tree root with uniform grid leaves. Choose for sparse volumes requiring balanced construction cost and fine-grained skipping.

### [ISSUE Algorithm](8000-issue-algorithm.md)
Operates in span space (value domain) using a lattice to classify cells by min/max values relative to an isovalue. Choose for isosurface extraction where value-domain skipping is more effective than spatial occupancy.

### Empty Space Skipping with HistoPyramid
A technique achieving extremely fine-grained empty space skipping by marching rays only through active volume cells, located efficiently with a HistoPyramid texture and rendered as point primitives [S1]. It locates active volume cells using a HistoPyramid texture, renders them as point primitives to create rays close to the isosurface, and accelerates by exploiting early-depth testing (comparing a fragment's interpolated z-coordinate with the depth buffer value to discard occluded fragments) [S1]. Primitives are rasterized in front-to-back order to increase discarded fragments, achieved via CPU-based sorting of volume slices [S1]. It is considered a hybrid object-order and image-order approach, meaning it is dependent on rendering resolution [S1].

### Mixture Graph Mipmap Skipping
Propagates current transfer function values to the leafs of the Mixture Graph and uses the hierarchy for skipping longer segments [S2]. If the opacity value in parent voxels falls below a certain threshold, the hierarchy is traversed upwards to establish larger blocks that can be skipped [S2]. The typical threshold is $10^{-8}$ [S2]. This results in an average 3× speedup compared to the same implementation without mipmaps using this threshold [S2].

## Background
Empty space skipping is a fundamental optimization in volume rendering, originating from the need to handle large volumetric datasets where significant portions are empty or transparent [S1]. The field evolved to include hierarchical structures like octrees and hybrid grids to handle sparsity more efficiently [G]. Recent developments integrate these techniques with neural rendering, using occupancy volumes and learned representations to skip empty space in dynamic scenes [G].

## Sources
[S1] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://www.uni-weimar.de/en/media/chairs/computer-science-department/vr/research/real-time-rendering/efficient-direct-isosurface-rasterization-of-scalar-volumes/, fetched 2026-11-01
[S2] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
