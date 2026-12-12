# Space Skipping and Empty Volume Culling


## Overview
Space skipping and empty volume culling are image-order acceleration techniques that reduce rendering work by identifying and bypassing regions of the volume or ray path that do not contribute to the final image [G]. This family sets itself apart from its siblings by using discrete segment lists, screen-space occlusion maps, or geometric bounding volumes to skip empty space or occluded blocks [G].

## Shared principles
The core mechanism shared by all children is the reduction of work units (samples, voxels, or pixels) processed per frame while maintaining acceptable visual fidelity [G]. This is achieved through three primary strategies:
1. **Culling/Skipping:** Identifying regions of the volume or ray path that do not contribute to the final image (e.g., empty space, occluded voxels) and bypassing their evaluation [G].
2. **Termination:** Halting the integration loop when the accumulated contribution becomes negligible (e.g., high opacity, low transmittance) [G].
3. **Adaptation:** Varying the computational effort based on local scene complexity or global performance budgets [G].

Mathematically, these methods modify the standard front-to-back compositing loop [G]:
$$ C_{acc} = C_{acc} + C_{sample} \cdot \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
$$ \alpha_{acc} = \alpha_{acc} + \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
by introducing conditions that break the loop early, skip iterations, or reduce the number of $C_{sample}$ queries [G].

## Subtopics

### [Parallel Ray Casting with Segment Lists](2565-parallel-ray-casting-with-segment-lists.md)
Parallel Ray Casting with Segment Lists is a multi-threaded volume rendering algorithm that distributes image rows across MPI ranks and OpenMP threads to accelerate ray casting. It solves the performance bottleneck of sequential ray casting by leveraging empty space skipping via segment lists, which allows rays to bypass non-volumetric regions. It differs from [Visibility Culling](6226-visibility-culling.md) by explicitly constructing a list of occupied intervals (segments) per ray rather than testing against bounding volumes or visibility masks, and from [Bounding Volume Empty-Space Culling](17140-bounding-volume-empty-space-culling.md) by using discrete segment lists for precise step alignment rather than hierarchical bounding volume traversal.

### [Visibility Culling](6226-visibility-culling.md)
Visibility culling is an image-order optimization that prevents the extraction and rendering of volume blocks (or cells) that are fully occluded by previously processed geometry. It solves the problem of redundant computation when a block’s scalar range suggests it might be visible, but its spatial projection is already covered by closer, opaque surfaces. It sets itself apart from [Empty Space Skipping](1002-empty-space-skipping.md), which uses acceleration structures to jump over empty data in volume space, by operating in screen space to reject blocks based on actual rendered coverage.

### [Bounding Volume Empty-Space Culling](17140-bounding-volume-empty-space-culling.md)
A technique to restrict reconstruction computation to the 'effective' reconstruction area by calculating an initial bounding volume and slicing it according to the viewing direction, using these slices as a depth buffer to guide reconstruction. It sets itself apart from siblings like [Parallel Ray Casting with Segment Lists](2565-parallel-ray-casting-with-segment-lists.md) by operating on the reconstruction pipeline's depth buffer rather than ray-segment lists, and differs from [Visibility Culling](6226-visibility-culling.md) by focusing on the geometric validity of the reconstructed volume rather than pre-rendering visibility.

### Parsimonious Ray Sampling and Fused Rendering
- **Definition:** A rendering optimization that infers ray-BBox intersection to sample query points only within the scene bounding box, applicable only to bounded scenes [S1, unofficial].
- **Steps:** Fuse approximately ten point-wise operations for the forward and backward pass of the density-to-alpha function conversion [S1, unofficial]. In the volume rendering accumulation, halt tracking a ray once the accumulated transmittance falls below $10^{-3}$ [S1, unofficial].

### Surface Localization Acceleration
- **Definition:** Acceleration methods that localize the surface interface and concentrate samples only in relevant regions, effectively skipping empty space, because only 10-20% of evaluated samples have non-zero density [S2].
- **Steps:** Refine the sampling strategy to focus solely on the localized surface [S2].
- **Comparison:** Standard volumetric rendering is inefficient because it samples the entire ray; surface localization reduces the number of required MLP evaluations by skipping empty space [S2].

### Per-ray Volume Culling
- **Definition:** Optimization to avoid visiting every volume at every step. Previously, the march visited every volume at every step just to ask cell_index whether it was inside, and almost always was not. The new method builds an active list up front, so a step only visits volumes whose t-range contains it [S3, unofficial].
- **Comparison:** Differs from the previous approach which visited every volume at every step. The new approach is pure work elimination and produces byte-identical output [S3, unofficial].

## Background
Per-ray volume culling was introduced in the cvcGL library to optimize multi-volume rendering [S3, unofficial]. Parsimonious ray sampling is associated with Direct Voxel Grid Optimization for Radiance Fields [S1, unofficial]. Surface localization acceleration is a general category of techniques discussed in recent surveys on learning-based 3D representations [S2].

## Sources
[S1] Improved Direct Voxel Grid Optimization for Radiance Fields Reconstruction, https://doi.org/10.48550/arxiv.2206.05085, fetched 2026-10-26 (unofficial)
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] cvcGL VolRenNode, CUDA raycast backend, and the volren_bunny demo, https://github.com/transfix/libcvc/pull/323, fetched 2026-10-25 (unofficial)
