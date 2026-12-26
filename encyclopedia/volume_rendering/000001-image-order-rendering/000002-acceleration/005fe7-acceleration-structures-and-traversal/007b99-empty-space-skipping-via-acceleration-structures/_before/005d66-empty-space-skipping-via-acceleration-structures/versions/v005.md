# Empty Space Skipping via Acceleration Structures


## Overview
Empty space skipping accelerates volume rendering by identifying and bypassing regions of the volume or ray path that do not contribute to the final image [G]. This family sets itself apart from its siblings by using discrete segment lists, screen-space occlusion maps, or geometric bounding volumes to skip empty space or occluded blocks [G].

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

### [SparseLeap](5152-sparseleap.md)
SparseLeap is a hybrid object-order (rasterization) and image-order (ray-casting) method for efficient empty space skipping in large, sparse volumes with fine structures. It decouples empty space skipping data structures from the underlying volume representation, avoiding the space fragmentation and hierarchy traversal overhead typical of standard octree-based approaches. By rasterizing view-independent occupancy geometry into per-pixel linked lists of ray segments, it moves the major cost of empty space skipping from the ray-casting shader to GPU hardware rasterization.

### [Hierarchical Bounding Box Tree for Empty-Space Skipping](8182-hierarchical-bounding-box-tree-for-empty-space-skipping.md)
This method accelerates traditional front-to-back ray casting for large-scale volumetric data (specifically aerosols like smoke, fog, and dust) by combining a Hierarchical Bounding Box Tree (BVH) for empty-space culling, early termination of the compositing loop, and adaptive sampling with grouped linear interpolation. It addresses the low efficiency and high resource consumption of standard ray casting when processing large scalar fields. Unlike sibling methods that may rely on octrees or sparse grids, this approach uses a BVH to avoid recording numerous empty nodes, thereby reducing computational complexity and allowing for dynamic updates when the dataset changes.

### [SparseLeap Ray-Casting with Occupancy Misses](9818-sparseleap-ray-casting-with-occupancy-misses.md)
SparseLeap is a volume rendering technique that separates meta-data for empty space skipping from volume data, using a ray-guided framework where ray segments are processed in a list. It extends standard ray-casting by adding an outer loop over ray segments and handling 'occupancy misses' to delay the determination of whether a brick is empty or non-empty until it is actually needed. Unlike octree-based skipping which incurs high depth complexity due to fragmented space subdivision, SparseLeap limits depth complexity significantly by substituting homogeneous sub-trees in the occupancy histogram tree on-the-fly. See [SparseLeap](5152-sparseleap.md), [Hierarchical Bounding Box Tree for Empty-Space Skipping](8182-hierarchical-bounding-box-tree-for-empty-space-skipping.md), [Space Skipping and Empty Volume Culling](10063-space-skipping-and-empty-volume-culling.md), [Empty-space skipping via Acceleration Structure](13062-empty-space-skipping-via-acceleration-structure.md), and [Progressive Ray Casting for Volumetric Models on Mobile Devices](16346-progressive-ray-casting-for-volumetric-models-on-mobile-devi.md) for related methods.

### [Space Skipping and Empty Volume Culling](10063-space-skipping-and-empty-volume-culling.md)
Space skipping and empty volume culling are image-order acceleration techniques that reduce rendering work by identifying and bypassing regions of the volume or ray path that do not contribute to the final image [G]. This family sets itself apart from its siblings by using discrete segment lists, screen-space occlusion maps, or geometric bounding volumes to skip empty space or occluded blocks [G].

### [Empty-space skipping via Acceleration Structure](13062-empty-space-skipping-via-acceleration-structure.md)
This method accelerates direct volume rendering by using a hierarchical min/max acceleration structure to skip transparent regions of the volume data. It reduces the number of samples taken per ray by jumping over blocks that contain no visible data, distinct from sibling methods that may use sparse voxel grids or hierarchical bounding box trees.

### [Progressive Ray Casting for Volumetric Models on Mobile Devices](16346-progressive-ray-casting-for-volumetric-models-on-mobile-devi.md)
This method addresses the computational constraints of interactive volume rendering on mobile devices by combining multiresolution data structures with acceleration techniques. It solves the trade-off between frame rate and visual fidelity by using a lower-resolution dataset for exploration and progressively refining high-resolution details in regions of interest. It incorporates Empty Space Skipping (ESS) and Early Ray Termination (ERT) to reduce sampling overhead.

### Auxiliary terms for empty space skipping and smoke mitigation
#### definition
- [S1, unofficial] A method to skip empty space using a hierarchical formulation to reduce computational impact, and a quadratic term on visibility to mitigate smoke-like artifacts in real scenes.
#### step
- [S1, unofficial] For each hierarchical level above the first, store the voxel grid of the previous level. If the density value for a voxel in that grid is smaller than a threshold $\lambda_v = 1.0$, skip the voxel and treat it as empty [S1, unofficial].
#### formula
- [S1, unofficial] Auxiliary loss $L_s = \lambda_s (-4(T - 0.5)^2 + 1)$, where $T$ is the total visibility for each ray, and $\lambda_s = 0.1$ [S1, unofficial]. This term helps mitigate smoke-like artifacts and keeps real scenes sparse [S1, unofficial].
#### parameter
- [S1, unofficial] $\lambda_s = 0.1$ [S1, unofficial].

## Background
The concept of empty space skipping is fundamental to efficient volume rendering, particularly for sparse datasets [G]. Early implementations relied on simple grid traversal with min/max checks [G].

## Sources
[S1] Addressing the Shape-Radiance Ambiguity in View-Dependent Radiance Fields, https://doi.org/10.48550/arxiv.2203.01553, fetched 2026-10-29 (unofficial)
