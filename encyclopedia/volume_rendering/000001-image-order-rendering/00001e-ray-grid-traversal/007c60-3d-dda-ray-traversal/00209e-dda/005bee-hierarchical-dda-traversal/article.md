# Hierarchical DDA Traversal
## Overview
Hierarchical DDA Traversal accelerates volume rendering by traversing sparse voxel grids or hierarchical data structures (e.g., VDB, MIP-maps) using Digital Differential Analyzer logic [G]. Unlike standard DDA which steps voxel-by-voxel, these methods exploit multi-resolution structures to skip large empty subspaces or coarse regions in single operations [G]. This sets it apart from its siblings: [VolumeHDDA](2353-volumehdda.md) focuses on generic volume tree recursion, [Multi-level DDA with Adaptive Mip Selection](4086-multi-level-dda-with-adaptive-mip-selection.md) uses adaptive mip-level selection for null-collision sampling, and [Macro-Cell Optimization](22568-macro-cell-optimization.md) uses pre-computed macro-cells for opacity culling, whereas the core HDDA algorithm dynamically adapts step sizes based on the underlying tree topology [G].
## Shared principles
All methods in this family maintain a DDA state (time $t$, next boundary crossing $t_{next}$, step direction, and grid dimension) to determine when the ray crosses a structural boundary [G]. The core distinction from flat DDA is the handling of the "step" operation: instead of advancing by a fixed voxel size, the traversal either refines to a finer level of the hierarchy upon entering an occupied node or skips to the next boundary of a coarser empty node [G]. 

The common state variables include:
- $t$: Current ray parameter.
- $t_{next}$: Time of the next boundary crossing along the ray.
- `voxel`: Integer coordinate of the current grid element.
- `dim`: Size of the current grid element (e.g., $2^k$).
- `step`: Direction per axis ($1$ or $-1$).
- `delta`: Time delta per step per axis ($|1/d|$).

The traversal loop generally follows this pattern:
1. Query occupancy at the current `voxel` and `dim` [Hierarchical Digital Differential Analyzer (HDDA)](1122-hierarchical-digital-differential-analyzer-hdda.md).
2. If empty/coarse, advance $t$ to the minimum $t_{next}$ and potentially refine `dim` if the ray enters an occupied child [Hierarchical Digital Differential Analyzer (HDDA)](1122-hierarchical-digital-differential-analyzer-hdda.md).
3. If occupied/leaf, yield the segment or sample [Hierarchical Digital Differential Analyzer (HDDA)](1122-hierarchical-digital-differential-analyzer-hdda.md).
4. Update $t_{next}$ and `voxel` for the axis with the minimum crossing time [Hierarchical Digital Differential Analyzer (HDDA)](1122-hierarchical-digital-differential-analyzer-hdda.md).
## Subtopics

### [Hierarchical Digital Differential Analyzer (HDDA)](1122-hierarchical-digital-differential-analyzer-hdda.md)
HDDA is the canonical implementation for sparse voxel grids like VDB. It maintains a separate DDA state for each level of the tree hierarchy. It performs "multi-resolution leapfrogging," allowing it to traverse coarse nodes when empty and refine to finer voxels only when occupied. Choose this when rendering sparse level sets or VDB data where large empty regions dominate.

### [VolumeHDDA](2353-volumehdda.md)
VolumeHDDA specializes HDDA for generic volume trees to find active ray segments (time spans). It templates the entry level of the hierarchy and recurses down to the leaf level. It sets itself apart by being specialized for generic volume trees rather than level sets, and from [Multi-level DDA with Adaptive Mip Selection](4086-multi-level-dda-with-adaptive-mip-selection.md) by using a fixed hierarchical traversal rather than adaptive mip-level selection. Choose this when extracting temporal or categorical spans from complex tree structures.

### [Multi-level DDA with Adaptive Mip Selection](4086-multi-level-dda-with-adaptive-mip-selection.md)
This method uses a standard DDA loop but dynamically selects the mip level at each step to balance step size and accuracy. It utilizes a majorant texture to perform null-collision sampling. It sets itself apart by avoiding execution divergence on SIMT devices through a single-loop, dynamically selected mip level heuristic rather than separate nested loops for each hierarchy level. Choose this for dense volume rendering on GPUs where branch divergence is costly.

### [Macro-Cell Optimization](22568-macro-cell-optimization.md)
Macro-Cell Optimization partitions the spatial domain into disjoint macro-cells to minimize null collisions and reduce neural network inferences. It stores maximum opacity bounds to bypass transparent regions entirely. Unlike standard DDA, this method groups voxels to enable coarse-grained opacity culling. Choose this for neural volume rendering where inference cost is the bottleneck.

## Background
Not given in the sources.
## Sources
