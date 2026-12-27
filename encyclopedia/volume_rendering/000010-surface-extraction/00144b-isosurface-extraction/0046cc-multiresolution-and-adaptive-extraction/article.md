# Multiresolution and Adaptive Extraction
## Overview
Multiresolution and Adaptive Extraction encompasses techniques that extract isosurfaces from hierarchical data structures (such as octrees or voxel pyramids) to balance geometric fidelity with computational performance [G]. This family addresses the problem of excessive geometry generation in low-detail areas and insufficient detail in high-curvature regions, enabling real-time interaction with large-scale volumetric data [G]. A representative approach is a sequential pipeline that extracts isosurfaces at multiple resolutions by downsampling the input grid [S1, unofficial].
## Shared principles
All methods in this family operate on a discretized domain, typically a regular grid (Cartesian, octree, or tetrahedral) where each cell contains scalar values or occupancy states at its vertices or centers [G]. The core mechanism involves a hierarchical data structure that allows traversal at multiple resolution levels [G]. The extraction process is decoupled from a fixed grid resolution; instead, a selection criterion determines the depth of traversal for each region of the domain [G]. This selection is often dynamic, changing per frame based on rendering performance or camera position [G]. A critical challenge shared by these methods is the management of discontinuities at the boundaries where cells of different resolutions meet; methods either explicitly patch these cracks to ensure watertightness or accept the resulting gaps as a visual trade-off for performance [G].
## Subtopics

### [Adaptive Minimum Projected Size Adjustment](7457-adaptive-minimum-projected-size-adjustment.md)
A dynamic level-of-detail (LOD) control mechanism for isosurface extraction that automatically adjusts the minimum projected size of surface elements frame-to-frame to maintain a target framerate during user interaction. Unlike fixed minimum projected size approaches, which cause surface complexity to scale directly with camera distance and can result in poorly or over-populated geometry, this method balances detail and performance based on actual frame timing. It ensures that the displayed surface remains refined during idle moments while preventing excessive geometry generation during active interaction. The method operates by modulating the minimum projected size threshold used during the surface extraction process, adjusting the criteria for which geometric primitives are generated or retained based on the rendering performance of the previous frame.

### [Non-reconnected Multiresolution Isosurfacing](7512-non-reconnected-multiresolution-isosurfacing.md)
A surface extraction technique that intentionally omits geometric reconnection between adjacent cells of different resolutions to maintain interactive frame rates during dynamic Level of Detail (LOD) selection. It solves the problem of computational overhead in tracking neighbors and reconnecting surface elements in unconstrained hierarchies, relying on sufficient polygon density to keep resulting cracks visually negligible. Unlike sibling methods that enforce mesh coherence through explicit reconnection or oracle-based constraints, this method accepts visible gaps as a trade-off for speed, particularly in dynamic sculpting contexts where the surface is constantly changing. The output is a set of independent surface polygons; if a standard mesh is required for export, a global offline reconnection process must be performed separately.

### [Adaptive Multiresolution Extraction with Oracle](11830-adaptive-multiresolution-extraction-with-oracle.md)
A technique that adaptively extracts meshes from coarser-resolution nodes to gain speed, using an 'oracle' structure to manage level of detail and patch cracks at resolution junctions. It solves the problem of cracks appearing at junctions where finer-resolution octree cells are adjacent to coarser cells by patching resulting meshes to guarantee continuity. Unlike methods that process only the deepest leaves, this approach exploits the multiresolution nature of the octree to process higher-resolution volumes at real-time rates by adaptively deciding to extract the mesh from fewer, coarser-resolution nodes. The oracle determines the traversal depth based on criteria such as predicted maximum surface curvature and distance to the camera view position.

### [Extended Particle System with Gradient-Weighted Projection](15135-extended-particle-system-with-gradient-weighted-projection.md)
A surface extraction method using a particle system where repulsive and attractive forces are decoupled in time, using gradient-weighted projection to settle particles on the isosurface and Voronoi diagrams for incremental insertion. It sets itself apart from sibling methods by explicitly separating the temporal dynamics of attraction (projection to the isosurface) and repulsion (distribution optimization), allowing for adaptive weighting between grayscale and second-order gradient terms during the projection phase. The method builds on traditional particle system-based surface extraction algorithms but introduces decoupled force mechanisms and gradient-weighted projection. It operates on a voxel pyramid, initializing particles at coarse levels and refining them through iterative projection and insertion.

### Multi-Resolution Iso-surface Extraction Pipeline
A sequential pipeline that extracts isosurfaces at multiple resolutions by downsampling the input grid [S1, unofficial].
#### step
- [S1, unofficial] Call RunMarchingCubes on the base grid with resolution = 0.
- [S1, unofficial] Loop i from 0 to scalingLevels - 1.
- [S1, unofficial] Downsample the current grid.
- [S1, unofficial] Call RunMarchingCubes on the downsampled grid with resolution = i + 1.
#### parameter
- [S1, unofficial] zVoxelRes float32 - Z-axis voxel resolution, passed to driver.
- [S1, unofficial] isoValue float32 - Hardcoded to 0.5.
- [S1, unofficial] scalingLevels uint - Number of downsampling steps.

## Background
The techniques described in this family are primarily associated with the development of interactive visualization tools for large-scale volumetric datasets, particularly in the neurodata domain [S1, unofficial]. The approach reflects the need for real-time rendering capabilities in scientific visualization where data volumes are too large for uniform high-resolution extraction [G]. The provided evidence shows a Go implementation that reads CUTOUT data from HDF5 files and calls a C++ IsoSurfaceExtraction library driver to perform the extraction [S1, unofficial].
## Sources
[S1] neurodata/meshconverter, https://github.com/neurodata/meshconverter, fetched 2026-10-28 (unofficial)
