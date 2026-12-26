# Multiresolution and level of detail
## Overview
Multiresolution and level of detail (LOD) techniques manage volumetric data at varying spatial resolutions to balance rendering fidelity against memory and computational constraints [S2, unofficial]. By representing data hierarchically, these methods allow the renderer to select the most economical resolution for each feature or viewing distance, making hierarchical structures explicit and efficient [S1, unofficial]. Unlike [Dense grids and memory layout](3-dense-grids-and-memory-layout.md) which focuses on static storage, or [Compression](4-compression.md) which focuses on bitstream efficiency, this family focuses on the structural hierarchy and dynamic selection of resolution levels during rendering [S2, unofficial].

## Shared principles
All methods in this family share the core mechanism of generating a hierarchy of data representations at different spatial resolutions [G]. This hierarchy is typically constructed using one of two approaches:
1. **Spatial Hierarchies:** Structures like Octrees or Bricks that partition the volume domain into sub-regions of varying sizes [G].
2. **Frequency-Domain Transforms:** Methods like Wavelets that decompose data into coefficients representing different spatial frequencies [G].

Common mathematical and structural operations include:
* **Scaling Factors:** Defining a scale factor $s$ such that the new resolution $N_{\text{new}}$ relates to the previous resolution $N_{\text{prev}}$ by $N_{\text{new}} = s \times N_{\text{prev}}$ or $N_{\text{new}} / N_{\text{prev}} = s$ [G].
* **Interpolation and Filtering:** Using interpolation kernels (e.g., trilinear) or filtering to estimate values at new grid points or to generate coarser levels from finer ones [G].
* **Selection and Culling:** Dynamically choosing which resolution level to render based on spatial hierarchy (distant or less important regions) and hardware constraints [G].

## Subtopics

### [Mesh Simplification](1032-mesh-simplification.md)
Reduces triangle count of extracted isosurfaces using iterative edge collapses. Chosen when rendering extracted geometry rather than raw voxels.

### [Wavelet-based Volume Rendering](1052-wavelet-based-volume-rendering.md)
Uses frequency-domain decomposition for error-bounded lossy compression and on-the-fly decompression. Chosen for large datasets exceeding memory.

### [Multi-Tetra Framework](1183-multi-tetra-framework.md)
Approximates regular volumes with a hierarchy of tetrahedra via recursive subdivision. Chosen for error-based simplification without interpolation artifacts.

### [Multi-Resolution Volume Visualization (Split-and-Collapse)](1692-multi-resolution-volume-visualization-split-and-collapse.md)
Dynamically adjusts spatial resolution of regions using greedy split/collapse operations. Chosen for interactive rendering within fixed memory limits.

### [Multiresolution Decomposed Volume Rendering](2277-multiresolution-decomposed-volume-rendering.md)
Exploits multiresolution decomposition properties *during* rendering for adaptive refinement. Chosen for progressive rendering and error-bounded visualization.

### [iNGP Hierarchy Configuration](2404-ingp-hierarchy-configuration.md)
Defines parameters for multi-resolution hash grids in neural rendering. Chosen for efficient mapping of 3D coordinates to feature embeddings.

### [Level of Detail for Volumetric Terrain](2459-level-of-detail-for-volumetric-terrain.md)
GPU-friendly LOD for procedural terrain using hexahedral blocks. Chosen for infinite procedural terrain without preprocessing.

### [Window/Level Volume Raycasting with Bricking](2775-window-level-volume-raycasting-with-bricking.md)
Renders brick-structured datasets with configurable quality modes. Chosen for direct volume rendering with spatial partitioning.

### [Active Cut Management](3380-active-cut-management.md)
View-dependent LOD maintaining an "active cut" of octree nodes. Chosen for balancing visual fidelity against frame time and bandwidth.

### [World Dimension Constants and Hierarchy](3635-world-dimension-constants-and-hierarchy.md)
Defines static spatial partitioning parameters (bricks, tiles, chunks). Chosen as the structural foundation for memory management.

### [LOD Selection and Culling](5338-lod-selection-and-culling.md)
Family of techniques for dynamically choosing resolution levels and culling regions. Chosen for decision logic on *when* and *where* to apply lower fidelity.

### [Upsampling and Super-Resolution](5339-upsampling-and-super-resolution.md)
Increases spatial resolution to address detail loss. Chosen for reconstruction of high-frequency content.

### [Face Subsampling](6025-face-subsampling.md)
Reduces tetrahedral mesh load by selecting internal faces. Chosen for interactive frame rates on large tetrahedral meshes.

### [Wavelet-based Multiresolution](6266-wavelet-based-multiresolution.md)
Decomposes data into approximation and detail coefficients. Chosen for efficient storage and view-dependent LOD.

### [Adaptive Resolution Data Management](8131-adaptive-resolution-data-management.md)
Dynamically adjusts resolution based on local data characteristics. Chosen for heterogeneous datasets.

### [Adaptive-FAM](8156-adaptive-fam.md)
Encodes micro-blocks into queryable micro-models. Chosen for out-of-core visualization with low latency.

### [Pyramid Level Model Selection](8808-pyramid-level-model-selection.md)
Selects LOD hierarchy model for streaming bricks. Chosen for resolving conflicts between metadata and renderer expectations.

### [Pyramid and Downsampling Structures](9527-pyramid-and-downsampling-structures.md)
Generates hierarchy of decreasing resolutions. Chosen for accelerating rendering and reducing aliasing.

### [Multiresolution Volume Sampling: Intrablock](11149-multiresolution-volume-sampling-intrablock.md)
Handles sampling within a single block. Chosen when rendering requires consistent sampling within a partition.

### [Tiled 2D Texture Volume Representation](11786-tiled-2d-texture-volume-representation.md)
Stores 3D volume in 2D texture tiles. Chosen for hardware lacking native 3D texture support.

### [Automatic Volume Decimation](19535-automatic-volume-decimation.md)
Reduces resolution upon load if voxel count exceeds threshold. Chosen for automatic memory management in interactive viewers.

### [Multiresolution Hilbert Curve for Annotations](20365-multiresolution-hilbert-curve-for-annotations.md)
Visualizes annotations using Hilbert curve hierarchy. Chosen for managing detail in genomic annotation visualization.

### [Level-of-Detail Joining and Stitching](24077-level-of-detail-joining-and-stitching.md)
Eliminates cracks at boundaries between different resolutions. Chosen for ensuring topological continuity.

### [Dynamic Representation](24334-dynamic-representation.md)
Parameterizes data evolution over time. Chosen for reducing memory for temporal sequences.

### Parallel Multiresolution
A parallel multiresolution technique proposed by Gao et al. to accelerate large dataset visualization [S3].

### Importance-based MIP Compositing
A compositing model that selects the current valid level of sparseness based on the associated volume object's importance [S4, unofficial]. It determines the valid level of sparseness for the volume object [S4, unofficial].

### Dynamic Isosurface and Level of Detail (DYNAISOLOD)
Represents different LODs as differently sized hexahedral "virtual voxels" [S5, unofficial]. It joins adjacent voxel cells to create larger virtual voxels, stores the resolution value as a third dimension of a kd-tree, and creates the LODTree file (3D kd-tree with associated data) in parallel using MPI [S5, unofficial]. At visualization time, it executes search, geometry-creation, and rendering algorithms [S5, unofficial]. It operates in voxel space rather than geometry space, avoiding the assumption of stable underlying surface geometry and eliminating the need for recalculation when thresholds change [S5, unofficial]. It is a core component of Sandia's EIGENNR project and is applied to structured rectilinear grid data from the CTH simulation code [S5, unofficial].

### World Metadata Visualization
Visualizes world metadata (u, v, anchor, extent, t) by encoding one field into an 8-bit color value based on `frame.flags.z` [S6, unofficial]. It computes intersection `t, u, v` using `appearance_intersection(anchor, extent, direction, ray)`; if false, it discards the ray [S6, unofficial]. It packs floats to uints: `fields[0]=u`, `fields[1]=v`, `fields[2]=anchor.x`, `fields[3]=anchor.y`, `fields[4]=anchor.z`, `fields[5]=extent.x`, `fields[6]=extent.y`, `fields[7]=t` [S6, unofficial]. It selects the field index from `frame.flags.z`, extracts the lowest 8 bits of `word`, and replicates to RGB: `color = (word & 0xFF) / 255.0` [S6, unofficial]. Input attributes include `legacyColor` (vec3, loc 0), `material` (uvec4, loc 1), `direction` (uint, loc 2), `anchor` (vec3, loc 3), and `extent` (vec2, loc 4) [S6, unofficial].

### Image Plane Subsampling
Subsamples the image plane by a factor of 8 to smooth out noise and reduce dimensions [S7, unofficial]. Original images are 512 pixels square with 18 layers, resulting in a voxel cube of 512x512x18 [S7, unofficial]. After subsampling by 8, the voxel cube dimensions become 64x64x18 [S7, unofficial].

### Sparse and Dense Rendering Styles
A method to define levels of sparseness by assigning different rendering techniques as different levels of sparseness, combined via compositing [S8]. The dense representation can be represented by direct volume rendering (DVR) and the sparse one by non-photorealistic contour rendering [S8]. The combination is achieved by the two level volume rendering concept, where each ray is partitioned by intersecting objects into sub-rays [S8]. Local compositing is done for each sub-ray according to the rendering technique chosen for the respective object [S8]. The result of an entire ray is achieved in a global compositing step which combines the results of the individual sub-rays [S8]. In the example shown, context information is rendered using standard DVR where no occlusion occurs, and in case of occlusion of the inner structure, a different sparse rendering technique (summation, contour enhancement, or maximum intensity projection) is applied for local compositing [S8]. Global compositing is done by using DVR [S8].

### Fine Mode Rendering
Sets `self.mode` to 'fine' [S9, unofficial].

### Coverage Threshold
For a fixed resolution of $1024^3$ and max depth 7, a coverage threshold of 0 results in 13802 tiles, 103 KB octree, 18.12 MB tile map, and 52% usage [S10]. A threshold of 0.25 results in 20520 tiles, 217 KB octree, 11.5 MB tile map, and 63.8% usage [S10]. A threshold of 0.5 results in 24423 tiles, 260 KB octree, 11.0 MB tile map, and 66.5% usage [S10]. A threshold of 0.75 results in 27373 tiles, 288 KB octree, 11.0 MB tile map, and 67.5% usage [S10]. A threshold of 1 results in 29185 tiles, 303 KB octree, 11.1 MB tile map, and 67.6% usage [S10]. Higher coverage constraint decreases tile map size but increases octree size, with optimal being intermediate [S10]. Practically, a coverage threshold of 1 is often used for compactness [S10].

### 3D Texture Volume Rendering
Rendering volumetric data by mapping it to 3D textures processed by hardware texture units [S11]. With a hardware texture memory limit of 64 MB and screen resolution of 1024x768 pixels, multimodal volumes under 64 MB occupying a quarter of the screen space achieve 10 frames per second (stereo) [S11]. Performance drops to 5 frames per second when volumes occupy more than half the screen due to Raster Manager overload [S11].

### HIVE Training Strategy
Stage 1 optimizes 8 hierarchical volumes (resolutions $2^3$ to $256^3$) for 80,000 iterations [S12, unofficial]. Stage 2 adds a sparse volume ($512^3$) and optimizes for 20,000 iterations [S12, unofficial]. Stage 3 adds a sparse volume ($1024^3$) and optimizes for 200,000 iterations [S12, unofficial]. Total iterations for NeuS+Ours example is 300,000 [S12, unofficial]. The optimizer is Adam (beta1=0.9, beta2=0.999) [S12, unofficial]. MLP Learning Rate is 5e-4, decreased to 1/20 [S12, unofficial]. Volume Learning Rates are: $2^3$: 1e-2, $4^3$: 1e-2, $8^3$: 1e-2, $16^3$: 1e-2, $32^3$: 1e-2, $64^3$: 1e-3, $128^3$: 1e-4, $256^3$: 1e-4, $512^3$: 1e-4, $1024^3$: 1e-4, all decreased to 1/100 [S12, unofficial].

### Recursive Virtual Segment Assignment
Computes virtual budget minimums for the root node: `computeVirtualBudgetMinimums(node)` [S13, unofficial]. If node is virtual, it resolves target: `const target = resolveVirtualNodeContentTarget(node, lodMaxDepth, samplingRatePerLevel)` [S13, unofficial]. It allocates targets to children: `allocateContentTargetsByChildCount(node, target)` [S13, unofficial]. It recursively processes all children: `for (const child of node.children) { assignVirtualSegmentContentTargetsRecursive(child, lodMaxDepth, samplingRatePerLevel); }` [S13, unofficial].

### Integer-Stride Subsampling for Previews
A system for building validated 3D volumes from DICOM series, preserving full resolution, and generating lower-resolution preview levels via integer-stride subsampling [S14, unofficial]. It loads SeriesVolume from DICOM series [S14, unofficial]. It creates PreparedVolume for full resolution with write=False flag on voxels array [S14, unofficial]. It calculates preview strides for target max_dimension: `stride_i = max(1, ceil(size_i / max_dimension))` for each axis i in Z, Y, X [S14, unofficial]. It generates preview levels by subsampling the volume using the calculated integer strides, preserving physical sample positions but not providing anti-aliasing [S14, unofficial]. DEFAULT_PREVIEW_DIMENSIONS is a tuple of integers (128, 256, 384) representing target maximum dimensions for preview levels [S14, unofficial]. Preview downsampling does not provide anti-alias filtering; previews are intended for navigation, not diagnosis [S14, unofficial].

### Foveated Rendering with Gabor Fields
A technique to reduce rendering costs by progressively discarding Gabor primitives as the distance from the gaze location (eccentricity) increases, done on a per-ray basis at render time [S15]. The primary bottleneck remains BVH traversal even after reducing primitive count and integration cost [S15]. This approach truncates the representation, whereas other methods might combine tight spectral control with post-rendering filtering techniques like denoising for more aggressive removal [S15].

### Virtual Budget Minimum Computation
If node is not virtual, it sets minimum to 1 if `node.count > 0`, else 0 [S13, unofficial]. If node is virtual, it sets minimum to the sum of `computeVirtualBudgetMinimums(child)` for all children [S13, unofficial]. The result is stored in the build state (exact storage mechanism not given in the sources). It returns minimum [S13, unofficial].

## Background
Multiresolution representations provide a simple hierarchical framework for interpreting image information, allowing the most economical resolution to be used for each feature [S1, unofficial]. At different resolutions, details characterize different physical structures, making hierarchical structures more explicit [S1, unofficial]. This approach is efficient for analyzing information content, as coarse resolutions correspond to larger structures providing context [S1, unofficial].

In volume rendering, hierarchical data structures are used to improve processing of data-intensive applications [S2, unofficial]. Most algorithms process volumetric data into different resolutions in the spatial or frequency domains [S2, unofficial]. Octree or similar spatial structures and wavelet transformation are the most popular methods [S2, unofficial]. Low-resolution data are selected to replace original data during rendering to reduce the size of volumetric data residing in GPU memory, without severely affecting rendering quality [S2, unofficial].

Historically, 3D texture volume rendering was used for multimodal volumes under 64 MB, achieving 10 fps on 1024x768 screens, but performance dropped to 5 fps for larger volumes due to Raster Manager overload [S11]. More recent developments include parallel multiresolution techniques for large dataset visualization [S3], importance-driven compositing [S4, unofficial], and voxel-space dynamic isosurfacing (DYNAISOLOD) for supercomputer simulation data [S5, unofficial].

## Sources
[S1] Direct rendering of multiresolution decomposed volume data., https://doi.org/10.82465/4870, fetched 2026-10-26 (unofficial)
[S2] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S3] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S4] Implementation of Importance-Driven Volume Rendering, https://www.cg.tuwien.ac.at/research/publications/2005/Thurner-2005-IVR/Thurner-2005-IVR-paper.pdf, fetched 2026-10-29 (unofficial)
[S5] Dynamic isosurface extraction and level-of-detail in voxel space, https://digital.library.unt.edu/ark:/67531/metadc707496/?q=marching cubes, fetched 2026-10-28 (unofficial)
[S6] aivv73/bend-voxel, https://github.com/aivv73/bend-voxel, fetched 2026-10-28 (unofficial)
[S7] Hardware accelerated volume rendering, https://paulbourke.net/miscellaneous/glvol/index.html, fetched 2026-10-30 (unofficial)
[S8] Importance-Driven Feature Enhancement in Volume Visualization, https://doi.org/10.1109/tvcg.2005.62, fetched 2026-11-05
[S9] Jumpat/SegmentAnythingin3D, https://github.com/Jumpat/SegmentAnythingin3D, fetched 2026-10-26 (unofficial)
[S10] TileTrees, https://doi.org/10.1145/1230100.1230104, fetched 2026-10-26
[S11] Multimodal volume-based tumor neurosurgery planning in the virtual workbench, https://doi.org/10.1007/bfb0056289, fetched 2026-10-26
[S12] HIVE: HIerarchical Volume Encoding for Neural Implicit Surface Reconstruction, https://doi.org/10.48550/arxiv.2408.01677, fetched 2026-10-26 (unofficial)
[S13] lzy-0618/3DGS-PLY-3DTiles-Converter, https://github.com/lzy-0618/3DGS-PLY-3DTiles-Converter, fetched 2026-10-27 (unofficial)
[S14] sarfrazkhan66003/sinus-3d-viewer-pro, https://github.com/sarfrazkhan66003/sinus-3d-viewer-pro, fetched 2026-10-26 (unofficial)
[S15] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
