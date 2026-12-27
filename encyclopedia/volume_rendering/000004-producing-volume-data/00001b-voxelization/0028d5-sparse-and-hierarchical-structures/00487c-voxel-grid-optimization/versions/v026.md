# Voxel Grid Optimization

Also called: Sparse and Hierarchical Voxel Structures, Voxel Grid Compression and Acceleration

## Overview
Voxel Grid Optimization encompasses techniques for compressing, accelerating, and structuring 3D voxel data to reduce memory footprint and improve rendering or traversal performance. It solves the problem of the $O(N^3)$ memory complexity and computational cost associated with dense uniform voxel grids, particularly in large scenes or high-resolution neural rendering pipelines. It sets itself apart from dense voxelization methods by prioritizing sparsity (storing only occupied regions) and hierarchical organization (varying resolution based on content), distinguishing it from [Sparse and Hierarchical Structures](4391-sparse-and-hierarchical-structures.md) by focusing specifically on the optimization of the grid representation itself rather than just the construction pipeline.

## Shared principles
The family shares the goal of reducing the storage and computational cost of representing a 3D scalar or vector field defined on a grid. Common mechanisms include:
1.  **Sparsity:** Discarding empty or low-information voxels to avoid storing $N^3$ elements when the active volume is small [S1, S2, unofficial].
2.  **Compression:** Using encoding schemes (e.g., Run-Length Encoding, predictive coding) to reduce the bit-depth or redundancy of voxel data [S1, unofficial][S3].
3.  **Hierarchical Resolution:** Allocating higher resolution to geometrically complex or informative regions and lower resolution elsewhere to balance quality and memory [S1, unofficial].
4.  **Acceleration:** Using bounding volumes or spatial structures (BVH, Octrees) to skip computations for empty space during ray marching or traversal [S2, unofficial].

## Subtopics

### [3D Voxel Grid Smoothing](833-3d-voxel-grid-smoothing.md)
A preprocessing operation that reduces high-frequency noise and aliasing artifacts in scalar voxel grids prior to isosurface extraction or rendering. It implements a local 3×3×3 convolution using a separable 1D kernel $\{0.5, 1.0, 0.5\}$, providing an efficient low-pass filter. Choose this when the input grid contains noisy density values that cause jagged artifacts in downstream processing.

### [Binary Voxel RLE Encoding](1071-binary-voxel-rle-encoding.md)
Compresses 3D occupancy grids using Run-Length Encoding (RLE) to store only binary occupancy data within a minimal bounding box. It solves the storage problem for large sparse grids by encoding runs of identical values (0 or 1) as a value byte and a count byte (stored as count-1, range 0-255). Choose this when memory bandwidth is critical and only binary occupancy (not density/color) is required.

### [Coordinate Grid Generation](1273-coordinate-grid-generation.md)
Creates structured sets of sample points (coordinate tensors) within a spatial domain, mapping discrete indices to continuous physical or Normalized Device Coordinates (NDC). It solves the input requirement for neural field training and SDF evaluation. Choose this as a foundational step for any method requiring explicit coordinate sampling, such as [Density Voxel Grid Reconstruction](8216-density-voxel-grid-reconstruction.md).

### [Occupancy Voxel Creation](2628-occupancy-voxel-creation.md)
Converts a continuous density matrix into a boolean occupancy mask by identifying fully occupied $2 \times 2 \times 2$ blocks via convolution. It returns a mask indicating which blocks are completely filled. Choose this when downsampling a high-resolution density field into a coarser, block-based occupancy representation for acceleration structures.

### [Grid Resolution Calculation](2908-grid-resolution-calculation.md)
Determines discrete grid dimensions $(N_x, N_y, N_z)$ by anchoring the Y-axis to a target voxel count and scaling X and Z based on the scene's bounding box aspect ratio. It solves the problem of mapping continuous extents to a finite addressable structure while preserving aspect ratio. Choose this when a specific memory budget or target resolution along one axis is required.

### [Voxelization Optimization](3191-voxelization-optimization.md)
Techniques that reduce the computational overhead of converting 3D geometry to voxel grids, focusing on the rasterization pipeline (stream output, instancing, LOD) rather than storage. It addresses bottlenecks in dynamic scenes by caching transformed vertices and using instanced rendering for slices. Choose this for real-time voxelization of dynamic or high-draw-call scenes.

### [Bounding Volume Optimization](3583-bounding-volume-optimization.md)
Minimizes raymarching computation by culling primitives using Axis-Aligned Bounding Boxes (AABBs) and resizing the voxel array to the tightest bounds of occupied data. It eliminates unused regions that cause false positives and skips SDF evaluations for non-intersecting primitives. Choose this to accelerate ray marching in sparse scenes or when using SDF-based primitives.

### [Bucket-based LBVH construction](5163-bucket-based-lbvh-construction.md)
Builds a Bounding Volume Hierarchy (BVH) for voxel models by grouping voxels into dynamic buckets rather than using fixed-size spatial partitioning. It solves the problem of efficiently building acceleration structures for sparse volumes on the GPU. Choose this when constructing BVHs for highly irregular sparse voxel distributions on the GPU.

### [Density Voxel Grid Reconstruction](8216-density-voxel-grid-reconstruction.md)
Generates high-quality 3D scenes and novel views using a density voxel grid after camera pose optimization. It serves as a final reconstruction stage, distinguishing itself from NeRF (MLP) and Plenoxels (SH) by using explicit density voxels. Choose this for high-fidelity novel view synthesis where explicit grid storage is preferred over implicit neural networks.

### [Incremental Voxel Training](17763-incremental-voxel-training.md)
A training strategy that suppresses optimization of peripheral voxels in early stages to prevent overfitting and degenerate solutions (holes/floaters). It dynamically expands the trainable bounding box based on iteration count. Choose this for training sparse voxel fields from limited or sparse input views to ensure stable convergence.

### [HieRarchical Sparse Radiance Grid (HrSRG)](20637-hierarchical-sparse-radiance-grid-hrsrg.md)
Assigns higher voxel resolution to informative 3D spaces and lower resolution elsewhere, avoiding Trilinear Interpolation to maintain speed. It treats voxel values as direct optimization parameters (like a texture atlas) and uses perceptual loss. Choose this for high-quality neural rendering with large memory footprints where interpolation artifacts are unacceptable.

### Volume Buffer
#### definition
- A volume data caching structure that encapsulates functionality, storage, and access similar to a Frame Buffer Object (FBO), but for 3D scalar data. It rasterizes primitives in 3D space and accumulates up to 1024 bits of arbitrary data per voxel [S1, unofficial].
#### step
- Generate the final volume by fusing three intermediate passes (one for each perpendicular sweep axis) into a single multi-buffer using the MAX blending operation [S1, unofficial].
- Disable face culling and z-test, and do not attach a z-buffer to the frame buffer object [S1, unofficial].
- Use the OpenGL extension for layered rendering, writing to `gl_Layer` in the geometry shader to render primitives to arbitrary volume texture layers [S1, unofficial].
#### parameter
- Max bits per voxel: 1024 bits [S1, unofficial].
- Max render targets: 8 floating point render targets (MRTs), as 8 is the current maximum available number of MRTs [S1, unofficial].
#### comparison
- Uses MAX blending for scalar data fusion instead of the OR operation used in binary voxelization [S1, unofficial].

### Voxelization Projection Culling
#### definition
- Optimizes multi-pass voxelization by skipping primitives whose precomputed dominant axis does not match the current projection direction, preventing redundant voxel writes [S2, unofficial].
#### step
- In the vertex shader, compute world position. If multi-pass mode is active, read the primitive's dominant axis from `triDominantAxis[vid / 3]`. Compare with `projDir.direction`. If they mismatch, skip the primitive [S2, unofficial].
#### parameter
- `kVoxelizationMultiPass = !kVoxelizationSinglePass` (compile-time flag controlling pass strategy) [S2, unofficial].
#### layout
- `VoxelProjectionDir` struct: `uint direction`; (bound to buffer 2). `triDominantAxis` buffer: bound to buffer index 10 (`TRI_DOMINANT_BUFFER_BINDING_IDX`) [S2, unofficial].
#### pitfall
- Vertex ID to triangle ID mapping uses integer division `vid / 3`, assuming contiguous triangle strips/arrays [S2, unofficial].

### Rate-distortion training objective with spatial predictive coding
#### step
- Incorporate the bitrate of prediction residuals into the loss function and jointly train for rate and distortion to enhance spatial correlation of the voxel grid [S3].
#### parameter
- Trade-off factor $\lambda$ controls the emphasis on bitrate during training; a larger $\lambda$ emphasizes bitrate more, while $\lambda=0$ removes rate loss entirely [S3].
#### number
- Ablation study shows disabling rate loss increases model size by +0.633 MB while improving PSNR by +0.13 dB and SSIM by +0.002 [S3].
#### comparison
- Training without rate loss ($\lambda=0$) yields better rendering quality but causes a rapid increase in bitrate, harming overall RD performance [S3].

### SuperVoxel Grid Representation
#### definition
- Extended voxel grid support in Mitsuba 3 for fair comparison, including SuperVoxels, Residual Ratio Tracking, weighted free flight sampler, and tricubic interpolation [S4].
#### step
- SuperVoxels: Voxel grid is downsampled by a constant factor in each axis at load time, storing aggregated medium density, local majorant and minorant statistics [S4].
- Residual Ratio Tracking: Used for next-event shadow ray transmittance queries, using aggregated statistics from SuperVoxels [S4].
- Weighted free flight distance sampler: Uses local SuperVoxels to reduce memory traffic [S4].
- Tricubic interpolation: Used for texture taps to the volume grid to reduce 'blocky' artifacts at lower LODs [S4].
#### number
- Compression rate: ~4000x compared to voxel grids, without quantization, compression, or pruning [S4].
- Hardware: NVIDIA RTX 6000 Pro (Blackwell) [S4].
- Scene: WDAS Cloud cloud, 1.4x downsampled version used as max voxel grid size [S4].
- Primitives: Mixture uses 46k primitives [S4].

## Background
The need for voxel grid optimization arises from the cubic memory complexity of dense 3D grids. Early methods focused on binary occupancy and GPU-based rasterization for real-time applications [S1, unofficial]. As neural rendering and high-fidelity volume visualization grew, methods like [Density Voxel Grid Reconstruction](8216-density-voxel-grid-reconstruction.md) and [HrSRG](20637-hierarchical-sparse-radiance-grid-hrsrg.md) introduced explicit grid representations with adaptive resolution and compression [S1, unofficial][S3, S4]. Techniques like [Binary Voxel RLE Encoding](1071-binary-voxel-rle-encoding.md) and rate-distortion training [S3] address the storage bottleneck, while [Bounding Volume Optimization](3583-bounding-volume-optimization.md) and [Bucket-based LBVH construction](5163-bucket-based-lbvh-construction.md) address traversal speed [S2, unofficial].

## Sources
[S1] Two Simple Single-pass GPU methods for Multi-channel Surface Voxelization of Dynamic Scenes, https://doi.org/10.2312/pe/pg/pg2011short/031-036, fetched 2026-10-26 (unofficial)
[S2] kakashidinho/VoxelConeTracingMetal, https://github.com/kakashidinho/VoxelConeTracingMetal, fetched 2026-10-26 (unofficial)
[S3] SPC-NeRF: Spatial Predictive Compression for Voxel-Based Radiance Field, https://doi.org/10.1145/3795528, fetched 2026-10-26
[S4] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
