# 3D Gaussian Splatting LOD methods

Also called: RTGS

## Overview
3D Gaussian Splatting LOD methods optimize the rendering and storage of 3D-GS scenes by reducing the number of primitives or compressing their attributes to mitigate memory bottlenecks and improve rendering performance [S1, unofficial][S2]. They set themselves apart from sibling methods like [Hierarchical Splatting](1168-hierarchical-splatting.md) by focusing specifically on the Gaussian primitive representation, often leveraging spatial overlap and temporal consistency for pruning [S1, unofficial].

## How it works
The core mechanism involves identifying and removing redundant Gaussians based on spatial overlap and temporal consistency [S1, unofficial].

**Inputs and Outputs:**
- Input: A set of 3D Gaussians $\mathcal{G} = \{g_i\}$, where each $g_i$ is defined by position $\mathbf{t}_i$, covariance $\Sigma_i$ (or scale/rotation), opacity $\alpha_i$, and spherical harmonic coefficients $\mathbf{c}_i$ [S1, unofficial][S2].
- Output: A reduced set of Gaussians $\mathcal{G}'$ or a compressed representation with fewer primitives or lower bit-depth attributes [S1, unofficial].

**Data Structures:**
- **Gaussian List:** A flat array or list of Gaussian attributes, organized into a tree structure (e.g., SPT) where nodes store aggregate properties in hierarchical variants [S3, unofficial].
- **Redundancy Metrics:** Spatial overlap scores and temporal consistency values are computed to determine the importance of each Gaussian [S1, unofficial].

**Steps:**
1. **Redundancy Analysis:** Compute a redundancy metric for each Gaussian based on spatial overlap with neighbors and temporal consistency across frames (for dynamic scenes) [S1, unofficial].
2. **Pruning/Selection:** Remove Gaussians with high redundancy scores [S1, unofficial].
3. **Aggregation:** In clustering-based LOD methods, group nearby Gaussians into clusters and merge their parameters (position, covariance, opacity, color) into representative primitives [G].
4. **Rendering:** Rasterize the reduced set of Gaussians using standard 2D Gaussian splatting [S1, unofficial].

**Formulas:**
- Exact formulas for spatial overlap estimation are not provided in the sources. The redundancy metric combines spatial overlap and temporal consistency scores [S1, unofficial].

**Parameters:**
- Pruning threshold: Not given in the sources [G].

**Edge Cases and Pitfalls:**
- **Unreachable Gaussians:** In hierarchical structures like SPTs, a child Gaussian may become larger than its parent, violating the cut condition. These are left in RAM but not rendered to avoid derailing training [S3, unofficial].
- **Rebalancing:** Rebalancing the hierarchy during training was experimented with but found to be too costly for little benefit [S3, unofficial]. Generating improper cuts to fix this is considered worse as it derails training [S3, unofficial]. This inefficiency affects less than 10% of Gaussians in practice [S3, unofficial].

## Subtopics

### EAGLES
EAGLES optimizes 3D-GS by reducing memory footprint, training time, and storage size while maintaining or improving reconstruction quality [S3, unofficial]. It achieves this through attribute quantization, progressive coarse-to-fine training, and aggressive pruning [S3, unofficial]. Unlike standard 3D-GS, which stores full-precision attributes for millions of Gaussians, EAGLES compresses color, rotation, opacity, position, and scale into latent vectors decoded by a small MLP, and reduces the Gaussian count via influence-based pruning [S1, S3, unofficial]. It sets itself apart from sibling LOD methods like H-3DGS by focusing on attribute-level compression and training-time acceleration rather than hierarchical spatial structures [S3, unofficial].

### [3D Gaussian Splatting Compression](8035-3d-gaussian-splatting-compression.md)
3D Gaussian Splatting Compression reduces the storage footprint of 3D-GS scenes by compressing geometric and attribute data. Compact3D avoids quantizing position and opacity to prevent overlapping Gaussians and visual artifacts. EGGS employs Luma-Aware and Volume-Preserving Attribute Factorization. These methods build on [3D Gaussian Splatting LOD methods](5439-3d-gaussian-splatting-lod-methods.md) by focusing on bitstream reduction rather than hierarchical rendering structures [G].

### [LightGaussian](8036-lightgaussian.md)
LightGaussian is a compression method for 3D-GS that reduces model size and accelerates rendering by combining importance-based pruning with Spherical Harmonic (SH) factorization and vector quantization. It achieves up to 15× size reduction with less than 0.5 dB quality drop, and over 200 FPS rendering on consumer-grade GPUs.

### TRIPS
TRIPS is a point-based radiance field rendering technique that rasterizes points into a screen-space image pyramid using trilinear splats, followed by a neural reconstruction network to produce hole-free, crisp images [G]. It solves the blurriness and cloudy artifacts of 3D-GS and the temporal instability and large-gap handling issues of ADOP by projecting neural color descriptors into an image pyramid using trilinear writes to two neighboring resolution layers based on projected point size, avoiding overdraw by rendering only 2x2 splats [G].

### [Multi-scale filtering](8244-multi-scale-filtering.md)
Multi-scale filtering is a family of techniques in 3D-GS that mitigate aliasing artifacts and optimize rendering performance by adapting the Gaussian representation to the camera's viewing frequency or resolution [G]. It sets itself apart from standard 3DGS by explicitly managing the spectral content of the primitives—either through training-time aggregation, test-time covariance regularization, or runtime hierarchical pruning—to ensure the rendered image remains consistent across varying scales [G].

### [Virtual Memory for 3D Gaussian Splatting](8403-virtual-memory-for-3d-gaussian-splatting.md)
Virtual Memory for 3D-GS (Vmem) enables the rendering of large-scale 3D-GS scenes that exceed available GPU memory by applying virtual texturing concepts [G]. It groups Gaussians into fixed-size pages, uses a proxy mesh for visibility culling, and streams only visible pages into a limited GPU buffer [G]. Unlike standard 3D-GS which loads all Gaussians or relies on simple distance culling, Vmem separates virtual and physical address spaces, allowing dynamic LOD selection and just-in-time memory allocation to maintain stable frame rates in memory-constrained environments [G].

### [Gaussian clustering and merging](8436-gaussian-clustering-and-merging.md)
Gaussian clustering and merging refers to a family of techniques that reduce the computational and memory cost of 3D-GS by grouping individual splats into representative clusters or hierarchical nodes. These methods solve the problem of rendering large-scale scenes with millions of Gaussians by enabling Level of Detail (LOD) generation, spatial culling, and memory management. What sets this family apart from sibling methods like [Multi-scale filtering](8244-multi-scale-filtering.md) or [Virtual Memory for 3D Gaussian Splatting](8403-virtual-memory-for-3d-gaussian-splatting.md) is the explicit construction of cluster structures (flat or hierarchical) and the aggregation of Gaussian parameters (position, covariance, opacity, color) to form fewer, larger primitives, rather than merely filtering or paging existing data [G].

### [Budgeted Gaussian Splatting](9672-budgeted-gaussian-splatting.md)
Budgeted Gaussian Splatting (BCT) is a training and deployment method for large-scale 3D-GS that enables continuous, variable primitive counts (Level of Detail) without retraining. It solves the problem of fixed-budget compression by constructing a Morton-ordered tree of primitives and a coverage-preserving prefix cut, allowing for near-lossless quality at low compression ratios. It distinguishes itself from sibling methods like [Hierarchical 3D Gaussian Splatting (H-3DGS)](10279-hierarchical-3d-gaussian-splatting-h-3dgs.md) by providing a single, global primitive ordering whose prefixes define successive approximations of the scene, rather than camera-dependent hierarchical selectors or discrete hierarchy methods.

### [Hierarchical 3D Gaussian Splatting (H-3DGS)](10279-hierarchical-3d-gaussian-splatting-h-3dgs.md)
Hierarchical 3D-GS (H-3DGS) is a Level-of-Detail (LoD) method that organizes 3D Gaussian primitives into a hierarchical structure to enable efficient rendering of large-scale scenes by dynamically selecting appropriate detail levels based on viewing distance. It addresses the memory bottlenecks of standard 3D-GS by training scene chunks independently and merging them into a global LoD hierarchy.

### [Sequential Point Trees (SPTs)](10290-sequential-point-trees-spts.md)
Sequential Point Trees (SPTs) are a hierarchical data structure originally developed for point cloud rendering, adapted here for efficient, view-dependent Level-of-Detail (LoD) selection in 3D-GS without requiring full tree traversal. Unlike sibling methods that rely on static spatial partitioning or post-training hierarchy construction, SPTs enable dynamic LoD hierarchies that evolve continuously during optimization. They are primarily used within the Hierarchical SPT (HSPT) framework to compute the correct LoD cut efficiently for individual views and camera paths.

#### SOGS (Sparse Orthographic Grid Splatting)
SOGS arranges Gaussian attributes into multiple 2D grids, sorts them, and applies a smoothness regularization to penalize pixels with values very different from their local neighborhood on the 2D grid [S2]. For storage, SOGS compresses the RGB grid with JPEG XL and stores all other attributes as 32-bit OpenEXR images with zip compression [S2]. On the MipNeRF360 dataset, SOGS achieves SSIM 0.801, PSNR 26.98, LPIPS 0.238, and a size of 28.80 MB [S2].

#### Unreachable Gaussian Handling
A strategy to tolerate cases where a child Gaussian becomes larger than its parent, making it impossible for the parent to fulfill the SPT cut condition, by leaving these Gaussians in RAM but not rendering them [S3, unofficial]. The steps are: identify Gaussians where the child's scale is larger than the parent's, violating the SPT cut condition; do not rebalance the hierarchy; leave these Gaussians in RAM, but never render or transfer them [S3, unofficial]. Rebalancing the hierarchy during training was experimented with but found to be too costly for little benefit [S3, unofficial]. Generating improper cuts to fix this is considered worse as it derails training [S3, unofficial]. This inefficiency affects less than 10% of Gaussians in practice [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Pruning and compression are typically offline or training-time operations [G]. Rendering complexity is reduced proportionally to the number of Gaussians removed [G].
- **Memory Complexity:** Significant reduction in disk storage is documented (e.g., SOGS achieves 28.80 MB on MipNeRF360) [S2]. VRAM reduction is implied by pruning and external memory streaming [G].
- **Measured Performance:** LightGaussian achieves over 200 FPS with slight quality loss [S1, unofficial]. SOGS achieves SSIM 0.801, PSNR 26.98, LPIPS 0.238 on MipNeRF360 [S2].
- **Scaling:** Methods like Vmem enable rendering of scenes exceeding GPU memory by streaming pages [G].
- **Strengths:** Reduced memory footprint, faster rendering, support for large-scale scenes [G].
- **Limitations:** Potential quality loss if pruning is too aggressive [G]. Training complexity for hierarchical methods is noted [S3, unofficial].
- **When to use:** Large-scale scenes, memory-constrained environments, real-time applications [G].
- **When not to use:** When maximum visual fidelity is required and resources are abundant [G].

## Background
3D Gaussian Splatting LOD methods emerged to address the high memory and computational costs of standard 3D-GS [G]. RTGS introduced a multi-level redundancy reduction strategy removing Gaussians based on spatial overlap and temporal consistency [S1, unofficial]. Subsequent works expanded the field with hierarchical structures, attribute compression, and pruning strategies [S1, S3, unofficial]. These methods are applied in large-scale 3D reconstruction, virtual reality, and real-time rendering [G].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S3] A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory, https://doi.org/10.48550/arXiv.2507.01110, fetched 2026-10-28 (unofficial)
