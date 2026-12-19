# Rendering Implementation and Acceleration


## Overview
This article defines the core rendering pipeline and acceleration strategies for 3D Gaussian Splatting (3DGS), which projects a set of 3D Gaussian primitives to 2D screen space and performs alpha blending [G]. It sets itself apart from sibling methods by providing the foundational mechanisms—tiling, sorting, culling, and memory management—that other articles extend with specific optimizations (e.g., hardware acceleration, occupancy criteria, or parallel rasterization) [G].

## Shared principles
All methods in this family operate on the set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ defined in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [G]. The core rendering operation involves projecting these 3D primitives to 2D screen space and performing alpha blending [G]. Acceleration relies on the following shared mechanisms:

1.  **Tiling:** Dividing the image plane into non-overlapping tiles (commonly $16 \times 16$ pixels) to localize Gaussian processing and enable coalesced memory accesses [G].
2.  **Sorting:** Sorting Gaussians within each tile by view-space depth (front-to-back) to enable correct alpha blending [G].
3.  **Culling:** Discarding Gaussians that do not overlap with the camera frustum or specific tiles to reduce enumeration overhead [G].
4.  **Memory Hierarchy Management:** Exploiting the distinction between global memory (VRAM), shared memory (on-chip), and host memory (CPU RAM) to minimize data movement [G].

## Subtopics

### [Data Compression and Storage Optimization](12943-data-compression-and-storage-optimization.md)
Addresses excessive memory footprint by reducing storage ~10x via clustering and quantization.

### [Hardware and Computational Acceleration](16214-hardware-and-computational-acceleration.md)
Optimizes pipelines for hardware bottlenecks (Tensor Cores, bandwidth) using tiling, sorting, and culling.

### [Occupancy Region Derivation & ϵ-Intersection Criterion](19020-occupancy-region-derivation-intersection-criterion.md)
Defines robust geometric intersection tests using elliptic occupancy regions and $\epsilon$-tolerance.

### [Gaussian Piling](19322-gaussian-piling.md)
Slice-based reconstruction using axial re-parameterization and opacity modulation to preserve internal structure.

### [Parallel Differentiable Rasterization](19784-parallel-differentiable-rasterization.md)
Jointly renders HDR and LDR images using two parallel pipelines sharing geometric logic.

### [Local-GS](23282-local-gs.md)
Warp-coherent rendering paradigm reducing warp divergence via tile-local coordinate reformulation and parameter hoisting.

### [CoherentRaster](23405-coherentraster.md)
Real-time rendering for Light Field Displays using cross-view attribute reuse and view-coherent remapping.

### Conditional Splat Approximation
- **Definition**: A technique to approximate the influence range of a 3D Gaussian on a slice by using a 2D ellipse splat scaled by the marginal factor, which closely matches the true iso-probability contours [S1, unofficial].
- **Validation**: Qualitative validation shows that the conditional splat approximation (dashed red contours) closely overlaps with the true 3D Gaussian iso-probability contours (solid blue contours) [S1, unofficial].
- **Comparison**: The conditional splat provides an accurate and efficient approximation of the original 3D Gaussian’s influence range [S1, unofficial].

### Conservative Region Pre-Culling
- **Definition**: A pre-rasterization optimization that skips spatially contiguous blocks of Gaussians before projection and preprocessing, reducing enumeration, sorting, and downstream rasterization overhead [S2, unofficial].
- **Step**: At export time, reorder the Gaussian model by Morton code and cut it into fixed-size contiguous memory blocks [S2, unofficial]. For each block, precompute an axis-aligned bounding box that contains the full $\tau_0$-support of every Gaussian it holds, inflated by a safety factor [S2, unofficial]. Pass surviving blocks to the rasterizer as contiguous ranges; Gaussians in rejected blocks are never read, incurring zero cost in projection, prefix scan, or duplication [S2, unofficial].
- **Parameter**: $\tau_0$: The finite-support radius used by the backbone's Gaussian culling predicate [S2, unofficial].
- **Layout**: Gaussians are stored in contiguous memory blocks ordered by Morton code. Each block has a precomputed AABB. Rejected blocks are passed to the rasterizer as contiguous ranges to be skipped [S2, unofficial].
- **Pitfall**: Conservative culling may skip visible Gaussians if their support extends beyond the inflated block box. Handled by inflating the box with a safety factor to guarantee bit-exactness [S2, unofficial].
- **Number**: Evaluated across 52 runs; images produced are bit-identical to the unmodified backbone [S2, unofficial].

### GaussianPile Forward Rendering
- **Definition**: A forward rendering process for slice-based volumetric reconstruction that converts 3D Gaussian primitives into 2D images by convolving the Gaussian with a reversed sensitivity map (PSF) along the axial direction, resulting in a 'focus Gaussian' that accounts for depth-of-field effects [S3, unofficial].
- **Step**: Represent each primitive as an anisotropic 3D Gaussian with parameters $G = (\mu, s, q, \alpha)$, where $\mu$ is position, $s$ is scale, $q$ is orientation quaternion, and $\alpha$ is opacity [S3, unofficial]. Convert scale $s$ and orientation $q$ into a 3D covariance matrix $\Sigma$ in world coordinates: $S = \text{diag}(\text{mod} \cdot s)$, $R = \text{quatToMatrix}(q)$, $\Sigma = R S S^\top R^\top$ [S3, unofficial]. Extract the 2D components from the focus Gaussian: $\Sigma_{2d}$ is the top-left 2x2 block of $\Sigma_e$, and $\mu_{2d} = [\mu_e[0], \mu_e[1]]^\top$ [S3, unofficial].

### GES Implementation and Rendering Pipeline
- **Parameter**: $\delta$: Depth offset in Eq. (2) and (3). Set $\delta = \sum_{k=1}^D s^k$ for each Gaussian, where $D$ is dimension of scaling and $s^k$ is the $k$-th axis length of scaling $\mathbf{s}$. This allows $\delta$ to vary adaptively to geometric granularity [S4].
- **Layout**: Optimization renderer: Pytorch framework, per-pixel rendering (GPU thread per pixel querying surfels and Gaussians) [S4]. Post-optimization renderer: OpenGL, per-primitive rendering (GPU thread per fragment of primitives querying covered pixels) [S4]. Uses 4x MSAA instead of 4x supersampling [S4]. Two rendering passes: 1. Depth testing/writing enabled, blending disabled [S4]. Geometry shader generates surfels from points, renders surfel color map and depth map [S4]. Multisampling textures resolved. Depth map modified by offset $\delta$ via post-processing shader [S4]. 2. Depth testing and additive blending enabled, depth writing disabled [S4]. Geometry shader generates 3D Gaussians from points, splats 3D Gaussians to obtain $\mathbf{C}$ and $\mathbf{D}$ [S4]. Final image computed using Eq. (5) via post-processing shader [S4].
- **Pitfall**: Depth offset $\delta$ impact: If too large, 3D Gaussians occluded by surface leak out. If too small, 3D Gaussians close to surface are wrongly truncated [S4].

## Background
Not given in the sources.

## Sources
[S1] InnerGS: Internal Scenes Reconstruction and Segmentation via Factorized 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2508.13287, fetched 2026-10-26 (unofficial)
[S2] TileSkipper: Region-Adaptive Tile Pruning for 3D Gaussian Splatting, https://arxiv.org/abs/2610.09343, fetched 2026-10-29 (unofficial)
[S3] GaussianPile: A Unified Sparse Gaussian Splatting Framework for Slice-based Volumetric Reconstruction, https://doi.org/10.48550/arXiv.2603.20611, fetched 2026-10-27 (unofficial)
[S4] When Gaussian Meets Surfel: Ultra-fast High-fidelity Radiance Field Rendering, https://doi.org/10.1145/3730925, fetched 2026-10-26
