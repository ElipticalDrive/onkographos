# Data Compression and Storage Optimization


## Overview
This family addresses the excessive memory footprint and storage requirements of 3D Gaussian Splatting (3DGS) scenes, which store per-Gaussian attributes including position, opacity, rotation, scale, and high-order spherical harmonic (SH) coefficients [S1, S2, unofficial]. Methods in this family reduce storage by approximately 10x through techniques such as vector clustering, residual vector quantization, attribute quantization, and codebook-based storage [S1, S2, unofficial].

## Shared principles
All methods in this family operate on the set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ defined in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [G]. The core rendering operation involves projecting these 3D primitives to 2D screen space and performing alpha blending [G]. Acceleration relies on the following shared mechanisms:

1.  **Tiling:** Dividing the image plane into non-overlapping tiles (commonly $16 \times 16$ pixels) to localize Gaussian processing and enable coalesced memory accesses [G].
2.  **Sorting:** Sorting Gaussians within each tile by view-space depth (front-to-back) to enable correct alpha blending [G].
3.  **Culling:** Discarding Gaussians that do not overlap with the camera frustum or specific tiles to reduce enumeration overhead [G].
4.  **Memory Hierarchy Management:** Exploiting the distinction between global memory (VRAM), shared memory (on-chip), and host memory (CPU RAM) to minimize data movement [G].

## Subtopics

### [ASCII-Based Data Compression](11820-ascii-based-data-compression.md)
ASCII-Based Data Compression is a method for optimizing data transmission speed during the training of 3D Gaussian Splatting models by encoding numerical values into ASCII strings. It uses base-95 integer and base-94 floating-point encoding to reduce payload size and improve throughput, though it introduces decoding overhead. See [ASCII-Based Data Compression](11820-ascii-based-data-compression.md).

### [Sensitivity-Aware Vector Clustering](12167-sensitivity-aware-vector-clustering.md)
Sensitivity-Aware Vector Clustering is a compression scheme for 3D Gaussian Splatting that reduces storage requirements by clustering spherical harmonic (SH) coefficients and Gaussian shape parameters (scale and rotation) into compact codebooks. It distinguishes itself from post-training quantization by deriving a sensitivity measure for each scene parameter to guide the clustering process, prioritizing the preservation of parameters that significantly affect image quality. See [Sensitivity-Aware Vector Clustering](12167-sensitivity-aware-vector-clustering.md).

### [Compact 3D Gaussian Representation (C3DGS)](12927-compact-3d-gaussian-representation-c3dgs.md)
Compact 3D Gaussian Representation (C3DGS) is a method for compressing 3D Gaussian Splatting (3DGS) scenes by reducing the number of Gaussian primitives and encoding their attributes into compact representations, thereby addressing the high memory and storage requirements of large scenes. It sets itself apart from standard 3DGS by exploiting spatial redundancy: instead of storing per-Gaussian attributes, it uses a grid-based neural field for view-dependent colors and a codebook for geometric attributes, combined with a learnable volume-based mask to prune redundant Gaussians. Unlike sibling methods that may rely on global significance scoring or 2D grid organization, C3DGS integrates pruning and attribute compression directly into the training loop using binary masks and shared representations. See [Compact 3D Gaussian Representation (C3DGS)](12927-compact-3d-gaussian-representation-c3dgs.md).

### [Monte Carlo Specular Energy Aggregator](15439-monte-carlo-specular-energy-aggregator.md)
The Monte Carlo Specular Energy Aggregator (MC-SEA) is a training-time compression technique that maps high-order (e.g., third-order) Spherical Harmonics (SH) radiance into a compact low-order (e.g., first-order) subspace without pre-training or distillation. It solves the problem of high memory overhead and inference latency associated with high-order SH in mobile rendering by extracting directional moments of the specular residual via Monte Carlo projection. Unlike distillation-based methods such as Mobile-GS, MC-SEA preserves high-frequency specular features by aggregating energy magnitude and direction into latent vectors, which are then mapped to low-order coefficients via a lightweight MLP. See [Monte Carlo Specular Energy Aggregator](15439-monte-carlo-specular-energy-aggregator.md).

### Sparse Adaptive Scalable Compact Gaussian Splatting
- [S1, unofficial] A compression method that utilizes vector clustering to encode color and geometric attributes.

### 3DGS Quantization Compression
- [S2, unofficial] Reduces storage footprint of 3DGS scenes by quantizing per-Gaussian attributes and using codebooks, achieving ~10x smaller sizes without significant quality loss.
- [S2, unofficial] Per-Gaussian attribute storage: position (FP16), scales (FP16), opacity (INT8), spherical harmonic coefficients (INT8 or codebook-based).

### Hierarchical Residency Model for Bandwidth Reduction
- [S3, unofficial] A multi-tier residency model to reduce bandwidth spikes in compute-light but bandwidth-heavy renderers by loading data in stages based on necessity.
- [S3, unofficial] Tier 1: Occupancy bitplanes only. Tier 2: Compressed splat metadata. Tier 3: Full SH/covariance payloads. Tier 4: Procedural reconstruction fallback.
- [S3, unofficial] Main bottlenecks are gaussian payload streaming, SH coefficient retrieval, covariance fetches, and cache misses during rapid camera motion, especially in VR/XR.

## Background
The high memory overhead of 3D Gaussian Splatting, particularly from storing high-order SH coefficients and per-Gaussian geometric attributes, has driven research into compression techniques. Methods such as SASCGS utilize vector clustering to encode color and geometric attributes into codebooks [S1, unofficial]. C3DGS adopts residual vector quantization (R-VQ) to represent geometric attributes including scaling and rotation [S1, unofficial]. Other approaches target specific bottlenecks, such as EAGLES quantizing all attributes including opacity to reduce floaters [S1, unofficial], or LightGaussian pruning Gaussians with smaller importance scores and adopting octree-based lossless compression for positions [S1, unofficial]. Streaming and hierarchical residency models address bandwidth constraints in large-scale or VR scenarios [S3, unofficial].

## Sources
[S1] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)
