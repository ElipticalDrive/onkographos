# Compression and Representation Efficiency

Also called: 3DGS Compression, Gaussian Pruning, Attribute Quantization

## Overview
Compression and Representation Efficiency methods reduce the storage footprint and memory bandwidth requirements of 3D Gaussian Splatting (3DGS) representations [G]. They address the inherent redundancy in dense Gaussian fields produced by standard training [G]. Unlike [Base 3DGS Optimization](7549-base-3dgs-optimization.md), which focuses on training dynamics, these methods explicitly target the scene representation's data structure by reducing primitive counts, quantizing attributes, or modeling dependencies between primitives [G].

## Shared principles
All methods in this family operate on the standard 3DGS attribute set for each Gaussian $i$: position $\mathbf{p}_i \in \mathbb{R}^3$, rotation $\mathbf{q}_i \in \mathbb{R}^4$ (normalized quaternion), scale $\mathbf{s}_i \in \mathbb{R}^3$, opacity $\alpha_i \in [0, 1]$, and spherical harmonic coefficients $\mathbf{c}_{i, lm}$ [G]. The core challenge is balancing the rate-distortion trade-off: minimizing bits for scene parameters while maintaining rendered visual fidelity [G]. General strategies include count reduction, attribute quantization, and dependency modeling [G].

## Subtopics

### [Mini-Splatting](7850-mini-splatting.md)
[Mini-Splatting](7850-mini-splatting.md) is a resource-efficient training and rendering method that explicitly constrains the total number of Gaussians to a hard limit, addressing spatial redundancy and inefficient distribution in vanilla 3DGS. Unlike [C3DGS](9184-c3dgs.md) which focuses on voxel-based pruning or [CompGS](18575-compgs.md) which relies on attribute quantization, Mini-Splatting pivots from direct simplification to spatial reorganization, leveraging screen-space and world-space information to densify around objects and remove redundant overlaps. It stacks densification and simplification passes to maintain a uniform spatial distribution, reducing memory footprint and training time while maintaining visual fidelity.

### [C3DGS](9184-c3dgs.md)
[C3DGS](9184-c3dgs.md) is a compression method that reduces storage size by applying residual vector quantization (R-VQ) to geometric attributes. It distinguishes itself from siblings like Mini-Splatting (which samples Gaussians) and CompGS (which uses different clustering strategies) by specifically targeting redundancy in scaling and rotation vectors through a hierarchical codebook approach.

### [CompGS](18575-compgs.md)
[CompGS](18575-compgs.md) is a compression method that reduces storage and transmission costs by replacing standard independent primitives with a hybrid structure of anchor and coupled primitives. It differs from siblings like Mini-Splatting and C3DGS by explicitly modeling dependencies between primitives to predict coupled attributes from anchors, rather than relying solely on quantization or pruning of independent Gaussians.

### MMGS
MMGS treats the compression of 3D Gaussians as an optimal transport problem, learning a compact set of summary Gaussians representing the original cloud under multi-view ranking constraints [S1, unofficial]. The optimization minimizes the Wasserstein distance between the original and compressed sets [S1, unofficial]. The constraint for Gaussian $i$ is defined as:
$$C_i = \sum_{v \in V} \sum_{u \in I} M_u^{(v)} \cdot I_{\omega}^{(v)i,u} > \epsilon_v$$
where $C_i$ is the constraint, $V$ is views, $I$ is pixels, $M$ is mask/intensity, $I$ is indicator, $\omega$ is view, $u$ is pixel, $v$ is view, and $\epsilon$ is threshold [S1, unofficial]. The cost matrix is calculated as:
$$\mathbf{C}_{ij} = d_{\mathbf{C}}^2(\mathbf{S}_{src}, \mathbf{S}_{tgt}) = \|\mu_i - \mu_j\|_2^2 + \|\Sigma_i^{1/2} - \Sigma_j^{1/2}\|_F^2$$
where $\mathbf{C}_{ij}$ is the cost matrix, $\mathbf{S}_{src/tgt}$ are source/target sets, $\mu$ is mean, $\Sigma$ is covariance, and $\|\cdot\|_F$ is Frobenius norm [S1, unofficial]. MMGS maintains rendering quality with only 10% primitives and 10× accelerated training speeds compared to 3DGS [S1, unofficial].

### HexPlane Encoder
HexPlane Encoder is an explicit encoder $R_l(i, j)$ that retains 3D Gaussians' spatial and temporal information to reduce storage consumption compared to purely explicit methods [S2]. Removing the HexPlane encoder reduces storage to 12 MB but drops PSNR to 27.05 dB, SSIM to 0.95, and LPIPS to 0.05, while training time drops to 4 mins and FPS rises to 140 [S2]. Discarding this module and using only a shallow MLP $\phi_d$ falls short in modeling complex deformations across various settings, trading rendering quality for minimal memory costs [S2].

## Background
The explosion in Gaussian counts for high-fidelity 3DGS reconstruction creates storage and memory bandwidth challenges [G]. Standard scenes contain millions of primitives, complicating mobile rendering and disk storage [G]. Early approaches like [Mini-Splatting](7850-mini-splatting.md) introduced hard limits on primitive counts during training [S2]. Subsequent research shifted to post-training compression, such as attribute quantization via [C3DGS](9184-c3dgs.md) and hybrid dependency modeling via [CompGS](18575-compgs.md) [S1, unofficial]. The field continues evolving with methods like [MMGS](#mmgs) that frame compression as an optimal transport problem [S1, unofficial].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] 4D Gaussian Splatting for Real-Time Dynamic Scene Rendering, https://doi.org/10.1109/cvpr52733.2024.01920, fetched 2026-10-26
