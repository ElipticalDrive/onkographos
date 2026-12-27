# Planar Factorization


## Overview
Planar Factorization methods represent a continuous scene function by decomposing high-dimensional feature grids into lower-rank components, typically 2D planes or vectors, to reduce memory consumption and accelerate training compared to dense 3D voxel grids or black-box MLPs [S1, S2]. It solves the high memory consumption of traditional voxel-based methods and the slow training times of MLP-based NeRFs by factoring the feature tensor into lower-rank components [S1, S2].

## Shared principles
All methods in this family define a scene function $F_\Theta: \mathbb{R}^d \rightarrow \mathbb{R}^k$ by factorizing a $d$-dimensional feature tensor into a set of lower-dimensional factors, primarily 2D feature planes [S1, S2]. The input is a continuous coordinate vector $\mathbf{q}$ (spatial $\mathbf{x}$, viewing direction $\mathbf{d}$, and/or time $t$), and the output is a signal vector (e.g., density $\sigma$ and color $\mathbf{c}$) [G].

The core mechanism involves:
1.  **Projection:** Projecting the query point $\mathbf{q}$ onto the coordinate axes defining each factor (e.g., $xy, xz, yz$ for 3D space) [S1, S2].
2.  **Interpolation:** Retrieving feature vectors from the factor grids using interpolation (typically bilinear) at the projected coordinates [S1, S2].
3.  **Fusion:** Combining features from multiple factors. Strategies vary by method: Hadamard product (element-wise multiplication) [S1, S2], concatenation followed by an MLP decoder [S1, S2], outer-product decomposition [S2], or permutation-invariant factor blending using self-attention [S1].
4.  **Decoding:** Mapping the fused features to output values using linear decoders (basis vectors/matrices) or small MLPs [S1, S2].

## Subtopics

### [K-planes](3317-k-planes.md)
K-planes is a white-box, interpretable neural radiance field representation that factorizes a $d$-dimensional scene into $k = \binom{d}{2}$ orthogonal 2D feature planes. It solves the scalability and black-box nature of implicit NeRFs by using explicit planar grids combined with a linear or small MLP decoder, achieving high compression and fast training. Unlike sibling methods that add plane features, K-planes multiplies them via Hadamard product, enabling spatial localization and allowing a linear decoder to replace non-linear MLPs while maintaining competitive quality.

### [Forplane](5177-forplane.md)
Forplane is a neural implicit representation method designed for efficient 4D reconstruction of deformable scenes, specifically targeting surgical endoscopy videos. It solves the problem of reconstructing dynamic, deformable tissues from monocular or binocular video by factorizing the 4D volume into a static 3D field and a dynamic 3D field, both represented by orthogonal 2D neural planes. Unlike methods that treat time steps as independent static volumes or rely on displacement fields that struggle with topological changes, Forplane uses space-time planes to model arbitrary deformations while sharing scene priors across time. It distinguishes itself from its sibling [K-planes](3317-k-planes.md) by explicitly separating static and dynamic components into distinct plane sets (space vs. space-time) and from [Feature Grid as Radiance Field](5508-feature-grid-as-radiance-field.md) by its specific application to deformable tissue reconstruction with spatiotemporal importance sampling.

### [Feature Grid as Radiance Field](5508-feature-grid-as-radiance-field.md)
Feature Grid as Radiance Field (commonly known as TensoRF) is a neural radiance field representation that compactly encodes scene geometry and appearance by decomposing 3D voxel grids into low-rank tensor components. It solves the high memory consumption of traditional voxel-based methods (like Plenoxels) and the slow training times of MLP-based NeRFs by factoring the feature tensor into vector and matrix factors. Unlike its sibling [K-planes](3317-k-planes.md), which uses a fixed set of orthogonal planes, TensoRF employs a more general tensor decomposition (CP or vector-matrix) that can capture complex spatial correlations with fewer parameters, achieving comparable quality to NeRF while training significantly faster.

### [2D Feature Grids for SDF](17216-2d-feature-grids-for-sdf.md)
2D Feature Grids for SDF is a memory-efficient neural scene representation that factorizes a 3D Signed Distance Function (SDF) feature grid into three separate 2D feature grids. It solves the $O(N^3)$ memory cost of a full 3D grid by assuming independence between feature distributions in orthogonal planes, enabling faster training and inference compared to dense 3D voxel representations. It differs from its sibling [K-planes](3317-k-planes.md) by using a fixed set of three coordinate-aligned planes (xy, yz, zx) rather than arbitrary rotated planes, and from [Forplane](5177-forplane.md) by explicitly modeling the SDF value directly via the grid features rather than as an implicit radiance field component.

### [AssetField](20066-assetfield.md)
AssetField is a neural scene representation that factorizes a 3D radiance field into a 2D ground feature plane and a vertical feature axis to enable object-aware scene editing and asset mining. It solves the problem of sparse-view overfitting and lack of explicit object structure in traditional grid-based methods by aligning the primary feature representation with the physical ground (Bird's Eye View). Unlike sibling methods like [K-planes](3317-k-planes.md) which use uniform factorization across all axes, AssetField specializes in ground-aligned scenes by decoupling horizontal spatial information from vertical height information, allowing for intuitive 2D manipulation of 3D assets.

### [Assets Mining on Ground Feature Plane](20074-assets-mining-on-ground-feature-plane.md)
Assets Mining on Ground Feature Plane is a post-processing technique for extracting individual object representations from a learned ground feature plane representation. It solves the problem of isolating specific scene elements (assets) from a continuous neural field by segmenting the 2D density feature plane into clusters and detecting contours to obtain bounding boxes and enclosed feature patches. It differs from its siblings by focusing on unsupervised extraction and reconfiguration of object-centric patches from the ground plane, rather than just efficient rendering or hierarchical scene modeling.

### Factor Aggregation
#### definition
- [S1] A permutation-invariant factor blending scheme using self-attention to predict weights for selected core and basis factors and blend them.
#### formula
- [S1] $\mathcal{G}(\mathbf{x}) = \ddot{\mathcal{V}} \circ \ddot{\mathcal{M}} \circ \mathcal{M}$, where $\ddot{\mathcal{V}} = \sum_{i=1}^{\hat{C}} w_i^{\ddot{V}} \ddot{V}_i(\ddot{t}_i)$, $\ddot{\mathcal{M}} = \sum_{i=1}^{\hat{C}} w_i^{\ddot{M}} \ddot{M}_i(\ddot{v}_i)$, and $\mathcal{M} = \sum_{j=1}^{\hat{L}} w_j^{M} M_j(v_j)$.

### Occupancy-Guided RGB-DINO Field
#### definition
- [S2] A neural representation that integrates color and semantic fields by sharing a single ground feature plane Mrgb-dino, guided by scene density features to decode 3D-aware features, solving the issue of vertical displacement causing feature divergence.
#### step
- [S2] Share the same ground feature plane Mrgb-dino for both color and semantic fields, instead of appending a vertical feature axis.
- [S2] For a query point at (x, y, z), retrieve density feature mσ and vertical axis feature hσ.
- [S2] Map the retrieved density features mσ and hσ to a color feature vrgb and a semantic feature vdino via two MLPs.
- [S2] Decode the color feature vrgb and semantic feature vdino along with the RGB-DINO plane feature mrgb-dino = Interp(Mrgb-dino, (x, y)) using decoders Decrgb and Decdino to produce scene color c and semantic fdino.

## Background
Planar factorization methods emerged to address the computational and memory limitations of dense 3D voxel representations and implicit neural fields [S1, S2]. Source [S1] introduces a permutation-invariant factor blending scheme for multi-scale novel view synthesis, utilizing self-attention to weight core and basis factors [S1]. Source [S2] proposes AssetField, which factorizes radiance fields into ground feature planes and vertical axes to enable object-centric scene editing and asset mining [S2].

## Sources
[S1] NeLF-Pro: Neural Light Field Probes for Multi-Scale Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.01875, fetched 2026-10-27
[S2] AssetField: Assets Mining and Reconfiguration in Ground Feature Plane Representation, https://doi.org/10.1109/iccv51070.2023.00301, fetched 2026-10-29
