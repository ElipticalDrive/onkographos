# Pruning and Reduction


## Overview
Pruning and reduction methods optimize the 3D Gaussian Splatting (3DGS) representation by removing redundant or low-impact Gaussians and compressing their attributes to reduce memory footprint and computational cost [S1, unofficial][S2, S3]. While base 3DGS relies on adaptive density control during training, these methods introduce explicit mechanisms for post-training or in-training reduction. They differ from sibling methods like [Inverse Multiquadric Splatting](9910-inverse-multiquadric-splatting.md) or [Atomized Proliferation](12935-atomized-proliferation.md) by focusing specifically on the elimination of primitives or attributes rather than altering the primitive shape or proliferation strategy.

## Shared principles
All methods in this family operate on the standard 3D Gaussian Splatting representation, where the scene is defined by a set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ [G]. Each Gaussian $G_i$ is defined by its mean $\boldsymbol{\mu}_i$, covariance matrix $\boldsymbol{\Sigma}_i$ (derived from rotation $\mathbf{R}_i$ and scale $\mathbf{S}_i$), opacity $\alpha_i$, and view-dependent color $\mathbf{c}_i(\omega)$ [G].

The rendering process evaluates the Gaussian density along a ray $\mathbf{r}(t) = \mathbf{o} + t\omega$ and integrates contributions [G]. The Gaussian density function is:
$$ G(\mathbf{x}) = \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})\right) $$

The core variation across methods lies in the definition, storage, and optimization of $\mathbf{c}_i(\omega)$ and potentially $\alpha_i$, moving beyond the fixed SH coefficients used in base 3DGS [G]. Common strategies include:
1. **Post-Processing Transformation:** Applying a learned affine transformation to the rendered image based on 3D position and view embedding [G].
2. **Factorized Illumination:** Separating scene lighting (via a tensor grid) from material properties (via BRDF features) to model specular effects [G].
3. **Image-Conditioned Modulation:** Using an MLP and per-image embeddings to modulate Gaussian color and opacity, enabling transient object removal and appearance synthesis [G].
4. **Neural Field Substitution:** Replacing per-Gaussian SH with a shared grid-based neural field to reduce parameters and improve generalization [G].
5. **Volumetric Attenuation:** Modifying the alpha-blending equation to incorporate medium properties, such as direct attenuation $B_d$ and backscatter parameters $B_\infty, B_b$, to model light transport in non-vacuum media [G].

## Subtopics

### [Vertex-level Pruning in Mixed-Primitive Gaussian Splatting](13983-vertex-level-pruning-in-mixed-primitive-gaussian-splatting.md)
Vertex-level pruning is a refinement mechanism for Mixed-Primitive Gaussian Splatting (MP-GS) that removes redundant vertices from Gaussian triangles and lines during training to reduce storage overhead and simplify the scene representation. Unlike standard 3D Gaussian Splatting which only performs primitive-level opacity pruning, this method dynamically downgrades primitives to lower-dimensional forms (ellipses or lines) when their vertices become geometrically degenerate. It complements the densification and splitting operations of the base framework, ensuring that complex primitives are not retained where simpler shapes suffice.

### [SplatQ](14415-splatq.md)
SplatQ is a post-training pruning framework for 3D Gaussian Splatting (3DGS) that addresses spatial quality imbalance and ignores joint deletion effects inherent in global Top-K selection methods. It partitions Gaussians into size-limited blocks based on spatial and appearance similarity, allocates retention quotas to balance regional capacity, and uses a Quadratic Unconstrained Binary Optimization (QUBO) model to jointly select Gaussians within each block under a fixed global budget.

### [Attribute Pruning](18516-attribute-pruning.md)
Attribute pruning selectively reduces the storage and computational overhead of per-Gaussian attributes, primarily spherical harmonics (SH) coefficients, to optimize memory usage and rendering efficiency. Unlike sibling methods that focus on primitive count reduction or quantization, attribute pruning specifically targets the dimensionality of the view-dependent color representation, allowing for variable SH degrees across the scene based on local complexity.

#### Vertex Pruning
- **Definition:** A pruning mechanism designed to support mixed-primitive-based learning, as standard pruning is incompatible with mixed primitives [S1, unofficial].
- **Step:** Prune vertices of the mixed primitives to optimize the representation [S1, unofficial].

#### Gaussian Reduction with Learnable Mask
- **Definition:** A method to reduce the number of Gaussians using a learnable mask during optimization, targeting small-sized kernels for removal [S2].
- **Step:** Apply binary masks $M$ to the opacities and scale attributes of the kernels at every densification step [S2]. Use residual vector quantization with $L$ stages of vector quantization for geometric attributes like scale and rotation [S2]. Represent view-dependent colors via a grid-based neural field using hash grids for input positions, features, and view direction, fed into an MLP [S2].
- **Formula:** The end-to-end loss is: $\mathcal{L} = \mathcal{L}_{ren} + \lambda_m \mathcal{L}_m + \mathcal{L}_r + \mathcal{L}_s$, where $\mathcal{L}_{ren}$ is L1+SSIM loss, $\mathcal{L}_m$ is masking loss ($\frac{1}{N} \sum \sigma(m_n)$), and $\mathcal{L}_r, \mathcal{L}_s$ are rotation and scale objective functions [S2].
- **Parameter:** $\epsilon$: Masking threshold for the sigmoid function in the learnable mask [S2]. $\lambda_m$: Weight for the masking loss term, typically $5 \times 10^{-4}$ [S2].

#### 3DGS Visibility Pruning
- **Definition:** Application of visibility-based pruning to 3D Gaussian Splatting, using Gaussian centroids as reference points for visibility calculation [S2].
- **Step:** Represent each Gaussian kernel by its centroid position, scaling matrix $S$, and rotation matrix $R$ defining the covariance $\Sigma$ [S2]. Use the Gaussian centroids as the 3D points $p_i$ in the visibility mask computation algorithm [S2].

#### Visibility List-Based Rendering
- **Definition:** A post-processing step that filters out Gaussians not visible to the current camera view to increase rendering speed without affecting image quality [S3].
- **Step:** Perform visibility filtering as a post-processing step on the Gaussian representation before rendering [S3].
- **Number:** On MipNeRF360 scenes, achieves up to 10% mean FPS speedup (e.g., 410 FPS vs 373 FPS without filtering) [S3]. On Zip-NeRF scenes, achieves up to 45% improvement in rendering speed (e.g., 630 FPS vs 435 FPS without filtering) [S3].
- **Comparison:** Provides significant speedup on large-scale scenes (Zip-NeRF) compared to central object-focused scenes (MipNeRF360), making it particularly important for large scenes [S3].

## Background
Pruning and reduction techniques have emerged as essential components of the 3D Gaussian Splatting ecosystem to address the high memory and computational costs associated with dense Gaussian representations. Early work in mixed-primitive Gaussian Splatting introduced vertex-level pruning to handle degenerate geometries in surface reconstruction tasks [S1, unofficial]. Subsequent research, such as [SplatQ](14415-splatq.md), addressed the limitations of global Top-K pruning by introducing block-wise optimization to preserve spatial quality. [Attribute Pruning](18516-attribute-pruning.md) methods have been developed to compress the dominant storage component, spherical harmonics, by adapting the SH degree to local scene complexity. Additionally, visibility-based pruning and rendering optimizations have been integrated into the training and inference pipelines to accelerate rendering speeds, particularly for large-scale scenes [S2, S3]. These methods collectively enable more efficient deployment of 3DGS in real-time applications and resource-constrained environments.

## Sources
[S1] A Mixed-Primitive-based Gaussian Splatting Method for Surface Reconstruction, https://core.ac.uk/works/308836756, fetched 2026-10-30 (unofficial)
[S2] Visibility-Based Geometry Pruning of Neural Plenoptic Scene Representations, https://doi.org/10.1109/tmm.2025.3618548, fetched 2026-10-26
[S3] RadSplat: Radiance Field-Informed Gaussian Splatting for Robust Real- Time Rendering with 900+ FPS, https://doi.org/10.1109/3dv66043.2025.00018, fetched 2026-10-26
