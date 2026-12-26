# Gaussian Representation and Truncation

Also called: 3DGS Representation, Gaussian Representation and Rendering

## Overview
This family defines the geometric primitives and density evaluation mechanisms for 3D Gaussian Splatting (3DGS), focusing on how the Gaussian density function is parameterized, truncated, and optimized to balance rendering fidelity with computational efficiency [G]. It differs from sibling methods like [Discontinuity-aware Gaussian Splatting](13138-discontinuity-aware-gaussian-splatting.md) or [Mesh Extraction and Representation](14095-mesh-extraction-and-representation.md) by operating directly on the volumetric Gaussian primitives rather than converting them to meshes or handling topological discontinuities explicitly [G].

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

### [Inverse Multiquadric Splatting](9910-inverse-multiquadric-splatting.md)
Replaces the standard Gaussian density with an inverse multiquadric radial basis function to alter decay characteristics. Chosen when non-Gaussian decay is desired.

### [Opacity-Independent Gaussian Truncation](10266-opacity-independent-gaussian-truncation.md)
Decouples the truncation threshold from the Gaussian's opacity parameter to ensure consistent gradient flow and truncation boundaries. Chosen when low-opacity Gaussians need to receive gradients or when consistent truncation at fewer than ~3.03 standard deviations is required.

### [Content-Aware Texturing for Gaussian Splatting](12606-content-aware-texturing-for-gaussian-splatting.md)
Augments 2D Gaussians with spatially varying texture maps to add offsets to spherical harmonic colors, decoupling texture resolution from primitive shape. Chosen when adaptive upscaling and splitting are needed to manage geometric and appearance errors independently.

### [Directed Distance Field (DDF) for Gaussian Splatting](12854-directed-distance-field-ddf-for-gaussian-splatting.md)
Uses a neural field to map rays to surface distance and visibility, serving as a constant-time oracle for secondary rays without mesh extraction. Chosen when efficient global illumination in large-scale captures is needed.

### [Atomized Proliferation](12935-atomized-proliferation.md)
Constrains fine-detail Gaussians into uniformly-sized "Atom Gaussians" to enhance geometric precision, merging large anisotropic Gaussians for smooth surfaces. Chosen when isotropic primitives are preferred to align closely with scene geometry.

### [Pruning and Reduction](14909-pruning-and-reduction.md)
Optimizes the representation by removing redundant or low-impact Gaussians and compressing attributes to reduce memory and computational cost. Chosen when post-training or in-training reduction is needed to address spatial quality imbalance or excessive storage overhead.

### POG (Potentially Over-large Gaussians)
POG is a variant of Gaussian growth that identifies "potentially over-large" Gaussians to address hard-to-render areas [S2]. In ablation studies on the Tanks&Temples dataset, POG yielded a PSNR of 26.26, SSIM of 0.879, and LPIPS of 0.121 [S2]. However, POG was found to degrade PSNR significantly compared to Hard Gaussians (HG) because it overgrows already learned areas, making them susceptible to redundant Gaussians [S2].

### View-Dependent Opacity Kernel
This method introduces a transparent Gaussian kernel where opacity is view-dependent, modeled by a half-period cosine function to approximate specular reflectance lobes [S3, unofficial]. The opacity $\hat{\alpha}$ is defined as:
$$ \hat{\alpha}(\theta, \beta, T, \alpha) = \alpha \cdot \frac{\cos(\max(0, \min(\frac{2\theta}{T}, \pi)))+1}{2}\exp(\beta) $$
where $\alpha$ is the base opacity, $\theta$ is the angle between the view direction and the lobe's central orientation, $T$ controls the angular span, and $\beta$ modulates sharpness [S3, unofficial]. This adds 5 learnable parameters to the standard 3DGS configuration [S3, unofficial]. A key property is that transparency diminishes to zero as $\theta$ increases, preventing artifacts outside the lobe's influence [S3, unofficial].

### GS-IR Representation
GS-IR extends the vanilla 3D Gaussian representation by adding a normal vector and material properties [S4]. Geometric properties $T$ are defined as $\{p, s, q, n\}$, where $p$ is position, $s$ is scaling, $q$ is rotation quaternion, and $n$ is the normal vector [S4]. Material properties $M$ are defined as $\{a, \rho, m\}$, representing albedo, roughness, and metallicity [S4]. Vanilla appearance parameters $A$ consist of opacity $\alpha$ and spherical harmonics coefficients $f_c$ [S4].

## Background
The standard 3D Gaussian Splatting representation was introduced by Kerbl et al. in 2023 [G]. Subsequent variants have been developed to address specific limitations in rendering fidelity, gradient flow, and geometric precision [G]. These methods are primarily used in differentiable rendering and 3D reconstruction pipelines to optimize scene representations from multi-view images [G].

## Sources
[S1] Visibility-Aware Texture Consensus and Local Structural Constraints for 3D Gaussian Reconstruction in Texture- Degraded Scenes, https://doi.org/10.21203/rs.3.rs-10727268/v1, fetched 2026-10-26 (unofficial)
[S2] Pushing Rendering Boundaries: Hard Gaussian Splatting, https://arxiv.org/abs/2412.04826v1, fetched 2026-10-26
[S3] Augmented Radiance Field: A General Framework for Enhanced Gaussian Splatting, https://doi.org/10.48550/arXiv.2602.19916, fetched 2026-10-30 (unofficial)
[S4] GS-IR: 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.1109/cvpr52733.2024.02045, fetched 2026-10-26
