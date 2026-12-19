# Scene Representation and Geometry Constraints


## Overview
This family of methods extends standard 3D Gaussian Splatting (3DGS) by integrating explicit geometric priors, surface constraints, or physical models into the scene representation and optimization process [G]. While base 3DGS relies on volumetric alpha-blending of soft Gaussians, which can result in floating artifacts and ambiguous geometry, these methods enforce alignment with underlying structures such as meshes, CAD models, or Signed Distance Fields (SDFs) [G]. They differ from sibling methods like [Gaussian Representation and Truncation](12855-gaussian-representation-and-truncation.md) by focusing on spatial fidelity and structural regularization rather than density evaluation or color modulation, and from [Mesh Extraction and Representation](14095-mesh-extraction-and-representation.md) by integrating geometry directly into the differentiable training loop rather than post-processing [G].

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

### [Gaussian Representation and Truncation](12855-gaussian-representation-and-truncation.md)
This method defines the geometric primitives and density evaluation mechanisms for 3DGS, focusing on how the Gaussian density function is parameterized, truncated, and optimized to balance rendering fidelity with computational efficiency [G]. It differs from sibling methods like [Discontinuity-aware Gaussian Splatting](13138-discontinuity-aware-gaussian-splatting.md) or [Mesh Extraction and Representation](14095-mesh-extraction-and-representation.md) by operating directly on the volumetric Gaussian primitives rather than converting them to meshes or handling topological discontinuities explicitly [G]. Choose this approach when density control and primitive parameterization are the primary optimization targets.

### [Discontinuity-aware Gaussian Splatting](13138-discontinuity-aware-gaussian-splatting.md)
Discontinuity-aware Gaussian Splatting (DisC-GS) is a framework that enables 3D Gaussian Splatting to represent and render sharp boundaries and discontinuities, addressing the limitation of standard Gaussian Splatting which tends to blur such features. It differs from sibling methods like [Planar Gaussian Splatting](16706-planar-gaussian-splatting.md) by explicitly modeling boundaries as cubic Bézier curves within the Gaussian's local subspace and applying a "pre-scissoring" operation during rendering, rather than relying solely on geometric constraints or mesh extraction. Choose this method when rendering scenes with hard edges, silhouettes, or material discontinuities.

### [Mesh Extraction and Representation](14095-mesh-extraction-and-representation.md)
This family converts the volumetric 3D Gaussian Splatting representation into explicit geometric structures, primarily triangular meshes or dense point clouds, to enable compatibility with standard 3D graphics pipelines, mesh editing tools, and physics simulations. Unlike standard 3DGS, which renders via alpha-blended splats, these methods extract a discrete surface or point set that approximates the underlying geometry, allowing for operations such as texture mapping and rigging [G]. Choose this approach when downstream compatibility with mesh-based tools or explicit geometry is required.

### [Appearance and Physical Modeling](15766-appearance-and-physical-modeling.md)
Appearance and Physical Modeling extends the standard 3D Gaussian Splatting (3DGS) representation to support physically based rendering (PBR), relighting, and volumetric light transport, solving the limitations of base 3DGS which relies on fixed Spherical Harmonic (SH) coefficients that cannot accurately represent complex specularities, dynamic lighting, or non-vacuum media [G]. It sets itself apart from sibling methods like [Gaussian Representation and Truncation](12855-gaussian-representation-and-truncation.md) by focusing on the radiance and material representation rather than geometric simplification, and distinguishes itself from [Physics and Optical Modeling](15148-physics-and-optical-modeling.md) by prioritizing surface material decomposition and relighting over volumetric attenuation equations, although both families modify the core Gaussian properties beyond simple color [G]. Choose this method when accurate lighting, material decomposition, or volumetric effects are required.

### [Sparse2DGS](18424-sparse2dgs.md)
Sparse2DGS is a Gaussian Splatting method designed for surface reconstruction from sparse input views, addressing the ill-posed nature of geometric optimization when dense Structure-from-Motion points are unavailable. It distinguishes itself from standard 3D Gaussian Splatting and its sibling [2DGS](12855-gaussian-representation-and-truncation.md) by initializing primitives with unsupervised Multi-View Stereo (MVS) points and employing geometric-prioritized enhancements—such as fixed feature splatting and selective updates—to prevent appearance overfitting and improve geometric learning. Choose this method when working with sparse input views and prioritizing geometric accuracy over appearance.

### [Surface Geometry Constraints](18488-surface-geometry-constraints.md)
Surface Geometry Constraints are optimization and initialization techniques applied to 3D Gaussian Splatting (3DGS) to enforce geometric fidelity, ensuring that the volumetric Gaussian representation aligns with underlying surface structures such as meshes, planes, or physical boundaries. They differ from sibling methods like [Mesh Extraction and Representation](14095-mesh-extraction-and-representation.md) by integrating constraints directly into the training loop rather than post-processing, and from [Appearance and Physical Modeling](15766-appearance-and-physical-modeling.md) by focusing on spatial geometry rather than radiance. Choose this approach when explicit surface alignment is needed during training.

### [CADSplat](19767-cadsplat.md)
CADSplat reconstructs photorealistic, geometrically accurate digital twins from sparse (< 15 views), wide-baseline posed images by regularizing 3D Gaussian Splatting with an explicit CAD shape prior. Unlike methods relying on learned generative priors (e.g., InstantSplat, pixelSplat) or sibling geometry-constrained approaches, it anchors Gaussians to a parametric CAD surface and jointly optimizes a non-rigid deformation field to bridge CAD-to-physical mismatches. Choose this method when reconstructing engineered objects or digital twins from sparse views where a CAD model is available.

### [Surface-Constrained Gaussian Splatting](20026-surface-constrained-gaussian-splatting.md)
Surface-Constrained Gaussian Splatting initializes and regularizes 3D Gaussian Splatting representations using a pre-existing mesh surface to eliminate floating artifacts and improve geometric fidelity. It anchors Gaussian means to sampled mesh points and enforces planar constraints via specific loss functions during training. Choose this approach when a ground-truth or pre-computed mesh is available to guide initialization and regularization.

### [Mesh-adsorbed Gaussian](20320-mesh-adsorbed-gaussian.md)
Mesh-adsorbed Gaussian (MaGS) is a hybrid scene representation that combines a triangular mesh with 3D Gaussians, where Gaussians are adsorbed to mesh facets rather than being rigidly anchored in 3D space. This allows Gaussians to roam on the surface, increasing their degrees of freedom for movement and deformation. It builds on [Scene Representation and Geometry Constraints](15421-scene-representation-and-geometry-constraints.md) by tying the spatial position of Gaussians to a parametric mesh surface defined by logical coordinates, enabling efficient dynamic reconstruction and simulation. Choose this method for dynamic scene reconstruction where Gaussians need to move along a known surface topology.

### [Surface Reconstruction via SDF](22162-surface-reconstruction-via-sdf.md)
This family of methods reconstructs high-quality, watertight 3D meshes from multi-view RGB images by coupling the explicit 3D Gaussian Splatting (3DGS) representation with an implicit Signed Distance Field (SDF) [G]. Standard 3DGS lacks explicit geometric structure, requiring post-processing for mesh extraction; these methods solve this by jointly optimizing Gaussians and an SDF to enforce surface constraints during training [17501-3d-gaussian-splatting-for-surface-reconstruction.md]. They differ from siblings like [Mesh Extraction and Representation](14095-mesh-extraction-and-representation.md) by integrating geometry regularization directly into the differentiable rendering loop rather than relying on separate reconstruction pipelines [G]. Choose this approach when watertight mesh extraction and implicit surface constraints are required.

### Model-based depth estimation for volume parameter update
- [S1] During optimization, use Eq. (6) to extract depth values $z$ from the current scene estimate. These depth values are then used to update the medium-parameter estimates ($B_\infty, B_b$).
- [S1] Depth extraction from 3DGS: $z = \frac{\sum_{i=1}^M d_i \alpha_i T_i}{\sum_{i=1}^M \alpha_i T_i}$. Here $d_i$ is the depth of Gaussian $i$. This is computed at each pixel during rendering.

### Normal Estimation via Back-propagation
- [S2] A method to solve for the normal attribute $n$ for each 3D Gaussian by optimizing it from an initial random vector via back-propagation, perceiving the depth of all Gaussians along a ray as a distribution.
- [S2] Determine the normal for each pixel by estimating the expectation of the depth distribution along the ray.
- [S2] Normal consistency loss: $\mathcal {L}_{n}=\|\mathcal {N}-\tilde {\mathcal {N}}\|_2$.

### Constrained 3D Gaussian Splatting with CAD Prior
- [S3, unofficial] A constrained formulation of 3DGS for sparse views where a fixed, dense splat set is anchored to the surface of a deformable shape prior in a canonical frame.
- [S3, unofficial] Anchor splats: Anchor every splat to a face of the CAD mesh.
- [S3, unofficial] Deform splats: Move splats using a single smooth deformation field.
- [S3, unofficial] Unlike SuGaR or GaMeS which anchor to meshes extracted from dense captures or given in known alignment, CADSplat anchors to a retrieved CAD model whose pose is initially unknown.
- [S3, unofficial] The anchoring transfers part decomposition, labels, and metadata from the CAD model to the photorealistic twin without manual annotation.

### 3DGS Optimization Pipeline
- [S4] A pipeline to generate high-quality 3DGS scenes from video data, involving frame selection, depth initialization, sharpness filtering, and regularization.
- [S4] Select scenes with at least 400 frames to ensure sufficient multi-view coverage.
- [S4] If depth information is available, initialize Gaussians at fused point cloud locations and apply depth supervision to maximize geometry quality.
- [S4] Use gsplat [78] for 3DGS optimization.
- [S4] Filter blurry frames using the variance of the Laplacian as a sharpness metric.
- [S4] Compress the 3DGS scene using the Markov Chain Monte Carlo strategy [25] and add opacity and scale regularization.
- [S4] Filter 3DGS scenes based on PSNR and depth quality before using them as inputs for model training.

## Background
The standard 3D Gaussian Splatting (3DGS) method [G] represents scenes as a collection of anisotropic 3D Gaussians, enabling real-time rendering but often resulting in floating artifacts and ambiguous geometry due to the lack of explicit surface constraints [G]. To address these limitations, various extensions have been developed. Underwater volumetric rendering methods extract depth values from the scene estimate to update medium parameters like direct attenuation and backscatter coefficients [S1]. Normal estimation techniques optimize Gaussian normals via back-propagation by treating depth along a ray as a distribution and enforcing consistency with pseudo-normals derived from rendered depth [S2]. CADSplat anchors a fixed set of splats to a retrieved CAD model's surface and optimizes a non-rigid deformation field for sparse-view digital twin reconstruction [S3, unofficial]. The SceneSplat++ pipeline generates high-quality 3DGS scenes from video data by selecting frames with sufficient coverage, initializing Gaussians with depth, filtering blurry frames via Laplacian variance, and compressing scenes using Markov Chain Monte Carlo strategies [S4]. These methods are used in applications requiring high geometric accuracy, such as robotics, AR/VR, digital twins, and physical simulation [S3, unofficial].

## Sources
[S1] Gaussian splashing enables direct volumetric rendering underwater, https://doi.org/10.1038/s41598-026-56917-4, fetched 2026-10-27
[S2] Relightable 3D Gaussians: Realistic Point Cloud Relighting with BRDF Decomposition and Ray Tracing, https://doi.org/10.1007/978-3-031-72995-9_5, fetched 2026-10-26
[S3] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
[S4] SceneSplat++: A Large Dataset and Comprehensive Benchmark for Language Gaussian Splatting, https://zenodo.org/records/19113098, fetched 2026-10-26
