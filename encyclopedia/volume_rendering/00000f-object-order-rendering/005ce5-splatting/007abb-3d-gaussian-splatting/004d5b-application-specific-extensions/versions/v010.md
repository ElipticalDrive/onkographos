# Application-Specific Extensions
## Overview
Application-Specific Extensions adapt the standard 3D Gaussian Splatting (3DGS) representation and rendering pipeline to domains beyond novel-view synthesis of static, illuminated scenes [G]. While standard 3DGS optimizes for view-dependent RGB appearance using spherical harmonics, these extensions replace or augment the attribute representation with scalar fields, physical parameters, or appearance embeddings to solve problems such as sparse-view consistency, X-ray tomography, mesh extraction, and unconstrained appearance variation [G]. They differ from their siblings by modifying the primitive attributes or the optimization objective rather than the core geometric rasterization kernel [G].

## Shared principles
All extensions in this family retain the core 3D Gaussian primitive representation defined in [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) [G]. A scene is represented as a set of $M$ anisotropic 3D Gaussian kernels $\mathcal{G} = \{G_i\}_{i=1}^M$ [G]. Each kernel $G_i$ is defined by:
*   $\mathbf{p}_i \in \mathbb{R}^3$: Position (mean) [G].
*   $\mathbf{R}_i \in \mathbb{R}^{3 \times 3}$: Rotation matrix [G].
*   $\mathbf{S}_i \in \mathbb{R}^{3 \times 3}$: Scale matrix [G].
*   The covariance matrix is $\mathbf{\Sigma}_i = \mathbf{R}_i \mathbf{S}_i \mathbf{S}_i^\top \mathbf{R}_i^\top$ [G].

The geometric projection pipeline remains consistent for ray-based methods: 3D Gaussians are transformed into ray space, and the projected 2D covariance $\mathbf{\hat{\Sigma}}_i$ is computed using the Jacobian $J$ of the affine approximation of the projection and the rotation part $W$ of the extrinsic matrix:
$$ \mathbf{\hat{\Sigma}}_i = J W \mathbf{\Sigma}_i W^T J^T $$ [G].

However, the attribute representation and loss functions diverge significantly from the standard RGB opacity/color model [G]. Standard 3DGS uses view-dependent color $\mathbf{c}_i(\mathbf{d})$ [G]. In these extensions, this is replaced by view-independent scalar attributes, feature vectors, or physical parameters (e.g., density, albedo, extinction) depending on the specific application [G].

## Subtopics

### [CoR-GS](1486-cor-gs.md)
CoR-GS improves sparse-view reconstruction by defining two independent reconstructions and comparing them to discard inaccurate Gaussians. It differs from feed-forward network approaches by relying on a consistency check between dual optimization paths to prune erroneous primitives.

### [Radiative and Tomographic Gaussians](4971-radiative-and-tomographic-gaussians.md)
This family adapts 3D Gaussian Splatting (3DGS) for X-ray imaging and radiative physics by replacing view-dependent color with view-independent scalar attributes (density or intensity) [G]. It solves the problem of reconstructing volumetric density fields or synthesizing X-ray projections from 2D attenuation measurements, where physical attenuation depends on integrated density along the ray path rather than surface appearance [G]. Unlike standard 3DGS, which uses spherical harmonics for view-dependent appearance, these methods remove angular dependence to model isotropic radiative transfer [G].

### [Domain-Specific Adaptations](5621-domain-specific-adaptations.md)
Domain-Specific Adaptations extend 3D Gaussian Splatting to non-photometric domains by replacing view-dependent RGB color with scalar attributes or specialized geometric intersections [G]. Unlike standard 3D Gaussian Splatting which optimizes for novel-view synthesis from calibrated RGB images, these methods optimize against 3D volume data, microscopy stacks, or ultrasound probe planes using domain-specific loss functions and rendering primitives [G].

### [Surface and Mesh Extraction](8498-surface-and-mesh-extraction.md)
This family comprises methods to extract explicit triangular meshes from trained 3D Gaussian Splatting (3DGS) models [G]. Standard 3DGS represents scenes as implicit volumetric primitives, lacking a native surface representation [G]. These methods solve the problem of obtaining watertight, textured geometry for downstream applications like simulation, AR/VR, or editing [G]. They differ from sibling methods like [Radiative and Tomographic Gaussians](4971-radiative-and-tomographic-gaussians.md) by focusing on geometric extraction rather than physical property rendering, and from [Domain-Specific Adaptations](5621-domain-specific-adaptations.md) by targeting general mesh generation rather than specific domain constraints like microscopy [G].

### [Rendering Pipelines and Extensions](8587-rendering-pipelines-and-extensions.md)
This family defines extensions to the 3D Gaussian Splatting rendering pipeline to support advanced effects such as order-independent transparency, explicit geometry, volumetric lighting, inverse rendering, and physically-based dynamic relighting [G]. While standard 3DGS uses view-dependent spherical harmonic colors and simple alpha blending, these methods diverge by introducing physical parameters (extinction, albedo), explicit primitives (polyhedra), or multi-stage training to decouple geometry from lighting [G].

### [WildGaussians Rendering and Appearance Modeling](19193-wildgaussians-rendering-and-appearance-modeling.md)
WildGaussians extends 3D Gaussian Splatting to handle unconstrained image collections with significant appearance variations, such as changing illumination, weather, and transient objects. It solves the problem of standard 3DGS failing to generalize across images with different appearances by introducing trainable per-image and per-Gaussian embeddings to model complex appearance changes via affine color transformations. Unlike standard 3DGS which assumes static appearance, WildGaussians decouples geometry and base color from appearance-specific toning, allowing the same 3D structure to be rendered under diverse lighting conditions.

### 3D Gaussian Splatting for X-ray Projection Rasterization
This rendering technique leverages 3D Gaussian Splatting (3DGS) to rasterize X-ray projections by modeling X-ray attenuation using the Beer-Lambert law, treating the volume as a collection of 3D Gaussians with density and isotropic absorption [S1, unofficial]. The exponential transmittance model $T(t)$ is defined as $T(t) = \exp\left(-\int_{t_0}^t \sigma(\mathbf{r}(s)) ds\right)$, where $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ represents a 3D point along a ray with origin $\mathbf{o}$ and direction $\mathbf{d}$, and $\sigma(\mathbf{p})$ denotes the density at point $\mathbf{p}$ [S1, unofficial]. Color attributes are optional and can be excluded from the rendering model, accounting solely for isotropic absorption [S1, unofficial].

## Background
Not given in the sources. The application-specific extensions described here emerged subsequently to address limitations in sparse-view reconstruction, physical simulation (X-ray), geometric extraction, and appearance generalization.

## Sources
[S1] X-GRM: Large Gaussian Reconstruction Model for Sparse-view X-rays to Computed Tomography, https://doi.org/10.48550/arXiv.2505.15235, fetched 2026-10-27 (unofficial)
