# Application-Specific Extensions


## Overview
Application-Specific Extensions modify the standard 3D Gaussian Splatting (3DGS) pipeline to address requirements beyond novel-view synthesis of RGB imagery, such as physical property rendering, explicit geometry extraction, and advanced lighting effects [G]. Unlike standard 3DGS, which optimizes view-dependent spherical harmonic colors for photometric accuracy, these methods replace or augment the attribute representation with scalar densities, feature vectors, or physical parameters, and often introduce post-processing or multi-stage rendering pipelines to support downstream tasks like simulation, medical imaging, or inverse rendering [G].

## Shared principles
All extensions in this family retain the core 3D Gaussian primitive representation defined in [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) [G]. A scene is represented as a set of $M$ anisotropic 3D Gaussian kernels $\mathcal{G} = \{G_i\}_{i=1}^M$ [G]. Each kernel $G_i$ is defined by: $\mathbf{p}_i \in \mathbb{R}^3$ (position), $\mathbf{R}_i \in \mathbb{R}^{3 \times 3}$ (rotation), and $\mathbf{S}_i \in \mathbb{R}^{3 \times 3}$ (scale) [G]. The covariance matrix is computed as $\mathbf{\Sigma}_i = \mathbf{R}_i \mathbf{S}_i \mathbf{S}_i^\top \mathbf{R}_i^\top$ [G]. The geometric projection pipeline remains consistent for ray-based methods: 3D Gaussians are transformed into ray space, and the projected 2D covariance $\mathbf{\hat{\Sigma}}_i$ is computed using the Jacobian $J$ of the affine approximation of the projection and the rotation part $W$ of the extrinsic matrix [G]. This yields $\mathbf{\hat{\Sigma}}_i = J W \mathbf{\Sigma}_i W^T J^T$ [G]. However, the attribute representation and loss functions diverge significantly from the standard RGB opacity/color model [G]. Standard 3DGS uses view-dependent color $\mathbf{c}_i(\mathbf{d})$ [G]. In these extensions, this is replaced by view-independent scalar attributes, feature vectors, or physical parameters (e.g., density, albedo, extinction) depending on the specific application [G].

## Subtopics

### [Radiative and Tomographic Gaussians](4971-radiative-and-tomographic-gaussians.md)
Adapts 3DGS for X-ray imaging and radiative physics by replacing view-dependent color with view-independent scalar attributes (density or intensity) [4971-radiative-and-tomographic-gaussians.md]. It solves the problem of reconstructing volumetric density fields or synthesizing X-ray projections from 2D attenuation measurements, where physical attenuation depends on integrated density along the ray path rather than surface appearance [4971-radiative-and-tomographic-gaussians.md]. Unlike standard 3DGS, which uses spherical harmonics for view-dependent appearance, these methods remove angular dependence to model isotropic radiative transfer [G].

### [Domain-Specific Adaptations](5621-domain-specific-adaptations.md)
Extends 3DGS to non-photometric domains by replacing view-dependent RGB color with scalar attributes or specialized geometric intersections [5621-domain-specific-adaptations.md]. Unlike standard 3DGS which optimizes for novel-view synthesis from calibrated RGB images, these methods optimize against 3D volume data, microscopy stacks, or ultrasound probe planes using domain-specific loss functions and rendering primitives [5621-domain-specific-adaptations.md].

### [Surface and Mesh Extraction](8498-surface-and-mesh-extraction.md)
Comprises methods to extract explicit triangular meshes from trained 3DGS models [8498-surface-and-mesh-extraction.md]. Standard 3DGS represents scenes as implicit volumetric primitives, lacking a native surface representation [8498-surface-and-mesh-extraction.md]. These methods solve the problem of obtaining watertight, textured geometry for downstream applications like simulation, AR/VR, or editing [8498-surface-and-mesh-extraction.md]. They differ from siblings like [Radiative and Tomographic Gaussians](4971-radiative-and-tomographic-gaussians.md) by focusing on geometric extraction rather than physical property rendering, and from [Domain-Specific Adaptations](5621-domain-specific-adaptations.md) by targeting general mesh generation rather than specific domain constraints like microscopy [G].

### [Rendering Pipelines and Extensions](8587-rendering-pipelines-and-extensions.md)
Defines extensions to the 3DGS rendering pipeline to support advanced effects such as order-independent transparency, explicit geometry, volumetric lighting, inverse rendering, and physically-based dynamic relighting [8587-rendering-pipelines-and-extensions.md]. While standard 3DGS uses view-dependent spherical harmonic colors and simple alpha blending, these methods diverge by introducing physical parameters (extinction, albedo), explicit primitives (polyhedra), or multi-stage training to decouple geometry from lighting [G].

### 3D Gaussian Splatting for X-ray Projection Rasterization
A rendering technique that leverages 3DGS to rasterize X-ray projections by modeling X-ray attenuation using the Beer-Lambert law, treating the volume as a collection of 3D Gaussians with density and isotropic absorption [S1, unofficial]. The exponential transmittance model $T(t)$ is defined as:
$$ T(t) = \exp\left(-\int_{t_0}^t \sigma(\mathbf{r}(s)) ds\right) $$
where $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ represents a 3D point along a ray with origin $\mathbf{o}$ and direction $\mathbf{d}$, and $\sigma(\mathbf{p})$ denotes the density at point $\mathbf{p}$ [S1, unofficial]. Color attributes are optional and can be excluded from the rendering model, accounting solely for isotropic absorption [S1, unofficial].

## Background
Originating from the need to apply the efficiency of 3D Gaussian Splatting to domains beyond standard computer graphics, these extensions emerged as the 3DGS framework matured [G]. The core primitive representation was established in [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) [G]. X-ray projection rasterization adaptations use the Beer-Lambert law for attenuation [S1, unofficial]. Surface extraction methods have developed as a post-processing step to bridge the gap between implicit Gaussian representations and explicit mesh-based workflows [G].

## Sources
[S1] X-GRM: Large Gaussian Reconstruction Model for Sparse-view X-rays to Computed Tomography, https://doi.org/10.48550/arXiv.2505.15235, fetched 2026-10-27 (unofficial)
