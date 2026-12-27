# Semantic and Structural Extensions


## Overview
This family extends 3D Gaussian Splatting by attaching high-dimensional semantic, language, or structural feature vectors to each Gaussian primitive, enabling simultaneous photometric and semantic rasterization within a unified alpha-compositing pipeline [see 3D Gaussian Splatting with Feature Vectors](8060-3d-gaussian-splatting-with-feature-vectors.md). It prevents boundary bleeding by ensuring geometric parameters dictate blending weights for both color and semantic rendering, intrinsically aligning visual and semantic boundaries [G]. Unlike standard 3D Gaussian Splatting which renders only color, these methods render feature maps suitable for segmentation, phrase grounding, or open-vocabulary querying [G].

## Shared principles
All methods in this family rely on the differentiable alpha-blending accumulation of feature vectors or colors during the rasterization step [G]. For a pixel $p$, the rendered vector $\mathbf{V}(p)$ is computed by sorting overlapping Gaussians $\mathcal{O}_p$ front-to-back and applying:

$$
\mathbf{V}(p) = \sum_{i \in \mathcal{O}_p} \mathbf{v}_i \cdot \alpha_i \cdot \prod_{j=1}^{i-1} (1 - \alpha_j)
$$

where:
*   $\mathbf{v}_i$ is the vector (feature $\mathbf{f}_i$ or color $\mathbf{c}_i$) of the $i$-th Gaussian [G].
*   $\alpha_i$ is the opacity of the $i$-th Gaussian [G].
*   $\prod_{j=1}^{i-1} (1 - \alpha_j)$ is the transmittance from all preceding Gaussians $j < i$ [G].
*   If $\mathcal{O}_p$ is empty, $\mathbf{V}(p) = \mathbf{0}$ [G].

For structural extensions, all methods share a canonical space representation where 3D Gaussians are initialized in a reference pose (e.g., T-pose or neutral expression) [G]. Deformation is achieved by mapping these canonical Gaussians to a target pose defined by parameters (e.g., skeleton joints, expression coefficients) [G]. The rendering pipeline remains differentiable, allowing optimization of Gaussian attributes and deformation parameters via photometric loss [G].

The deformation function $D(\cdot)$ maps a canonical Gaussian $i$ with position $\mathbf{p}_i^{\text{canonical}}$ to a target position $\mathbf{p}_i^{\text{target}}$ based on pose parameters $\theta$:
$$
\mathbf{p}_i^{\text{target}} = D(\mathbf{p}_i^{\text{canonical}}, \theta)
$$
The rotation and scale of the Gaussian may also be transformed by the deformation function to maintain physical consistency [G].

## Subtopics

### [Semantic and Language Embeddings](8130-semantic-and-language-embeddings.md)
This family extends 3D Gaussian Splatting by attaching high-dimensional semantic, language, or structural feature vectors to each Gaussian primitive, enabling simultaneous photometric and semantic rasterization within a unified alpha-compositing pipeline. It prevents boundary bleeding by ensuring geometric parameters dictate blending weights for both color and semantic rendering, intrinsically aligning visual and semantic boundaries [see 3D Gaussian Splatting with Feature Vectors](8060-3d-gaussian-splatting-with-feature-vectors.md). Unlike standard 3D Gaussian Splatting which renders only color, these methods render feature maps suitable for segmentation, phrase grounding, or open-vocabulary querying.

### [Human and Articulated Avatars](8209-human-and-articulated-avatars.md)
This family reconstructs animatable 3D human (or articulated animal) avatars from 2D observations by embedding 3D Gaussians into a canonical space and driving their deformation via pose parameters [G]. It solves the problem of dynamic appearance and geometry modeling for real-time rendering, distinguishing itself from static avatar methods by optimizing time-varying deformation fields or latent features alongside Gaussian attributes [G]. It differs from sibling [Semantic and Language Embeddings](8130-semantic-and-language-embeddings.md) by focusing on geometric articulation and temporal dynamics rather than semantic or linguistic feature binding [G].

### 3D Gaussian Splatting on Mesh Surfaces
GVA [222] proposes a surface-guided Gaussians re-initialization strategy to make the trained Gaussians better fit the input monocular video, addressing the unbalanced aggregation of Gaussians caused by densification and splitting operations [S1]. HAHA [223] attaches Gaussians onto the surface of a mesh and combines rendered results from a textured human body mesh and Gaussians together to reduce the number of Gaussians [S1].

## Background
For human head modeling with 3DGS, MonoGaussianAvatar [214] first applies 3DGS to dynamic head reconstruction using the canonical space modeling and deformation prediction [S1]. Further, PSAvatar [224] introduces the explicit FLAME face model [225] to initialize Gaussians, which can capture the high-fidelity facial geometry and even complicated volumetric objects (e.g., glasses) [S1]. The tri-plane representation and the motion fields are used in GaussianHead [226] to simulate geometrically changing heads in continuous movements [S1].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
