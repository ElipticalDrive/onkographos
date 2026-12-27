# Human and Articulated Avatars


## Overview
This family reconstructs animatable 3D human (or articulated animal) avatars from 2D observations by embedding 3D Gaussians into a canonical space and driving their deformation via pose parameters [G]. It solves the problem of dynamic appearance and geometry modeling for real-time rendering, distinguishing itself from static avatar methods by optimizing time-varying deformation fields or latent features alongside Gaussian attributes [G]. It differs from sibling [Semantic and Language Embeddings](8130-semantic-and-language-embeddings.md) by focusing on geometric articulation and temporal dynamics rather than semantic or linguistic feature binding [G].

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

### [GaussianHead](8051-gaussianhead.md)
GaussianHead reconstructs animatable head avatars by combining a tri-plane representation with motion fields to simulate geometrically changing heads during continuous movements. It renders rich textures, including skin and hair. It builds on the canonical space deformation principles of [Human and Articulated Avatars](8209-human-and-articulated-avatars.md) [G].

### [GART](8093-gart.md)
GART extends human models to more articulated models (e.g., animals) based on the 3DGS representation. It builds on [Human and Articulated Avatars](8209-human-and-articulated-avatars.md) [G].

### [D3GA](8094-d3ga.md)
D3GA creates animatable human avatars using drivable 3D Gaussians and tetrahedral cages for full-body modeling. It addresses dynamic human reconstruction from multi-view videos by providing promising geometry and appearance modeling. It sets itself apart from head-only siblings like [GaussianHead](8051-gaussianhead.md), [GART](8093-gart.md), and [HeadGas](17293-headgas.md) by extending the drivable Gaussian representation to the full body.

### [SplattingAvatar / GoMAvatar](17290-splattingavatar-gomavatar.md)
SplattingAvatar and GoMAvatar are methods for real-time dynamic human avatar reconstruction that embed 3D Gaussians onto a canonical human body mesh. They solve the problem of unbalanced Gaussian aggregation and geometric inconsistency in standard 3D Gaussian Splatting (3DGS) by constraining Gaussian positions to a surface representation. Unlike sibling methods that may use dense volumetric representations or separate head/body models, these methods explicitly tie the Gaussian distribution to the mesh topology, ensuring better fit to the input monocular video and reducing the number of required Gaussians for comparable quality.

### [HeadGas](17293-headgas.md)
HeadGaS is a method for real-time animatable 3D head reconstruction and animation that extends 3D Gaussian Splatting (3DGS) with a base of learnable latent features. It solves the problem of modeling dynamic facial expressions by allowing Gaussians to alter their opacity and color over time, achieving dynamics via over-representation (duplicates of dynamic face areas that become active one at a time) rather than explicit geometric deformation. It sets itself apart from siblings like [GaussianHead](8051-gaussianhead.md) and [GART](8093-gart.md) by blending latent features with 3DMM expression weights to predict appearance, avoiding the complexity of optimizing 3D motion for every Gaussian.

### 3D Gaussian Splatting for Human101
Pushes the speed of high-fidelity dynamic human creation to 100 seconds using a fixed-perspective camera [S1][S2, unofficial].

### 3DPSHR
Combines hand geometry priors (MANO) with 3DGS to provide the first real-time hand reconstruction [S2, unofficial].

### MonoGaussianAvatar
Applies 3DGS to dynamic head reconstruction using canonical space modeling and deformation prediction [S2, unofficial].

### MANUS
Explores the interaction between hands and objects using 3DGS [S2, unofficial].

## Background
The family originates from the application of 3D Gaussian Splatting to dynamic human modeling [G]. Early works like GaussianAvatar [S1] incorporated optimizable tensors with dynamic appearance networks. Human101 [S1] further optimized creation speed. SplattingAvatar and GoMAvatar [S1] introduced mesh-constrained Gaussians. Head-focused methods like MonoGaussianAvatar [S2, unofficial] and GaussianHead [S2, unofficial] adapted these principles to facial dynamics. [GART](8093-gart.md) extends the articulation to animals.

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
