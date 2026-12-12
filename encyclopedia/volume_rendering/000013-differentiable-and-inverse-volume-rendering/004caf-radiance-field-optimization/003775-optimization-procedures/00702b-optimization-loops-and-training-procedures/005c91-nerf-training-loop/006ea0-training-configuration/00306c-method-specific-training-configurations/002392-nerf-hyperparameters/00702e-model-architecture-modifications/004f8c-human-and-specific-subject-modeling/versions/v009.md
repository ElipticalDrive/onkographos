# Human and Specific Subject Modeling


## Overview
This family modifies the NeRF architecture to represent human subjects, integrating parametric body priors like SMPL or semantic latent codes to handle articulated motion and appearance [S1][S2, unofficial]. Unlike general scene modeling, these methods condition the radiance field on pose and shape parameters to enable novel view synthesis for unseen poses [S1][S2, unofficial].

## Shared principles
The baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) defines a continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$, where $\mathbf{x} \in \mathbb{R}^3$ is the spatial position, $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction, $\sigma$ is the volume density, and $\mathbf{c} \in \mathbb{R}^3$ is the view-dependent color [G]. The rendering process integrates these outputs along rays using standard volume rendering equations [G].

Most modifications in this family retain the core volume rendering equation but alter one or more of the following components:
1.  **Input Space:** Augmenting $\mathbf{x}$ and $\mathbf{d}$ with external feature vectors $\mathbf{f}$ from vision models , or with conditioning signals for dynamic and generative modeling [S1].
2.  **Network Topology:** Replacing the monolithic MLP with specialized branches (e.g., separate density and color networks), modular experts, or hybrid structures combining MLPs with convolutional or transformer backbones [S1][S2, unofficial].
3.  **Output Space:** Extending the output tuple $(\sigma, \mathbf{c})$ to include additional fields such as uncertainty, semantic labels, or physical properties [S1].

## Subtopics

### LISA
LISA is a part-based implicit neural representation method specifically designed for modeling human hands [S1]. It approximates the hand structure as a collection of rigid parts, leveraging the MANO parametric model to define the underlying skeletal and shape topology [S2, unofficial]. Unlike monolithic NeRF approaches, LISA decouples geometry and appearance by using Signed Distance Fields (SDFs) for shape description and a separate color field for realistic rendering [S2, unofficial].

### [Unified Volumetric Avatar (UVA)](13784-unified-volumetric-avatar-uva.md)
Unified Volumetric Avatar (UVA) is a neural radiance field representation for dynamic human avatars that enables local and independent editing of both geometry and texture while supporting novel view and pose synthesis. It distinguishes itself from UV-mapping-based methods by anchoring structured latent codes to a deformable mesh in canonical space, thereby avoiding the 3D-to-2D directionality limitation that hinders local texture editing, and from two-stage distillation methods by being end-to-end trainable with joint optimization of the skinning field.

### HumanNeRF
HumanNeRF is a generalizable neural radiance field method for free-view synthesis of dynamic humans from multi-view inputs, which learns a generalized field that can be fine-tuned for a specific actor [S2, unofficial]. It distinguishes itself by combining aggregated pixel-alignment features with a pose-embedded non-rigid deformation field and a neural appearance blending scheme to preserve high-frequency details [S2, unofficial].

### [HumanNeRF-SE](15640-humannerf-se.md)
HumanNeRF-SE is a method for synthesizing novel pose images of humans from monocular video inputs by combining explicit SMPL shape priors with an implicit NeRF representation. It solves the problems of overfitting and high computational complexity inherent in previous monocular human NeRF methods. Unlike sibling methods that rely on frame-level features or learnable blend weights, HumanNeRF-SE uses frozen SMPL blending weights for rigid deformation and point-level spatial-aware features for non-rigid refinement, ensuring pose generalization without pose leakage.

### [Dynamic Semantic Human NeRF](21763-dynamic-semantic-human-nerf.md)
Dynamic Semantic Human NeRF (H-NeRF) models dynamic human motion and appearance in a scene by learning a continuous function that maps spatial positions to canonical geometric and appearance descriptors, conditioned on semantic latent codes. It solves the problem of rendering humans in arbitrary poses and shapes from sparse or dynamic video inputs by warping observations into a canonical reference frame using a pre-trained human model, allowing a single NeRF to represent the human across time. It differs from static NeRFs by incorporating semantic latent codes for shape and pose, and from other dynamic human NeRFs by using imGHUM to provide explicit spatial-temporal correspondences and residual Signed Distance Fields (SDFs) for fine-grained deformation.

#### NeuMan Network Architecture
- **Definition:** A NeRF architecture consisting of a coarse sub-model and a fine sub-model for the scene, and a single sub-model for the human NeRF model, leveraging SMPL geometry priors [S1].
- **Layout:** Architecture visualization (Fig. 10): Blue boxes are raw inputs, green boxes are positional encoded values, black boxes are hidden layers, pink boxes are final outputs. Numbers indicate feature dimensions. '+' indicates concatenation. ReLU is applied after each hidden layer [S1].
- **Comparison:** Unlike NeuralBody which overfits to training observations and produces poor rendering on the back of the subject, NeuMan generalizes better and faithfully renders the back [S1].

#### HumanNeRF (Monocular)
- **Definition:** A method showing how to train a neural radiance field for a specific actor based on monocular input data [S2, unofficial].

## Background
Origin: The application of NeRF to human modeling emerged shortly after the initial NeRF publication [G]. Early works like NeuMan [S1] and NeuralBody [S1] demonstrated the feasibility of using SMPL priors to guide human NeRF training from monocular or sparse multi-view video. Subsequent developments, such as HumanNeRF [S2, unofficial], shifted focus toward generalizable models that can be fine-tuned for a specific actor, while methods like UVA [S1] and LISA [S1][S2, unofficial] introduced more sophisticated representations for geometry and appearance decoupling.

## Sources
[S1] NeuMan: Neural Human Radiance Field from a Single Video, https://doi.org/10.1007/978-3-031-19824-3_24, fetched 2026-10-29
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
