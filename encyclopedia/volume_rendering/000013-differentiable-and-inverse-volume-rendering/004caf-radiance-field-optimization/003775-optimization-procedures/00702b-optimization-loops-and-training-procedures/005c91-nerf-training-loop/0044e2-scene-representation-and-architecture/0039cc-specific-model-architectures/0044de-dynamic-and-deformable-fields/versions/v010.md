# Dynamic and Deformable Fields


## Overview
Dynamic and Deformable Fields extend static neural radiance fields to model scenes that change over time or undergo non-rigid deformation [S1][S2, unofficial]. They solve the problem of novel-view synthesis for dynamic content by mapping 3D spatial coordinates and time to a canonical space, where a static radiance field is defined, and applying a time-dependent deformation field to warp points to their observed positions [S1][S2, unofficial]. This family is distinguished from static methods by explicitly including time as an input to the deformation mechanism, and from methods like DyNeRF that rely on temporal latent codes rather than direct time inputs [S2, unofficial].

## Shared principles
All methods in this family share the mechanism of mapping 6D input coordinates (3D position $\mathbf{x}$ and 2D viewing direction $\mathbf{d}$) to 4D output values (density $\sigma$ and color $\mathbf{c}$) using a differentiable neural network [G]. This allows the radiance field to be optimized through the volumetric rendering integral [G].

**Input Representation:**
Raw coordinates $\mathbf{x}$ and $\mathbf{d}$ are rarely used directly due to the spectral bias of MLPs, which struggle to fit high-frequency details [G]. They are mapped to a higher-dimensional space using positional encoding $\gamma(\cdot)$ [G]. For a coordinate $\mathbf{x}$, the encoding includes the original value and sinusoidal functions at increasing frequencies:
$$
\gamma(\mathbf{x}) = (\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x}))
$$
where $L$ is the number of frequency bands [G].

**Network Topology:**
The canonical implementation uses two coupled Multi-Layer Perceptrons (MLPs): a density network $F_\sigma$ and a color network $F_c$ [G].
1.  **Density Network:** Takes the encoded position $\gamma(\mathbf{x})$ as input [G]. It consists of $L$ hidden layers with ReLU activations and skip connections from the input to every 4th layer to preserve low-frequency information [G]. The output is the density $\sigma$.
2.  **Color Network:** Takes the encoded position $\gamma(\mathbf{x})$, the raw viewing direction $\mathbf{d}$, and the intermediate feature vector from the density network (usually the output of the last hidden layer before the density head) as input [G]. It predicts the color $\mathbf{c}$ using a final ReLU or sigmoid activation [G].

**Rendering Integration:**
During training, rays are sampled at points $\mathbf{x}_i$ along the ray [G]. The MLPs predict $\sigma_i$ and $\mathbf{c}_i$ [G]. The pixel color $C(\mathbf{r})$ is computed via volumetric rendering:
$$
C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
and $\delta_i$ is the distance between samples [G].

## Subtopics

### [Neural Deformable Voxel Grid (NDVG)](11353-neural-deformable-voxel-grid-ndvg.md)
NDVG replaces heavy MLP computations with fast voxel-grid feature interpolation to achieve training speeds more than 70× faster than D-NeRF while maintaining comparable image quality. It uses a hybrid explicit-implicit representation with deformation, density, and color grids, making it suitable for efficient optimization from monocular sequences.

### [Dynamic Neural Radiance Fields (TöRF)](11355-dynamic-neural-radiance-fields-t-rf.md)
TöRF reconstructs dynamic scenes using raw Time-of-Flight (ToF) sensor measurements (phasors) alongside RGB images, replacing data-driven priors with raw sensor data. It enables high-fidelity novel-view synthesis from a potentially moving camera pair, providing superior accuracy compared to methods relying solely on RGB or processed depth maps.

### [Fast Per-subject Fine-tuning](13107-fast-per-subject-fine-tuning.md)
A compensation strategy to address artifacts for unseen persons by fine-tuning specific network parameters after initial generalizable training. It treats the network optimized on a diverse set of performers as an initialization state, adapting only the deformation field and radiance field for a new subject while leaving the feature blending network frozen.

### Deformable Radiance Fields
- **Definition:** Represents a dynamic surgical scene as a static canonical radiance field and a time-dependent displacement field to handle non-rigid deformations [S1].
- **Step:** Preprocessing maps input coordinates and time into Fourier features using positional encoding $\gamma(\cdot)$ before feeding to the networks [S1].
- **Formula:** Color and occupancy at time $t$ for point $\mathbf{x}$ are retrieved as $F_\Theta(\mathbf{x} + G_\Phi(\mathbf{x}, t), \mathbf{d})$ [S1].
- **Layout:** The canonical field $F_\Theta(\mathbf{x}, \mathbf{d})$ is an 8-layer MLP with parameters $\Theta$, mapping coordinates $\mathbf{x} \in \mathbb{R}^3$ and unit view direction $\mathbf{d} \in \mathbb{R}^3$ to RGB color $\mathbf{c}(\mathbf{x}, \mathbf{d}) \in \mathbb{R}^3$ and space occupancy $\sigma(\mathbf{x}) \in \mathbb{R}$ [G]. The displacement field $G_\Phi(\mathbf{x}, t)$ is an 8-layer MLP with parameters $\Phi$, mapping space-time coordinates $(\mathbf{x}, t)$ to the displacement vector between point $\mathbf{x}$ at time $t$ and the corresponding point in the canonical field [S1].

### Deformation-based Dynamic NeRF
- **Definition:** The pioneer work introducing a deformation field to NeRF to model dynamic scenes in canonical space, considering time as an additional input [S2, unofficial].
- **Step:** Splits the learning process into two stages: encoding the scene into a canonical space and mapping this representation to the deformed scene at a specific time with a deformation field [S2, unofficial]. It captures the transformation between the scene at a specific time and a canonical scene configuration [S2, unofficial].

### TiNeuVox
- **Definition:** A method that employs a compact deformation network to encode coarse motion trajectories and enhances temporal information within a radiance network [S2, unofficial].
- **Step:** Proposes a multi-distance interpolation method to model both small and large motions effectively, sweeping movements by interpolating features from voxels at various distances [S2, unofficial].

## Background
The concept of modeling dynamic scenes using a canonical space and a deformation field was pioneered by D-NeRF [S2, unofficial]. D-NeRF introduced the idea of splitting the learning process into encoding the scene into a canonical space and mapping it to the deformed scene at a specific time [S2, unofficial]. This approach allows the deformation field to capture the transformation between the scene at a specific time and a canonical scene configuration [S2, unofficial]. Nerfies optimizes an additional continuous volumetric deformation field with elastic regularization [S2, unofficial]. TiNeuVox employs a compact deformation network with multi-distance interpolation [S2, unofficial]. DyNeRF represents scenes using temporal latent codes rather than direct time inputs [S2, unofficial].

## Sources
[S1] Neural Rendering for Stereo 3D Reconstruction of Deformable Tissues in Robotic Surgery, https://doi.org/10.1007/978-3-031-16449-1_41, fetched 2026-10-26
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
