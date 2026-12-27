# Dynamic and Deformable Fields


## Overview
Dynamic and Deformable Fields extend static neural radiance fields to model scenes that change over time, either through scene motion, non-rigid object deformation, or temporal appearance variations [S1][S2, unofficial]. Unlike static representations, these methods introduce time as an explicit input or latent variable to warp a canonical space representation into the observed dynamic state [S2, unofficial]. They are chosen when the scene content is not static, distinguishing them from sibling architectures like [SinNeRF](6199-sinnerf.md) (which focuses on semantic consistency) or [Sparse and Efficient Representations](9326-sparse-and-efficient-representations.md) (which focuses on static efficiency).

## Shared principles
The core mechanism involves defining a **canonical space** (a static reference configuration) and a **deformation field** (or time-conditioned network) that maps points from the observed space-time domain to the canonical space [S2, unofficial].

1.  **Canonical Representation:** A base radiance field $F_\Theta$ maps canonical position $\mathbf{x}'$ and viewing direction $\mathbf{d}$ to density $\sigma$ and color $\mathbf{c}$ [S1][S2, unofficial].
2.  **Deformation/Time Mapping:** A deformation field $G_\Phi$ or time-conditioned network maps observed coordinates $\mathbf{x}$ and time $t$ to a displacement $\Delta \mathbf{x}$ or latent code [S1][S2, unofficial]. The canonical position is computed as $\mathbf{x}' = \mathbf{x} + G_\Phi(\mathbf{x}, t)$ or via a learned warp [S1][S2, unofficial].
3.  **Positional Encoding:** Time $t$ and spatial coordinates $\mathbf{x}$ are typically encoded using Fourier features (positional encoding) to help MLPs capture high-frequency temporal and spatial variations [S1][S2, unofficial].
4.  **Rendering:** Standard volume rendering is performed on the warped points, integrating density and color along rays sampled in the observed space [S1][S2, unofficial].

## Subtopics

### [Neural Deformable Voxel Grid (NDVG)](11353-neural-deformable-voxel-grid-ndvg.md)
Uses hybrid explicit-implicit voxel grids for deformation and density/color, replacing heavy MLPs with fast interpolation to enable 70× faster training than D-NeRF.

### [Dynamic Neural Radiance Fields (TöRF)](11355-dynamic-neural-radiance-fields-t-rf.md)
Optimizes against raw Time-of-Flight (ToF) phasors and RGB, explicitly modeling ToF physics to handle moving cameras and weakly reflecting regions.

### [Fast Per-subject Fine-tuning](13107-fast-per-subject-fine-tuning.md)
A fine-tuning strategy that freezes a generalizable feature blending network and only optimizes the deformation field and radiance field for unseen subjects.

### Deformable Radiance Fields
*   **Definition:** Represents a dynamic surgical scene as a static canonical radiance field and a time-dependent displacement field to handle non-rigid deformations [S1].
*   **Step:** Preprocessing maps input coordinates and time into Fourier features using positional encoding $\gamma(\cdot)$ before feeding to the networks [S1].
*   **Formula:** Color and occupancy at time $t$ for point $\mathbf{x}$ are retrieved as $F_\Theta(\mathbf{x} + G_\Phi(\mathbf{x}, t), \mathbf{d})$ [S1].
*   **Layout:** Canonical field $F_\Theta(\mathbf{x}, \mathbf{d})$ is an 8-layer MLP with parameters $\Theta$, mapping coordinates $\mathbf{x} \in \mathbb{R}^3$ and unit view direction $\mathbf{d} \in \mathbb{R}^3$ to RGB color $\mathbf{c}(\mathbf{x}, \mathbf{d}) \in \mathbb{R}^3$ and space occupancy $\sigma(\mathbf{x}) \in \mathbb{R}$ [S1]. Displacement field $G_\Phi(\mathbf{x}, t)$ is an 8-layer MLP with parameters $\Phi$, mapping space-time coordinates $(\mathbf{x}, t)$ to the displacement vector between point $\mathbf{x}$ at time $t$ and the corresponding point in the canonical field [S1].

### Deformation-based Dynamic NeRF
*   **Definition:** The pioneer work introducing a deformation field to NeRF to model dynamic scenes in canonical space, considering time as an additional input [S2, unofficial].
*   **Step:** Splits the learning process into two stages: encoding the scene into a canonical space and mapping this representation to the deformed scene at a specific time with a deformation field [S2, unofficial].
*   **Step:** Captures the transformation between the scene at a specific time and a canonical scene configuration with the deformation field [S2, unofficial].

### TiNeuVox
*   **Definition:** A method that employs a compact deformation network to encode coarse motion trajectories and enhances temporal information within a radiance network [S2, unofficial].
*   **Step:** Proposes a multi-distance interpolation method to model both small and large motions effectively, sweeping movements by interpolating features from voxels at various distances [S2, unofficial].

## Background
The concept of modeling dynamic scenes with neural radiance fields originated with **D-NeRF**, which introduced a deformation field to warp a canonical 5D NeRF, allowing the representation of non-rigidly deforming scenes [S2, unofficial]. This approach split learning into encoding a canonical space and mapping it to deformed states via a deformation field [S2, unofficial]. Subsequent works like **Nerfies** optimized a continuous volumetric deformation field concurrently with the canonical NeRF, using elastic regularization for robustness [S2, unofficial]. More recent developments include **TiNeuVox**, which uses compact deformation networks and multi-distance interpolation [S2, unofficial], and **TöRF**, which integrates raw ToF sensor data [S2, unofficial]. These methods are widely used in dynamic scene reconstruction and novel view synthesis for moving objects [S2, unofficial], and surgical scene reconstruction [S1].

## Sources
[S1] Neural Rendering for Stereo 3D Reconstruction of Deformable Tissues in Robotic Surgery, https://doi.org/10.1007/978-3-031-16449-1_41, fetched 2026-10-26
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
