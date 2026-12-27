# Dynamic Scene and Temporal Modeling


## Overview
Dynamic Scene and Temporal Modeling adapts the static Neural Radiance Field (NeRF) architecture to represent and render scenes that change over time [G]. These methods augment the input space or network topology to incorporate a temporal dimension $t$, enabling novel view synthesis for video sequences [G]. The family encompasses diverse strategies for handling temporal dynamics: simple global time encoding [14705-nerf-with-time-parameter.md], semantic stratification [13848-gear-nerf.md], canonical space warping [15541-forward-warping-for-novel-view-synthesis.md], particle-based dynamics [15550-dynamic-appearance-particle-neural-radiance-field.md], Kalman-filtered deformation [15551-kfd-nerf.md], latent space attention [16576-sls4d.md], and layered entity modeling [18515-st-nerf.md] [G].

## Shared principles
The baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) defines a continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$, where $\mathbf{x} \in \mathbb{R}^3$ is the spatial position, $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction, $\sigma$ is the volume density, and $\mathbf{c} \in \mathbb{R}^3$ is the view-dependent color [G]. The rendering process integrates these outputs along rays using standard volume rendering equations [G].

Most modifications in this family retain the core volume rendering equation and the baseline NeRF architecture [Parent](3065-nerf-hyperparameters.md) [G]. The modifications generally fall into three categories:
1. **Input Space Augmentation:** Adding auxiliary signals (e.g., latent codes, temporal signals, external features) to the input tuple $(\mathbf{x}, \mathbf{d})$ [G].
2. **Network Topology Changes:** Replacing the monolithic MLP with specialized branches, hybrid structures, or modular experts [G].
3. **Output Space Extension:** Predicting additional signals beyond density and color, such as uncertainty, semantic labels, or geometric primitives [G].

## Subtopics

### [Gear-NeRF](13848-gear-nerf.md)
Gear-NeRF is a framework for free-viewpoint rendering and tracking of dynamic scenes that leverages semantic information from image segmentation models to stratify the scene into motion-based 'gears', allowing for region-specific spatio-temporal sampling resolution. It solves the inefficiency of uniform 4D volume representations by assigning higher sampling resolution to regions with larger motion scales, thereby improving photo-realistic dynamic novel view synthesis. It sets itself apart by replacing the single unified 4D volume with parallel 4D feature volumes stratified by semantic motion scales, enabling higher-resolution sampling for high-motion regions while sharing spatial features. Choose it when region-specific spatio-temporal resolution and free-viewpoint object tracking are required.

### [NeRF with Time Parameter](14705-nerf-with-time-parameter.md)
This method adapts the static Neural Radiance Field (NeRF) architecture for dynamic scenes by introducing a temporal dimension to the input space. It solves the problem of "ghosting" and blurry predictions that occur when a static implicit representation is forced to model time-varying geometry and appearance. It sets itself apart by using the simplest possible modification: direct concatenation of a positional-encoded time coordinate to the spatial input, without auxiliary latent codes, graph structures, or warping fields. Choose it as a baseline for temporal NeRF variants or when computational simplicity is prioritized over explicit motion modeling.

### [Forward Warping for Novel View Synthesis](15541-forward-warping-for-novel-view-synthesis.md)
Forward Warping for Novel View Synthesis is a method for rendering dynamic scenes by modeling a static scene at a canonical time step and forward warping the entire canonical field to other time steps. It addresses the many-to-one and one-to-many mapping difficulties inherent in dynamic scene representation using differentiable forward warping with average splatting and an inpaint network. It sets itself apart from backward-flow methods by leveraging a canonical-based representation that achieves state-of-the-art performance, particularly for canonical frames. Choose it when canonical frame quality is paramount and many-to-one mapping difficulties need to be addressed.

### [Dynamic Appearance Particle Neural Radiance Field](15550-dynamic-appearance-particle-neural-radiance-field.md)
Dynamic Appearance Particle Neural Radiance Field is a dynamic radiance field model that captures and models scene dynamics across all time frames using a particle motion network and appearance particles, designed for monocular video data. It solves the problem of modeling temporal scene dynamics without requiring multi-view stereo data or prior geometric knowledge of moving objects. It sets itself apart by applying appearance particles only to dynamic elements while maintaining a grid-based static field, and by supporting single-camera inputs rather than requiring multiple views per frame. Choose it when modeling temporal dynamics without multi-view data or prior geometric knowledge is required.

### [KFD-NeRF](15551-kfd-nerf.md)
KFD-NeRF is a dynamic neural radiance field method that models the 4D radiance field as a dynamic system with temporally varying states, estimated using a Kalman filter to combine direct observations from input data with predictions based on local linear motion equations. It sets itself apart by explicitly integrating control-theoretic state estimation (Kalman filtering) into the deformation field prediction, rather than relying solely on implicit temporal encoding or explicit optical flow. It improves upon simple time-parameter methods by using a deformation field $D(\mathbf{x}, t) \rightarrow \Delta \mathbf{x}$ instead of time-conditioned feature interpolation, leveraging the inductive smoothness bias of MLPs to fit smoother deformation signals. Choose it when smoother deformation fields and explicit motion estimation are needed over implicit temporal encoding.

### [SLS4D](16576-sls4d.md)
SLS4D is a method for 4D novel view synthesis that represents dynamic scenes using a sparse, compact, and informative latent feature space, replacing dense voxel grids with learnable latent codes to significantly reduce network parameters while capturing global dynamics. It sets itself apart by abandoning direct coordinate-based feature determination in favor of relative relationships within a sparse latent space, utilizing an attention mechanism to weight global latent codes and a dedicated deformation field to decouple temporal and spatial dimensions. Choose it for 4D novel view synthesis where reducing network parameters and capturing global dynamics efficiently is critical.

### [ST-NeRF](18515-st-nerf.md)
ST-NeRF is a layered radiance field representation designed for editable free-viewpoint videos of dynamic scenes containing independently moving or articulated objects. It solves the problem of spatial and temporal consistency in dynamic neural rendering by disentangling the position, deformation, and appearance of each entity into separate continuous functions spanning space and time. It sets itself apart by treating each dynamic entity as an independent layer with separate continuous functions spanning space and time, enabling precise spatial and temporal editing operations such as rescaling, shifting, duplication, removal, and re-timing. Choose it for editable free-viewpoint videos containing independently moving or articulated objects.

### ER-NeRF
- [S1] A Conditional NeRF framework for effective, high-accuracy dynamic portrait creation, producing dynamic portrait videos synchronized with audio.
- [S1] Utilizes spatial regions’ distinct contributions to steer dynamic head modeling.
- [S1] Develops a concise and articulate Tri-Plane Hash Representation.
- [S1] Introduces rapid and straightforward Adaptive Pose Encoding to enhance the separation of the head and torso.
- [S1] Attains instantaneous rendering and rapid convergence using a compact model size.
- [S1] Additional fine-tuning might be necessary to sustain superior rendering outcomes for poses that exceed the scope of the training dataset.

### NeRF-MS
- [S1] A method that diminishes vagueness in visual alterations by implementing a ternary loss to standardize the spread of visual codes across each image.
- [S1] Suggests a temporary decomposition unit to more effectively distinguish still scenes from dynamic objects.
- [S1] Trials using both real-life outdoor and artificial datasets reveal that NeRF-MS attains cutting-edge results in multi-sequence scenarios, markedly enhancing rendering efficiency through the reconstruction of 3D-consistent visuals and minimizing ghost effects.
- [S1] Might encounter difficulties in managing significant sequence discrepancies, like severe alterations in the visual aspect of scenes caused by the activation of lights.

### DCT-NeRF
- [S2, unofficial] A method that learns smooth and stable trajectories for each point in space in an input video sequence using Discrete Cosine Transform (DCT) parameterization, allowing for high-quality reconstruction and consistent motion extrapolation beyond the last available frame.
- [S2, unofficial] Parameterize trajectories with the Discrete Cosine Transform (DCT) to model motion.
- [S2, unofficial] Handle temporal occlusions and reflect changes in reflectance over time.

## Background
The concept of extending NeRF to dynamic scenes emerged shortly after the original static NeRF paper by Mildenhall et al. (2020) [G]. Reviews categorize these advancements based on their handling of temporal consistency, computational efficiency, and ability to model non-rigid deformations [S1][S2, unofficial].

## Sources
[S1] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
