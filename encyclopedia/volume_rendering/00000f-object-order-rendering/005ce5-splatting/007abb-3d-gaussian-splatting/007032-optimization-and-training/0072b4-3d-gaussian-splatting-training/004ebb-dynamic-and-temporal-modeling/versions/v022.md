# Dynamic and Temporal Modeling


## Overview
Dynamic and Temporal Modeling addresses the limitation of static 3D Gaussian Splatting and NeRFs by enabling the reconstruction and rendering of scenes that change over time, including non-rigid deformations, emerging/vanishing objects, and motion blur [G]. It solves the problem of modeling temporal evolution from static image or video sequences by parameterizing scene attributes as functions of time or by explicitly modeling deformation fields [G]. This family sets itself apart from static reconstruction methods by explicitly handling time-varying components, either through neural deformation fields mapping to canonical spaces [13852-deformation-field-modeling.md], explicit parametric temporal functions for Gaussian attributes [9169-temporal-3d-gaussian-splatting.md], or on-the-fly streaming architectures that update radiance fields incrementally [7582-on-the-fly-dynamic-nerf-training.md].

## Shared principles
The methods in this family share the following core mechanisms for handling temporal dynamics:

1.  **Temporal Parameterization:** Attributes that vary with time, such as position $\mathbf{c}$, rotation $\mathbf{q}$, opacity $\alpha$, density $\sigma$, or color $\mathbf{c}$, are expressed as functions of time $t$ [G]. Common functional forms include:
    *   **Polynomial/Linear:** $\mathbf{q}(t) = \mathbf{q}_0 + \mathbf{m}t$ [G].
    *   **Fourier Series:** $\mathbf{c}(t) = \mathbf{c}_0 + \sum_{k=0}^{K} (\mathbf{a}_k \cos(k \omega t) + \mathbf{b}_k \sin(k \omega t))$ [S2, unofficial].
    *   **Neural Deformation:** A neural network $\Psi_t(x, t)$ predicts a displacement $\Delta x$ to warp dynamic coordinates to a canonical space [G].
    *   **Implicit Fields:** Time-dependent NeRFs map $(x, d, t)$ to density and color, often using local neighborhoods of frames [G].

2.  **Canonical Space Mapping:** Many methods introduce a canonical configuration, typically at $t=0$, where the scene is static [G]. A deformation network maps dynamic coordinates $x$ at time $t$ to canonical coordinates $x'$:
    $$ x' = x + \Psi_t(x, t) $$
    The radiance field is then queried in the canonical space: $[\sigma, c] = \Psi_x(x', d)$ [G].

3.  **Rendering with Dynamics:** The rendering process integrates time-dependent attributes [G]. For Gaussian-based methods, position and rotation are computed for the specific time $t$ of the camera ray before rasterization [S2, unofficial]. For NeRF-based methods, density $\sigma$ and color $c$ are queried at the deformed or time-conditioned point [G].

4.  **Loss Functions:** Optimization typically minimizes photometric loss (L1 or LPIPS) between rendered and ground truth images [G]. Additional constraints often include:
    *   **Temporal Smoothness:** Penalizing abrupt changes in attributes between adjacent frames [G].
    *   **Rigid/Flow Constraints:** Using optical flow or KNN rigid loss to guide deformation [G].
    *   **Regularization:** Elastic or background regularization to prevent overfitting in deformation fields [G].

## Subtopics

### [Projected Color-Guided Dynamic NeRF](7523-projected-color-guided-dynamic-nerf.md)
An on-the-fly training method that replaces temporal deformation fields with a NeRF model conditioned on multi-view projected colors, leveraging color invariance to track correspondence across frames with minimal optimization iterations [7523-projected-color-guided-dynamic-nerf.md]. Choose this when minimizing per-frame optimization time is critical and scenes have diffuse surfaces.

### [On-the-Fly Dynamic NeRF Training](7582-on-the-fly-dynamic-nerf-training.md)
A streaming method for dynamic NeRFs that applies a first-order Markov assumption to decouple current estimation from history, allowing interactive-speed reconstruction using only the current frame and the previous field state [7582-on-the-fly-dynamic-nerf-training.md]. Choose this for real-time streaming of forward-facing multi-view dynamic scenes.

### [Temporal 3D Gaussian Splatting](9169-temporal-3d-gaussian-splatting.md)
Extends 3DGS by parameterizing Gaussian attributes (opacity, motion, rotation) as explicit temporal functions (RBFs, polynomials) rather than using neural deformation fields [9169-temporal-3d-gaussian-splatting.md]. Choose this for explicit, differentiable Gaussian representations of dynamic scenes without canonical space mapping.

### [3DGStream](9203-3dgstream.md)
An on-the-fly method for Free-Viewpoint Videos using a Neural Transformation Cache (NTC) to model state transitions and an adaptive addition strategy for emerging content, eliminating offline training [9203-3dgstream.md]. Choose this for real-time streaming of dynamic scenes with emerging objects.

### [Blur and Transient Modeling](13851-blur-and-transient-modeling.md)
Addresses temporal dynamics and transient artifacts like motion blur and NLOS phenomena by explicitly modeling time-varying components or transient signals [13851-blur-and-transient-modeling.md]. Choose this when dealing with capture imperfections or non-line-of-sight effects.

### [Deformation Field Modeling](13852-deformation-field-modeling.md)
Reconstructs dynamic scenes by mapping time-varying coordinates to a static canonical space using a learned implicit function (MLP) for continuous displacement vectors, allowing complex non-rigid deformations [13852-deformation-field-modeling.md]. Choose this for general non-rigid dynamic scene reconstruction where explicit parametric priors are insufficient.

### [4D-GS](17368-4d-gs.md)
Extends 3DGS to dynamic scenes using multi-resolution hexplane voxels for spatiotemporal encoding and a two-stage optimization process (static then deformation) [17368-4d-gs.md]. Choose this for high-quality dynamic Gaussian splatting with stable optimization.

### [Temporal Input Conditioning](17390-temporal-input-conditioning.md)
Parameterizes scene attributes as explicit functions of time to enable novel view synthesis for dynamic scenes, decomposing representation into static canonical geometry and time-varying deformation fields [17390-temporal-input-conditioning.md]. Choose this as a foundational approach for time-conditioned neural rendering.

### Multi-scale Motion-Compensated Reconstruction
- **Definition:** A procedure coupled with the two-step DynART/P-DVC algorithm to handle large displacement amplitudes by resolving large-scale features first and progressively enriching with finer details [S1].
- **Steps:** Resolve large-scale features of both microstructure and motion, then progressively enrich the description with finer details [S1].

### Fourier Series Deformation
- **Definition:** An explicit deformation modeling method using parametric functions to ensure temporal continuity and robustness, where the number of parameters is independent of time [S2, unofficial].
- **Steps:** Use a Fourier series to fit changes in the Gaussian’s position, approximate rotation by a linear function, keep other attributes unchanged over time, and use dynamic optimization to optimize the parameters; introduce a bidirectional optical flow loss in addition to image losses [S2, unofficial].

### Adaptive 3DG Addition Strategy
- **Definition:** A strategy to handle emerging objects in dynamic scenes by spawning new 3D Gaussians specifically for the current frame [S3].
- **Steps:** Spawn frame-specific additional 3DGs at potential locations where new objects appear, and optimize these additional 3DGs along with periodic splitting and pruning operations [S3].
- **Pitfall:** Emerging objects that were not present in previous frames cannot be represented by the transformed 3DGs from the NTC; they require new primitives [S3].

## Background
The problem of dynamic scene reconstruction has been addressed through various paradigms, including dynamic tomographic reconstruction for deforming volumes [S1], neural radiance fields (NeRFs) extended to 4D [S2, unofficial], and recently, 3D Gaussian Splatting adapted for temporal dynamics [S2, unofficial][S3]. Early methods like Dynamic Tomographic Reconstruction used multi-scale motion-compensated algorithms to handle large displacement amplitudes by resolving large-scale features first and progressively enriching with finer details [S1]. More recently, 3D Gaussian Splatting has been extended to dynamic scenes through explicit temporal parameterization (e.g., Fourier series, polynomials) [S2, unofficial], neural deformation fields (e.g., 4D-GS) [17368-4d-gs.md], and on-the-fly streaming approaches (e.g., 3DGStream, OD-NeRF) [S3, 7582-on-the-fly-dynamic-nerf-training.md]. These methods aim to balance rendering quality, training speed, and storage efficiency for real-time applications in VR/AR/XR [S3].

## Sources
[S1] Dynamic Tomographic Reconstruction of Deforming Volumes, https://doi.org/10.3390/ma11081395, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S3] 3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52733.2024.01954, fetched 2026-11-01
