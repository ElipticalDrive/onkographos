# Deformable and Dynamic Fields
## Overview
Deformable and Dynamic Fields extend static radiance field optimization to handle non-rigid motion and temporal changes in scenes [G]. They solve the problem of reconstructing time-varying geometry (e.g., hair, smoke, tissue) from multi-view or monocular video without explicit mesh tracking [G]. What sets this family apart from static methods like [Neural Radiance Fields](4972-neural-radiance-fields.md) is the explicit modeling of deformation or temporal variation, typically via a learned warp field or time-conditioned latent codes, distinguishing them from fluid-specific physics models like [Fluid Motion Reconstruction Framework](10672-fluid-motion-reconstruction-framework.md) or static generalizations like [NeRF++](6198-nerf.md) [G].

## Shared principles
The family generally maps observed space-time coordinates $(\mathbf{x}, t)$ to a static canonical or template space where standard volume rendering is applied [G]. Specific implementations differ across children: [Neural Volumes](912-neural-volumes.md) uses explicit voxel grids and learned warp fields, [EndoNeRF](5540-endonerf.md) uses MLP-based displacement fields, and [Fluid Motion Reconstruction Framework](10672-fluid-motion-reconstruction-framework.md) uses physics-based velocity fields [G]. Not given in the sources.

## Subtopics

### [Neural Volumes](912-neural-volumes.md)
Neural Volumes (NV) uses an explicit 3D voxel grid for the template volume and a learned 3D warp grid for deformation [G]. It is chosen when explicit volumetric interpretability and viewpoint generalization are prioritized over the flexibility of implicit MLPs [G]. It differs from implicit methods by using a fixed-function differentiable ray-marching operator over a voxel tensor [G].

### [EndoNeRF](5540-endonerf.md)
EndoNeRF reconstructs deformable surgical scenes using a canonical radiance field and a time-dependent displacement field, optimized with stereo depth-cueing [G]. It is chosen for endoscopic video where stereo cues are available [G]. It explicitly models temporal deformation through a displacement field rather than a static volume, differing from fluid methods by leveraging endoscopic stereo cues [G].

### [Fluid Motion Reconstruction Framework](10672-fluid-motion-reconstruction-framework.md)
This framework reconstructs temporally coherent fluid density fields from monocular video by combining differentiable rendering with physics-based coupled estimation [G]. It is chosen when physical plausibility of fluid flow is critical [G]. It differs from general deformable fields by explicitly modeling fluid dynamics and velocity to maintain temporal coherence [G].

### Binary Feature Encoding for Dynamic Scenes
An adaptation of the binary feature encoding technique applied to time-aware voxel features to enable highly compact reconstruction of dynamic scenes without conventional dense feature encoding [S1].
*   **Step:** 1. Initialize TiNeuVox base model with time-aware voxel features [S1]. 2. Replace conventional feature encoding with binary feature encoding on the voxel grid [S1]. 3. Train the model on dynamic scene datasets (D-NeRF, HyperNeRF) [S1]. 4. Evaluate storage size and reconstruction metrics [S1].
*   **Metrics:** TiNeuVox-S on D-NeRF (synthetic): Size reduced from 7.63 MB to 0.59 MB; PSNR drops from 31.03 to 28.68; SSIM drops from 0.957 to 0.938 [S1]. TiNeuVox-B on D-NeRF (synthetic): Size reduced from 47.51 MB to 3.88 MB; PSNR drops from 33.02 to 31.23; SSIM drops from 0.972 to 0.961 [S1]. TiNeuVox-B on HyperNeRF (real): Size reduced from 47.85 MB to 3.90 MB; PSNR drops from 24.20 to 23.87; MS-SSIM drops from 0.835 to 0.826 [S1]. Achieves 0.6 MB storage for the synthetic jumpingjacks dynamic scene [S1].

### Tool De-occlusion via Pre-computed Ray Screening
A technique to handle occlusions by surgical tools in endoscopic scenes [S2].
*   **Step:** 1. Generate binary tool masks for the left view of each frame [S2]. 2. Pre-compute all possible camera rays and check for intersections between these rays and the tool masks prior to training [S2]. 3. Exclude any rays that pass through the tool masks from the training set [S2].
*   **Comparison:** Differs from EndoNeRF by pre-computing rays and checking intersections prior to training, rather than bypassing rays per training iteration, which saves computational costs during optimization [S2].

### Stereo Correspondence Distillation
A technique to exploit stereo geometry by distilling stereo correspondence learned by Unimatch into the surgical scene optimization, using rendered depth as a constraint [S2].
*   **Step:** Optimize the scene representation such that the rendered depth converges to the estimated stereo depth obtained from Unimatch [S2].

## Background
The concept of dynamic radiance fields originated with [Neural Volumes](912-neural-volumes.md) [G]. [EndoNeRF](5540-endonerf.md) adapted these principles for medical endoscopy [G]. More recent developments include [Fluid Motion Reconstruction Framework](10672-fluid-motion-reconstruction-framework.md) for physics-based fluid coherence [G]. Source [S1] introduces binary feature encoding for dynamic scenes to reduce storage size. Source [S2] focuses on efficient EndoNeRF reconstruction for surgical simulation, detailing tool de-occlusion and stereo correspondence distillation.

## Sources
[S1] Binary Radiance Fields, https://doi.org/10.52202/075280-2438, fetched 2026-10-26
[S2] Efficient EndoNeRF reconstruction and its application for data-driven surgical simulation., https://doi.org/10.1007/s11548-024-03114-1, fetched 2026-10-26
