# Relightable Gaussian Codec Avatars

Also called: GHG, GoHA, GoHA / GHG, Relightable Gaussian head methods using FLAME rig

## Overview
Relightable Gaussian Codec Avatars (GHG/GoHA) creates photorealistic, relightable 3D head avatars from monocular video by coupling 3D Gaussians to the FLAME parametric head model [S1, unofficial]. It extends [Gaussian Avatar Reconstruction](1575-gaussian-avatar-reconstruction.md) by introducing a relightable appearance model, allowing rendering under diverse lighting conditions [S2, unofficial]. Unlike sibling methods such as [GaussianShader](1470-gaussianshader.md) or [SplattingAvatar](1477-gaussian-avatars.md), GHG specifically leverages the FLAME rig for head-driven, riggable deformation and explicit relighting capabilities [S1, unofficial].

## How it works
**Inputs:**
- Monocular video of a talking head [S1, unofficial].
- FLAME head model parameters (pose, expression, shape) [S1, unofficial].

**Outputs:**
- A set of 3D Gaussians with position, covariance, opacity, and spherical harmonic coefficients for appearance [G].
- A relightable BRDF model or appearance representation that separates geometry from lighting [S1, unofficial].

**Data Structures:**
- **Gaussian:** Position $\mathbf{p}$, rotation matrix $\mathbf{R}$, scale vector $\mathbf{s}$, opacity $\alpha$, spherical harmonics coefficients $\mathbf{c}$, and deformation offsets [G].
- **FLAME Model:** Provides mesh vertices and topology [G].

**Steps:**
1. **Capture and Fit:** Capture ~30 seconds of multi-angle video. Use MICA or DECA to fit the FLAME model to the video frames, obtaining initial pose and expression parameters [S1, unofficial].
2. **Initialization:** Initialize one 3D Gaussian per triangle of the FLAME mesh in tangent space [S1, unofficial].
3. **Geometry Training:** Train the 3D Gaussian Splatting (3DGS) representation with pose-conditioned offsets and an expression-conditioned network to reconstruct the head geometry and appearance under the captured lighting [S1, unofficial].
4. **Relighting Model:** Freeze the geometry and train a relightable BRDF or appearance model [S1, unofficial].
5. **Compression:** Compress the final model to $\le 30$ MB for efficient storage and transmission [S1, unofficial].

**Formulas:**
- The appearance of a Gaussian is typically modeled using spherical harmonics (SH) for view-dependent effects [G]. For relighting, the BRDF $f_r$ is integrated with the environment map $L_e$ [G].
- $C = \int_{\Omega} f_r(\omega_i, \omega_o) L_e(\omega_i) (\mathbf{n} \cdot \omega_i) d\omega_i$ [G].
- The deformation of a Gaussian is conditioned on the FLAME pose and expression parameters [S1, unofficial].

**Parameters:**
- Training duration: Not given in the sources.
- Compression target: $\le 30$ MB [S1, unofficial].

**Edge Cases:**
- Sparse views may lead to local minima in optimization [S2, unofficial].
- Monocular input limits the accuracy of depth estimation, requiring strong priors from the FLAME model [S1, unofficial].

## Subtopics

### [iVR-GS Relighting via Gaussian Primitives](7018-ivr-gs-relighting-via-gaussian-primitives.md)
iVR-GS is a relighting method for volume visualization (VolVis) scenes that leverages editable 3D Gaussian primitives to decouple geometry from lighting effects. Unlike linear interpolation (LERP) of rendered images, which fails to produce faithful relighting results, iVR-GS models the underlying geometry information to ensure accurate shading transitions. It is chosen when flexible exploration and real-time editing of lighting direction are required without access to the original volume data.

## Operating characteristics
- **Time Complexity:** Training time is not explicitly given, but involves optimizing 3DGS parameters and a relightable BRDF [S1, unofficial].
- **Memory Complexity:** Target compression is $\le 30$ MB [S1, unofficial].
- **Performance:** Supports real-time rendering and editing of lighting direction [S1, unofficial]. Hardware, resolution, and scene metrics are not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** High photorealism, relightable, compact size [S1, unofficial].
- **Limitations:** Relies on FLAME model accuracy; monocular input may limit geometric fidelity compared to multi-view setups [S1, unofficial].
- **When to use:** Head-driven, riggable avatar creation with novel lighting from monocular video [S1, unofficial].
- **When not to use:** Multi-view setups or non-head subjects where FLAME priors are invalid [S1, unofficial].

## Background
Relightable Gaussian Codec Avatars was introduced to support more diverse lighting conditions for 3D avatars [S2, unofficial]. It builds on the Gaussian Avatar Reconstruction framework and uses the FLAME rig for head-driven, riggable deformation [S1, unofficial].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
