# Human and Avatar Modeling


## Overview
This family addresses the reconstruction and novel-view synthesis of dynamic human subjects, solving the limitation of standard NeRF which assumes static scenes [G]. It sets itself apart from siblings like [Specific Model Architectures](8585-specific-model-architectures.md) by explicitly incorporating parametric body models (e.g., SMPL) or latent codes to handle articulation and deformation, rather than treating the human as a static volume [G].

## Shared principles
All methods in this family build on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) by introducing a deformation mechanism that maps observation-space coordinates to a canonical space where the radiance field is defined [G]. This allows the network to learn a static representation of the human geometry and appearance, which is then warped to match the observed pose [G].

**Canonical Space Mapping:**
For a human avatar, the input to the radiance field is not the raw 3D position $\mathbf{x}$ in the camera frame, but a canonical position $\mathbf{x}'$ [G]. The mapping from observation space to canonical space is typically driven by a parametric model (like SMPL) or a learned deformation field [G].
$$
\mathbf{x}' = \mathcal{D}(\mathbf{x}, \theta)
$$
where $\theta$ represents pose parameters or latent codes [G].

**Pose-Conditioned Rendering:**
The neural network $F$ takes the canonical position $\mathbf{x}'$, the viewing direction $\mathbf{d}$, and potentially pose-dependent features as input to predict density $\sigma$ and color $\mathbf{c}$ [G].
$$
(\sigma, \mathbf{c}) = F(\mathbf{x}', \mathbf{d}, \theta)
$$
The rendering integral remains the same as in static NeRF, but samples are taken along rays in observation space, transformed to canonical space for querying, and then composited [G].

## Subtopics

### [NeRF with Per-Frame Latent Codes](12042-nerf-with-per-frame-latent-codes.md)
A method for dynamic human face modeling that uses a morphable model for expressions and per-frame latent codes [12042-nerf-with-per-frame-latent-codes.md]. It is distinguished from siblings like [Neural Body](12176-neural-body.md) by focusing on facial expressions via blendshapes rather than full-body articulation, and from [NeuMan](12480-neuman.md) by not explicitly modeling the body as a deformable volume in canonical space [12042-nerf-with-per-frame-latent-codes.md]. Choose this for monocular face video reconstruction where explicit body modeling is unnecessary or unavailable [12042-nerf-with-per-frame-latent-codes.md].

### [Neural Body](12176-neural-body.md)
A method for novel view synthesis of human performances from sparse multi-view videos using a vertex-based deformable body model (SMPL) to anchor latent codes [12176-neural-body.md]. It sets itself apart from [NeuMan](12480-neuman.md) by using SMPL vertex latents rather than a structured implicit body model with signed distance fields [12176-neural-body.md]. Choose this for sparse multi-view dynamic body capture [12176-neural-body.md].

### [NeuMan](12480-neuman.md)
A method that jointly optimizes a scene NeRF and a pose-driven human NeRF from a single video, explicitly modeling the human as a deformable volume in canonical space driven by SMPL parameters [12480-neuman.md]. It differs from siblings by enabling true novel-pose synthesis through explicit canonical space warping and error-correction networks, unlike per-frame latent codes or static templates [12480-neuman.md]. Choose this for single-video human-in-scene reconstruction with novel pose support [12480-neuman.md].

### Xu et al.
[S1] A method for creating relightable and animatable human avatars from sparse or monocular video [S1]. It models the avatar as MLPs that predict material properties (light visibility, albedo, roughness) and geometric properties (SDF and surface normal) in canonical space [S1]. It transforms canonical space properties into world space via a neural deformation field [S1]. It uses a hierarchical distance query algorithm blending world-space KNN and canonical SDF distances, enabling accurate pixel-surface intersection via sphere tracing and improving rendering under arbitrary poses [S1]. It extends distance field soft shadow (DFSS) computation to deformed SDFs, allowing efficient soft shadow rendering [S1].

### ARAH Pipeline
[S2] A model to create animatable clothed human avatars with detailed geometry that generalizes well to out-of-distribution poses, combining an articulated implicit surface representation (SDF) with volume rendering [S2]. Given a ray $(c, v)$ with camera center $c$ and ray direction $v$ in observation space, it applies a novel joint root-finding algorithm to simultaneously search for the intersection with the SDF iso-surface in observation space and the correspondence of the intersection point in canonical space [S2]. It trains all network modules end-to-end with a photometric loss in image space and regularization losses in canonical space [S2]. The model consists of three network modules defined in canonical space: (1) a forward linear blend skinning (LBS) network $LBS_{\boldsymbol{\theta}, \boldsymbol{\eta}}$, (2) a canonical SDF network $f_{\boldsymbol{\theta}_f}$, and (3) a canonical color network $f_{\boldsymbol{\theta}_c}$ [S2]. These networks do not condition on inputs in observation space [S2].

## Background
The application of NeRF to human avatars emerged shortly after the original NeRF paper [G]. Early works like [NeuMan](12480-neuman.md) and [Neural Body](12176-neural-body.md) addressed the static assumption by integrating parametric models like SMPL to handle articulation [G]. Subsequent research focused on improving generalization to unseen poses, handling sparse inputs, and incorporating detailed geometry via SDFs and latent codes [S1, S2]. Methods like [NeRF with Per-Frame Latent Codes](12042-nerf-with-per-frame-latent-codes.md) extended this to facial animation using blendshapes [G]. Xu et al. incorporates relighting and improves rendering under arbitrary poses [S1], while the ARAH Pipeline incorporates robust out-of-distribution pose generalization [S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
