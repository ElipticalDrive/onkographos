# Dynamic and Articulated Scene Modeling
## Overview
Dynamic and Articulated Scene Modeling extends static neural radiance fields to represent scenes that change over time or consist of moving parts [G]. It solves the problem of novel view synthesis for non-static environments, such as humans performing actions or objects undergoing rigid/semi-rigid transformations, which static NeRF cannot capture [G]. It sets itself apart from static methods by introducing temporal or pose-dependent conditioning [S3, unofficial].

## Shared principles
Builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

## Subtopics

### [MoCo-NeRF](16197-moco-nerf.md)
MoCo-NeRF is a framework for free-viewpoint rendering of dynamic human subjects from monocular videos that models non-rigid motions (e.g., cloth dynamics) as radiance residual fields rather than spatial offsets. It decomposes the representation into a rigid branch learning a canonical T-pose radiance field via rigid skeletal transformations and a non-rigid branch optimizing pose-driven radiance residuals. Unlike offset-based strategies that suffer from high computational complexity and misaligned learning objectives, MoCo-NeRF reduces prediction range to the radiance space and establishes direct supervision from ground-truth pixel colors.

### [Neural Scene Graphs](17706-neural-scene-graphs.md)
Neural Scene Graphs (NSG) is a method for novel view synthesis from monocular videos that decomposes a dynamic scene containing multiple independent rigidly moving objects into a learned hierarchical scene graph. Unlike methods that encode the entire scene into a single static network, NSG decouples object transformations and scene representations, allowing for the rendering of unseen object arrangements and facilitating background-foreground decomposition. It is specifically designed for ego-vehicle views where objects move rigidly and independently.

### [A-NeRF](18108-a-nerf.md)
A-NeRF is a method for learning actor-specific volumetric neural body models from monocular footage in a self-supervised manner. It solves the problem of reconstructing 3D human shape, appearance, and pose from unlabelled video by combining a dynamic NeRF volume with explicit controllability of an articulated human skeleton embedding. Unlike sibling methods that rely on explicit surface models (like SMPL) or require multi-view calibration, A-NeRF uses implicit conditioning relative to a skeleton to overcome ill-posed inverse operations, enabling novel view synthesis and motion retargeting from single videos.

### [Pixel-aligned Volumetric Avatars (PVA)](18139-pixel-aligned-volumetric-avatars-pva.md)
Pixel-aligned Volumetric Avatars (PVA) estimates a volumetric 3D avatar from a small number of input images of a human head, enabling view synthesis for unseen identities and expressions. It differs from global latent code approaches (like SRNs) and explicit mesh-based methods by using local, pixel-aligned features extracted directly from input images to condition a radiance field, thereby preserving high-frequency details and arbitrary topology without requiring 3D supervision.

### [SelfNeRF](18160-selfnerf.md)
SelfNeRF is a novel view synthesis method for human performance that trains from scratch using monocular self-rotating video inputs, achieving high-fidelity results in approximately twenty minutes. It distinguishes itself from sibling methods like [MoCo-NeRF](16197-moco-nerf.md) and [A-NeRF](18108-a-nerf.md) by eliminating the need for multi-view inputs or explicit deformation fields (canonical space mapping). Instead, it employs a surface-relative hash encoding to aggregate inter-frame information directly from a single camera view, enabling rapid convergence.

### [CLA-NeRF](20285-cla-nerf.md)
CLA-NeRF is a differentiable radiance field representation designed for category-level articulated objects that explicitly models part and joint attributes, disentangling camera pose, part pose, part segmentation, and joint attributes to allow independent control during rendering. Unlike standard NeRF formulations which model camera poses but ignore object articulation, CLA-NeRF enables view synthesis, part segmentation, and articulated pose estimation for unseen 3D object instances using only RGB images and part segmentation labels, without requiring CAD models or depth data. It distinguishes itself from sibling methods like NARF by inferring joint attributes from the predicted segmentation field rather than assuming known joint attributes (e.g., bone length) at test time.

### [Object-Centric Voxelization for Dynamic Scenes](20318-object-centric-voxelization-for-dynamic-scenes.md)
DynaVol is an unsupervised 3D dynamic scene decomposition method that unifies geometric structures and object-centric learning within a differentiable volume rendering framework. It solves the multi-view mismatch inherent in 2D object segmentation by ensuring 3D consistency, enabling novel view synthesis, and allowing direct scene editing. Unlike 2D decomposition methods such as SAVi, DynaVol infers a probability distribution over objects at individual spatial locations via object-centric voxelization, facilitating fine-grained separation of object-centric information in 3D space without geometric priors.

### [MI-NeRF](21740-mi-nerf.md)
MI-NeRF is a dynamic neural radiance field method that learns a single unified implicit representation for multiple human identities from monocular videos of arbitrary length. It solves the scalability problem of training separate NeRFs for each subject by decoupling identity-specific geometry from time-varying expression and appearance. Unlike sibling methods that require multi-view setups or static scenes, MI-NeRF operates on wild, monocular footage and reduces total training time by up to 90% compared to standard single-identity NeRFs. It builds on [Dynamic and Articulated Scene Modeling](13550-model-architecture-and-encoding.md) by using explicit head pose transformation to a canonical space and conditioning the radiance field on learned identity and latent codes.

### Neural Human Performer
[S1, unofficial] A feed-forward method for synthesizing novel-view videos of arbitrary human performers from sparse multi-view camera inputs (3-4 views) by learning generalizable neural radiance fields using a parametric 3D body model (SMPL) and transformer-based aggregation of spatio-temporal features. It takes sparse multi-view videos with known intrinsics and extrinsics, assumes a 3D SMPL body model fit is given for each frame, and aims to synthesize a novel view video for a query viewpoint. It samples memory frames to augment each queried timestep, constructs time-augmented skeletal features leveraging SMPL, and constructs frame-level skeletal features by sampling pixel-aligned image features at the 2D projected locations of SMPL vertices.

### HOSNeRF
[S2] A novel 360° free-view rendering method capable of reconstructing dynamic human-object-scene neural radiation fields from a single monocular video. It estimates complex object motion during human-object interaction by introducing new object skeletons into the traditional human skeletal hierarchy and introduces two learnable object state embeddings for interacting with different objects at different times. It significantly outperforms existing techniques on two challenging datasets, with a 40% to 50% improvement on the LPIPS metric.

### MonoNeRF
[S2] A method for learning generic dynamic radiation fields from monocular video. It learns both point features and scene streams through video feature extraction, implicit velocity fields, and stream-based feature aggregation modules. It supports new applications such as scene editing, unseen frame synthesis, and fast new scene adaptation.

### Implicit Time-varying NeRF
[S3, unofficial] Models deformations implicitly by conditioning the NeRF on a representation of the deformation state (e.g., a time input). It conditions the volume on a vector that represents the deformed state, with conditioning inputs being a time input (potentially positionally encoded) or an auto-decoded latent code per time step.

### NeRF with Deformation MLP
[S4, unofficial] A method that uses a deformation MLP to model non-rigid scenes. It has no reliance on pre-computed scene information apart from camera parameters. NR-NeRF generates slightly less sharp outputs compared to Nerfies.

### NeRF with Ray Bending for Non-Rigid Deformation
[S5, unofficial] A method that achieves scene deformation by using ray bending, allowing for complex rendering effects like bullet-time (time slice/freeze effect) without explicit supervision for rigidity network learning. Input consists of multiple images from a non-rigid scene with extrinsics and intrinsics. A single canonical neural radiance volume is searched and deformed via ray bending to render colors. Appearance and geometry information of the static canonical volume is weighted and parameterized with weights. Deformation modeling collects information from straight rays sent from the camera and defines a deformation that presents the ray bending processing. An MLP design is added on the ray bending with weight as input parameters. It handles mapping processing on the static canonical volume, gaining form from a designed auto-decoded latent code. A weakness is that it takes a whole NeRF rendering network for a unit or independent object or scene rendering.

### Factored-NeRF
[S6] A method that computes static and dynamic fields independently to enable separate rendering, object trajectory mapping, and non-rigid movement adaptation. It leverages annotations from keyframes and propagates them to adjacent frames to deduce scene flows, map object trajectories, and determine rigidities. It performs comprehensive end-to-end optimization to modify object placements, trajectories, and adapt to non-rigid movements.

### Video-NeRF
[S7, unofficial] Leverages monocular video depth estimation to constrain time-varying geometry within a globally consistent representation. It models scene dynamics by encoding time information into the MLP, concatenating temporal data with spatial coordinates and view direction. It aggregates frame-wise 2.5D representations and propagates scene contents across time using a static scene loss.

## Background
Dynamic NeRF methods emerged shortly after the original NeRF paper, initially focusing on implicit time-conditioning [S3, unofficial]. Early approaches like Nerfies and D-NeRF used deformation fields to map deformed space to a canonical space [S3, S4, unofficial]. Subsequent research expanded to articulated humans and complex dynamic scenes, with methods like Neural Human Performer leveraging parametric body models for generalizable rendering [S1, unofficial]. While the number of Dynamic NeRF papers reduced in 2022 compared to 2021, the field saw growth in 2023, with research focusing on ray bending for non-rigid deformation and complex rendering effects [S5, unofficial].

## Sources
[S1] Neural Human Performer: Learning Generalizable Radiance Fields for Human Performance Rendering, https://doi.org/10.48550/arxiv.2109.07448, fetched 2026-10-30 (unofficial)
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S4] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S5] Dynamic NeRF: A Review, https://doi.org/10.48550/arXiv.2405.08609, fetched 2026-10-27 (unofficial)
[S6] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S7] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
