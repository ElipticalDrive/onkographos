# Dynamic and Articulated Scene Modeling

Also called: Dynamic NeRF, Articulated NeRF, Dynamic Radiance Fields

## Overview
Dynamic and Articulated Scene Modeling extends static neural radiance fields to represent scenes that change over time or consist of moving parts. It solves the problem of novel view synthesis for non-static environments, such as humans performing actions or objects undergoing rigid/semi-rigid transformations, which static NeRF cannot capture. It sets itself apart from static methods by introducing temporal or pose-dependent conditioning, and from explicit mesh-based methods by maintaining the differentiable volumetric rendering pipeline without requiring explicit surface parameterization [S1, S3, unofficial].

## Shared principles
The canonical architecture consists of two primary components: a hierarchical positional encoding function that maps low-dimensional inputs to a high-dimensional feature space, and a dual-branch Multi-Layer Perceptron (MLP) that predicts radiance field properties [18457, 18459].

### Positional Encoding
The input coordinates $\mathbf{x} \in \mathbb{R}^3$ (position) and $\mathbf{d} \in \mathbb{R}^3$ (view direction) are mapped to higher dimensions using a deterministic hierarchical positional encoding function $\gamma(\cdot)$ [18459]. The core mathematical operation for a scalar component $p$ of the input vector is defined by the sine and cosine basis functions:

$$ \gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p)) $$

where $L$ is the number of frequency bands [G]. For a $D$-dimensional vector $\mathbf{v} = (v_1, \dots, v_D)$, the encoded vector is the concatenation of the encoded components:

$$ \gamma(\mathbf{v}) = (\gamma(v_1), \dots, \gamma(v_D)) $$

This results in an output dimension of $2DL$ [G]. In the canonical implementation, the maximum frequency for position is $L_x = 10$, yielding $3 \times (2^{10+1}-1) = 63$ features, and for direction is $L_d = 4$, yielding $3 \times (2^{4+1}-1) = 27$ features [S1, unofficial].

### Dual-Branch MLP
The network predicts density $\sigma$ and color $\mathbf{c}$ using a shared feature representation [18457]. The architecture is divided into three logical parts:

1.  **Density Branch:** Takes the encoded position features $\gamma(\mathbf{x})$ as input. It consists of a series of fully connected (FC) layers with ReLU activations. The canonical layout is:
    *   FC: 63 $\to$ 192 + ReLU
    *   FC: 192 $\to$ 192 + ReLU
    *   FC: 192 $\to$ 192 + ReLU
    *   FC: 192 $\to$ 192 + ReLU
    *   FC: 192 $\to$ 1 (output $\sigma$) [S1, unofficial].
    The output of the fourth layer (192-dimensional) serves as the bottleneck feature vector $\mathbf{f}$.

2.  **View Feature Branch:** Takes the bottleneck feature vector $\mathbf{f}$ and projects it to a lower-dimensional view feature vector $\mathbf{v}_{view}$:
    *   FC: 192 $\to$ 128 [S1, unofficial].

3.  **Color Branch:** Takes the view feature vector $\mathbf{v}_{view}$ and the encoded direction features $\gamma(\mathbf{d})$. It concatenates them ($128 + 27 = 155$ dimensions) and passes them through:
    *   FC: 155 $\to$ 64 + ReLU
    *   FC: 64 $\to$ 3 (output RGB color $\mathbf{c}$) [S1, unofficial].

The final output of the network is the concatenation of the color and density: $[\mathbf{c}, \sigma]$ [S1, unofficial].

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
MI-NeRF is a dynamic neural radiance field method that learns a single unified implicit representation for multiple human identities from monocular videos of arbitrary length. It solves the scalability problem of training separate NeRFs for each subject by decoupling identity-specific geometry from time-varying expression and appearance. Unlike sibling methods that require multi-view setups or static scenes, MI-NeRF operates on wild, monocular footage and reduces total training time by up to 90% compared to standard single-identity NeRFs. It builds on [Dynamic and Articulated Scene Modeling](18219-dynamic-and-articulated-scene-modeling.md) by using explicit head pose transformation to a canonical space and conditioning the radiance field on learned identity and latent codes.

### Neural Human Performer
#### definition
- [S1, unofficial] A feed-forward method for synthesizing novel-view videos of arbitrary human performers from sparse multi-view camera inputs (3-4 views) by learning generalizable neural radiance fields using a parametric 3D body model (SMPL) and transformer-based aggregation of spatio-temporal features.
#### step
- [S1, unofficial] Input: Sparse multi-view videos $I_{c,1:T}$ for cameras $c=1..C$, with intrinsics $K_c$ and extrinsics $[R|t]_c$. Assume 3D SMPL body model fit is given for each frame. Goal: Synthesize novel view video $\tilde{I}_{q,1:T}$ for query viewpoint $q$ defined by $\tilde{K}_q, [\tilde{R}|\tilde{t}]_q$.
- [S1, unofficial] Sample M memory frames from the input videos to augment each queried timestep t. Construct time-augmented skeletal features $\tilde{s}$ by leveraging SMPL.
- [S1, unofficial] Construct frame-level skeletal features $s_{c,t} \in \mathbb{R}^{L \times d}$ by sampling pixel-aligned image features at the 2D projected locations of SMPL vertices on image $I_{c,t}$. L is the number of SMPL vertices, d is the feature dimension.

### HOSNeRF
#### definition
- [S2] A novel 360° free-view rendering method capable of reconstructing dynamic human-object-scene neural radiation fields from a single monocular video.
#### step
- [S2] Estimates complex object motion during human-object interaction by introducing new object skeletons into the traditional human skeletal hierarchy.
- [S2] Introduces two learnable object state embeddings for the case of interacting with different objects at different times.

### number
- [S2] Significantly outperforms existing techniques on two challenging datasets, with a 40% to 50% improvement on the LPIPS metric.

### MonoNeRF
#### definition
- [S2] A method for learning generic dynamic radiation fields from monocular video.
#### step
- [S2] Learns both point features and scene streams through video feature extraction, implicit velocity fields, and stream-based feature aggregation modules.

### usage
- [S2] Supports new applications such as scene editing, unseen frame synthesis, and fast new scene adaptation.

### Implicit Time-varying NeRF
#### definition
- [S3, unofficial] Models deformations implicitly by conditioning the NeRF on a representation of the deformation state (e.g., a time input).
#### step
- [S3, unofficial] Condition the volume on a vector that represents the deformed state.

### parameter
- [S3, unofficial] Conditioning input: Time input (potentially positionally encoded) or an auto-decoded latent code per time step.

### NeRF with Deformation MLP
#### definition
- [S4, unofficial] A method that uses a deformation MLP to model non-rigid scenes. It has no reliance on pre-computed scene information apart from camera parameters.

### comparison
- [S4, unofficial] NR-NeRF generates slightly less sharp outputs compared to Nerfies.

### NeRF with Ray Bending for Non-Rigid Deformation
#### definition
- [S5, unofficial] A method that achieves scene deformation by using ray bending, allowing for complex rendering effects like bullet-time (time slice/freeze effect) without explicit supervision for rigidity network learning.
#### step
- [S5, unofficial] Input consists of multiple images $\{\tilde{c}_t\}_{t=0}^{T-1}$ from a non-rigid scene with extrinsics $R_t$ and intrinsics $K_t$.
- [S5, unofficial] A single canonical neural radiance volume is searched/found, which is deformed via ray bending to render colors.
- [S5, unofficial] Appearance and geometry information of the static canonical volume (represented by $\sigma$) is weighted and parameterized with weights $\alpha$.
- [S5, unofficial] Deformation modeling: Collect information from straight rays sent from the camera and define a deformation $\phi$ that presents the ray bending deformation processing.
- [S5, unofficial] Add MLP design $\phi$ on the ray bending with weight $\alpha$ as input parameters.
- [S5, unofficial] Handle mapping processing on the static canonical volume $\sigma$, gaining form from a designed auto-decoded latent code $I_t$.

### pitfall
- [S5, unofficial] Weakness: Takes a whole NeRF rendering network for a unit or independent object or scene rendering.

### Factored-NeRF
#### definition
- [S6] A method that computes static and dynamic fields independently to enable separate rendering, object trajectory mapping, and non-rigid movement adaptation.
#### step
- [S6] Leverage annotations from keyframes and propagate them to adjacent frames to deduce scene flows, map object trajectories, and determine rigidities.
- [S6] Perform comprehensive end-to-end optimization to modify object placements, trajectories, and adapt to non-rigid movements.

### Video-NeRF
#### step
- [S7, unofficial] Leverage monocular video depth estimation to constrain time-varying geometry within a globally consistent representation.
- [S7, unofficial] Model scene dynamics by encoding time information into the MLP, concatenating temporal data with spatial coordinates and view direction.
- [S7, unofficial] Aggregate frame-wise 2.5D representations and propagate scene contents across time using a static scene loss.

## Background
Dynamic NeRF methods emerged shortly after the original NeRF paper, initially focusing on implicit time-conditioning [S3, unofficial]. Early approaches like Nerfies and D-NeRF used deformation fields to map deformed space to a canonical space [S3, S4, unofficial]. Subsequent research expanded to articulated humans (A-NeRF, MoCo-NeRF) and complex dynamic scenes (Neural Scene Graphs, DynaVol) [S1, unofficial][S2][S1, unofficial]. The field has seen significant growth in 2022 and 2023, with a focus on monocular inputs, generalizable models, and efficient training [S5, unofficial].

## Sources
[S1] Neural Human Performer: Learning Generalizable Radiance Fields for Human Performance Rendering, https://doi.org/10.48550/arxiv.2109.07448, fetched 2026-10-30 (unofficial)
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S4] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S5] Dynamic NeRF: A Review, https://doi.org/10.48550/arXiv.2405.08609, fetched 2026-10-27 (unofficial)
[S6] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
[S7] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
