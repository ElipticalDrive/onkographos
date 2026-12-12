# Model Architecture and Encoding

Also called: Compact NeRF Architecture & Ray Casting, Mildenhall et al. (2021) NeRF, NeRF Model Architecture and Encoding, Wang et al. (2021) NeRF

## Overview
This article defines the canonical neural radiance field (NeRF) architecture and encoding scheme introduced by Mildenhall et al. [S1]. It solves the problem of mapping low-dimensional spatial and directional coordinates to high-dimensional radiance properties (density and view-dependent color) using a coordinate-based Multi-Layer Perceptron (MLP) [18457]. What sets this baseline apart from its siblings is its use of hierarchical positional encoding to overcome spectral bias, combined with a dual-branch MLP structure that separates density prediction from view-dependent color prediction [18457, 18459].

## Shared principles
The canonical architecture consists of two primary components: a hierarchical positional encoding function that maps low-dimensional inputs to a high-dimensional feature space, and a dual-branch Multi-Layer Perceptron (MLP) that predicts radiance field properties [18457, 18459].

### Positional Encoding
The input coordinates $\mathbf{x} \in \mathbb{R}^3$ (position) and $\mathbf{d} \in \mathbb{R}^3$ (view direction) are mapped to higher dimensions using a deterministic hierarchical positional encoding function $\gamma(\cdot)$ [18459]. The core mathematical operation for a scalar component $p$ of the input is:
$$
\gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^L \pi p), \cos(2^L \pi p))
$$
where $L$ is the maximum frequency [S1]. This encoding allows the MLP to approximate high-frequency functions, addressing the spectral bias of deep learning models which naturally prefer low-frequency functions [18459].

### Ray Parameterization
Rays are parameterized in world space as $r(\lambda) = o_{world} + \lambda d_{world}$ [S1]. Camera-space direction is computed as $d_{cam} = (\frac{i - c_x}{f_x}, \frac{j - c_y}{f_y}, 1)$, where $(i, j)$ is the pixel coordinate, $(f_x, f_y)$ is the focal length, and $(c_x, c_y)$ is the principal point [S1]. The world-space direction is $d_{world} = R d_{cam}$, and the world-space origin is $o_{world} = t$ (camera translation) [S1]. Position samples are taken as $x = o_{world} + \lambda_k d_{world}$ for $k=1,...,N$ [S1]. The direction is normalized: $d = \frac{d_{world}}{\|d_{world}\|}$ [S1].

### MLP Layout
The MLP is split into three functional branches [S1]:
1.  **Density Branch:** Takes the positional encoding of the sample point (63 features for $L_x=10$) and predicts volume density $\sigma$. The architecture is: FC 63→192+ReLU, FC 192→192+ReLU, FC 192→192+ReLU, FC 192→192+ReLU, FC 192→1 ($\sigma$) [S1].
2.  **Feature Branch:** Takes the output of the density branch (192 features) and projects it to a 128-dimensional latent feature vector [S1].
3.  **Color Branch:** Takes the view direction encoding (27 features for $L_d=4$) and concatenates it with the 128-dimensional latent feature from the Feature Branch (total 155 features) [S1]. It predicts RGB color via: FC 155→64+ReLU, FC 64→3 (RGB) [S1].

### Hyperparameters
*   **Sampling:** $N_{samples} = 128$ stratified samples per ray [S1].
*   **Sampling Range:** Near/far planes $[0, 1]$ in normalized device coordinates (NDC) [S1].
*   **Positional Encoding Frequencies:** $L_x = 10$ (max frequency for position, yields 63 features), $L_d = 4$ (max frequency for direction, yields 27 features) [S1].

## Subtopics

### [SUDS](14964-suds.md)
SUDS is a 4D neural radiance field representation designed for large-scale dynamic urban scenes, scaling to tens of thousands of objects across hundreds of kilometers and millions of frames. It solves the problem of reconstructing dynamic environments from multiple unaligned video sources without requiring expensive 3D annotations (e.g., bounding boxes or segmentation masks) by factorizing the scene into static, dynamic, and far-field components using multi-resolution hash tables. Unlike sibling methods that rely on per-object NeRFs or supervised labels, SUDS uses unlabeled RGB, sparse LiDAR, and self-supervised descriptors.

### [Rip-NeRF](15532-rip-nerf.md)
Rip-NeRF is a radiance field method that renders high-fidelity anti-aliased images by combining cone casting with an anisotropic 3D Gaussian representation encoded via Platonic Solids and Ripmaps. It differs from standard NeRF by replacing discrete point sampling with area-sampling of conical frustums, and from Zip-NeRF by using a compact Ripmap-Encoded Platonic Solid projection instead of a multi-sampling mechanism, resulting in significantly faster training and smaller model size.

### [UE4-NeRF](15539-ue4-nerf.md)
UE4-NeRF is a neural rendering system designed for the real-time interactive rendering of large-scale 3D scenes by partitioning environments into sub-NeRFs represented by textured polygonal meshes. Unlike standard NeRFs that render volumetrically per-pixel, UE4-NeRF integrates a neural shader into the Unreal Engine 4 (UE4) rasterization pipeline, leveraging Level of Detail (LOD) hierarchies to achieve real-time frame rates at 4K resolution. It distinguishes itself from prior real-time methods like Mobile-NeRF and Mega-NeRF by using regular octahedra for mesh initialization to handle large-scale scenes.

### [Multi-view Aggregation with Skeletal Features](16433-multi-view-aggregation-with-skeletal-features.md)
This method integrates discrete skeletal geometry with continuous radiance field optimization by aggregating time-augmented skeletal features and pixel-aligned image features across multiple camera views. It differs from standard NeRF by explicitly modeling temporal skeletal dynamics and using a Transformer-based cross-attention mechanism to fuse geometric and photometric cues.

### [Residual-NeRF](18113-residual-nerf.md)
Residual-NeRF is a method for improving depth perception and training speed for transparent objects in mostly static scenes by leveraging a static scene prior. It solves the problem of inaccurate depth estimation for transparent objects, where standard volume rendering fails due to multiple surfaces radiating light along a ray, leading to holes or hallucinated surfaces in depth maps. It sets itself apart from sibling methods like [SUDS](14964-suds.md) or [Rip-NeRF](15532-rip-nerf.md) by explicitly decoupling the scene into a pre-trained background NeRF and a residual NeRF, blended via a Mixnet.

### [MZEN (Multi-zoom Enhanced NeRF)](18116-mzen-multi-zoom-enhanced-nerf.md)
MZEN is a 3-D reconstruction framework designed for industrial imaging systems (e.g., optical microscopes, digital inspection cameras, SEMs) where camera poses are unknown and images are captured at significantly different optical magnifications. It solves the problem of geometric inconsistency across zoom levels by explicitly modeling optical zoom as a learnable intrinsic parameter and using cross-zoom pose registration to align non-overlapping views. Unlike alternatives such as Mip-NeRF, Zip-NeRF, or CamP, which require high-resolution image pyramids or external pose initialization, MZEN integrates zoom into the standard NeRF architecture.

### [UV Volumes](18151-uv-volumes.md)
UV Volumes is a real-time, editable free-view rendering framework for human performance that decouples smooth 3D geometry and UV coordinate estimation from high-frequency appearance details. Unlike standard NeRFs that encode all appearance in a 3D volume or MLP, UV Volumes uses a 3D feature volume (the "UV Volume") to predict density and UV texture coordinates, while storing detailed appearance in a 2D Neural Texture Stack (NTS). This separation allows for real-time rendering speeds (30 FPS at 960×540) and enables applications such as retexturing and pose-dependent appearance editing.

### [Switch-NeRF](18158-switch-nerf.md)
Switch-NeRF++ is a large-scale Neural Radiance Field (NeRF) method that scales to massive scenes (e.g., >6.5 km²) by learning a heterogeneous decomposition of the 3D space and representing it with a Mixture of Experts (MoE). Unlike its predecessor Switch-NeRF, which uses homogeneous MLP experts and an MLP gating network, Switch-NeRF++ employs a hash-based gating network and heterogeneous hash experts with varying resolution ranges to capture multi-scale scene details efficiently. It solves the problem of modeling heterogeneous large-scale scenes in an end-to-end trainable manner with limited memory.

### [Low-Light NeRF (LLNeRF)](18162-low-light-nerf-llnerf.md)
Low-Light NeRF (LLNeRF) is an unsupervised method that synthesizes normal-light novel views directly from low-light sRGB images by decomposing radiance field learning into view-dependent and view-independent components. Unlike HDR-NeRF which requires RAW data with exposure metadata, LLNeRF operates on camera-finished sRGB images without ground truth supervision. It addresses the failure of standard NeRF on low-light sRGB data, where the camera ISP process changes linearity and blends scene radiance with noise, resulting in low signal-to-noise ratio and color distortion.

### [Compression and Model Efficiency](18217-compression-and-model-efficiency.md)
This family reduces the memory footprint and computational cost of Neural Radiance Fields (NeRFs) by compressing MLP weight matrices or replacing the MLP entirely with compact tensor structures [15008, 18163, S1]. Unlike standard NeRFs that rely on dense fully connected layers [13550-model-architecture-and-encoding.md], these methods enforce low-rank approximations or sparse pruning to enable efficient storage and rendering [15008-ccnerf.md, 18163-low-rank-nerf-approximation-with-admm.md]. The primary distinction lies in the compression mechanism: some methods decompose weight matrices into tensors, while others prune connections [18217-compression-and-model-efficiency.md].

### [Dynamic and Articulated Scene Modeling](18219-dynamic-and-articulated-scene-modeling.md)
Dynamic and Articulated Scene Modeling extends static neural radiance fields to represent scenes that change over time or consist of moving parts [G]. It solves the problem of novel view synthesis for non-static environments, such as humans performing actions or objects undergoing rigid/semi-rigid transformations, which static NeRF cannot capture [G]. It sets itself apart from static methods by introducing temporal or pose-dependent conditioning, and from explicit mesh-based methods by maintaining the differentiable volumetric rendering pipeline without requiring explicit surface parameterization [G].

### [View-Dependent Appearance and Lighting](18221-view-dependent-appearance-and-lighting.md)
This method family modifies the standard NeRF color prediction pipeline to handle view-dependent appearance and lighting conditions [G]. While canonical NeRFs bake illumination into view-dependent color predictions, this family enables inverse rendering, relighting, and robust novel view synthesis by either removing the view direction from color prediction to prevent spurious correlations or explicitly modeling view-dependent effects (specularity, reflections) through architectural changes [G]. It differs from sibling methods like [UrbanIR](16200-urbanir.md) and [REF2-NeRF](18221-view-dependent-appearance-and-lighting.md) by their specific handling of the viewing direction vector $\mathbf{d}$.

### [Generative and GAN-Based Methods](18360-generative-and-gan-based-methods.md)
Generative and GAN-Based Methods synthesize novel 3D objects or scenes by training a Neural Radiance Field (NeRF) to be consistent with a pretrained 2D Generative Adversarial Network (GAN) or by directly optimizing a generative radiance field against a discriminator [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md), [Generative Occupancy Fields (GOF)](15773-generative-occupancy-fields-gof.md). Unlike standard NeRFs that reconstruct a specific static scene from input images, these methods generate new instances from a learned category distribution [Lifting 2D GAN to 3D Radiance Field](18126-lifting-2d-gan-to-3d-radiance-field.md).

### [Training Configuration and Optimization](18409-training-configuration-and-optimization.md)
This family defines the specific hyperparameters, loss functions, and optimization schedules required to train Neural Radiance Field (NeRF) models [G]. It addresses the problem of converging the dual-branch MLP to accurately represent scene geometry and appearance from sparse or unconstrained input views [G]. It differs from sibling methods by focusing on the configuration of the training loop (e.g., learning rates, sampling strategies, loss weights) rather than architectural modifications or encoding schemes [G].

### [Surface and SDF-Based Representations](18411-surface-and-sdf-based-representations.md)
Surface and SDF-based representations replace the standard volume density $\sigma$ of NeRF with a Signed Distance Function (SDF) or Unsigned Distance Function (UDF) to explicitly model scene geometry as a zero-level set. This approach enables high-fidelity surface reconstruction and mesh extraction, distinguishing itself from density-based methods that only implicitly represent geometry through opacity. By tying density to the distance field, these methods achieve sharper surface boundaries and allow for the disentanglement of geometry and appearance via separate networks.

### [MLP Network Architecture](18457-mlp-network-architecture.md)
This family defines the Multi-Layer Perceptron (MLP) architectures used to predict volume density and view-dependent color from a radiance field representation. It solves the problem of mapping low-dimensional spatial and directional inputs to high-dimensional radiance properties, serving as the core differentiable function in neural volume rendering. It differs from sibling methods primarily in its specific layer configurations, activation functions, and handling of positional encoding (e.g., integrated vs. standard, hash grids vs. hierarchical sine/cosine), as seen in [Mip-NeRF 360 MLP Architecture](18457-mlp-network-architecture.md) [18457].

### [Position Encoding and Embedding](18459-position-encoding-and-embedding.md)
Position Encoding and Embedding maps low-dimensional input coordinates to a high-dimensional feature space to help neural networks approximate high-frequency functions and recover scene details. It addresses the spectral bias of deep learning models, which naturally prefer low-frequency functions.

### [NeuRay](18646-neuray.md)
NeuRay is an image-based rendering method for novel view synthesis that represents a scene by occlusion probabilities defined on input rays, enabling efficient estimation of visibility from arbitrary 3D points to input views. It solves the problem of inconsistent image features from invisible views due to occlusions, which interferes with radiance field construction in generalization methods. Unlike NeRF, which learns a scene-specific network, NeuRay constructs a radiance field on-the-fly to generalize to unseen scenes, and unlike other generalization methods, it uses visibility to disambiguate features.

### [AReT (Anatomy-Regularized TensoRF)](18648-aret-anatomy-regularized-tensorf.md)
AReT is a patient-specific inverse solver that reconstructs 3D lung nodule volumes from only three orthogonal Digitally Reconstructed Radiographs (DRRs) using a Tensorial Radiance Field (TensoRF). It solves the sparse-view medical reconstruction problem where standard TensoRF fails due to a density-parameterization dead zone that suppresses gradients. Unlike generative-prior methods like MedNeRF, AReT is prior-free during training, relying instead on a corrected density initialization and anatomy-aware regularization ($\ell_1$ sparsity and Total Variation smoothing).

### [AutoRF](18649-autorf.md)
AutoRF is a method for learning 3D object radiance fields from a single RGB image observation without relying on prior geometry knowledge such as CAD models. It disentangles the object representation into separate shape and appearance components, conditioned on 3D bounding boxes and 2D occupancy masks derived from pre-trained detectors. Unlike multi-view methods like PixelNeRF, AutoRF operates in a single-view setting by using an encoder to generate latent codes and decoders to render views via volumetric integration. It outperforms its auto-decoder variant (AutoRF AutoDecoder) in generalization.

### [HALO](18659-halo.md)
HALO is a training configuration for Neural Radiance Fields (NeRF) that prevents overfitting in few-shot view synthesis by regularizing a high-frequency NeRF (Hi-NeRF) using a low-frequency NeRF (Lo-NeRF). It solves the problem of high-frequency positional encoding leading to poor interpolation and overfitting when training data is sparse. Unlike sibling methods such as [DietNeRF](18409-training-configuration-and-optimization.md) which require semantic supervision (e.g., CLIP), HALO relies solely on input-space frequency regularization, maintaining lighting consistency.

### [Neural LiDAR Fields](18679-neural-lidar-fields.md)
Neural LiDAR Fields (LiDAR4D) reconstructs LiDAR point clouds into an implicit continuous representation by modeling geometric depth, reflection intensity, and ray-drop probability, differing from standard NeRFs which optimize for photometric RGB loss. It distinguishes itself by combining coarse-resolution multi-planar features with high-resolution hash grids to handle large-scale dynamic driving scenarios efficiently.

### [NeRF Optimization via SDS](20275-nerf-optimization-via-sds.md)
This method optimizes the parameters of a Neural Radiance Field (NeRF) to match a user-provided text prompt by leveraging Score Distillation Sampling (SDS) gradients from a pretrained 2D diffusion model. It replaces the standard photometric reconstruction loss with a text-conditioned diffusion prior to enable text-to-3D generation. It distinguishes itself from mesh-based SDS methods by using a volumetric ray-marching renderer and incorporating view-dependent text conditioning based on camera azimuth angles.

### [NeX-MPI](20277-nex-mpi.md)
NeX-MPI is a novel view synthesis method that combines Multiplane Image (MPI) parameterization with an MLP scene representation to model view-dependent effects in real time. It solves the limitation of standard MPIs, which assume Lambertian surfaces and fail on non-Lambertian objects like glass or ceramics, by parameterizing pixel color as a linear combination of globally learned neural basis functions. Unlike NeRF, which requires expensive per-pixel network inference for every frame, NeX-MPI precomputes its representation into a cached 3D grid, allowing real-time rendering.

### [AS-NeRF](20280-as-nerf.md)
AS-NeRF is a 3D reconstruction method designed for high-accuracy recovery of objects with complex details (specifically toys) from single or few sparse viewpoints. It integrates multi-task learning feature extraction, adaptive scale adjustment with spectral sensing, and a conditional diffusion model to guide the NeRF optimization. Unlike methods that rely solely on feature extraction (e.g., Transformer-based NeRF) or sparse viewpoint fusion via distillation (e.g., SparseFusion), AS-NeRF explicitly models local geometric consistency and spectral details, using the diffusion model to stabilize training.

### [CoNeRF](20282-conerf.md)
CoNeRF (Controllable Neural Radiance Field) is a learning framework that extends Neural Radiance Fields to allow intuitive and interpretable user control over specific scene attributes (e.g., facial expressions) via few-shot supervision. It treats attributes as latent variables regressed by the network, enabling the synthesis of novel attribute combinations (e.g., closed eyes with a smiling mouth) that were not present in the training data. Unlike HyperNeRF, which learns an arbitrary attribute space that cannot be directly supervised or related to specific local attributes, CoNeRF prunes the attribute space to be semantically meaningful.

### [NARFD with Autoencoder for Appearance Variation](20290-narfd-with-autoencoder-for-appearance-variation.md)
This method extends the Neural Articulated Radiance Field (NARFD) framework by integrating a 2D CNN-based autoencoder to model shape and appearance variations across multiple articulated objects, specifically human bodies. It solves the problem of single-view reconstruction and appearance transfer by learning a disentangled latent representation from a single input RGB image. Unlike standard NeRF variants that optimize per-scene, this approach trains a single global model capable of reconstructing diverse individuals and poses from one view, allowing independent control of camera view and pose.

### [MTL-FeatureNet](20296-mtl-featurenet.md)
MTL-FeatureNet is a feature extraction network designed for multi-task learning that improves the accuracy and relevance of features extracted from a single 2D input view. It addresses the challenge of adapting a single feature representation to multiple distinct tasks by integrating task dynamic attention modulation and a dynamic adapter layer. The method dynamically modulates positional encodings and attention mechanisms based on computed task relevance scores.

### [Adaptive-Scale and Spectral-Aware NeRF](20309-adaptive-scale-and-spectral-aware-nerf.md)
Adaptive-Scale and Spectral-Aware NeRF is a NeRF variant that integrates an adaptive scale function to modulate sample point contributions and a spectral decoder to handle multispectral information, including infrared and ultraviolet bands, for improved color fidelity. It distinguishes itself from standard NeRF by explicitly modeling spectral variations and dynamically adjusting density contributions based on local feature context, rather than relying solely on fixed positional encoding and standard RGB MLPs.

### [Panoptic and Semantic Scene Representations](20495-panoptic-and-semantic-scene-representations.md)
Panoptic and Semantic Scene Representations extend the standard NeRF framework to predict semantic class distributions and instance identifiers alongside density and color, enabling higher-level scene understanding and object-centric manipulation. Unlike standard radiance fields that only encode geometry and appearance, these methods decompose the scene into individual objects or predict part-level semantics, enabling tasks such as novel view synthesis with semantic masks and category-level generalization.

### [Satellite and Remote Sensing NeRFs](20496-satellite-and-remote-sensing-nerfs.md)
Not given in the sources.

### [NeO 360](20971-neo-360.md)
NeO 360 is a generalizable neural field method for few-shot novel view synthesis of unbounded 360-degree outdoor scenes. It solves the problem of rendering novel viewpoints from only one or a few source images without optimizing a per-scene latent code or using inference-time GAN inversion, enabling zero-shot generalization. It distinguishes itself from siblings like [PixelNeRF](18457-mlp-network-architecture.md) by combining a global image-conditional tri-planar representation with local residual features and separate foreground/background rendering MLPs, rather than relying solely on feature averaging.

### [SCADE](20972-scade.md)
SCADE is a NeRF reconstruction approach that regularizes optimization with multimodal depth estimates from an ambiguity-aware prior, resolving ambiguities via a space carving loss that fuses estimates across views to achieve globally consistent 3D reconstruction. Unlike Dense Depth Prior (DDP) which uses a unimodal Gaussian prior and 2D supervision on moments, SCADE uses a multimodal prior and 3D supervision on the full distribution.

### [PBR-NeRF](21721-pbr-nerf.md)
PBR-NeRF is an inverse rendering model that jointly estimates scene geometry, materials, and illumination by extending the NeILF/NeILF++ neural fields framework with two novel physics-based priors: Conservation of Energy and NDF-weighted Specular Losses. Unlike standard NeRF variants or NeILF++ which use a Lambertian prior that assumes perfectly rough, non-metallic materials and suppresses the specular lobe, PBR-NeRF uses physics-based losses that enhance physical validity without sacrificing expressiveness. It achieves state-of-the-art material estimation (albedo, metallicness, roughness).

### [Static Semantic Human NeRF](21733-static-semantic-human-nerf.md)
Static Semantic Human NeRF (H-NeRF) is a neural rendering method that co-learns a volumetric radiance field for free-viewpoint rendering and a signed distance function (SDF) for 3D geometric reconstruction of a static human subject. It solves the problem of poor generalization and ambiguous opacity fields in sparse-view human NeRFs by leveraging an implicit parametric human model (imGHUM) as a geometric prior. Unlike standard NeRF which relies solely on photometric consistency, H-NeRF enforces semantic and geometric constraints via coupling losses that align the SDF with the parametric model.

### [Attention-Based Volumetric Rendering](21739-attention-based-volumetric-rendering.md)
Attention-Based Volumetric Rendering (implemented as ABLE-NeRF) replaces the physics-based volumetric rendering equation with a self-attention mechanism to handle view-dependent effects, glossy surfaces, and translucent objects. Unlike standard NeRF which assigns weights based on density $\sigma$ and interval $\delta$, this method uses Transformer attention to determine point importance, allowing it to capture indirect lighting and specular effects that standard NeRF renders as murky. It differs from sibling methods like Ref-NeRF by not assuming precise physical meanings for the attention weights.

### [Deferred NeRF](21757-deferred-nerf.md)
Deferred NeRF is a radiance field optimization method that decouples view-independent diffuse geometry and color from view-dependent specular effects to enable real-time rendering via voxel grid baking. Unlike standard NeRF which encodes all view-dependent effects directly in the MLP output, Deferred NeRF separates the rendering equation into an accumulated diffuse component and a residual specular component predicted by a secondary network, allowing the diffuse properties to be stored in a dense 3D grid.

### [Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems](21804-neural-surface-reconstruction-and-rendering-for-lidar-visual.md)
M2Mapping is a method that combines LiDAR-derived occupancy maps with neural radiance fields (NeRF) and signed distance fields (SDF) to reconstruct geometry and render appearance. It distinguishes itself by using visible-aware occupancy to classify unknown spaces and spatial-varying scale for adaptive sharpness, enabling generalized training for LiDAR-visual systems.

### [CRAYM](22860-craym.md)
CRAYM is a method for 3D neural field optimization that jointly optimizes camera poses and an implicit field to handle noisy camera poses. It constructs a 3D feature volume $V$ and optimizes it by matching rays across different images. It differs from standard NeRF by explicitly parameterizing camera transformation matrices as optimization variables and using a Key Rays Enrichment (KRE) module to stabilize training against pose noise.

### [ColNeRF](23138-colnerf.md)
ColNeRF is a generalizable sparse-input neural radiance field method that achieves accurate 3D modeling with color and geometric consistency without auxiliary supervision. It differs from sibling methods like PixelNeRF by using Collaborative Cross-View Volume Integration (CCVI) to implicitly determine spatial locations and correct occluded regions, rather than directly averaging pixel features which introduces negative biases. Unlike methods relying on external depth or semantic cues (e.g., DS-NeRF), ColNeRF employs self-supervised ray regularization to enforce multi-view consistency.

### [VolSDF Model Architecture](23580-volsdf-model-architecture.md)
VolSDF is a volume rendering framework for implicit neural surfaces that represents volume density as a transformed version of the signed distance function (SDF) to the learned surface geometry, allowing disentanglement of geometry (density) and radiance field. It differs from mask-dependent methods like IDR by using the volume rendering integral, which avoids extraneous surface parts and does not require object masks.

### [Hierarchical and Sparse Grid Representations](23610-hierarchical-and-sparse-grid-representations.md)
Hierarchical and Sparse Grid Representations replace or augment coordinate-based MLPs with discretized 3D structures (voxels, octrees, or planes) to store scene features. This family decouples spatial storage from decoding, enabling efficient querying and explicit scene manipulation [G]. It is primarily used to handle large-scale scenes such as street-view data, buildings, and entire cities, distinguishing itself from coordinate-only MLPs by providing explicit spatial structures that can be sparsified or adapted to resolution [G].

### [LiveScene](23710-livescene.md)
LiveScene is a scene-level language-embedded interactive radiance field that efficiently reconstructs and controls multiple objects in complex physical scenes by decomposing the interactive scene into local deformable fields and using interaction-aware language embedding. It solves the challenge of inaccurate interactive motion recovery and language grounding in scenes with topology changes, where static fields fail. Unlike methods that jointly model spatial coordinates and all interaction variables, LiveScene compresses high-dimensional interaction spaces into low-dimensional embeddings.

### [NeuTex](23768-neutex.md)
NeuTex is a neural scene representation that explicitly disentangles scene geometry from appearance by representing geometry as a continuous 3D volume and appearance as a continuous 2D texture map in an automatically discovered UV space. Unlike standard NeRF, which uses a single MLP to regress both density and radiance in 3D, NeuTex uses three separate MLPs for geometry, texture mapping, and texture, enabling disentangled modeling and texture editing. It achieves this by introducing a 3D-to-2D texture mapping network constrained by an inverse mapping network and a cycle consistency loss.

### [FLex (Flow-optimized Local Hexplanes)](24228-flex-flow-optimized-local-hexplanes.md)
FLex is a NeRF-based architecture for 4D reconstruction in highly dynamic endoscopic scenes that operates without prior camera pose information. It implicitly separates the scene into multiple overlapping 4D neural radiance fields (NeRFs) and employs a progressive optimization scheme for joint reconstruction and camera pose estimation from scratch. Unlike unified scene representations, FLex uses local models to represent boundlessly large scenes both temporally and spatially without prohibitive memory growth, while maintaining high feature grid resolution. It distinguishes itself by using HexPlane representations optimized by optical flow.

### NeRF-Liif
A baseline method that super-resolves LR images using a pretrained LIIF (Local Implicit Image Function) model, which requires LR-HR pairs for training and introduces external data priors [S2]. On synthetic Blender dataset, LIIF may produce false predictions due to domain mismatch with its external training set [S2]. On real-world LLFF dataset, LIIF tends to be oversmooth and may predict false color or geometry [S2]. Performance metrics: Blender ×2 (100x100): PSNR 27.07, SSIM 0.919, LPIPS 0.067; Blender ×4 (100x100): PSNR 25.36, SSIM 0.885, LPIPS 0.125; Blender ×2 (200x200): PSNR 28.81, SSIM 0.934, LPIPS 0.058; Blender ×4 (200x200): PSNR 27.34, SSIM 0.912, LPIPS 0.096; LLFF ×2: PSNR 26.81, SSIM 0.823, LPIPS 0.145; LLFF ×4: PSNR 24.76, SSIM 0.723, LPIPS 0.292 [S2].

### SGC Optimization Framework
Uses a loss function $L = L_{rgb1} + \gamma_{sh} L_{rgb2} + \gamma_{sm} L_{normalSM} + \gamma_{bi} L_{bilateral}$, where $L_{rgb1}$ is standard rendering loss, $L_{rgb2}$ is physical shading loss [S3]. Optimizer: Adam. Initial learning rate: $5 \times 10^{-4}$ [S3]. Batch size: 1024 sampled rays [S3]. Samples per ray: 128 sampled 3D points [S3]. Unlike standard NeRF which may blur boundaries, this method addresses limitations in elevation and structural recovery by ensuring smoothness in flat areas and sharpness at building edges [S3].

### ViiNeuS Hybrid Architecture
MLP Size: Both $F^h_\Theta$ and $F^c_\Theta$ use 2 layers with 64 hidden units [S4]. Positional Encoding: Hash encoding is used for positions, with default parameters from InstantNGP [S4]. Directional Encoding: Spherical harmonics are used to encode viewing directions [S4]. First MLP ($F^h_\Theta$): Input is positional embedding $emb_x(x)$. Output is tuple $(\sigma, f(x), h)$, where $\sigma$ is density, $f(x)$ is SDF value, and $h$ is a latent vector [S4]. Second MLP ($F^c_\Theta$): Inputs are directional embedding $emb_d(d)$, latent vector $h$ from $F^h_\Theta$, and normal vector $-\vec{n}$ derived from SDF gradient. Output is color $c$ [S4].

### Generalized PlenOctree Fusion
A method to boost NeRF rendering by modifying the MLP outputs to Spherical Harmonic (SH) coefficients z and density σ, cached in PlenOctree leaves. It uses a generalized neural rendering network Ψ to infer implicit volumes without per-scene training [S5]. A generalized neural rendering network Ψ takes images of adjacent views of a target view as inputs and infers an implicit volume with regard to the target view [S5]. Directly query colors and densities of sample points corresponding to leaves in PlenOctree from this volume without per-scene training [S5]. The colors and densities predicted by Ψ are specific to the target view direction. To obtain a view-independent PlenOctree, multiple target views must be sampled and fused [S5].

### Neural Field Classifier (NFC)
A framework that formulates neural field methods as classification tasks rather than regression tasks by encoding continuous regression targets into high-dimensional discrete encodings and optimizing a classification loss [S6, unofficial]. Encode the continuous color target value y into an 8-bit binary vector using BinaryEncod(y) [S6, unofficial]. Modify the final layer of the MLP to output 24 logits (3 channels × 8 bits) representing predicted probabilities ŷ for each bit [S6, unofficial]. λ: Weight for the classification loss term. Typical range is [0.1, 100] [S6, unofficial]. ϵ: Constant for numerical stability to prevent gradient explosion. Default value is 0.001 [S6, unofficial]. Predicted probability Ĉ may exceed 1 due to volume rendering, causing gradient explosion in BCE loss. This is handled by clamping Ĉ to 1 - ϵ [S6, unofficial]. If ground truth C is not in (0, 1), the gradient of the clamped BCE loss vanishes. This is handled by adding an MSE loss term to ensure updates [S6, unofficial]. NFC uses classification loss (BCE) while NFR uses regression loss (MSE). NFC outperforms NFR with nearly free extra computational cost [S6, unofficial]. NFC uses binary encoding (8 bits per channel) instead of naive one-hot encoding (256 classes per channel) to reduce memory/computation and preserve ordinal information [S6, unofficial].

### RT-NeRF
A neural radiance field variant designed to effectively model a rigidly transformed object part [S7]. Converts a global 3D location into a local coordinate system using an explicit transformation [S7]. Uses the local 3D location to estimate density (implementation details referenced in main paper Eqs. 9 and 10) [S7]. Takes the 6D vector $se(3)$ representation $\xi$ of transformation $l$ as a network input to estimate RGB color $c$ [S7]. Transformation representation: 6D vector $\xi$ from $se(3)$ group representing rigid transformation $l$ [S7]. Differs from RP-NeRF by using explicit local coordinate transformation for density estimation instead of feeding global 3D location and $\xi$ directly to the network [S7]. Differs from RT-NeRF w/o $\xi$ by including the transformation $\xi$ as a network input for color estimation [S7]. Evaluated on a synthetic dataset of a rigidly transforming bulldozer rendered in Blender [S7].

### Hierarchical Volume Sampling with Coarse-Fine Feature Propagation
A strategy to retain ray representation from the coarse network by reusing the coarse ray token as the input fine ray token, avoiding the quadratic cost of scaling up to N_c + N_f samples in every transformer layer of the fine network [S8]. Use N_c stratified samples for the coarse network [S8]. Generate N_f = N_c samples for the fine network by sampling from the attention weights of the output coarse ray token at state R^C_L (after L layers attending to all coarse volume embeddings) [S8]. N_c: Number of coarse samples. Typical value: 96 [S8]. N_f: Number of fine samples. Typical value: 96 [S8]. Unlike mip-NeRF which discards coarse sample information entirely and uses only N_f samples for final computation, ABLE-NeRF retains coarse information to inform the fine network [S8].

### Nerflet Representation
A scene representation using N local 'nerflets', where each nerflet i has: 1) 9 pose parameters defining an influence function gi, 2) a tiny MLP fi generating density and radiance, 3) a single semantic logit vector si, and 4) an instance ID Insi [S9]. Influence function gi(x) = η exp(-1/(2τ) (x - µi)^T Σi^-1 (x - µi)), where µi is the center, Σi is a 6-DOF covariance matrix determined by 3 Euler angles and 3 radii (reciprocal of variance), η=5 is a scaling hyper-parameter, and τ is a scheduled temperature hyper-parameter reduced after each epoch [S9]. Pose parameters: 9 values per nerflet consisting of a 3D center µi, 3 axis-aligned radii, and 3 rotation angles [S9]. η: Scaling hyper-parameter for the influence function, set to 5 for all experiments [S9]. τ: Scheduled temperature hyper-parameter controlling falloff hardness, reduced after each training epoch to minimize overlap [S9]. Uses a single semantic logit vector si per nerflet instead of an MLP to encode semantics, reducing MLP capacity burden and providing inductive bias for 3D spatial consistency [S9].

### Adaptive Scale NeRF
An improvement on standard NeRF designed to increase accuracy and efficiency of 3D reconstruction by dynamically adjusting rendering accuracy according to scene complexity and detail requirements [S10]. Combine with adaptive scale function to adaptively adjust the contribution of each sample point in the NeRF rendering process [S10]. Adaptive scaling function: $S(FA(G,x(t)),G) = sigmoid(\beta \cdot D_{complex}(CT(FA(G,x(t)),G)))$, where $x(t)$ is 3D location, $FA$ is estimation function for local features, $G$ is global feature, $CT$ is co-feature merging function, $D_{complex}$ is deep neural network for complexity analysis, and $\beta$ is learnable scaling factor [S10]. $\beta$: A learnable scaling factor that regulates the sensitivity of the scale-adaptive function, balancing detail preservation and computational efficiency [S10]. $D_{complex}$: A deep neural network used to analyze integrated local and global features, whose output determines the degree of scale tuning [S10].

### Pixel-Aligned Avatars
Leverages local conditioning in a volume rendering framework where features are aggregated over multiple views, and a MLP produces color and density fields [S11, unofficial]. Leverage local conditioning in a volume rendering framework [S11, unofficial]. Aggregate features over multiple views [S11, unofficial]. Use a MLP to produce color and density fields that are rendered as in NeRF [S11, unofficial].

### NeRF Baseline with DINO
Extend NeRF with an extra head to predict view-independent DINO feature in parallel with density [S12].

### MI-NeRF Multiplicative Interaction Module
A module that learns multiplicative interactions between facial expression vectors and identity codes to disentangle identity and expression information [S13, unofficial]. $M(\mathbf{e}, \mathbf{i}) = \mathbf{C} [(\mathbf{U}_1 \mathbf{e}) * (\mathbf{U}_2 \mathbf{i})] + \mathbf{W}_2 \mathbf{e} + \mathbf{W}_3 \mathbf{i}$, where $*$ is the Hadamard (element-wise) product, $\mathbf{e} \in \mathbb{R}^d$ is the expression vector, $\mathbf{i} \in \mathbb{R}^d$ is the identity vector, $\mathbf{U}_1 \in \mathbb{R}^{k \times d}$, $\mathbf{U}_2 \in \mathbb{R}^{k \times d}$, $\mathbf{C} \in \mathbb{R}^{d \times k}$, $\mathbf{W}_2 \in \mathbb{R}^{d \times d}$, $\mathbf{W}_3 \in \mathbb{R}^{d \times d}$ are learnable parameters, $d=79$, and $k=8$ [S13, unofficial]. k: The rank of the low-rank matrices U1 and U2. Typical value: 8 [S13, unofficial]. d: The dimension of the expression and identity vectors. Typical value: 79 [S13, unofficial]. Module M uses Hadamard product of projected vectors, whereas variant A7 uses a 3D tensor $W \in \mathbb{R}^{d \times d \times d}$ requiring $d^3$ parameters compared to M's $d^2$ [S13, unofficial].

### Orientation Loss Regularizer
A regularizer to encourage normal vectors of the density field to face toward the camera when visible, preventing geometry from appearing to face backwards [S14, unofficial]. $L_{orient} = \sum_i \text{stop grad}(w_i) \max(0, n_i \cdot v)^2$ [S14, unofficial]. v is the direction of the ray (viewing direction) [S14, unofficial]. A stop-gradient is placed on the rendering weights w_i to prevent unintended local minima where the generated object shrinks or disappears [S14, unofficial].

### Feed-forward NeRF
An architecture presented by Yu et al. that conditions NeRF on image inputs using a fully convolutional method to learn a scene prior [S15]. Performs feed-forward view synthesis from a small number of viewpoints, even as few as one [S15].

### Tera-NeRF
A radiance field representation introduced by Kulhanek and Sattler that adjusts to 3D geometry priors given as a sparse point cloud [S15].

### Light Field Networks
Enhances rendering speeds by training the MLP itself [S16, unofficial].

### Hierarchical Encoding-Based Neural Representation
A two-stage neural representation designed to stylize sparse-view 3D scenes by disentangling content semantics and style textures. It avoids high-frequency artifacts common in few-shot NeRFs by first optimizing a low-frequency coarse geometry field, then using its intermediate features to guide a high-frequency fine stylization field [S17]. Stage 2 (Fine): Model the scene with multi-resolution dense feature grids. Use the intermediate implicit features e_c from the coarse stage as additional input to an MLP decoder, which generates high-quality stylized appearance from the feature grids [S17]. Input: A few input images of a 3D scene and a reference image defining the target artistic style [S17]. Output: Arbitrary novel views of the scene with multi-view consistency and the target style [S17]. Unlike fine-tuning-based methods (e.g., FreeNeRF+ARF) that optimize a pre-trained photo-realistic radiance field, this method directly optimizes the hierarchical representation from sparse inputs, yielding more reasonable content identity and better style detail [S17].

## Background
The canonical NeRF architecture was introduced by Mildenhall et al. in 2020 [S1]. It established the standard for neural volume rendering by demonstrating that a simple MLP with positional encoding could synthesize photorealistic novel views from a sparse set of input images. The method has become the foundational baseline for subsequent research in neural radiance fields, with most variants building upon or modifying this specific architecture and encoding scheme [18457].

## Sources
[S1] MZEN: Multi-zoom Enhanced NeRF for 3-D Reconstruction with Unknown Camera Poses, https://link.springer.com/article/10.1007/s10994-026-07114-x, fetched 2026-10-26
[S2] NeRF-SR: High-Quality Neural Radiance Fields using Supersampling, https://arxiv.org/abs/2112.01759v3, fetched 2026-10-26
[S3] Shading and Geometric Constraint Neural Radiance Field for DSM Reconstruction from Multi-View Satellite Images, https://doi.org/10.3390/rs18071091, fetched 2026-11-05
[S4] ViiNeuS: Volumetric Initialization for Implicit Neural Surface reconstruction of urban scenes with limited image overlap, https://hal.science/hal-05104965v1, fetched 2026-10-26
[S5] Fourier PlenOctrees for Dynamic Radiance Field Rendering in Real-time, https://doi.org/10.1109/cvpr52688.2022.01316, fetched 2026-10-26
[S6] Neural Field Classifiers via Target Encoding and Classification Loss, https://doi.org/10.48550/arxiv.2403.01058, fetched 2026-10-26 (unofficial)
[S7] Neural Articulated Radiance Field, https://doi.org/10.1109/iccv48922.2021.00571, fetched 2026-10-26
[S8] ABLE-NeRF: Attention-Based Rendering with Learnable Embeddings for Neural Radiance Field, https://doi.org/10.1109/cvpr52729.2023.01589, fetched 2026-10-26
[S9] Nerflets: Local Radiance Fields for Efficient Structure-Aware 3D Scene Representation from 2D Supervision, https://doi.org/10.1109/cvpr52729.2023.00800, fetched 2026-10-26
[S10] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26
[S11] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S12] AssetField: Assets Mining and Reconfiguration in Ground Feature Plane Representation, https://doi.org/10.1109/iccv51070.2023.00301, fetched 2026-10-29
[S13] MI-NeRF: Learning a Single Face NeRF from Multiple Identities, https://arxiv.org/abs/2403.19920v2, fetched 2026-10-26 (unofficial)
[S14] DreamFusion: Text-to-3D using 2D Diffusion, https://doi.org/10.48550/arxiv.2209.14988, fetched 2026-10-27 (unofficial)
[S15] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
[S16] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
[S17] Stylizing Sparse-View 3D Scenes with Hierarchical Neural Representation, https://doi.org/10.48550/arXiv.2404.05236, fetched 2026-10-29
