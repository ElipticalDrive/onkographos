# Model Architecture and Encoding

Also called: Compact NeRF Architecture & Ray Casting, Mildenhall et al. (2021) NeRF, NeRF Model Architecture and Encoding, Wang et al. (2021) NeRF

## Overview
Model Architecture and Encoding defines the canonical neural network structure and input representation used to map 3D spatial coordinates and viewing directions to volume density and view-dependent radiance in Neural Radiance Fields (NeRF) [S1, 18457, 18459]. It solves the problem of representing continuous 3D scenes as differentiable functions, enabling novel view synthesis through volume rendering [G]. What sets the canonical architecture apart from its siblings is its strict dual-branch design: a view-independent density branch and a view-dependent color branch, connected by a bottleneck feature vector, which balances computational efficiency with the capacity to model complex view-dependent effects [18457].

## Shared principles
The canonical architecture consists of two primary components: a hierarchical positional encoding function that maps low-dimensional inputs to a high-dimensional feature space, and a dual-branch Multi-Layer Perceptron (MLP) that predicts radiance field properties [18457, 18459].

### Positional Encoding
The input coordinates $\mathbf{x} \in \mathbb{R}^3$ (position) and $\mathbf{d} \in \mathbb{R}^3$ (view direction) are mapped to higher dimensions using a deterministic hierarchical positional encoding function $\gamma(\cdot)$ [18459]. The core mathematical operation for a scalar component $p$ of the input vector is defined by the sine and cosine basis functions:

$$ \gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p)) $$

where $L$ is the number of frequency bands [G]. For a $D$-dimensional vector $\mathbf{v} = (v_1, \dots, v_D)$, the encoded vector is the concatenation of the encoded components:

$$ \gamma(\mathbf{v}) = (\gamma(v_1), \dots, \gamma(v_D)) $$

This results in an output dimension of $2DL$ [G]. In the canonical implementation, the maximum frequency for position is $L_x = 10$, yielding $3 \times (2^{10+1}-1) = 63$ features, and for direction is $L_d = 4$, yielding $3 \times (2^{4+1}-1) = 27$ features [S1].

### Dual-Branch MLP
The network predicts density $\sigma$ and color $\mathbf{c}$ using a shared feature representation [18457]. The architecture is divided into three logical parts:

1.  **Density Branch:** Takes the encoded position features $\gamma(\mathbf{x})$ as input. It consists of a series of fully connected (FC) layers with ReLU activations. The canonical layout is:
    *   FC: 63 $\to$ 192 + ReLU
    *   FC: 192 $\to$ 192 + ReLU
    *   FC: 192 $\to$ 192 + ReLU
    *   FC: 192 $\to$ 192 + ReLU
    *   FC: 192 $\to$ 1 (output $\sigma$) [S1].
    The output of the fourth layer (192-dimensional) serves as the bottleneck feature vector $\mathbf{f}$.

2.  **View Feature Branch:** Takes the bottleneck feature vector $\mathbf{f}$ and projects it to a lower-dimensional view feature vector $\mathbf{v}_{view}$:
    *   FC: 192 $\to$ 128 [S1].

3.  **Color Branch:** Takes the view feature vector $\mathbf{v}_{view}$ and the encoded direction features $\gamma(\mathbf{d})$. It concatenates them ($128 + 27 = 155$ dimensions) and passes them through:
    *   FC: 155 $\to$ 64 + ReLU
    *   FC: 64 $\to$ 3 (output RGB color $\mathbf{c}$) [S1].

The final output of the network is the concatenation of the color and density: $[\mathbf{c}, \sigma]$ [S1].

## Subtopics

### [SUDS](14964-suds.md)
SUDS is a 4D radiance field representation designed for large-scale, dynamic urban environments, enabling free-viewpoint rendering, semantic decomposition, and 3D scene flow estimation across hundreds of kilometers and thousands of videos. It distinguishes itself from sibling methods by factorizing the scene into three distinct hash-table-based branches (static, dynamic, and far-field) and utilizing unlabeled auxiliary signals (sparse LiDAR, optical flow, and DINO descriptors) for supervision, thereby avoiding the need for expensive 3D bounding box or panoptic segmentation annotations.

### [Rip-NeRF](15532-rip-nerf.md)
Rip-NeRF is a radiance field method that renders high-fidelity, anti-aliased images by combining cone casting with an explicit hybrid representation of anisotropic 3D Gaussians. It differs from standard NeRF by replacing discrete point sampling with area-sampling via Platonic Solid Projection and Ripmap Encoding, allowing it to efficiently model the spatial extent of pixels as conical frustums. This approach outperforms similar area-sampling methods like Zip-NeRF in training speed, model size, and rendering FPS, while maintaining competitive or superior reconstruction quality.

### [UE4-NeRF](15539-ue4-nerf.md)
UE4-NeRF is a neural rendering system designed for the real-time interactive rendering of large-scale 3D scenes, such as industrial parks and farmlands, by integrating Neural Radiance Fields (NeRF) with the Unreal Engine 4 (UE4) rasterization pipeline. Unlike standard NeRF implementations that rely on ray-marching or those limited to grid structures like Block-NeRF, UE4-NeRF partitions scenes into sub-NeRFs represented by textured polygonal meshes initialized from regular octahedra, enabling real-time performance at 4K resolution. It addresses the slow convergence of Mobile-NeRF on t

### [Multi-view Aggregation with Skeletal Features](16433-multi-view-aggregation-with-skeletal-features.md)
This method integrates discrete, time-augmented skeletal features with continuous 3D query points to resolve view-dependent ambiguities in human radiance field optimization. It differs from standard NeRF by explicitly leveraging the geometric prior of a parametric human model (SMPL) to guide feature aggregation, ensuring that the learned representation respects the underlying body topology rather than relying solely on volumetric density.

### [Residual-NeRF](18113-residual-nerf.md)
Residual-NeRF is a method for improving depth perception and training speed for transparent objects in mostly static scenes by leveraging a static scene prior. It solves the problem of inaccurate depth estimation for transparent objects, where standard volume rendering fails due to multiple surfaces radiating light along a ray. Unlike methods that require pre-defined spatial areas or fusion techniques (e.g., Block-NeRF, NeRFusion), Residual-NeRF uses a learned Mixnet to adaptively blend a pre-trained background NeRF and a residual NeRF at every point in space without spatial partitio

### [MZEN (Multi-zoom Enhanced NeRF)](18116-mzen-multi-zoom-enhanced-nerf.md)
MZEN is a framework for 3-D reconstruction from images with unknown camera poses that explicitly models optical zoom as a learnable intrinsic parameter and uses cross-zoom pose registration to align non-overlapping zoomed-in and zoomed-out views, enabling stable training across multiple zoom levels without high-resolution images or external pose initialization. Unlike Mip-NeRF, Zip-NeRF, and CamP which require large high-resolution images for image pyramids and rely on SfM-supplied poses, MZEN keeps every frame at native resolution and does not require external pose initialization. I

### [UV Volumes](18151-uv-volumes.md)
UV Volumes is a real-time rendering method for editable free-view human performance that decouples high-frequency appearance from 3D geometry. Unlike standard NeRFs that encode all appearance details in a 3D volume, UV Volumes encodes smooth density and UV coordinates in a 3D volume while storing detailed appearance in a 2D Neural Texture Stack (NTS). This separation enables real-time rendering (30 FPS at 960×540) and allows for retexturing and pose editing via the underlying SMPL model.

### [Switch-NeRF](18158-switch-nerf.md)
Switch-NeRF++ is a large-scale Neural Radiance Field (NeRF) method that employs a Heterogeneous Mixture of Hash Experts (HMoHE) to efficiently model complex, large-scale scenes. It extends Switch-NeRF by replacing the homogeneous MLP experts and gating network with a hash-based gating mechanism and heterogeneous hash experts with varying resolution ranges. This allows the method to learn a heterogeneous decomposition of the scene and allocate specialized representation capacities to different spatial partitions, achieving state-of-the-art accuracy and significantly faster training an

### [Low-Light NeRF (LLNeRF)](18162-low-light-nerf-llnerf.md)
Low-Light NeRF (LLNeRF) is an unsupervised method that synthesizes normal-light novel views directly from low-dynamic-range (LDR) sRGB images captured in low-light conditions. It solves the problem of training Neural Radiance Fields on camera-processed images where the Image Signal Processor (ISP) has introduced non-linearity, noise, and color distortion, which standard NeRF cannot handle. Unlike HDR-NeRF, which requires RAW data with exposure metadata, LLNeRF operates on standard sRGB inputs without ground-truth supervision. It sets itself apart by decomposing the radiance fiel

### [Compression and Model Efficiency](18217-compression-and-model-efficiency.md)
This family covers techniques that reduce the storage and computational requirements of neural radiance fields through weight decomposition and pruning [15008-ccnerf.md, 18163-low-rank-nerf-approximation-with-admm.md, S1]. Unlike sibling methods that modify the network architecture (e.g., [Switch-NeRF](18158-switch-nerf.md)) or use sparse voxel grids (e.g., [Hierarchical and Sparse Grid Representations](23610-hierarchical-and-sparse-grid-representations.md)), these approaches compress the learned MLP weights or the field representation directly [15008-ccnerf.md, 18163-low-rank-nerf-approximati

### [Dynamic and Articulated Scene Modeling](18219-dynamic-and-articulated-scene-modeling.md)
Dynamic and Articulated Scene Modeling extends static neural radiance fields to represent scenes where geometry and appearance change over time due to non-rigid deformation (e.g., cloth, facial expressions) or rigid articulation (e.g., skeletal motion) [G]. It solves the problem of novel view synthesis for moving subjects, which static NeRFs cannot handle [G]. Unlike static methods, these models introduce temporal or pose-dependent conditioning to the radiance field, mapping 3D coordinates and view directions to time-varying density and color [G]. Key distinctions among siblings include: [MoCo

### [View-Dependent Appearance and Lighting](18221-view-dependent-appearance-and-lighting.md)
This method covers architectural modifications to the NeRF color prediction branch to handle view-dependent effects, often by removing the view direction to prevent spurious correlations. It addresses the limitation of view-independent NeRFs that bake shading and shadows into observed color, resulting in non-relightable assets. It sets itself apart from standard NeRFs by explicitly decomposing radiance into view-independent material properties and view-dependent illumination components, whereas siblings like [UrbanIR](16200-urbanir.md) or [SAMURA

### [Generative and GAN-Based Methods](18360-generative-and-gan-based-methods.md)
Generative and GAN-Based Methods synthesize novel 3D scenes or objects by training a Neural Radiance Field (NeRF) or occupancy field to match the distribution of a pretrained 2D Generative Adversarial Network (GAN). Unlike inverse rendering methods that reconstruct a specific static scene from images, these methods generate new instances by sampling latent codes.

### [Training Configuration and Optimization](18409-training-configuration-and-optimization.md)
This family defines the hyperparameter configurations, optimization schedules, and loss formulations required to train Neural Radiance Field (NeRF) models. It addresses the problem of converging the implicit radiance field representation to match observed images by specifying optimizer settings, learning rate schedules, and specific loss weights for auxiliary tasks. It differs from sibling methods by focusing on the numerical stability and convergence criteria of the training loop rather than the architectural definition of the MLP or the sampling strategy itself.

### [Surface and SDF-Based Representations](18411-surface-and-sdf-based-representations.md)
Surface and SDF-based representations replace the standard volume density $\sigma$ of NeRF with a Signed Distance Function (SDF) $s(\mathbf{x})$ or Unsigned Distance Function (UDF) $f_u(\mathbf{x})$ to explicitly model scene geometry as a zero-level set. This approach enables high-fidelity surface extraction and disentanglement of geometry from appearance, distinguishing it from sibling methods that rely on volumetric integration of neural densities.

### [MLP Network Architecture](18457-mlp-network-architecture.md)
The MLP Network Architecture family defines the neural network components that map spatial coordinates and viewing directions to volume density and view-dependent radiance in neural radiance fields [G]. It solves the problem of representing continuous 3D scenes as differentiable functions, enabling novel view synthesis through volume rendering [G]. What sets the canonical architecture apart from its siblings is its strict dual-branch design: a view-independent density branch and a view-dependent color branch, connected by a bottleneck feature vector, which balances computational efficiency wit

### [Position Encoding and Embedding](18459-position-encoding-and-embedding.md)
Position Encoding and Embedding refers to the family of techniques that map low-dimensional input coordinates (such as 3D spatial positions $\mathbf{x}$ and view directions $\mathbf{d}$) into high-dimensional feature spaces to better recover scene details. The canonical implementation uses deterministic sine and cosine basis functions with geometrically increasing frequencies [G].

### [NeuRay](18646-neuray.md)
NeuRay is an occlusion-aware image-based rendering method that represents a scene by occlusion probabilities defined on input rays, enabling efficient estimation of visibility from arbitrary 3D points to input views. It solves the problem of inconsistent image features from invisible views due to occlusions, which interferes with radiance field construction in generalization methods. Unlike NeRF, which learns a scene-specific network, NeuRay constructs a radiance field on-the-fly to generalize to unseen scenes, and unlike other generalization methods, it uses visibility to distinguis

### [AReT (Anatomy-Regularized TensoRF)](18648-aret-anatomy-regularized-tensorf.md)
AReT is a patient-specific, inverse volume rendering framework that reconstructs 3D lung nodules from only three orthogonal Digitally Reconstructed Radiographs (DRRs). It solves the sparse-view medical reconstruction problem where standard TensoRF fails due to a density-parameterization dead zone that suppresses gradients. Unlike generative-prior methods like MedNeRF, AReT trains from scratch without population-level latent codes, using anatomy-aware regularization ($\ell_1$ + TV) to enforce physiologically plausible attenuation distributions.

### [AutoRF](18649-autorf.md)
AutoRF is a method for learning 3D object radiance fields from a single RGB image observation without relying on prior geometry knowledge such as CAD models. It disentangles the object representation into shape and appearance components using a normalized, object-centric encoding conditioned on 3D bounding boxes and 2D occupancy masks. Unlike multi-view methods like [PixelNeRF](15532-rip-nerf.md) which assume access to at least a second view, AutoRF operates in a single-view setting, leveraging panoptic segmentation to supervise the accumulated transmittance. It outperforms its

### [HALO](18659-halo.md)
HALO is a few-shot view synthesis method that prevents high-frequency NeRFs from overfitting by regularizing them with a low-frequency neural field. It solves the problem of poor generalization and floating artifacts when training on sparse views by leveraging the different interpolation and extrapolation properties of low- and high-frequency representations. Unlike semantic-supervision methods like DietNeRF, HALO requires no extra labels and maintains better lighting consistency.

### [Neural LiDAR Fields](18679-neural-lidar-fields.md)
Neural LiDAR Fields (LiDAR4D) reconstructs LiDAR point cloud scenes into an implicit continuous representation by redefining neural fields to model geometric depth, reflection intensity, and ray-drop probability, differing from standard NeRFs which rely on photometric loss for RGB images. It distinguishes itself by explicitly predicting ray-drop probability to handle missing data caused by sensor noise and surface properties, and by combining coarse multi-planar features with high-resolution hash grids to avoid hash collisions in large-scale dynamic driving scenarios.

### [NeRF Optimization via SDS](20275-nerf-optimization-via-sds.md)
This method optimizes the parameters of a Neural Radiance Field (NeRF) to generate 3D-consistent images that match a user-provided text prompt, leveraging Score Distillation Sampling (SDS) from a pretrained 2D diffusion model. Unlike standard NeRF training which minimizes pixel-wise reconstruction error against ground-truth images, this approach treats the NeRF as a differentiable renderer within an optimization loop driven by text-to-image diffusion priors. It distinguishes itself from mesh-based SDS methods by employing a volumetric ray-marching representati

### [NeX-MPI](20277-nex-mpi.md)
NeX-MPI is a novel view synthesis method that combines Multiplane Image (MPI) parameterization with an MLP scene representation to model view-dependent effects in real time. It solves the limitation of standard MPIs, which assume Lambertian surfaces and fail on non-Lambertian objects like glass or ceramics, by parameterizing pixel color as a linear combination of globally learned neural basis functions. Unlike NeRF, which requires expensive per-pixel network inference for rendering, NeX-MPI precomputes its representation into a cached MPI grid, enabling real-time rend

### [AS-NeRF](20280-as-nerf.md)
AS-NeRF is a 3D reconstruction method that improves accuracy and quality from single or few views by integrating multi-task learning feature extraction, adaptive scale adjustment with spectral sensing, and a conditional diffusion model. It addresses the limitations of existing methods that either focus solely on feature extraction (e.g., Transformer-based NeRF) or sparse viewpoint fusion (e.g., SparseFusion) by explicitly modeling local details and geometric consistency via adaptive scaling and spectral sensing, while using diffusion for consistency. Unlike [SparseFusion](14964-suds.

### [CoNeRF](20282-conerf.md)
CoNeRF (Controllable Neural Radiance Field) is a learning framework that extends Neural Radiance Fields to allow intuitive and interpretable user control over specific scene attributes (e.g., facial expressions) via few-shot supervision. It treats attributes as latent variables regressed by the network, enabling the synthesis of novel attribute combinations (e.g., closed eyes with a smiling mouth) that were not present in the training data. Unlike HyperNeRF, which learns an arbitrary attribute space that cannot be directly supervised or related to specific local attributes, CoNeRF pr

### [NARFD with Autoencoder for Appearance Variation](20290-narfd-with-autoencoder-for-appearance-variation.md)
This method extends the Neural Articulated Radiance Field (NARFD) by integrating a 2D CNN-based autoencoder to model shape and appearance variations across multiple articulated objects (specifically human bodies) from a single input image. It solves the problem of single-view reconstruction and appearance transfer by learning a disentangled latent representation. Unlike standard NeRF variants that model a single static scene, this approach allows for individual control of camera viewpoint, bone parameters, human pose, and color appearance via a disentangled latent code, enabling the gener

### [MTL-FeatureNet](20296-mtl-featurenet.md)
MTL-FeatureNet is a feature extraction network for multi-task learning that improves the accuracy and relevance of features extracted from a single 2D input view. It addresses the challenge of adapting a single feature representation to multiple distinct tasks by integrating task dynamic attention modulation and a dynamic adapter layer. Unlike standard NeRF encodings which map 3D coordinates to radiance field properties, MTL-FeatureNet operates on 2D image features to support downstream tasks, distinguishing it from sibling methods like [SUDS](14964-suds.md) or [Rip-NeRF](15532-rip-n

### [Adaptive-Scale and Spectral-Aware NeRF](20309-adaptive-scale-and-spectral-aware-nerf.md)
Adaptive-Scale and Spectral-Aware NeRF is a variant of Neural Radiance Fields that integrates an adaptive scale function to dynamically adjust sample point contributions and a spectral decoder to handle multispectral information, including infrared and ultraviolet wavelengths, for improved color fidelity and realism. It differs from standard NeRF by explicitly modeling spectral components $\varepsilon$ and using global features $G$ from MTL-FeatureNet to modulate the rendering process, addressing limitations in handling complex spectral data and lighting conditions.

### [Panoptic and Semantic Scene Representations](20495-panoptic-and-semantic-scene-representations.md)
Panoptic and Semantic Scene Representations extend standard radiance fields by predicting semantic labels and instance identifiers alongside density and color, enabling high-level scene understanding and object-level manipulation. Unlike standard NeRFs that only model geometry and appearance, these methods decompose the scene into semantic regions and discrete objects, allowing for semantic segmentation, instance tracking, and category-level generalization. They build on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) by appending additional output branche

### [Satellite and Remote Sensing NeRFs](20496-satellite-and-remote-sensing-nerfs.md)

### [NeO 360](20971-neo-360.md)
NeO 360 is a generalizable neural field method for few-shot novel view synthesis of unbounded 360-degree outdoor scenes. It solves the problem of rendering novel viewpoints from only one or a few source images without optimizing a per-scene latent code or using inference-time GAN inversion, enabling true zero-shot performance. Unlike [Parent](13550-model-architecture-and-encoding.md) which focuses on the canonical MLP architecture, NeO 360 introduces an image-conditional tri-planar representation combined with local residual features and separate foreground/background rendering MLPs

### [SCADE](20972-scade.md)
SCADE is a NeRF reconstruction approach that regularizes optimization with multimodal depth estimates from an ambiguity-aware prior, resolving ambiguities via a space carving loss that fuses estimates across views to achieve globally consistent 3D reconstruction. Unlike Dense Depth Prior (DDP) which uses a unimodal Gaussian prior and 2D supervision on moments, SCADE uses a multimodal prior and 3D supervision on the full distribution.

### [PBR-NeRF](21721-pbr-nerf.md)
PBR-NeRF is an inverse rendering model that jointly estimates scene geometry, materials, and illumination by extending the NeILF/NeILF++ neural fields framework. It solves the material-lighting ambiguity inherent in standard NeRF approaches by introducing two physics-based priors: Conservation of Energy and NDF-weighted Specular Losses. Unlike sibling methods that often bake highlights into diffuse albedo or assume Lambertian surfaces, PBR-NeRF explicitly models the Disney BRDF, ensuring physically valid material estimation without compromising novel view synthesis quality.

### [Static Semantic Human NeRF](21733-static-semantic-human-nerf.md)
Static Semantic Human NeRF (H-NeRF) co-learns a volumetric radiance field $F_\omega$ for free-viewpoint rendering and a signed distance function (SDF) $\hat{d}$ for 3D geometric reconstruction of a static human. It solves the problem of poor generalization and ambiguous opacity fields in standard NeRF under sparse camera views by leveraging an implicit parametric human model (imGHUM) as a geometric prior. Unlike generic NeRF variants, H-NeRF explicitly couples the radiance field's opacity with an SDF zero-isosurface, ensuring learned geometry aligns with the h

### [Attention-Based Volumetric Rendering](21739-attention-based-volumetric-rendering.md)
Attention-Based Volumetric Rendering (ABLE-NeRF) replaces the physics-based volumetric rendering (VR) equation with a self-attention mechanism to handle view-dependent effects, glossy surfaces, and translucent objects. It differs from standard NeRF variants like Ref-NeRF, which rely on normal prediction and regularization to exclude back-facing points, by using a transformer to model the rendering process directly without assuming precise physical meanings for interior points. Unlike other transformer-based methods (e.g., IBRNet, NeRF-in-detail) that use transformers for feature aggr

### [Deferred NeRF](21757-deferred-nerf.md)
Deferred NeRF is a radiance-field optimization method that decouples view-independent diffuse geometry and color from view-dependent specular effects to enable real-time rendering via voxel grid baking. Unlike standard NeRF which encodes all view-dependent information in a single deep MLP query, Deferred NeRF separates the rendering equation into an accumulated diffuse component and a residual specular component, allowing the diffuse properties to be stored in a 3D grid while retaining high-frequency lighting details through a small feature vector.

### [Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems](21804-neural-surface-reconstruction-and-rendering-for-lidar-visual.md)
M2Mapping is a method that combines LiDAR-derived occupancy maps with neural radiance fields (NeRF) and signed distance fields (SDF) to reconstruct geometry and render appearance. It distinguishes itself by using visible-aware occupancy to classify unknown spaces and spatial-varying scale for adaptive sharpness. This enables precise geometric detail capture in slim objects while retaining both structure and texture in extrapolation rendering.

### [CRAYM](22860-craym.md)
CRAYM is a method for 3D neural field optimization that jointly optimizes camera poses and an implicit field by matching rays across different images to handle noisy camera poses. It constructs a 3D feature volume to represent the target object, distinguishing itself from standard NeRF approaches by explicitly incorporating geometric priors derived from keypoint-based ray matching to stabilize optimization under pose noise.

### [ColNeRF](23138-colnerf.md)
ColNeRF is a generalizable sparse-input neural radiance field method that achieves accurate 3D modeling with color and geometric consistency without auxiliary supervision. It solves the problem of multi-view inconsistency and blurriness in sparse settings by integrating collaborative cross-view volume integration and self-supervised ray regularization. Unlike PixelNeRF, which averages pixel features directly and suffers from negative biases in occluded regions, ColNeRF uses attention-based fusion to implicitly determine spatial locations. Unlike DS-NeRF or RegNeRF, it does not r

### [VolSDF Model Architecture](23580-volsdf-model-architecture.md)
VolSDF is a volume rendering framework that represents volume density as a transformed version of a signed distance function (SDF) to learned surface geometry, allowing the disentanglement of geometry (density) and radiance field. Unlike methods such as IDR that require object masks and set pixel color based on a single intersection point, VolSDF uses the volume rendering integral and does not require masks, avoiding extraneous surface parts.

### [Hierarchical and Sparse Grid Representations](23610-hierarchical-and-sparse-grid-representations.md)
Hierarchical and Sparse Grid Representations organize scene data into discretized, multi-scale, or sparse structures to enable efficient rendering of large-scale or high-frequency scenes. They differ from dense voxel grids by avoiding cubic memory costs through sparsity or hierarchical subdivision, and from planar representations by preserving full 3D spatial coherence [G].

### [LiveScene](23710-livescene.md)
LiveScene is a scene-level language-embedded interactive radiance field that efficiently reconstructs and controls multiple objects in complex physical scenes by decomposing the interactive scene into local deformable fields and using interaction-aware language embedding. Unlike methods that jointly model spatial coordinates and all interaction variables as input, LiveScene compresses high-dimensional interaction spaces into compact 4D feature planes, reducing memory consumption while enabling independent control of individual objects. It addresses the failure

### [NeuTex](23768-neutex.md)
NeuTex is a neural scene representation that explicitly disentangles scene geometry from appearance by representing geometry as a continuous 3D volume and appearance as a continuous 2D texture map in an automatically discovered UV space. Unlike standard NeRF which uses a single MLP to regress both density and radiance in 3D, NeuTex uses three separate MLPs for geometry, texture mapping, and texture, enabling disentangled modeling and texture editing.

### [FLex (Flow-optimized Local Hexplanes)](24228-flex-flow-optimized-local-hexplanes.md)
FLex (Flow-optimized Local Hexplanes) is a NeRF-based architecture for 4D reconstruction in highly dynamic endoscopic scenes that operates without prior camera pose information. It solves the problem of jointly optimizing camera poses and scene geometry from scratch for arbitrarily long, dynamic video sequences by implicitly separating the scene into multiple overlapping local 4D neural radiance fields (NeRFs). Unlike unified scene representations, FLex employs a progressive optimization scheme with local HexPlane models, allowing it to handle boundlessly large spatio-temporal domain

#### NeRF-Liif
A baseline method that super-resolves LR images using a pretrained LIIF (Local Implicit Image Function) model, which requires LR-HR pairs for training and introduces external data priors [S2]. On synthetic Blender dataset, LIIF may produce false predictions due to domain mismatch with its external training set [S2]. On real-world LLFF dataset, LIIF tends to be oversmooth and may predict false color or geometry [S2]. Performance metrics: Blender ×2 (100x100): PSNR 27.07, SSIM 0.919, LPIPS 0.067; Blender ×4 (100x100): PSNR 25.36, SSIM 0.885, LPIPS 0.125; Blender ×2 (200x200): PSNR 28.81, SSIM 0.934, LPIPS 0.058; Blender ×4 (200x200): PSNR 27.34, SSIM 0.912, LPIPS 0.096; LLFF ×2: PSNR 26.81, SSIM 0.823, LPIPS 0.145; LLFF ×4: PSNR 24.76, SSIM 0.723, LPIPS 0.292 [S2].

#### SGC Optimization Framework
Uses a loss function $L = L_{rgb1} + \gamma_{sh} L_{rgb2} + \gamma_{sm} L_{normalSM} + \gamma_{bi} L_{bilateral}$, where $L_{rgb1}$ is standard rendering loss and $L_{rgb2}$ is physical shading loss [S3]. Optimizer: Adam. Initial learning rate: $5 \times 10^{-4}$. Batch size: 1024 sampled rays. Samples per ray: 128 sampled 3D points [S3]. Unlike standard NeRF which may blur boundaries, this method addresses limitations in elevation and structural recovery by ensuring smoothness in flat areas and sharpness at building edges [S3].

#### ViiNeuS Hybrid Architecture
MLP Size: Both $F^h_\Theta$ and $F^c_\Theta$ use 2 layers with 64 hidden units [S4]. Positional Encoding: Hash encoding is used for positions, with default parameters from InstantNGP [S4]. Directional Encoding: Spherical harmonics are used to encode viewing directions [S4]. First MLP ($F^h_\Theta$): Input is positional embedding $emb_x(x)$. Output is tuple $(\sigma, f(x), h)$, where $\sigma$ is density, $f(x)$ is SDF value, and $h$ is a latent vector [S4]. Second MLP ($F^c_\Theta$): Inputs are directional embedding $emb_d(d)$, latent vector $h$ from $F^h_\Theta$, and normal vector $-\vec{n}$ derived from SDF gradient. Output is color $c$ [S4].

#### Generalized PlenOctree Fusion
A method to boost NeRF rendering by modifying the MLP outputs to Spherical Harmonic (SH) coefficients z and density σ, cached in PlenOctree leaves. It uses a generalized neural rendering network Ψ to infer implicit volumes without per-scene training [S5]. A generalized neural rendering network Ψ takes images of adjacent views of a target view as inputs and infers an implicit volume with regard to the target view [S5]. Directly query colors and densities of sample points corresponding to leaves in PlenOctree from this volume without per-scene training [S5]. The colors and densities predicted by Ψ are specific to the target view direction. To obtain a view-independent PlenOctree, multiple target views must be sampled and fused [S5].

#### Neural Field Classifier (NFC)
A framework that formulates neural field methods as classification tasks rather than regression tasks by encoding continuous regression targets into high-dimensional discrete encodings and optimizing a classification loss [S6, unofficial]. Encode the continuous color target value y into an 8-bit binary vector using BinaryEncod(y) [S6, unofficial]. Modify the final layer of the MLP to output 24 logits (3 channels × 8 bits) representing predicted probabilities ŷ for each bit [S6, unofficial]. λ: Weight for the classification loss term. Typical range is [0.1, 100] [S6, unofficial]. ϵ: Constant for numerical stability to prevent gradient explosion. Default value is 0.001 [S6, unofficial]. Predicted probability Ĉ may exceed 1 due to volume rendering, causing gradient explosion in BCE loss. This is handled by clamping Ĉ to 1 - ϵ [S6, unofficial]. If ground truth C is not in (0, 1), the gradient of the clamped BCE loss vanishes. This is handled by adding an MSE loss term to ensure updates [S6, unofficial]. NFC uses classification loss (BCE) while NFR uses regression loss (MSE). NFC outperforms NFR with nearly free extra computational cost [S6, unofficial]. NFC uses binary encoding (8 bits per channel) instead of naive one-hot encoding (256 classes per channel) to reduce memory/computation and preserve ordinal information [S6, unofficial].

#### RT-NeRF
A neural radiance field variant designed to effectively model a rigidly transformed object part [S7]. Converts a global 3D location into a local coordinate system using an explicit transformation [S7]. Uses the local 3D location to estimate density (implementation details referenced in main paper Eqs. 9 and 10) [S7]. Takes the 6D vector $se(3)$ representation $\xi$ of transformation $l$ as a network input to estimate RGB color $c$ [S7]. Transformation representation: 6D vector $\xi$ from $se(3)$ group representing rigid transformation $l$ [S7]. Differs from RP-NeRF by using explicit local coordinate transformation for density estimation instead of feeding global 3D location and $\xi$ directly to the network [S7]. Differs from RT-NeRF w/o $\xi$ by including the transformation $\xi$ as a network input for color estimation [S7]. Evaluated on a synthetic dataset of a rigidly transforming bulldozer rendered in Blender [S7].

#### Hierarchical Volume Sampling with Coarse-Fine Feature Propagation
A strategy to retain ray representation from the coarse network by reusing the coarse ray token as the input fine ray token, avoiding the quadratic cost of scaling up to N_c + N_f samples in every transformer layer of the fine network [S8]. Use N_c stratified samples for the coarse network [S8]. Generate N_f = N_c samples for the fine network by sampling from the attention weights of the output coarse ray token at state R^C_L (after L layers attending to all coarse volume embeddings) [S8]. N_c: Number of coarse samples. Typical value: 96 [S8]. N_f: Number of fine samples. Typical value: 96 [S8]. Unlike mip-NeRF which discards coarse sample information entirely and uses only N_f samples for final computation, ABLE-NeRF retains coarse information to inform the fine network [S8].

#### Nerflet Representation
A scene representation using N local 'nerflets', where each nerflet i has: 1) 9 pose parameters defining an influence function gi, 2) a tiny MLP fi generating density and radiance, 3) a single semantic logit vector si, and 4) an instance ID Insi [S9]. Influence function $g_i(x) = \eta \exp(-\frac{1}{2\tau} (x - \mu_i)^T \Sigma_i^{-1} (x - \mu_i))$, where $\mu_i$ is the center, $\Sigma_i$ is a 6-DOF covariance matrix determined by 3 Euler angles and 3 radii (reciprocal of variance), $\eta=5$ is a scaling hyper-parameter, and $\tau$ is a scheduled temperature hyper-parameter reduced after each epoch [S9]. Pose parameters: 9 values per nerflet consisting of a 3D center $\mu_i$, 3 axis-aligned radii, and 3 rotation angles [S9]. $\eta$: Scaling hyper-parameter for the influence function, set to 5 for all experiments [S9]. $\tau$: Scheduled temperature hyper-parameter controlling falloff hardness, reduced after each training epoch to minimize overlap [S9]. Uses a single semantic logit vector $s_i$ per nerflet instead of an MLP to encode semantics, reducing MLP capacity burden and providing inductive bias for 3D spatial consistency [S9].

#### Adaptive Scale NeRF
An improvement on standard NeRF designed to increase accuracy and efficiency of 3D reconstruction by dynamically adjusting rendering accuracy according to scene complexity and detail requirements [S10]. Combine with adaptive scale function to adaptively adjust the contribution of each sample point in the NeRF rendering process [S10]. Adaptive scaling function: $S(FA(G,x(t)),G) = \text{sigmoid}(\beta \cdot D_{complex}(CT(FA(G,x(t)),G)))$, where $x(t)$ is 3D location, $FA$ is estimation function for local features, $G$ is global feature, $CT$ is co-feature merging function, $D_{complex}$ is deep neural network for complexity analysis, and $\beta$ is learnable scaling factor [S10]. $\beta$: A learnable scaling factor that regulates the sensitivity of the scale-adaptive function, balancing detail preservation and computational efficiency [S10]. $D_{complex}$: A deep neural network used to analyze integrated local and global features, whose output determines the degree of scale tuning [S10].

#### Pixel-Aligned Avatars
Leverages local conditioning in a volume rendering framework where features are aggregated over multiple views, and a MLP produces color and density fields [S11, unofficial]. Leverage local conditioning in a volume rendering framework [S11, unofficial]. Aggregate features over multiple views [S11, unofficial]. Use a MLP to produce color and density fields that are rendered as in NeRF [S11, unofficial].

#### NeRF Baseline with DINO
Extend NeRF with an extra head to predict view-independent DINO feature in parallel with density [S12].

#### MI-NeRF Multiplicative Interaction Module
A module that learns multiplicative interactions between facial expression vectors and identity codes to disentangle identity and expression information [S13, unofficial]. $M(\mathbf{e}, \mathbf{i}) = \mathbf{C} [(\mathbf{U}_1 \mathbf{e}) * (\mathbf{U}_2 \mathbf{i})] + \mathbf{W}_2 \mathbf{e} + \mathbf{W}_3 \mathbf{i}$, where $*$ is the Hadamard (element-wise) product, $\mathbf{e} \in \mathbb{R}^d$ is the expression vector, $\mathbf{i} \in \mathbb{R}^d$ is the identity vector, $\mathbf{U}_1 \in \mathbb{R}^{k \times d}$, $\mathbf{U}_2 \in \mathbb{R}^{k \times d}$, $\mathbf{C} \in \mathbb{R}^{d \times k}$, $\mathbf{W}_2 \in \mathbb{R}^{d \times d}$, $\mathbf{W}_3 \in \mathbb{R}^{d \times d}$ are learnable parameters, $d=79$, and $k=8$ [S13, unofficial]. k: The rank of the low-rank matrices U1 and U2. Typical value: 8 [S13, unofficial]. d: The dimension of the expression and identity vectors. Typical value: 79 [S13, unofficial]. Module M uses Hadamard product of projected vectors, whereas variant A7 uses a 3D tensor $W \in \mathbb{R}^{d \times d \times d}$ requiring $d^3$ parameters compared to M's $d^2$ [S13, unofficial].

#### Orientation Loss Regularizer
A regularizer to encourage normal vectors of the density field to face toward the camera when visible, preventing geometry from appearing to face backwards [S14, unofficial]. $L_{orient} = \sum_i \text{stop grad}(w_i) \max(0, n_i \cdot v)^2$ [S14, unofficial]. v is the direction of the ray (viewing direction) [S14, unofficial]. A stop-gradient is placed on the rendering weights w_i to prevent unintended local minima where the generated object shrinks or disappears [S14, unofficial].

#### Feed-forward NeRF
An architecture presented by Yu et al. that conditions NeRF on image inputs using a fully convolutional method to learn a scene prior [S15]. Performs feed-forward view synthesis from a small number of viewpoints, even as few as one [S15].

#### Tera-NeRF
A radiance field representation introduced by Kulhanek and Sattler that adjusts to 3D geometry priors given as a sparse point cloud [S15].

#### Light Field Networks
Enhances rendering speeds by training the MLP itself [S16, unofficial].

#### Hierarchical Encoding-Based Neural Representation
A two-stage neural representation designed to stylize sparse-view 3D scenes by disentangling content semantics and style textures. It avoids high-frequency artifacts common in few-shot NeRFs by first optimizing a low-frequency coarse geometry field, then using its intermediate features to guide a high-frequency fine stylization field [S17]. Stage 2 (Fine): Model the scene with multi-resolution dense feature grids. Use the intermediate implicit features e_c from the coarse stage as additional input to an MLP decoder, which generates high-quality stylized appearance from the feature grids [S17]. Input: A few input images of a 3D scene and a reference image defining the target artistic style [S17]. Output: Arbitrary novel views of the scene with multi-view consistency and the target style [S17]. Unlike fine-tuning-based methods (e.g., FreeNeRF+ARF) that optimize a pre-trained photo-realistic radiance field, this method directly optimizes the hierarchical representation from sparse inputs, yielding more reasonable content identity and better style detail [S17].

## Background
The canonical NeRF architecture was introduced by Mildenhall et al. in 2020 [S1]. It established the standard approach of using hierarchical positional encoding and a dual-branch MLP to represent continuous 3D scenes for novel view synthesis. The method has since become the foundational baseline for numerous extensions in dynamic scenes, large-scale environments, and generalizable rendering [S1, 18457].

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
