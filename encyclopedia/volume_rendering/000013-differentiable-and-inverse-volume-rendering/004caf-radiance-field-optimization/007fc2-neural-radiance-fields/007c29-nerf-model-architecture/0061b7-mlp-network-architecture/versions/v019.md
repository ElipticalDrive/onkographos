# MLP Network Architecture


## Overview
The MLP Network Architecture family defines the neural network components that map spatial coordinates and viewing directions to volume density and view-dependent radiance in neural radiance fields [G]. It solves the problem of representing continuous 3D scenes as differentiable functions, enabling novel view synthesis through volume rendering [G]. What sets the canonical architecture apart from its siblings is its strict dual-branch design: a view-independent density branch and a view-dependent color branch, connected by a bottleneck feature vector, which balances computational efficiency with the capacity to model complex view-dependent effects [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

## Shared principles
The canonical architecture consists of two primary components: a hierarchical positional encoding function that maps low-dimensional inputs to a high-dimensional feature space, and a dual-branch MLP that predicts radiance field properties [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

### Positional Encoding
The input coordinates $\mathbf{x} \in \mathbb{R}^3$ (position) and $\mathbf{d} \in \mathbb{R}^3$ (view direction) are mapped to higher dimensions using a hierarchical positional encoding function $\gamma(\cdot)$ [Model Architecture and Encoding](13550-model-architecture-and-encoding.md). This encoding overcomes the spectral bias of standard MLPs, enabling them to approximate high-frequency functions [Model Architecture and Encoding](13550-model-architecture-and-encoding.md). The encoding is defined as:
$$ \gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p)) $$
where $L$ is the maximum frequency level [Model Architecture and Encoding](13550-model-architecture-and-encoding.md). For position $\mathbf{x}$, the default parameters are $L_x = 10$, yielding $3 \times (2^{10+1}-1) = 63$ features [Model Architecture and Encoding](13550-model-architecture-and-encoding.md). For view direction $\mathbf{d}$, the default parameters are $L_d = 4$, yielding $3 \times (2^{4+1}-1) = 27$ features [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

### MLP Network Architecture
The canonical architecture splits the network into a density branch and a view-dependent color branch [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

1.  **Density Branch ($F_\sigma$):** Takes the 63-dimensional positional encoding of position $\mathbf{x}$ as input [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).
    *   FC 63→192+ReLU
    *   FC 192→192+ReLU
    *   FC 192→192+ReLU
    *   FC 192→192+ReLU
    *   FC 192→1 (outputs volume density $\sigma$) [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

2.  **View Feature Branch ($F_v$):** Takes the output of the last hidden layer of the density branch (192 dimensions) [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).
    *   FC 192→128 (outputs view-dependent feature vector) [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

3.  **Color Branch ($F_c$):** Takes the concatenation of the view-dependent feature vector (128 dimensions) and the 27-dimensional positional encoding of the viewing direction $\mathbf{d}$, resulting in a 155-dimensional input [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).
    *   FC 155→64+ReLU
    *   FC 64→3 (outputs RGB color $\mathbf{c}$) [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

The final output for a query $(\mathbf{x}, \mathbf{d})$ is the concatenation of the density $\sigma$ and color $\mathbf{c}$ [Model Architecture and Encoding](13550-model-architecture-and-encoding.md).

## Subtopics

### [Mip-NeRF 360 MLP Architecture](14098-mip-nerf-360-mlp-architecture.md)
Replaces standard positional encoding with integrated positional encoding to handle ray segment covariance, reducing aliasing. Choose for large-scale, unbounded scenes requiring high-frequency detail preservation.

### [Lightning-NeRF Model Configuration](18065-lightning-nerf-model-configuration.md)
Decouples density and color into smaller MLPs and uses a hash-based density grid for acceleration. Choose for memory-constrained environments or real-time rendering requirements.

### [Mip-NeRF Network Architecture](18138-mip-nerf-network-architecture.md)
Uses a compact, unified hidden representation with a fixed 256-channel width, prioritizing computational efficiency. Choose when reducing network width is necessary without sacrificing structural integrity.

### [SUDS](14964-suds.md)
Specialized for urban driving scenes with specific handling of dynamic elements.

### [Rip-NeRF](15532-rip-nerf.md)
Focuses on robustness to input perturbations and noise.

### [UE4-NeRF](15539-ue4-nerf.md)
Integrated with Unreal Engine 4 for real-time interactive rendering.

### [Multi-view Aggregation with Skeletal Features](16433-multi-view-aggregation-with-skeletal-features.md)
Incorporates skeletal features for human-centric scene representation.

### [Residual-NeRF](18113-residual-nerf.md)
Uses residual connections to improve training stability and convergence.

### [MZEN (Multi-zoom Enhanced NeRF)](18116-mzen-multi-zoom-enhanced-nerf.md)
Enhances multi-scale representation for detailed zooming capabilities.

### [UV Volumes](18151-uv-volumes.md)
Maps 3D volumes to 2D UV space for efficient texture-like representation.

### [Switch-NeRF](18158-switch-nerf.md)
Dynamically switches between different network paths based on input characteristics.

### [Low-Light NeRF (LLNeRF)](18162-low-light-nerf-llnerf.md)
Optimized for low-light conditions with enhanced noise handling.

### [Compression and Model Efficiency](18217-compression-and-model-efficiency.md)
Techniques for compressing the MLP weights and activations.

### [Dynamic and Articulated Scene Modeling](18219-dynamic-and-articulated-scene-modeling.md)
Extends MLP to handle time-varying and articulated scenes.

### [View-Dependent Appearance and Lighting](18221-view-dependent-appearance-and-lighting.md)
Advanced modeling of complex lighting and material effects.

### [Generative and GAN-Based Methods](18360-generative-and-gan-based-methods.md)
Uses GANs to generate realistic radiance fields.

### [Training Configuration and Optimization](18409-training-configuration-and-optimization.md)
Details on training loops and optimization strategies.

### [Surface and SDF-Based Representations](18411-surface-and-sdf-based-representations.md)
Uses Signed Distance Fields instead of volume density.

### [Position Encoding and Embedding](18459-position-encoding-and-embedding.md)
Advanced positional encoding techniques beyond standard sine/cosine.

### [NeuRay](18646-neuray.md)
Ray-based sampling strategies for improved efficiency.

### [AReT (Anatomy-Regularized TensoRF)](18648-aret-anatomy-regularized-tensorf.md)
Applies anatomical regularization for medical imaging.

### [AutoRF](18649-autorf.md)
Automatic architecture search for radiance fields.

### [HALO](18659-halo.md)
Handles occlusions and lighting variations in large scenes.

### [Neural LiDAR Fields](18679-neural-lidar-fields.md)
Integrates LiDAR data for precise geometric modeling.

### [NeRF Optimization via SDS](20275-nerf-optimization-via-sds.md)
Uses Score Distillation Sampling for optimization.

### [NeX-MPI](20277-nex-mpi.md)
Multi-Plane Image representation for efficient rendering.

### [AS-NeRF](20280-as-nerf.md)
Adaptive sampling for NeRF training.

### [CoNeRF](20282-conerf.md)
Collaborative NeRF for distributed training.

### [NARFD with Autoencoder for Appearance Variation](20290-narfd-with-autoencoder-for-appearance-variation.md)
Uses autoencoders to model appearance variations.

### [MTL-FeatureNet](20296-mtl-featurenet.md)
Multi-task learning for feature extraction.

### [Adaptive-Scale and Spectral-Aware NeRF](20309-adaptive-scale-and-spectral-aware-nerf.md)
Adapts to different scales and spectral properties.

### [Panoptic and Semantic Scene Representations](20495-panoptic-and-semantic-scene-representations.md)
Adds semantic and panoptic labels to radiance fields.

### [Satellite and Remote Sensing NeRFs](20496-satellite-and-remote-sensing-nerfs.md)
Specialized for satellite imagery and remote sensing.

### [NeO 360](20971-neo-360.md)
Optimized for 360-degree panoramic scenes.

### [SCADE](20972-scade.md)
Scene-aware dynamic editing.

### [PBR-NeRF](21721-pbr-nerf.md)
Physically Based Rendering for NeRF.

### [Static Semantic Human NeRF](21733-static-semantic-human-nerf.md)
Semantic human modeling.

### [Attention-Based Volumetric Rendering](21739-attention-based-volumetric-rendering.md)
Uses attention mechanisms for rendering.

### [Deferred NeRF](21757-deferred-nerf.md)
Deferred rendering techniques for NeRF.

### [Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems](21804-neural-surface-reconstruction-and-rendering-for-lidar-visual.md)
Combines LiDAR and visual data.

### [CRAYM](22860-craym.md)
Compact Ray Marching.

### [ColNeRF](23138-colnerf.md)
Color calibration for NeRF.

### [VolSDF Model Architecture](23580-volsdf-model-architecture.md)
Volume SDF representation.

### [Hierarchical and Sparse Grid Representations](23610-hierarchical-and-sparse-grid-representations.md)
Sparse grid structures for efficiency.

### [LiveScene](23710-livescene.md)
Real-time live scene capture.

### [NeuTex](23768-neutex.md)
Neural texture mapping.

### [FLex (Flow-optimized Local Hexplanes)](24228-flex-flow-optimized-local-hexplanes.md)
Flow-optimized local hexplanes.

### Intrinsic Neural Fields Network Architecture
A neural network architecture for learning functions on a 2-manifold, using an eigenfunction embedding for intrinsic coordinates and sine/cosine positional encoding for view directions [S1]. Embeddings are $\gamma_{Intr}(p)$ (eigenfunction embedding) and $\gamma_{FF}(d)$ (sine/cosine positional encoding from NeRF [29]) [S1]. Input consists of point $p$ on the 2-manifold and unit ray direction $d$. The operation is the concatenation of $\gamma_{Intr}(p)$ and $\gamma_{FF}(d)$, denoted by $+$ [S1]. This first architecture is used in all experiments except those in Section 5.4 [S1]. A second architecture (described in Fig. 9) is used in the experiments of Section 5.4 [S1].

### Nerflets Model Architecture
Coarse-to-fine sampling is performed as in NeRF, but both coarse and fine samples are drawn from a single MLP rather than two distinct networks [S2]. Each nerflet uses an MLP with 4 hidden layers and 32 hidden dimensions per layer. The shortcut connection from the original NeRF architecture is removed [S2]. The background neural field uses NeRF++ style encoding [S2]. Its MLP $f_{far}$ has 6 hidden layers and 128 hidden dimensions [S2].

### NeRF Network Architecture
A fully-connected ResNet architecture used to predict volume density and color from spatial coordinates and encoded features [S3]. Aggregate features across source views after block 3 using an average-pooling operation to enable arbitrary number of views as input [S3]. Architecture consists of 5 ResNet blocks with width 512 [S3]. Each linear layer in the ResNet blocks is followed by a ReLU activation [S3].

### H-NeRF Architecture
The specific network architecture and training hyperparameters used for all H-NeRF experiments, consisting of two MLPs for the radiance field and deformation field [S4, unofficial]. Number of coarse-level ray samples is 256 [S4, unofficial]. Number of fine-level ray samples is 256 [S4, unofficial]. Positional encoding dimension for $F_\omega$ is 8 [S4, unofficial]. Positional encoding dimension for $\Delta H_\omega$ is 1 [S4, unofficial]. Module $F_\omega$ (radiance field): 8 MLP layers, 256 dimensions per layer, skip connection to the middle layer, Swish activation [S4, unofficial]. Module $\Delta H_\omega$ (deformation field): 6 MLP layers, 128 dimensions per layer, skip connection to the middle layer, Swish activation [S4, unofficial].

### HelixSurf Network Architecture
HelixSurf uses two MLPs to encode the implicit signed distance field (SDF-MLP) and implicit radiance field (RF-MLP), respectively [S5]. Positional encoding $\gamma(x)$ applied to input spatial position $x$: $\gamma(x) = (\sin(2^0 \pi x), \cos(2^0 \pi x), \dots, \sin(2^{L-1} \pi x), \cos(2^{L-1} \pi x))$. Frequencies $L$ is set to 6 [S5]. SDF-MLP uses Softplus activation function defined as $\text{Softplus}(x) = \beta_1 \times \log(1 + \exp(\beta \times x))$, where $\beta = 100$ [S5]. Spherical encoding $Sh(\cdot)$ applied to input view direction $v$. Degrees of spherical encoding are set to 4 [S5]. Input: position $x$ (3D vector), view direction $v$. Output: SDF and color $c$. Surface normal $n = \nabla f(x)$ [S5].

### MLP Architecture for Context & Quantization
Neural network architecture for quantization and context modeling in HAC++, combining specific MLPs and varying input channels [S6]. MLPq and MLPc combined into a single 3-layer MLP with ReLU activation. MLPa consists of multiple MLPs with varying input channels to accommodate different number of input chunks across different intra steps [S6]. Synthetic-NeRF uses a lightweight version of MLPa [S6].

## Background
The canonical MLP architecture for neural radiance fields was introduced by Mildenhall et al. in the original NeRF paper (2020) [G]. It established the standard dual-branch design that separates density and color prediction, leveraging hierarchical positional encoding to mitigate spectral bias [G]. Subsequent variations have adapted this core structure to address specific challenges such as computational efficiency (Lightning-NeRF, Mip-NeRF), manifold learning (Intrinsic Neural Fields), and multi-view aggregation (pixelNeRF) [S1, S2, S3][S4, unofficial][S5, S6].

## Sources
[S1] Intrinsic Neural Fields: Learning Functions on Manifolds, https://doi.org/10.1007/978-3-031-20086-1_36, fetched 2026-10-26
[S2] Nerflets: Local Radiance Fields for Efficient Structure-Aware 3D Scene Representation from 2D Supervision, https://doi.org/10.1109/cvpr52729.2023.00800, fetched 2026-10-26
[S3] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S4] H-NeRF: Neural Radiance Fields for Rendering and Temporal Reconstruction of Humans in Motion, https://doi.org/10.48550/arxiv.2110.13746, fetched 2026-10-26 (unofficial)
[S5] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
[S6] HAC++: Towards 100X Compression of 3D Gaussian Splatting, https://doi.org/10.1109/tpami.2025.3594066, fetched 2026-10-28
