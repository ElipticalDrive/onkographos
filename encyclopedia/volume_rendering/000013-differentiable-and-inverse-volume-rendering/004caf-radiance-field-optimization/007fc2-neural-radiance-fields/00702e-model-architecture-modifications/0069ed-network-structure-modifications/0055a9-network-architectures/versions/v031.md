# Network Architectures

Also called: NeRF Network Architectures

## Overview
Network Architectures (method) refers to structural modifications of the continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$, where $\mathbf{x} \in \mathbb{R}^3$ is spatial position, $\mathbf{d} \in \mathbb{R}^3$ is viewing direction, $\sigma$ is volume density, and $\mathbf{c} \in \mathbb{R}^3$ is view-dependent color [Parent]. These modifications alter the input space, network topology, or output space to address specific challenges such as dynamic scenes, noise, semantic understanding, or computational efficiency [S1]. Unlike the baseline NeRF [Parent](20497-network-structure-modifications.md), which uses a monolithic MLP, these architectures employ specialized branches, hybrid structures, or multi-input/output designs to improve rendering quality, training speed, or semantic consistency [S1].

## How it works
**Inputs and outputs:** The method modifies the continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$ [G]. Modifications augment inputs with external features or conditioning signals, alter network topology from a monolithic MLP to specialized branches or hybrid structures, and extend outputs to include additional fields [S1].

**Data structures:** Not given in the sources [G].

**Numbered steps:** 1. Sample spatial points along camera rays [G]. 2. Apply positional encoding $\gamma(\cdot)$ to inputs [G]. 3. Process through the modified network topology [G]. 4. Decode outputs $(\sigma, \mathbf{c})$ [G]. 5. Integrate outputs along rays using standard volume rendering equations [G].

**Formulas:** The baseline rendering equation integrates density and color along rays [G]. Specific architectural formulas and variant-specific equations are detailed in the Subtopics section [G].

**Parameters:** The baseline NeRF uses an MLP with 8 hidden layers and 256 units per layer [G]. Positional encoding $\gamma(\cdot)$ is applied to inputs $\mathbf{x}$ and $\mathbf{d}$ [G].

**Edge cases and pitfalls:** Not given in the sources [G].

## Subtopics

### [MIMO-DONeRF](16217-mimo-donerf.md)
MIMO-DONeRF applies the Multi-Input Multi-Output (MIMO) neural rendering concept to the DONeRF architecture. It modifies the shading network to accept multiple spatial inputs and view directions simultaneously, producing multiple color and density outputs per forward pass. This approach improves inference speed compared to increasing the number of samples in standard DONeRF, while maintaining or improving image quality by allowing the network to accumulate neighbor information through grouped samples. It differs from standard DONeRF by processing $N_p$ samples in parallel rather than sequentially, and from MIMO-NeRF by being specifically adapted to the two-network structure (depth oracle and shading) of DONeRF.

### [Point-NeRF Adaptation for Object Manipulation](16395-point-nerf-adaptation-for-object-manipulation.md)
This method adapts the Point-NeRF architecture to enable 3D scene geometry decomposition and manipulation from 2D images. It solves the problem of editing specific objects within a complex scene by replacing the standard Multi-View Stereo (MVS) point cloud generation with ground-truth dense data during training and using a diffusion model to infer object codes for manipulation. It differs from standard Point-NeRF by integrating a DM-NeRF module to map spatial locations to object codes and modifying the rendering pipeline to support point transformation.

### [Sparse Latent Space for 4D Novel View Synthesis (SLS4D)](18112-sparse-latent-space-for-4d-novel-view-synthesis-sls4d.md)
SLS4D is a method for 4D novel-view synthesis that represents dynamic radiance fields using a learnable sparse latent space, reducing network parameters compared to dense grid discretizations while maintaining high-frequency detail via attention-based interpolation. It differs from dense grid methods (like TiNeuVox) by avoiding the $O(N^3TF)$ space complexity of 4D grids, and from per-image latent code methods by offering better generalization across time through continuous temporal interpolation.

### [Neural Feature Fusion Fields (N3F)](18114-neural-feature-fusion-fields-n3f.md)
Neural Feature Fusion Fields (N3F) is a method that distills dense 2D image features from a pre-trained teacher network into a 3D neural field (student) via differentiable volumetric rendering, enabling 3D-aware feature representation. Unlike Semantic NeRF or Panoptic NeRF which fuse discrete semantic labels, N3F fuses continuous dense feature vectors, allowing for open-world applications without manual labels. It differs from standard feature distillation because the student operates in 3D world space (ensuring spatial consistency) while the teacher operates in 2D image space.

### [CLNeRF Architecture with Embeddings](18159-clnerf-architecture-with-embeddings.md)
CLNeRF is a model architecture modification for NeRF that enables continual learning by incorporating scene changes (appearance and geometry) over time within a single model, preventing model size growth as new scans are added. It sets itself apart from sibling methods like MIMO-DONeRF and SLS4D by using explicit, trainable per-scan embedding vectors rather than latent space compression or multi-instance networks, allowing for efficient updates and low overhead for generative replay.

### [Mutual Information Gradient Shaping](18669-mutual-information-gradient-shaping.md)
Mutual Information Gradient Shaping (MIGS), implemented as JacobiNeRF, is a training regularization technique that shapes the tangent space of a Neural Radiance Field (NeRF) to encode semantic correlations between scene entities. Unlike first-order approaches that distill 2D features into 3D radiance channels or treat labels as separate output channels, MIGS aligns the Jacobians of correlated entities to maximize their mutual information under random weight perturbations, enabling efficient sparse label propagation and semantic consensus.

### [Multi-Level Neural Scene Graph](19889-multi-level-neural-scene-graph.md)
Multi-Level Neural Scene Graph (NSG) is a scene representation that decomposes an environment into a graph of static, dynamic, and temporal nodes to model urban environments with moving objects and appearance variations. It distinguishes itself from sibling architectures by explicitly separating the radiance field into a static component $\phi$ and a dynamic component $\psi$, conditioned on sequence-level and object-level latent vectors respectively, enabling the disentanglement of scene-dependent appearance from object texture.

### [NAN (Noise-Aware NeRFs)](20279-nan-noise-aware-nerfs.md)
NAN is a burst-denoising method that extends the IBRNet architecture to handle degraded noisy images, such as those captured in low-light conditions, by modifying feature extraction, aggregation, and color blending to be noise-aware. Unlike standard NeRFs that synthesize novel views, NAN fixes an existing view image by leveraging multiple noisy inputs of the same scene. It distinguishes itself from its sibling [MIMO-DONeRF](16217-mimo-donerf.md) and [Point-NeRF Adaptation for Object Manipulation](16395-point-nerf-adaptation-for-object-manipulation.md) by explicitly modeling spatial noise statistics through 3D blending kernels and cross-view variance features, rather than relying solely on single-pixel cross-view consistency.

### [Multiplicative Interaction Module](21736-multiplicative-interaction-module.md)
The Multiplicative Interaction Module (MIM) is a neural component that generates conditional inputs for a NeRF by computing multiplicative interactions between expression, identity, and optional latent codes to improve facial disentanglement and rendering quality. It explicitly models second- and third-order multiplicative dependencies between semantic codes rather than relying on linear concatenation or simple additive fusion.

### [Part-Wise NARF (NARFP)](23078-part-wise-narf-narfp.md)
Part-Wise NARF (NARFP) is a neural articulated radiance field method that models an articulated object by training a separate Ray-Traced NeRF (RT-NeRF) for each rigid part, combining their outputs to estimate global density and color. It differs from holistic approaches by explicitly computing rigid transformations via forward kinematics, thereby avoiding implicit transformation issues and part dependency problems inherent in other methods.

### Pyramid NeRF
Accomplishes rapid NeRF training and inference through the application of an image pyramid and a strategy based on frequency optimization [S2]. It utilizes a 'low-frequency-first, high-frequency-second' approach, substitutes large MLPs with thousands of smaller ones via progressive segmentation, and introduces a depth-aware sampling approach to enhance rendering quality and hasten training convergence [S2]. Enhances training speed by 15x and inference speed by 805x relative to the original NeRF [S2].

### Residual-NeRF-S
An ablation variant of Residual-NeRF where background and residual NeRFs are merged by simply adding their outputs before activation, instead of using a Mixnet [S3]. The combined color is computed as $\mathbf{c}_{bg+res} = S(\mathbf{c}'_{bg} + \mathbf{c}'_{res})$, where $S(\cdot)$ is the sigmoid activation, and the background and residual networks are defined as $(\mathbf{c}'_{bg}, \sigma_{bg}) = \Phi_{bg}(h(\mathbf{x}, y, z, \theta, \phi))$ and $(\mathbf{c}'_{res}, \sigma_{res}) = \Phi_{res}(h(\mathbf{x}, y, z, \theta, \phi))$ [S3]. Produces worse depth and view reconstruction compared to Residual-NeRF with Mixnet, especially for partially opaque objects [S3].

### OccNet
Occupancy Networks, a single-level version of NeRF that does not leverage positional encodings [S4, unofficial]. Performance on 2D Images: 13.90 PSNR / 0.437 SSIM [S4, unofficial]. Performance on Radiance Field: 20.60 PSNR / 0.849 SSIM [S4, unofficial]. Training Time: 02:17 / 100:23 [S4, unofficial]. Model Size: 0.38 / 0.43 [S4, unofficial].

### Dynamic Scene Network Architecture
Divides dynamic scenes into static and dynamic parts modeled by two separate MLPs [S5]. The dynamic network $F_{\Theta}^{dy}$ takes positional encoding of position $\gamma(\mathbf{x})$, direction $\gamma(\mathbf{d})$, and time $\gamma(t)$, outputting color $\mathbf{c}_t$, density $\sigma_t$, scene flow $\mathcal{F}_t$, and disocclusion weights $\mathcal{W}_t$ [S5]. The static network $F_{\Theta}^{st}$ takes $\gamma(\mathbf{x})$ and $\gamma(\mathbf{d})$, outputting color $\mathbf{c}$, density $\sigma$, and blending weight $v$ [S5]. Uses equidistant sampling instead of hierarchical sampling, and uses predicted scene flow to establish inter-frame relationship for time consistency [S5].

### NeRF Network Architecture with Blend Weight Field
Extends the radiance field ($F_\sigma$, $F_c$) with a blend weight field ($F_{\Delta w}$) to handle dynamic human bodies [S6]. Uses single-level NeRF sampling 64 points along each camera ray [S6]. The blend weight field $F_{\Delta w}$ is almost identical to $F_\sigma$, except the final output layer has 24 channels and applies $\exp(\cdot)$ to the output [S6]. Appearance code and blend weight field code both have dimensions of 128 [S6].

### MobileNeRF Architectures (A, F, H)
Exploits the polygon rasterization pipeline for efficient neural field rendering on mobile architectures [S1]. MLPs A and F use the NeRF-designed MLP with hidden layer sizes increased from 256 to 384 [S1]. Small MLP H is the same as the small MLP used in SNeRG, with two hidden layers, each consisting 16 neurons [S1]. MLPs A and F are not used during inference, allowing more time on training [S1].

## Operating characteristics
- **Dynamic Scene Network Architecture:** Uses equidistant sampling instead of hierarchical sampling, which may affect convergence speed but simplifies the training pipeline [S5]. Joint optimization of camera parameters and MLPs increases computational load per iteration [S5].
- **NeRF with Blend Weight Field:** Single-level sampling (64 points) reduces memory usage compared to multi-level approaches [S6]. Two-stage training pipeline increases total training time but allows for specialized optimization of blend weights [S6].
- **Residual-NeRF-S:** Simpler architecture (additive merge) reduces computational complexity compared to Mixnet-based Residual-NeRF, but results in worse depth and view reconstruction for partially opaque objects [S3].
- **OccNet:** Single-level design without positional encodings significantly reduces model size and training time compared to multi-level NeRF, but suffers from lower PSNR and SSIM scores [S4, unofficial].
- **Pyramid NeRF:** Progressive segmentation and frequency optimization drastically improve training (15x) and inference (805x) speeds relative to original NeRF [S2].
- **MobileNeRF (A, F, H):** Increased hidden layer sizes (384) for MLPs A and F increase training time but are not used during inference, maintaining mobile efficiency [S1].

## Background
Network architectures for NeRF have evolved from the original monolithic MLP [Parent](20497-network-structure-modifications.md) to specialized structures addressing dynamic scenes [S5], noise [S1], semantic understanding [S1], and mobile deployment [S1]. The baseline NeRF uses an MLP with 8 hidden layers and 256 units per layer [G]. Modifications include dynamic scene decomposition [S5], blend weight fields for human bodies [S6], residual networks for transparent objects [S3], occupancy networks without positional encodings [S4, unofficial], pyramid-based frequency optimization [S2], and mobile-optimized structures [S1].

## Sources
[S1] MobileNeRF: Exploiting the Polygon Rasterization Pipeline for Efficient Neural Field Rendering on Mobile Architectures, https://doi.org/10.1109/cvpr52729.2023.01590, fetched 2026-10-26
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S3] Residual-NeRF: Learning Residual NeRFs for Transparent Object Manipulation, https://doi.org/10.1109/icra57147.2024.10611224, fetched 2026-10-26
[S4] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
[S5] Dynamic View Synthesis From Small Camera Motion Videos, https://doi.org/10.1109/tvcg.2025.3565642, fetched 2026-10-27
[S6] Animatable Neural Radiance Fields for Modeling Dynamic Human Bodies, https://doi.org/10.1109/iccv48922.2021.01405, fetched 2026-10-26
