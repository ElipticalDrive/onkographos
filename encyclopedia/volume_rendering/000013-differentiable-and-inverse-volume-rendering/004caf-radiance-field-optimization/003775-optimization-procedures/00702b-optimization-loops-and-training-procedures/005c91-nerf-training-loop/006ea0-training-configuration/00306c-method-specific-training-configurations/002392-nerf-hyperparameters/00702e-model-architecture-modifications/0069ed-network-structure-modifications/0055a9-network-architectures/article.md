# Network Architectures

Also called: NeRF Network Architectures

## Overview
Network Architectures (method) refers to structural modifications of the continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$ [Parent]. These modifications adjust network topology, layer dimensions, and sampling strategies to optimize training efficiency, handle specific scene properties (e.g., dynamics, transparency, noise), or adapt to hardware constraints [S1, S2, S3, S5, S6]. Unlike the baseline NeRF [Parent](20497-network-structure-modifications.md), which relies on a single monolithic MLP, these variants employ specialized MLP configurations, multi-network splits, or progressive segmentation to balance rendering quality with computational overhead.

## How it works
**Inputs and outputs:** The method modifies the continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$ [G]. Inputs typically include spatial position $\mathbf{x}$, viewing direction $\mathbf{d}$, and optional conditioning signals (e.g., time $t$, appearance codes, or latent vectors) depending on the variant [G]. Outputs include volume density $\sigma$ and view-dependent color $\mathbf{c}$, with some variants extending outputs to additional fields such as scene flow, disocclusion weights, or blend weights [S5, S6].

**Data structures:** Not given in the sources.

**Numbered steps:** 1. Sample spatial points along camera rays using the variant's sampling strategy (e.g., equidistant, hierarchical, or depth-aware) [G]. 2. Apply positional encoding $\gamma(\cdot)$ to inputs [G]. 3. Process encoded inputs through the modified network topology (e.g., split static/dynamic MLPs, multi-input networks, or progressive segmentation) [G]. 4. Decode outputs $(\sigma, \mathbf{c})$ and any auxiliary fields [G]. 5. Integrate outputs along rays using standard volume rendering equations [G].

**Formulas:** The baseline rendering equation integrates density and color along rays [G]. Specific architectural formulas are detailed in the Subtopics section. For example, the Dynamic Scene Network Architecture uses $(\mathbf{c}_t, \sigma_t, \mathcal{F}_t, \mathcal{W}_t) = F_{\Theta}^{dy}(\gamma(\mathbf{x}), \gamma(\mathbf{d}), \gamma(t))$ and $(\mathbf{c}, \sigma, v) = F_{\Theta}^{st}(\gamma(\mathbf{x}), \gamma(\mathbf{d}))$ [S5]. The Residual-NeRF-S variant computes combined color as $\mathbf{c}_{bg+res} = S(\mathbf{c}'_{bg} + \mathbf{c}'_{res})$ with sigmoid activation $S(\cdot)$ [S3].

**Parameters:** The baseline NeRF uses an MLP with 8 hidden layers and 256 units per layer [G]. Variants adjust these dimensions: MLPs A and F increase hidden layer sizes from 256 to 384 [S1]. Small MLP H uses two hidden layers with 16 neurons each [S1]. Sampling configurations vary: single-level sampling uses 64 points per ray [S6], while dynamic variants use equidistant sampling instead of hierarchical sampling [S5]. Appearance and blend weight codes use 128 dimensions [S6].

**Edge cases and pitfalls:** Not given in the sources.

## Subtopics

### [MIMO-DONeRF](16217-mimo-donerf.md)
Applies Multi-Input Multi-Output neural rendering to DONeRF by processing $N_p$ samples in parallel to improve inference speed while maintaining quality. Choose when parallel sample accumulation is needed for speed.

### [Point-NeRF Adaptation for Object Manipulation](16395-point-nerf-adaptation-for-object-manipulation.md)
Adapts Point-NeRF for 3D scene geometry decomposition and manipulation from 2D images using ground-truth dense data and a diffusion model. Choose when editing specific objects in complex scenes is required.

### [Sparse Latent Space for 4D Novel View Synthesis (SLS4D)](18112-sparse-latent-space-for-4d-novel-view-synthesis-sls4d.md)
Represents dynamic radiance fields using a learnable sparse latent space with attention-based interpolation. Choose for 4D novel-view synthesis when avoiding $O(N^3TF)$ grid complexity and ensuring temporal generalization is critical.

### [Neural Feature Fusion Fields (N3F)](18114-neural-feature-fusion-fields-n3f.md)
Distills dense 2D image features from a pre-trained teacher into a 3D neural field via differentiable rendering. Choose for open-world 3D-aware feature representation without manual labels.

### [CLNeRF Architecture with Embeddings](18159-clnerf-architecture-with-embeddings.md)
Enables continual learning by incorporating scene changes over time within a single model using explicit per-scan embedding vectors. Choose when updating models with new scans without size growth is required.

### [Mutual Information Gradient Shaping](18669-mutual-information-gradient-shaping.md)
Shapes the tangent space of a NeRF to encode semantic correlations by aligning Jacobians under random weight perturbations. Choose when efficient sparse label propagation and semantic consensus are needed.

### [Multi-Level Neural Scene Graph](19889-multi-level-neural-scene-graph.md)
Decomposes environments into a graph of static, dynamic, and temporal nodes. Choose for urban environments with moving objects and appearance variations requiring disentanglement of scene-dependent appearance from object texture.

### [NAN (Noise-Aware NeRFs)](20279-nan-noise-aware-nerfs.md)
Extends IBRNet to handle degraded noisy images via noise-aware feature extraction and blending. Choose when fixing existing low-light or noisy views rather than synthesizing novel views.

### [Multiplicative Interaction Module](21736-multiplicative-interaction-module.md)
Computes multiplicative interactions between expression, identity, and latent codes for facial disentanglement. Choose when modeling second- and third-order semantic dependencies improves rendering quality.

### [Part-Wise NARF (NARFP)](23078-part-wise-narf-narfp.md)
Trains a separate RT-NeRF for each rigid part of an articulated object, combining outputs via forward kinematics. Choose when explicit rigid transformations are needed to avoid implicit transformation issues.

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
Uses MLPs A and F with hidden layer sizes increased from 256 to 384, and small MLP H with two hidden layers of 16 neurons each [S1]. MLPs A and F are not used during inference, allowing more time on training [S1]. Texture features are stored in PNG images with 8 channels, squeezing alpha into the first feature channel to avoid extra images, respecting hardware constraints of power-of-2 sizes up to 4096×4096 [S1].

## Operating characteristics
- **Dynamic Scene Network Architecture:** Uses equidistant sampling instead of hierarchical sampling, which simplifies the training pipeline but may affect convergence speed [S5]. Joint optimization of camera parameters and MLPs increases computational load per iteration [S5].
- **NeRF with Blend Weight Field:** Single-level sampling (64 points) reduces computational load per ray compared to multi-level approaches [S6]. Two-stage training pipeline increases total training time but allows for specialized optimization of blend weights [S6].
- **Residual-NeRF-S:** Simpler architecture (additive merge) reduces computational complexity compared to Mixnet-based Residual-NeRF, but results in worse depth and view reconstruction for partially opaque objects [S3].
- **OccNet:** Single-level design without positional encodings significantly reduces model size and training time compared to multi-level NeRF, but suffers from lower PSNR and SSIM scores [S4, unofficial].
- **Pyramid NeRF:** Progressive segmentation and frequency optimization drastically improve training (15x) and inference (805x) speeds relative to original NeRF [S2].
- **MobileNeRF (A, F, H):** Increased hidden layer sizes (384) for MLPs A and F increase training time but are not used during inference, maintaining mobile efficiency [S1].

## Background
Network architectures for NeRF have evolved from the original monolithic MLP [Parent](20497-network-structure-modifications.md) to specialized structures addressing dynamic scenes [S5], transparency [S3], mobile deployment constraints [S1], and frequency optimization [S2]. The baseline NeRF uses an MLP with 8 hidden layers and 256 units per layer [G]. Modifications include dynamic scene decomposition [S5], blend weight fields for human bodies [S6], residual networks for transparent objects [S3], occupancy networks without positional encodings [S4, unofficial], pyramid-based frequency optimization [S2], and mobile-optimized structures [S1].

## Sources
[S1] MobileNeRF: Exploiting the Polygon Rasterization Pipeline for Efficient Neural Field Rendering on Mobile Architectures, https://doi.org/10.1109/cvpr52729.2023.01590, fetched 2026-10-26
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S3] Residual-NeRF: Learning Residual NeRFs for Transparent Object Manipulation, https://doi.org/10.1109/icra57147.2024.10611224, fetched 2026-10-26
[S4] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
[S5] Dynamic View Synthesis From Small Camera Motion Videos, https://doi.org/10.1109/tvcg.2025.3565642, fetched 2026-10-27
[S6] Animatable Neural Radiance Fields for Modeling Dynamic Human Bodies, https://doi.org/10.1109/iccv48922.2021.01405, fetched 2026-10-26
