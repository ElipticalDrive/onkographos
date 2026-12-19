# Specific Model Architectures

Also called: NeRF Architectures, Neural Radiance Field Variants

## Overview
Specific Model Architectures refers to the diverse family of neural network structures and optimization strategies designed to modify the canonical Neural Radiance Field (NeRF) MLP [G]. While the parent [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) defines the baseline mapping of 6D coordinates to radiance, this family addresses specific limitations such as single-view ambiguity, semantic editing, computational efficiency, dynamic scene modeling, and physical material decomposition [G]. These methods set themselves apart by introducing conditional latent codes, hybrid explicit-implicit representations, diffusion-based priors, or multi-scale feature grids, rather than relying solely on the standard coupled density/color MLPs [G].

## Shared principles
All methods in this family build on the mechanism of mapping 6D input coordinates (3D position $\mathbf{x}$ and 2D viewing direction $\mathbf{d}$) to 4D output values (density $\sigma$ and color $\mathbf{c}$) using a differentiable neural network [G]. This allows the radiance field to be optimized through the volumetric rendering integral [G].

**Input Representation:**
Raw coordinates $\mathbf{x}$ and $\mathbf{d}$ are rarely used directly due to the spectral bias of MLPs, which struggle to fit high-frequency details [G]. They are mapped to a higher-dimensional space using positional encoding $\gamma(\cdot)$ [G]. For a coordinate $\mathbf{x}$, the encoding includes the original value and sinusoidal functions at increasing frequencies:
$$
\gamma(\mathbf{x}) = (\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x}))
$$
where $L$ is the number of frequency bands [G].

**Network Topology:**
The canonical implementation uses two coupled Multi-Layer Perceptrons (MLPs): a density network $F_\sigma$ and a color network $F_c$ [G].
1.  **Density Network:** Takes the encoded position $\gamma(\mathbf{x})$ as input [G]. It consists of $L$ hidden layers with ReLU activations and skip connections from the input to every 4th layer to preserve low-frequency information [G]. The output is the density $\sigma$.
2.  **Color Network:** Takes the encoded position $\gamma(\mathbf{x})$, the raw viewing direction $\mathbf{d}$, and the intermediate feature vector from the density network (usually the output of the last hidden layer before the density head) as input [G]. It predicts the color $\mathbf{c}$ using a final ReLU or sigmoid activation [G].

**Rendering Integration:**
During training, rays are sampled at points $\mathbf{x}_i$ along the ray [G]. The MLPs predict $\sigma_i$ and $\mathbf{c}_i$ [G]. The pixel color $C(\mathbf{r})$ is computed via volumetric rendering:
$$
C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
and $\delta_i$ is the distance between samples [G].

## Subtopics

### [SinNeRF](6199-sinnerf.md)
SinNeRF reconstructs Neural Radiance Fields (NeRF) from a single input image, addressing the severe ambiguity inherent in single-view scene reconstruction. It distinguishes itself from other single-view methods by combining image warping for depth supervision, adversarial training for local texture fidelity, and global perceptual features from a Vision Transformer (ViT) to enforce structural consistency. SinNeRF propagates pseudo-labels from limited data via an implicit inverse process, though this approach is noted as risky because pseudo-label confidence is not considered.

### [CLIP-NeRF](8661-clip-nerf.md)
CLIP-NeRF is a neural radiance field method that enables text- and image-driven editing of 3D scenes by extracting latent space displacements from user input via the CLIP model. It builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) by introducing a disentangled conditional NeRF architecture with separate shape and appearance codes, allowing independent manipulation of geometry and texture. Unlike Edit-NeRF, which requires slow per-edit latent code optimization, CLIP-NeRF uses learned mappers to project CLIP features directly into the latent space, achieving a speed-up of ~8–60x.

### [NeRF-RPN](8663-nerf-rpn.md)
NeRF-RPN is a region proposal network designed for 3D object detection directly within Neural Radiance Fields (NeRFs) without requiring rendered images or explicit mesh extraction. It solves the problem of identifying and localizing objects in a continuous volumetric representation by predicting 3D bounding boxes and objectness scores from the NeRF's internal feature volumes. Unlike methods that rely on rendering 2D views for detection, NeRF-RPN operates natively in 3D space, enabling the detection of objects without class labels and serving as a general framework for downstream 3D instance segmentation tasks like NeRF-RCNN.

### [RefSR-NeRF](8691-refsr-nerf.md)
RefSR-NeRF is a framework for high-resolution novel view synthesis that combines a modified Neural Radiance Field (NeRF) with a Reference-guided Super-Resolution CNN (RefSR-CNN). It addresses the parameter explosion and computational complexity of training NeRF directly on high-resolution images by decoupling the 3D scene representation from high-frequency detail reconstruction. The method builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) [G]. The method adapts the Inverse Degradation Process (IDP) from NeRF rendering to high-resolution images to rectify distortions, balancing rendering quality, speed, and memory consumption.

### [AligNeRF](8695-alignerf.md)
AligNeRF is a training strategy and architectural modification for Neural Radiance Fields (NeRF) designed to address misalignment artifacts caused by moving objects or camera calibration errors, while improving high-frequency detail recovery in high-resolution settings. It distinguishes itself from standard NeRF variants by combining a convolution-augmented architecture with a staged, alignment-aware fine-tuning procedure that uses patch-based sampling and optimal subpatch matching. Unlike methods that rely solely on positional encoding or larger MLPs, AligNeRF explicitly models local neighborhood information and alignment uncertainty during the optimization loop.

### [DiffusioNeRF](8703-diffusionerf.md)
DiffusioNeRF is a method that integrates a denoising diffusion model (DDM) as an initial learning factor to standardize the training of Neural Radiance Fields (NeRF). It utilizes the DDM to learn priors for scene geometry and color, normalizing these fields to achieve higher quality reconstruction, particularly under sparse input views. Unlike standard NeRF which relies solely on photometric consistency, DiffusioNeRF steers the optimization by backpropagating gradients derived from the diffusion model's likelihood estimates.

### [Pool proposer architecture](8953-pool-proposer-architecture.md)
The Pool proposer architecture is a trainable network component used in differentiable volume rendering to generate fine sampling positions from coarse features. It solves the problem of adaptive ray sampling by learning to propose high-density regions for the fine network, improving reconstruction quality over uniform sampling. It is distinguished from its sibling [MLPMix Proposer](8585-specific-model-architectures.md#mlpmix-proposer) by using a bottleneck fully connected layer with summed sinusoidal positional encodings, whereas MLPMix uses a different mixing mechanism. It is preferred over the [Transformer proposer](8585-specific-model-architectures.md#transformer-proposer), which exhibits significantly worse performance on specific scenes and unstable training curves.

### [MS-NeRF](9111-ms-nerf.md)
MS-NeRF (Multi-Space Neural Radiance Field) is a scene representation method that extends MLP-based NeRF architectures to handle unbounded virtual scenes containing reflective and refractive surfaces, such as mirrors. Standard NeRF methods fail to maintain multi-view consistency in the presence of such surfaces, leading to rendering distortion and blurring. MS-NeRF addresses this by decomposing the radiance field into $K$ parallel sub-spaces, each representing a characteristic field, allowing the model to automatically handle mirror objects in 360-degree scenes without requiring manually labeled masks. It builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) [G].

### [NeRDi](9112-nerdi.md)
NeRDi is a single-view synthesis model that leverages general image priors from a pre-trained 2D diffusion model to optimize a Neural Radiance Field (NeRF). It solves the ambiguity inherent in single-view reconstruction by minimizing the diffusion loss of rendered arbitrary views under the constraint of the input image. Unlike traditional NeRF variants that rely on multi-view consistency or explicit geometric supervision alone, NeRDi uses semantic guidance and geometric regularization to ensure multi-view consistency and structural correctness.

### [RING-NeRF](9323-ring-nerf.md)
RING-NeRF is a neural field architecture designed for robust 3D scene reconstruction in unconstrained environments, specifically addressing the challenges of varying observation distances and sparse viewpoints. It bridges robustness gaps by introducing two structural inductive biases: a continuous multi-scale representation of the scene and a strictly enforced invariance of the decoder’s latent space across spatial and scale domains. Unlike methods that require explicit LOD supervision or heavy volume-integrating computations, RING-NeRF decouples LOD from the decoder, enabling intrinsic continuous Level of Detail (LOD) and dynamic resolution extension without retraining.

### [Sparse and Efficient Representations](9326-sparse-and-efficient-representations.md)
Sparse and Efficient Representations address the computational and memory bottlenecks of dense Neural Radiance Fields (NeRFs) by reducing the number of parameters, sample points, or network evaluations required for rendering [G]. Unlike global implicit models that map every 3D coordinate to radiance via a single large MLP, these methods decompose the scene into localized structures, sparse data structures, or fixed geometric primitives to enable real-time rendering and scalability to large scenes [G]. They set themselves apart from sibling methods by explicitly trading off global scene coherence for localized, parallelizable, or sparsified computations [G].

### [Edit-NeRF](9388-edit-nerf.md)
Edit-NeRF is a pioneering method for editing implicit radiance fields by introducing a conditional neural field with latent vectors for shape and appearance to facilitate user-directed local edits. It solves the problem of modifying 3D scenes by formulating editing as a joint optimization problem of NeRF network parameters and latent codes. It differs from its siblings [Instruct-NeRF2NeRF](12265-instruct-nerf2nerf.md) and [SINE](12350-sine.md) by explicitly modeling shape and appearance via separate latent codes and a shared deformation field, rather than relying on 2D diffusion priors or cyclic consistency constraints.

### [Geometric Priors and Depth Integration](9395-geometric-priors-and-depth-integration.md)
Geometric Priors and Depth Integration refers to a family of NeRF optimization strategies that incorporate explicit geometric constraints—such as monocular depth estimates, Structure-from-Motion (SfM) features, or Signed Distance Fields (SDF)—to resolve the ambiguity inherent in sparse-view or ill-posed volume rendering [G]. Unlike standard NeRF, which relies solely on photometric consistency and often produces "floaters" or translucent artifacts in unobserved regions, these methods enforce hard geometric boundaries or depth ordering, enabling metric reconstruction and robust novel view synthesis from limited input [G].

### [Generative and Style-based Models](9572-generative-and-style-based-models.md)
Generative and Style-based Models synthesize novel, photorealistic 3D-consistent images by learning a mapping from a latent space to a radiance field, rather than optimizing a single scene representation for a fixed dataset [G]. This family addresses the limitation of single-scene reconstruction by training a generator network to approximate the distribution of a scene class [G]. Unlike standard NeRF training which fits a single MLP to a specific set of views, these methods enable unconditional or conditional generation of diverse scenes [G]. They are distinguished from sibling methods like [SinNeRF](6199-sinnerf.md) or [CLIP-NeRF](8661-clip-nerf.md) by their primary focus on generative priors (GANs, Diffusion, or Latent Optimization) rather than semantic or text-based conditioning, although some hybrids exist.

### [IRON](10251-iron.md)
IRON is a neural inverse rendering pipeline that reconstructs high-quality 3D geometry and spatially varying materials from photometric images (multi-view images captured with a collocated flashlight and moving camera). It outputs triangle meshes and material textures suitable for standard graphics pipelines. Unlike methods that assume fixed environmental lighting or ignore self-shadows, IRON uses a hybrid optimization scheme: it first recovers correct object topology using volumetric radiance field rendering, then refines geometry and disentangles materials from lighting using edge-aware physics-based surface rendering.

### [Instance-NeRF](10611-instance-nerf.md)
Instance-NeRF is a learning-based 3D instance segmentation pipeline that extends a pre-trained NeRF with an additional instance field to detect all objects within a scene, producing bounding boxes, continuous 3D masks, and class labels. Unlike Semantic-NeRF, which relies on view-consistent 2D semantic priors, Instance-NeRF addresses the multi-view inconsistency of 2D instance IDs by projecting coarse 3D masks to 2D, matching them across views using panoptic segmentation models, and using the resulting consistent 2D masks to supervise the continuous 3D instance field. It differs from Panoptic NeRF by not relying on 3D bounding volume priors, thereby avoiding ambiguity when objects of the same class have overlapping volumes.

### [MIMO-NeRF](10928-mimo-nerf.md)
MIMO-NeRF is a neural rendering method that accelerates volume rendering by replacing the standard Single-Input Single-Output (SISO) Multi-Layer Perceptron (MLP) with a Multi-Input Multi-Output (MIMO) MLP. It solves the computational bottleneck of evaluating the radiance field for every sample point individually by grouping neighboring samples on a ray and processing them simultaneously. Unlike [SinNeRF](6199-sinnerf.md) which uses positional encoding variations, or [CLIP-NeRF](8661-clip-nerf.md) which uses semantic priors, MIMO-NeRF modifies the network I/O dimensions to reduce the number of MLP forward passes (# Run) per pixel. It employs self-supervised learning with a 3D consistency loss to resolve the ambiguity in color and density that arises when multiple points are processed in a single forward pass.

### [Appearance and Lighting Decomposition](11061-appearance-and-lighting-decomposition.md)
Appearance and Lighting Decomposition methods extend standard neural radiance fields by explicitly decoupling view-independent geometric and material properties from view-dependent lighting effects. This decomposition enables intrinsic scene analysis, allowing for novel view synthesis with relighting capabilities and robust handling of varying illumination conditions. Unlike standard NeRF, which models outgoing radiance as a monolithic function of position and view direction, these methods structure the output to separate reflectance from illumination, often using physically-based rendering principles or explicit latent embeddings to disentangle these factors.

### [STensoRRF](11359-stensorrf.md)
STensoRRF is a differentiable volume rendering method that represents a 3D scene using a single 4D tensor to enable high-quality novel view synthesis and relighting. It distinguishes itself from standard NeRF variants by decomposing this single tensor via vector-matrix (VM) decomposition to accelerate convergence, and by explicitly decoding a BRDF value alongside density and color to facilitate relighting without relying on complex geometric surface priors.

### [Ced-NeRF](11364-ced-nerf.md)
Ced-NeRF is a method for reconstructing dynamic 3D scenes from multi-view video by combining a high-resolution hash grid with a canonical space deformation network. It solves the problem of overfitting artifacts (floaters, noisy geometry) that typically plague hybrid representations in dynamic scenes, where the grid converges too quickly before accurate motion is predicted. It distinguishes itself from siblings like [SinNeRF](6199-sinnerf.md) or [CLIP-NeRF](8661-clip-nerf.md) by explicitly targeting the stability of grid-based dynamic reconstruction through a compact auxiliary deformation model, avoiding the slow convergence of sparse voxels or the training instability of separated static/dynamic fields.

### [Dynamic and Deformable Fields](11366-dynamic-and-deformable-fields.md)
Dynamic and Deformable Fields extend static neural radiance fields to model scenes that change over time, either through scene motion, non-rigid object deformation, or temporal appearance variations. Unlike static representations, these methods introduce time as an explicit input or latent variable to warp a canonical space representation into the observed dynamic state. They are chosen when the scene content is not static, distinguishing them from sibling architectures like [SinNeRF](6199-sinnerf.md) (which focuses on semantic consistency) or [Sparse and Efficient Representations](9326-sparse-and-efficient-representations.md) (which focuses on static efficiency).

### JacobiNeRF
JacobiNeRF synthesizes a NeRF model based on second-order information (Jacobian matrix) to maximize mutual information between highly correlated entities under random scene perturbations [S1]. The rendering equation used is: $\hat{C}(r, z_s, z_c) = \sum_{i=1}^{N_c-1} c_i \alpha_i \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$, where $a_i = 1 - \exp(-\sigma_i \delta_i)$ is consistent with discrete volume rendering [S1].

### RelightingNeRF
RelightingNeRF is proposed for handling unstructured photographs and free-viewpoint reconstruction, changing model architecture to output SDF values and latent features [S2]. The method involves the following steps:
1. Input sampling point position into the first MLP, which outputs SDF values and latent features [S2].
2. Obtain normals, shadow cues, and specular cues from the SDF values [S2].
3. Provide sampling point positions, lighting positions, and viewing directions, along with latent features from the first MLP, to the second MLP [S2].
4. Second MLP produces the final color [S2].

### DT-NeRF
In DT-NeRF, both the Diffusion and Transformer models are trained jointly within a unified optimization framework, sharing the same loss function, and are not pretrained but optimized simultaneously during training through backpropagation [S3].

### Baked Models
Baked Models are models that train, precompute, and store NeRF MLP evaluations into more accessible data structures to improve inference speed significantly without affecting training time [S4].

## Background
The specific model architectures for NeRF have evolved rapidly since the original NeRF paper [G]. Early extensions focused on improving rendering quality and efficiency, including the use of pre-trained models to optimize NeRF for better performance [S2]. Subsequent works categorized into baked models (precomputing MLP evaluations) and non-baked models (hybrid representations) [S4]. More recent developments have integrated generative priors, such as diffusion models and transformers, to address single-view synthesis and sparse-view reconstruction [S3]. Additionally, methods like NeRF-RPN have extended NeRF to 3D object detection, while others like Edit-NeRF have introduced semantic editing capabilities [S1]. The field continues to expand with methods addressing dynamic scenes [S1], physical materials [S2], and high-resolution synthesis [S2].

## Sources
[S1] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
[S2] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
[S3] DT-NeRF: A Diffusion and Transformer-Based Optimization Approach for Neural Radiance Fields in 3D Reconstruction, https://doi.org/10.62762/tis.2025.874668, fetched 2026-10-26
[S4] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
