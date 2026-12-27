# Semantic and Language Embeddings

Also called: SAM-guided Gaussian Grouping

## Overview
This family extends 3D Gaussian Splatting by attaching semantic or language embedding vectors to each primitive, enabling simultaneous photometric and semantic rasterization within a unified alpha-compositing pipeline [G]. It solves the problem of decoupled geometry and semantics by ensuring that blending weights for semantic features are identical to those for color, thereby hard-coding alignment between visual and semantic boundaries [G]. Unlike standard 3D Gaussian Splatting which renders only color, this approach produces feature maps suitable for downstream tasks like segmentation, open-vocabulary querying, or 3D model retrieval [G]. See [3D Gaussian Splatting with Feature Vectors](8060-3d-gaussian-splatting-with-feature-vectors.md) for intrinsic alignment, [LangSplat](8104-langsplat.md) for compressed querying, and [CLIP-Based 3D Model Search](#clip-based-3d-model-search) for asset retrieval.

## Shared principles
All methods in this family rely on the differentiable alpha-blending accumulation of feature vectors or colors during the rasterization step [G]. For a pixel $p$, the rendered vector $\mathbf{V}(p)$ is computed by sorting overlapping Gaussians $\mathcal{O}_p$ front-to-back and applying:

$$
\mathbf{V}(p) = \sum_{i \in \mathcal{O}_p} \mathbf{v}_i \cdot \alpha_i \cdot \prod_{j=1}^{i-1} (1 - \alpha_j)
$$

where:
*   $\mathbf{v}_i$ is the vector (feature $\mathbf{f}_i$ or color $\mathbf{c}_i$) of the $i$-th Gaussian [G].
*   $\alpha_i$ is the opacity of the $i$-th Gaussian [G].
*   $\prod_{j=1}^{i-1} (1 - \alpha_j)$ is the transmittance from all preceding Gaussians $j < i$ [G].
*   If $\mathcal{O}_p$ is empty, $\mathbf{V}(p) = \mathbf{0}$ [G].

For structural extensions, all methods share a canonical space representation where 3D Gaussians are initialized in a reference pose (e.g., T-pose or neutral expression) [G]. Deformation is achieved by mapping these canonical Gaussians to a target pose defined by parameters (e.g., skeleton joints, expression coefficients) [G]. The rendering pipeline remains differentiable, allowing optimization of Gaussian attributes and deformation parameters via photometric loss [G].

The deformation function $D(\cdot)$ maps a canonical Gaussian $i$ with position $\mathbf{p}_i^{\text{canonical}}$ to a target position $\mathbf{p}_i^{\text{target}}$ based on pose parameters $\theta$:
$$
\mathbf{p}_i^{\text{target}} = D(\mathbf{p}_i^{\text{canonical}}, \theta)
$$
The rotation and scale of the Gaussian may also be transformed by the deformation function to maintain physical consistency [G].

## Subtopics

### [3D Gaussian Splatting with Feature Vectors](8060-3d-gaussian-splatting-with-feature-vectors.md)
Attaches a 512-dimensional semantic embedding vector to each primitive, enabling simultaneous photometric and semantic rasterization. It eliminates boundary bleeding by using identical alpha compositing weights for color and semantics, ensuring intrinsic alignment between visual and semantic boundaries. Choose this when intrinsic geometric-semantic alignment is required without compression.

### [Language Embedded 3D Gaussians](8103-language-embedded-3d-gaussians.md)
Encodes object-level embeddings for phrase grounding alongside pixel-level features, enabling full scene understanding and open-vocabulary segmentation via CLIP comparison. Choose this for tasks requiring both pixel-level segmentation and object-level phrase grounding in a unified feature map.

### [LangSplat](8104-langsplat.md)
Enables real-time open-vocabulary semantic segmentation by distilling vision-language features into a scene-specific latent space via an autoencoder. Unlike methods that store high-dimensional embeddings, it compresses features to trade high-frequency geometric detail for memory efficiency and query speed. Choose this when memory efficiency and real-time querying are prioritized over preserving high-frequency semantic details.

### [3D Vision-Language GS](8105-3d-vision-language-gs.md)
Projects vision-language models into the 3DGS framework to create a joint embedding space for 3D visual question answering and zero-shot semantic reasoning. It includes a specific inference protocol for instance-level retrieval using isolated rendering and CLIP image embeddings. Choose this for instance-level retrieval and visual question answering tasks.

### [Text Embedding Generation with Directional Views](8239-text-embedding-generation-with-directional-views.md)
Generates semantic text embeddings by appending directional view descriptors (e.g., "front", "side") to language prompts, conditioning the text representation on the viewpoint. Unlike static global embeddings, it enables view-specific semantic guidance during optimization. Choose this when view-dependent semantic consistency is critical.

### [LSeg Feature Encoding](12078-lseg-feature-encoding.md)
Generates pixel-level or patch-level semantic supervision using a vision-language model (LSeg) with multi-scale inference. It provides dense semantic features rather than global embeddings. Choose this when dense, pixel-level semantic supervision is needed for training or refinement.

### [VLM-Augmented Segmentation](15758-vlm-augmented-segmentation.md)
Augments 3D Gaussians with compact language features distilled from a knowledge-enhanced medical VLM using a scene-specific autoencoder. It solves the memory explosion problem while preserving volumetric consistency. Choose this for domain-specific applications (e.g., medical) requiring compact, consistent semantic representations.

### CLIP-Based 3D Model Search
Searches a database of 3D models (3D-FUTURE) to find assets matching segmented objects in an input image using CLIP embeddings [S2]. It encodes database renderings and input image crops into normalized 768-dimensional vectors, selecting nearest neighbors via cosine distance [S2]. Choose this for asset retrieval and scene reconstruction from single photos [S2].

## Background
The concept of attaching semantic attributes to 3D primitives has evolved alongside 3D Gaussian Splatting [G]. Early methods like Gaussian Grouping assigned per-Gaussian instance IDs supervised by SAM or video tracking [S1, unofficial]. Subsequent works like SAGA, SegAnyGaussians, and OmniSeg3D-GS lifted 2D promptable segmentation to 3D [S1, unofficial]. Feature-3DGS and LangSplat introduced per-Gaussian language features (CLIP, LSeg) for open-vocabulary 3D segmentation [S1, unofficial]. Object-level retrieval methods utilize CLIP embeddings to search databases like 3D-FUTURE for matching assets [S2].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] PSDR-Room: Single Photo to Scene using Differentiable Rendering, https://doi.org/10.1145/3610548.3618165, fetched 2026-11-08
