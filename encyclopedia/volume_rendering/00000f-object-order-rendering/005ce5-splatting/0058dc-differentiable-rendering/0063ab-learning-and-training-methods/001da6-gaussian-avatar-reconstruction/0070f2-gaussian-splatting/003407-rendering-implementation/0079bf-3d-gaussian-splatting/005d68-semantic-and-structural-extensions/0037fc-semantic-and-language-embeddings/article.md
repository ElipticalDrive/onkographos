# Semantic and Language Embeddings

Also called: SAM-guided Gaussian Grouping

## Overview
This family extends 3D Gaussian Splatting by attaching high-dimensional semantic, language, or structural feature vectors to each Gaussian primitive, enabling simultaneous photometric and semantic rasterization within a unified alpha-compositing pipeline [S1, unofficial]. It prevents boundary bleeding by ensuring geometric parameters dictate blending weights for both color and semantic rendering, intrinsically aligning visual and semantic boundaries [see 3D Gaussian Splatting with Feature Vectors](8060-3d-gaussian-splatting-with-feature-vectors.md). Unlike standard 3D Gaussian Splatting which renders only color, these methods render feature maps suitable for segmentation, phrase grounding, or open-vocabulary querying [S1, unofficial].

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
Attaches a high-dimensional semantic embedding vector (e.g., 512-dim) to each primitive, enabling simultaneous photometric and semantic rasterization. It prevents boundary bleeding by ensuring geometric parameters dictate blending weights for both color and semantic rendering, intrinsically aligning visual and semantic boundaries.

### [Language Embedded 3D Gaussians](8103-language-embedded-3d-gaussians.md)
Expands feature blending to encode object-level embeddings for phrase grounding alongside pixel-level features, enabling full scene understanding. It decodes rendered 2D feature maps via segmentation heads or direct CLIP comparison for open-vocabulary querying.

### [LangSplat](8104-langsplat.md)
Pioneers real-time open-vocabulary segmentation by distilling 2D vision-model features into 3D Gaussians via a scene-specific autoencoder. It compresses features into a latent space to optimize memory consumption, enabling real-time semantic querying at the cost of high-frequency detail preservation.

### [3D Vision-Language GS](8105-3d-vision-language-gs.md)
Projects vision-language models into the 3DGS framework to train a joint embedding space for natural language querying. It enables 3D visual question answering and zero-shot reasoning by integrating language queries directly into the feature blending pipeline, avoiding fixed feature vectors.

### [Text Embedding Generation with Directional Views](8239-text-embedding-generation-with-directional-views.md)
Generates semantic text embeddings by encoding language prompts into latent vectors using a frozen CLIP text encoder, explicitly incorporating directional context (e.g., "front view"). It decouples appearance from geometry through directional conditioning, allowing for geometry-consistent stylization and view-aware diffusion priors.

### [LSeg Feature Encoding](12078-lseg-feature-encoding.md)
Utilizes the LSeg vision-language model to generate dense, pixel-aligned semantic feature maps from 2D images, serving as supervisory targets for distilling semantic knowledge into 3D representations. It provides localized, patch-level semantic supervision, enabling fine-grained semantic editing and segmentation.

### [VLM-Augmented Segmentation](15758-vlm-augmented-segmentation.md)
Augments 3D Gaussians with compact language features distilled from a Vision-Language Model (VLM) using a scene-specific autoencoder. It solves explicit high-dimensional memory explosion while preserving volumetric consistency, enabling precise 3D segmentation of Regions of Interest through open-vocabulary queries.

### CLIP-Based 3D Model Search
Searches a database of 3D models (3D-FUTURE) to find assets matching segmented objects in an input image using CLIP embeddings [S2]. It encodes all renderings from the 3D-FUTURE database into normalized 768-dimensional vectors, crops target images around object masks, and selects nearest neighbors in CLIP space using cosine distance [S2]. The database contains 10,000+ artist-made models [S2].

## Background
Introduced as extensions to 3D Gaussian Splatting to enable open-vocabulary querying and segmentation [S1, unofficial]. Early variants like Gaussian Grouping assigned per-Gaussian instance IDs supervised by SAM or video tracking [S1, unofficial]. Subsequent methods integrated vision-language models such as CLIP and LSeg to distill semantic features into Gaussian primitives [S1, unofficial]. Memory constraints and the Janus problem have driven variants like LangSplat and VLM-Augmented Segmentation to employ latent space compression and directional conditioning [S1, unofficial].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] PSDR-Room: Single Photo to Scene using Differentiable Rendering, https://doi.org/10.1145/3610548.3618165, fetched 2026-11-08
