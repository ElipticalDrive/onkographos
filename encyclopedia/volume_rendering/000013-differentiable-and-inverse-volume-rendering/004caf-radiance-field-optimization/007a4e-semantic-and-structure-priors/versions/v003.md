# Semantic and Structure Priors
## Overview
Semantic and Structure Priors enhance radiance-field optimization by incorporating external geometric or semantic constraints to prevent overfitting, resolve ambiguities in single-view or sparse-view settings, and enforce global consistency across views . Unlike standard photometric optimization which minimizes pixel-wise color differences, this family introduces auxiliary losses derived from pre-trained vision models (e.g., DINO, CLIP) or multi-view geometric projections to guide the neural field toward semantically and geometrically plausible solutions .
## Shared principles
The family shares the mechanism of augmenting the standard radiance field loss $\mathcal{L}_{rgb}$ with an auxiliary prior loss $\mathcal{L}_{prior}$ [G]. The total optimization objective is:
$$
\mathcal{L}_{total} = \mathcal{L}_{rgb} + \lambda \mathcal{L}_{prior}
$$
where $\lambda$ is a weighting factor [G]. The prior $\mathcal{L}_{prior}$ is derived from either:
1. **Geometric Consistency:** Enforcing that depth and structure projected between views remain consistent, often using pseudo-labels generated from a reference view [11450-geometry-pseudo-label-via-image-warping.md].
2. **Semantic Consistency:** Enforcing that the semantic content of rendered views matches the reference view, using features from pre-trained vision transformers (ViT) or contrastive language-image models (CLIP) [11460-semantic-pseudo-label-with-global-structure-prior.md, 11870-hierarchical-semantic-guidance.md].
These priors are typically applied during the training loop of the radiance field, where gradients from $\mathcal{L}_{prior}$ are backpropagated through the rendering process to update the field parameters [G]. The specific implementation of $\mathcal{L}_{prior}$ varies by child method, ranging from pixel-wise warping errors to global token similarity metrics .
## Subtopics

### [Geometry Pseudo Label via Image Warping](11450-geometry-pseudo-label-via-image-warping.md)
Reconstructs 3D geometry from a single reference view by warping depth to unseen views, using the warping error as a geometric consistency loss. It sets itself apart by providing explicit depth supervision without ground-truth depth, preventing collapse in single-view NeRF [4972-neural-radiance-fields.md].

### [Semantic Pseudo Label with Global Structure Prior](11460-semantic-pseudo-label-with-global-structure-prior.md)
Enforces semantic consistency using the [CLS] token from a DINO-ViT model. It sets itself apart by using a global image representation, making it robust to pixel-wise misalignment between views compared to local feature matching.

### [Hierarchical Semantic Guidance](11870-hierarchical-semantic-guidance.md)
Aligns coarse-to-fine semantic content using CLIP features. It sets itself apart by dynamically adjusting the sampling stride of the semantic comparison to match the training stage, solving the issue of low cosine similarity when rendered images are initially blurred.

## Background
The methods in this family originate from research addressing the limitations of NeRF in single-view or sparse-view scenarios, where photometric loss alone leads to degenerate solutions or poor geometry . The use of pseudo-labels for geometry and pre-trained vision models for semantic guidance was introduced to leverage large-scale self-supervised and contrastive learning representations for 3D reconstruction .

## Sources
