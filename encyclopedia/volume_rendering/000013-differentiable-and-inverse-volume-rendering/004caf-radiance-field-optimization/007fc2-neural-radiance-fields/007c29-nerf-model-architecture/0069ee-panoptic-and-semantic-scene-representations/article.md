# Panoptic and Semantic Scene Representations

Also called: Semantic NeRFs, Panoptic NeRFs, Category-Level Semantic NeRF

## Overview
Panoptic and Semantic Scene Representations extend standard NeRFs by predicting semantic labels, instance identities, or part segmentations in addition to color and density, enabling high-level scene understanding [S1]. Unlike sibling methods that focus on geometry or appearance, these methods decompose the scene into semantic categories, moving objects, or articulated parts, allowing for tasks like 3D segmentation and object manipulation [G].

## Shared principles
The canonical architecture extends the dual-branch MLP by adding a semantic or instance branch [G]. The input coordinates $\mathbf{x} \in \mathbb{R}^3$ and viewing direction $\mathbf{d} \in S^2$ are processed as defined in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) [G].

**Semantic/Instance Output:**
*   **Semantic Logits:** A branch outputs pre-softmax logits $s(\mathbf{x})$ or probability distributions $\kappa(\mathbf{x})$ over $K$ semantic classes, formalized as a view-invariant function mapping world coordinates to label distributions [S1].
*   **Instance IDs:** For panoptic tasks, a separate branch outputs instance identifiers or distributions over surrogate IDs [G].

**Rendering Semantics:**
Semantic information is rendered along a ray $r$ by volume rendering the logits or probabilities weighted by transmittance and density [S1]:
$$
\hat{S}(r) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) s_i
$$
where $s_i$ are the semantic logits for sample $i$, and $T_i$ is the transmittance [S1].

**Loss Functions:**
*   **Semantic Loss:** Multi-class cross-entropy between ground truth probabilities $p_l(r)$ and predicted probabilities $\hat{p}_l(r)$ [S1]:
$$
\mathcal{L}_{2D}^{sem} = -\frac{1}{|R|} \sum_{r \in R} \sum_{l=1}^L p_l(r) \log \hat{p}_l(r)
$$
*   **Photometric Loss:** Standard L2 loss on rendered color [G].

## Subtopics

### [Panoptic Radiance Field](15849-panoptic-radiance-field.md)
Lifts noisy, view-inconsistent 2D panoptic masks to a unified 3D representation using surrogate identifiers and linear assignment. Choose this method when training with only machine-generated 2D segmentation masks and requiring robust instance consistency across views.

### [Panoptic Neural Fields](20291-panoptic-neural-fields.md)
Decomposes dynamic scenes into static "stuff" and moving "things" by assigning a dedicated MLP to each object instance. Choose this method when explicit modeling of dynamic, rigid objects and their specific appearances is required without manual 3D supervision.

### [Category-Level Semantic NeRF](20302-category-level-semantic-nerf.md)
Conditions the radiance field on image features extracted from input views to predict part segmentation logits. Choose this method when generalizing part segmentation to unseen articulated objects within the same category using only relative camera poses.

### Semantic Radiance Fields
*   **Definition:** A method where semantic labels are formalized as a view-invariant function mapping world coordinate $x$ to a distribution over semantic labels via pre-softmax semantic logits $s(x)$, while color $c$ additionally depends on viewing direction $d$ [S1].
*   **Inference:** Semantic logits are transformed into multi-class probabilities through a softmax normalization layer. The semantic label is determined as the class of the maximum probability in $\hat{S}(r)$ [S1].
*   **Formula:** $\hat{S}(r) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) s_i$ where $s_i$ are the semantic logits for sample $i$ [S1]. The loss is $L_{2D}^{sem} = -\frac{1}{|R|} \sum_{r \in R} \sum_{l=1}^L p_l(r) \log \hat{p}_l(r)$ where $p_l(r)$ and $\hat{p}_l(r)$ are the multi-class semantic probabilities of the ground truth and predicted map for class $l$ of ray $r$ [S1].
*   **Layout:** Network structure: Volume densities $\sigma$ and semantic logits $s$ are functions of $(x, y, z)$ only. Color $c$ is a function of $(x, y, z)$ and $(\theta, \phi)$ [S1].

## Background
Semantic and panoptic NeRFs emerged to address the lack of high-level understanding in standard radiance fields, which only encode geometry and appearance [S1]. Early work formalized semantic labels as view-invariant functions, allowing for 3D-aware object manipulation and scene understanding [S1]. The field has since expanded to include dynamic scenes, articulated objects, and panoptic segmentation, leveraging 2D segmentation priors and instance tracking [G].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
