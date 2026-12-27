# Panoptic and Semantic Scene Representations


## Overview
Panoptic and Semantic Scene Representations extend standard radiance fields by predicting semantic labels and instance identifiers alongside density and color, enabling high-level scene understanding and object-level manipulation [S1]. Unlike standard NeRFs that only model geometry and appearance, these methods decompose the scene into semantic regions and discrete objects, allowing for semantic segmentation, instance tracking, and category-level generalization [S1]. They build on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) by appending additional output branches to the radiance field function to predict non-photometric attributes [S1].

## Shared principles
The family builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) [S1]. The core extension involves adding one or more output branches to the radiance field function $\Phi(\mathbf{x}, \mathbf{d})$ that predict non-photometric attributes [S1].

1.  **Semantic Logits/Probabilities:** A branch outputs semantic logits $s(\mathbf{x})$ or probabilities $\kappa(\mathbf{x})$ for a set of classes $K$ [S1]. These are typically view-invariant (dependent only on $\mathbf{x}$) [S1].
2.  **Instance Identifiers:** A branch outputs instance identifiers or surrogate distributions $\pi(\mathbf{x})$ for "thing" classes [S1].
3.  **Rendering Aggregation:** Semantic fields are rendered using a volume rendering-like equation weighted by density $\sigma$ and transmittance $T$ [S1]:
    $$ \hat{S}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) s_i $$
    where $T_i$ is the transmittance and $s_i$ are the logits at sample $i$ [S1].
4.  **Loss Functions:** Training typically combines a photometric loss (L2 on color) with a semantic loss (Cross-Entropy on rendered semantic probabilities) [S1].

## Subtopics

### [Panoptic Radiance Field](15849-panoptic-radiance-field.md)
Learns a 3D panoptic radiance field from posed RGB images and machine-generated 2D panoptic segmentation masks, lifting noisy 2D labels into a consistent 3D representation. It differs from siblings by requiring only unannotated machine-generated 2D masks (via test-time augmentations) rather than manual ground truth, using linear assignment and confidence-weighted losses to resolve cross-view instance inconsistencies.

### [Panoptic Neural Fields](20291-panoptic-neural-fields.md)
Decomposes a dynamic 3D scene into distinct "things" (moving objects) and "stuff" (static background), representing each with separate MLP-based neural functions. It solves the limitation of previous frameworks that shared MLPs across instances by using instance-specific fully weight-encoded functions for each object, allowing for better reproduction of specific discrete instances and handling of dynamic scenes via moving bounding boxes. Unlike [Panoptic Radiance Field](15849-panoptic-radiance-field.md) which focuses on static fusion, PNF explicitly models temporal dynamics.

### [Category-Level Semantic NeRF](20302-category-level-semantic-nerf.md)
Extends NeRF to predict part segmentation in addition to density and color, allowing for category-level generalization by conditioning on image features. It differs from standard semantic NeRFs by incorporating a view-dependent image feature context to enable generalization across objects of the same category, rather than fitting a single instance.

#### Semantic Radiance Fields
A foundational method where semantic labels are formalized as a view-invariant function mapping world coordinate $\mathbf{x}$ to a distribution over semantic labels via pre-softmax semantic logits $s(\mathbf{x})$, while color $\mathbf{c}$ additionally depends on viewing direction $\mathbf{d}$ [S1]. Network structure: Volume densities $\sigma$ and semantic logits $s$ are functions of $(x, y, z)$ only. Color $c$ is a function of $(x, y, z)$ and $(\theta, \phi)$ [S1]. Inference: Semantic logits are transformed into multi-class probabilities through a softmax normalization layer. The semantic label is determined as the class of the maximum probability in $\hat{S}(\mathbf{r})$ [S1]. Formula: $\hat{S}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) s_i$ where $s_i$ are the semantic logits for sample $i$ [S1]. Loss: $L_{2D}^{sem} = -\frac{1}{|R|} \sum_{r \in R} \sum_{l=1}^L p_l(r) \log \hat{p}_l(r)$ where $p_l(r)$ and $\hat{p}_l(r)$ are the multi-class semantic probabilities of the ground truth and predicted map for class $l$ of ray $r$ [S1].

## Background
Semantic NeRFs emerged as extensions of the original NeRF [S1]. The concept of semantic radiance fields was introduced to provide higher-level understanding beyond low-level geometry and radiance [S1]. Early works formalized semantic labels as view-invariant functions [S1]. These methods address the limitations of standard NeRFs in sparse view scenarios and their lack of object-centric decomposition [S1].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
