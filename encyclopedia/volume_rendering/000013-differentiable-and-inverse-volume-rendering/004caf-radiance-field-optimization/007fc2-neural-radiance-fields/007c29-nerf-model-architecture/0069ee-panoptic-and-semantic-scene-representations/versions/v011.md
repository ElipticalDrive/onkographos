# Panoptic and Semantic Scene Representations

Also called: Semantic NeRFs, Panoptic Neural Fields, Category-Level Semantic NeRF

## Overview
Panoptic and Semantic Scene Representations extend the standard NeRF framework to predict semantic class distributions and instance identifiers alongside density and color, enabling higher-level scene understanding and object-centric manipulation [S1]. Unlike standard radiance fields that only encode geometry and appearance, these methods decompose the scene into individual objects or predict part-level semantics, enabling tasks such as novel view synthesis with semantic masks and category-level generalization [S1].

## Shared principles
The family builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md) [G]. The core extension involves modifying the output of the radiance field function $\Phi(\mathbf{x}, \mathbf{d})$ to include semantic or instance predictions [G].

1.  **Semantic Logits as View-Invariant Functions:** Semantic labels are formalized as a view-invariant function mapping world coordinate $\mathbf{x}$ to a distribution over semantic labels via pre-softmax semantic logits $s(\mathbf{x})$ [S1]. While color $\mathbf{c}$ depends on both position $\mathbf{x}$ and viewing direction $\mathbf{d}$, the semantic logits $s$ depend only on $\mathbf{x}$ [S1].
2.  **Volume Rendering of Semantics:** Semantic labels for a ray $\mathbf{r}$ are rendered by summing the weighted semantic logits over $K$ samples, similar to color rendering [S1]:
    $$ \hat{S}(\mathbf{r}) = \sum_{k=1}^K \hat{T}_k (1 - \exp(-\sigma_k (t_{k+1} - t_k))) s_k $$
    where $\hat{T}_k = \exp(-\sum_{k'<k} \sigma_{k'} (t_{k'+1} - t_k))$ is the transmittance, $s_k$ is the semantic logit vector at sample $k$, and $\sigma_k$ is the density [S1].
3.  **Probability Conversion:** Rendered logits $\hat{S}_i(\mathbf{r})$ are converted to probabilities $\hat{p}_i(\mathbf{r})$ using the softmax function:
    $$ \hat{p}_i(\mathbf{r}) = \frac{\exp(\hat{S}_i(\mathbf{r}))}{\sum_{j=1}^{P+1} \exp(\hat{S}_j(\mathbf{r}))} $$
    where $P$ is the number of parts/classes [S1].
4.  **Loss Functions:** Training typically minimizes a total loss composed of photometric and semantic components [S1]:
    $$ \mathcal{L}_{total} = \mathcal{L}_{color} + \lambda \cdot \mathcal{L}_{seg} $$
    The semantic loss $\mathcal{L}_{seg}$ is usually a multi-class cross-entropy loss between ground truth probabilities $p_l(\mathbf{r})$ and predicted probabilities $\hat{p}_l(\mathbf{r})$ [S1]:
    $$ \mathcal{L}_{2D}^{sem} = -\frac{1}{|R|} \sum_{\mathbf{r} \in R} \sum_{l=1}^L p_l(\mathbf{r}) \log \hat{p}_l(\mathbf{r}) $$
    where $L$ is the number of classes [S1].

## Subtopics

### [Panoptic Radiance Field](15849-panoptic-radiance-field.md)
Panoptic Lifting learns a 3D panoptic radiance field from posed RGB images and machine-generated 2D panoptic segmentation masks, lifting noisy 2D labels into a consistent 3D representation. It differs from [Panoptic Neural Fields](20291-panoptic-neural-fields.md) and [Category-Level Semantic NeRF](20302-category-level-semantic-nerf.md) by requiring only unannotated, machine-generated 2D masks rather than manual ground truth or coarse 3D meshes. It uses a linear assignment problem to map noisy 2D instance IDs to 3D surrogate identifiers and employs gradient blocking to prevent semantic/instance branches from corrupting the density field.

### [Panoptic Neural Fields](20291-panoptic-neural-fields.md)
Panoptic Neural Fields (PNF) is an object-aware neural scene representation that decomposes a dynamic 3D scene into distinct "things" (moving objects) and "stuff" (static background), representing each with separate MLP-based neural functions. Unlike sibling methods like [Panoptic Radiance Field](15849-panoptic-radiance-field.md) or [Category-Level Semantic NeRF](20302-category-level-semantic-nerf.md) which often share MLPs or lack dynamic object handling, PNF assigns a dedicated, instance-specific MLP to each object within a dynamic bounding box, enabling the modeling of multiple moving objects and scene editing. It jointly optimizes MLP weights and bounding box parameters (rotation, translation, extent) with SVD-based orthogonalization.

### [Category-Level Semantic NeRF](20302-category-level-semantic-nerf.md)
Category-Level Semantic NeRF (CLA-NeRF) extends the NeRF framework to predict part segmentation logits alongside density and color, enabling category-level generalization for articulated objects. It differs from sibling methods like Panoptic Radiance Field by conditioning the radiance field on image features extracted from input views, allowing the model to generalize to unseen objects within the same category using only relative camera poses and part segmentation labels. It uses a coarse-to-fine network architecture and augments positional encodings with projected image features.

### Semantic Radiance Fields
Semantic Radiance Fields formalize semantic labels as a view-invariant function mapping world coordinate $\mathbf{x}$ to a distribution over semantic labels via pre-softmax semantic logits $s(\mathbf{x})$, while color $\mathbf{c}$ additionally depends on viewing direction $\mathbf{d}$ [S1]. Inference determines the semantic label as the class of the maximum probability in the rendered logits $\hat{S}(\mathbf{r})$ [S1]. The network structure typically computes volume densities $\sigma$ and semantic logits $s$ as functions of $(x, y, z)$ only, while color $c$ is a function of $(x, y, z)$ and $(\theta, \phi)$ [S1]. The semantic loss is a multi-class cross-entropy loss $L_{2D}^{sem}$ between ground truth and predicted map probabilities [S1].

## Background
The concept of integrating semantic information into radiance fields emerged as a solution to the limitations of standard NeRF, which lacks high-level scene understanding and object-centric decomposition [S1]. Early work formalized semantic labels as view-invariant functions, allowing for the rendering of semantic masks alongside RGB images [S1]. These methods are used in applications requiring 3D-aware object manipulation, scene editing, and visual scene understanding [S1].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
