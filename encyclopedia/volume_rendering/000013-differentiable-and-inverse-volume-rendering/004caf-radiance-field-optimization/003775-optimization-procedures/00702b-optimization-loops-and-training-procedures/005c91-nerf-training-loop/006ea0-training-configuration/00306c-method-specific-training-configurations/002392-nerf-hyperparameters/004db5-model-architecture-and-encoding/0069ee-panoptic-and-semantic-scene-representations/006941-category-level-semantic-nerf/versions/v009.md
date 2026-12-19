# Category-Level Semantic NeRF

Also called: CLA-NeRF

## Overview
Category-Level Semantic NeRF (CLA-NeRF) extends the NeRF framework to predict part segmentation logits alongside density and color, enabling category-level generalization for articulated objects [S1]. It differs from sibling methods like Panoptic Radiance Field by conditioning the radiance field on image features extracted from input views, allowing the model to generalize to unseen objects within the same category using only relative camera poses and part segmentation labels [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of multi-view images $I$ of articulated objects from the same category, their relative camera poses, and part segmentation labels [S1]. The framework is described for a single input image $I$ [S1].
*   **Outputs:** Density $\sigma$, color $c$, and semantic segmentation logits $s$ for a 3D point $\mathbf{x}$ and viewing direction $\mathbf{d}$ [S1].

**Data Structures:**
*   **Image Encoder Output:** A feature map $W = E(I)$, where $E$ is an image encoder [S1].
*   **Projected Coordinates:** For each sampled 3D point $\mathbf{x}$, the projected coordinate $\pi(\mathbf{x})$ on the input image plane is computed [S1].
*   **Segmentation Logits:** A vector $s \in \mathbb{R}^{P+1}$, where $P$ is the number of parts and the extra dimension represents the background [S1].

**Method Steps:**
1.  **Image Feature Extraction:** Extract a feature map $W$ from the input image $I$ using an image encoder $E$ [S1].
2.  **Point Projection:** For each sampled 3D point $\mathbf{x}$ along a ray, compute its projected coordinate $\pi(\mathbf{x})$ on the input image plane [S1].
3.  **Feature Augmentation:** Retrieve the feature vector $W(\pi(\mathbf{x}))$ corresponding to the projected coordinate [S1].
4.  **NeRF Forward Pass:** Input the positional encoding $\gamma(\mathbf{x})$, viewing direction $\mathbf{d}$, and the augmented feature $W(\pi(\mathbf{x}))$ into the MLP backbone $F_\Theta$ to predict density $\sigma$, color $c$, and segmentation logits $s$ [S1]:
    $$ (\sigma, c, s) = F_\Theta(\gamma(\mathbf{x}), \mathbf{d}, W(\pi(\mathbf{x}))) $$
5.  **Volume Rendering of Segmentation:** Render the semantic label for a ray $\mathbf{r}$ by summing the weighted segmentation logits over $K$ samples [S1]:
    $$ \hat{S}(\mathbf{r}) = \sum_{k=1}^K \hat{T}_k (1 - \exp(-\sigma_k (t_{k+1} - t_k))) s_k $$
    where $\hat{T}_k = \exp(-\sum_{k'<k} \sigma_{k'} (t_{k'+1} - t_{k'}))$ is the transmittance, $s_k$ is the segmentation logit vector at sample $k$, and $\sigma_k$ is the density [S1].
6.  **Probability Conversion:** Convert rendered logits $\hat{S}_i(\mathbf{r})$ to probabilities $\hat{p}_i(\mathbf{r})$ using the softmax function [S1]:
    $$ \hat{p}_i(\mathbf{r}) = \frac{\exp(\hat{S}_i(\mathbf{r}))}{\sum_{j=1}^{P+1} \exp(\hat{S}_j(\mathbf{r}))} $$
    This conversion is applied separately for coarse ($\hat{p}_i^c$) and fine ($\hat{p}_i^f$) network predictions [S1].

**Loss Functions:**
The model is trained by minimizing a total loss composed of color and segmentation losses [S1]:
$$ \mathcal{L}_{total} = \mathcal{L}_{color} + \lambda \cdot \mathcal{L}_{seg} $$
where $\lambda$ is a weighting coefficient [S1].

*   **Color Loss ($\mathcal{L}_{color}$):** Mean squared error between ground truth color $C(\mathbf{r})$ and predictions from coarse ($\hat{C}_c(\mathbf{r})$) and fine ($\hat{C}_f(\mathbf{r})$) networks [S1]:
    $$ \mathcal{L}_{color} = \sum_{\mathbf{r} \in R} \frac{||\hat{C}_c(\mathbf{r}) - C(\mathbf{r})||^2 + ||\hat{C}_f(\mathbf{r}) - C(\mathbf{r})||^2}{2} $$
*   **Segmentation Loss ($\mathcal{L}_{seg}$):** Multi-class cross-entropy loss between ground truth part probabilities $p_i(\mathbf{r})$ and predicted probabilities from coarse and fine networks [S1]:
    $$ \mathcal{L}_{seg} = - \sum_{\mathbf{r} \in R} \sum_{i=1}^{P+1} \left( p_i(\mathbf{r}) \log \hat{p}_i^c(\mathbf{r}) + p_i(\mathbf{r}) \log \hat{p}_i^f(\mathbf{r}) \right) $$

**Parameters:**
*   $\lambda$: Coefficient modulating the segmentation loss. Value not given in the sources.
*   $P$: Number of semantic parts. Value not given in the sources.

**Edge Cases and Pitfalls:**
*   The method requires part segmentation labels for supervision during training [S1].
*   Joint attributes (rotation axis direction $\mathbf{u}$ and pivot point $\mathbf{v}$) are inferred from the predicted segmentation field via ray marching, but the specific algorithm for this inference is described in a separate section and not detailed here [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Scaling:** The method is jointly trained on a collection of articulated objects belonging to the same category to enable generalization [S1].
*   **Strengths:** Allows rendering of articulated objects at unseen articulated poses and generalizes to new objects within the same category [S1].
*   **Limitations:** Requires lengthy optimization for each object if not using the category-level conditioning; requires part segmentation labels [S1].

## Background
CLA-NeRF was introduced in 2022 by the authors of "CLA-NeRF: Category-Level Articulated Neural Radiance Field" [S1]. It builds on previous works to customize the NeRF framework for category-level generalization of articulated objects [S1].

## Sources
[S1] CLA-NeRF: Category-Level Articulated Neural Radiance Field, https://doi.org/10.1109/icra46639.2022.9812272, fetched 2026-10-29
