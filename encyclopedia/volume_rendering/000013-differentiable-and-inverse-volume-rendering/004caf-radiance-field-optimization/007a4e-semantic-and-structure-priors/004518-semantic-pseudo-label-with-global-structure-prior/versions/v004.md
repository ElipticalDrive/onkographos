# Semantic Pseudo Label with Global Structure Prior

Also called: DINO-ViT CLS Token Loss, DINO-based Prior Losses, Unsuccessful Experiment: DINO-based Prior Losses

## Overview
This method enforces semantic consistency between a rendered novel view and a reference view by leveraging a pre-trained Vision Transformer (ViT) as a global structure prior [S1]. It addresses pixel-wise misalignment in single-image novel view synthesis by comparing global image representations rather than local pixel values [S1]. Unlike DietNeRF, which uses projected image embeddings from CLIP-ViT, this approach directly extracts the [CLS] token from DINO-ViT as a representation of the entire image [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A radiance field model, a reference image $A$, and camera poses for novel views.
*   **Outputs:** Updated radiance field parameters minimizing the combined loss.

**Data Structures:**
*   **DINO-ViT Model:** A self-supervised Vision Transformer trained on ImageNet [S1]. It outputs a sequence of patch embeddings and a single [CLS] token [S1].
*   **Feature Vector:** The [CLS] token, a fixed-size vector representing the entire image [S1].

**Steps:**
1.  **Reference Feature Extraction:** Load or render the reference image $A$. Pass it through the pre-trained DINO-ViT model and extract the [CLS] token, denoted as $f_{\text{vit}}(A)$ [S1].
2.  **Novel View Rendering:** Render an image $B$ from a novel view pose using the current radiance field [G].
3.  **Novel View Feature Extraction:** Pass the rendered image $B$ through the same DINO-ViT model and extract the [CLS] token, denoted as $f_{\text{vit}}(B)$ [S1].
4.  **Loss Calculation:** Compute the L2 distance between the two feature vectors [S1]:
    $$
    \mathcal{L}_{\text{cls}} = ||f_{\text{vit}}(A) - f_{\text{vit}}(B) ||^2
    $$
    where $f_{\text{vit}}(\cdot)$ refers to the extracted [CLS] tokens [S1].
5.  **Optimization:** Backpropagate the gradient of $\mathcal{L}_{\text{cls}}$ through the rendering process to update the radiance field parameters [G].

**Parameters:**
*   **Model:** DINO-ViT [S1].
*   **Pre-training:** ImageNet [S1].
*   **Weighting Factor $\lambda$:** Not specified in the sources.

**Pitfalls:**
*   **Performance Impact:** In some implementations (e.g., RealFusion), maximizing cosine similarity with DINO embeddings was found to not noticeably improve or degrade performance and was excluded for simplicity [S2].
*   **Misalignment:** The method is robust to pixel-wise misalignment between views because deep ViT features capture invariant semantic content, providing supervision at the semantic level [S1].

## Subtopics

### Feature Correspondence via DiNO-ViT
Uses DINO-ViT features to establish semantic correspondences between source and target objects by comparing feature descriptors via cosine similarity [S3]. It is chosen when appearance transfer or alignment between distinct objects is required, rather than just view synthesis consistency [S3]. It differs from the main method by operating on pixel-level features sampled from rendered images to optimize object pose, whereas the main method uses global image tokens [G].
*   **Definition:** Establishes semantic correspondences using DINO-ViT features [S3].
*   **Steps:**
    1.  Randomly render 100 images per object [S3].
    2.  Sample 5,000 non-background pixels from each image to compute features and affinities [S3].
    3.  For each sampled pixel, compute cosine similarity to all feature descriptors in the source NeRF [S3].
    4.  Optimize rotation and translation of the target object to roughly align it with the source object if they are not pre-aligned [S3].
*   **Formula:** Cosine similarity between feature vectors $f_1$ and $f_2$:
    $$
    \operatorname{sim}(f_1, f_2) = \frac {\langle f_1, f_2 \rangle} {||f_1|| \cdot ||f_2||}
    $$
*   **Edge Cases:** Performance decreases on un-textured images because DINO was trained on natural images; textured geometry is required [S3]. Edge loss (Difference of Gaussians) is used to alleviate washed-out details at silhouettes [S3].

## Operating characteristics
*   **Time Complexity:** High, as it requires passing rendered images through a large Vision Transformer model for every optimization step [S1]. The variant in [S3] further increases cost by sampling 5,000 pixels and computing similarities against all source descriptors, though importance sampling and limiting to 10 closest views mitigate this [S3].
*   **Memory Complexity:** Depends on the ViT model size and the storage of feature descriptors if correspondence is used [S3].
*   **Strengths:** Robust to pixel-wise misalignment between views [S1]. Captures high-level semantic and structural information [S3].
*   **Limitations:** May not improve performance in all contexts [S2]. Requires textured geometry for best results in correspondence tasks [S3].
*   **When to use:** When semantic consistency is more important than geometric precision, or when dealing with significant viewpoint changes where pixel-wise warping fails [S1].
*   **When not to use:** When computational resources are limited, or if the method has been shown to provide no benefit for the specific dataset [S2].

## Background
Originated from SinNeRF [S1], which proposed using global structure priors from ViTs to guide single-image NeRF training. The approach leverages the self-supervised pre-training of DINO-ViT on ImageNet [S1]. The variant using feature correspondence was introduced in NeRF Analogies [S3] for appearance transfer. The specific "CLS token" formulation was highlighted as a straightforward alternative to projected embeddings used in DietNeRF [S1].

## Sources
[S1] SinNeRF: Training Neural Radiance Fields on Complex Scenes from a Single Image, https://doi.org/10.1007/978-3-031-20047-2_42, fetched 2026-10-26
[S2] RealFusion 360° Reconstruction of Any Object from a Single Image, https://doi.org/10.1109/cvpr52729.2023.00816, fetched 2026-10-30
[S3] NeRF Analogies: Example-Based Visual Attribute Transfer for NeRFs, https://doi.org/10.1109/cvpr52733.2024.00444, fetched 2026-10-26
