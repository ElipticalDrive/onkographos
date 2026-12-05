# LSeg Feature Encoding

Also called: LSeg

## Overview
LSeg Feature Encoding utilizes the LSeg vision-language model to generate high-dimensional semantic feature maps from 2D input images, which serve as supervision targets for distilling semantic knowledge into 3D representations [S1]. It differs from global embedding approaches by providing pixel-level or patch-level semantic supervision, enabling localized semantic editing and segmentation within the 3D scene [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D image $I$ of resolution $H \times W$.
*   **Output:** A semantic feature map $\mathbf{f}_{img}(I, r)$ resized to the original image resolution $H \times W$ via interpolation [S1].

**Data Structures:**
The LSeg model consists of two primary encoders:
1.  **Image Encoder:** Vision Transformer Large with 16x16 patches (ViT-L/16) [S1].
2.  **Text Encoder:** Vision Transformer Base with 32x32 patches (ViT-B/32) from CLIP [S1].

**Steps:**
1.  **Multi-scale Inference Preparation:** Define a list of inference scales $S$ [S1]. For the Replica dataset, use $S = [0.75, 0.83, 0.92, 1.0, 1.08, 1.17, 1.25]$ [S1]. For other datasets, use $S = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25]$ [S1].
2.  **Feature Extraction per Scale:** For each scale $s \in S$:
    a. Resize the input image $I$ to dimensions $(H \cdot s, W \cdot s)$ [S1].
    b. Pass the resized image through the LSeg image encoder to obtain patch-level features [S1].
    c. Resize the resulting low-resolution feature map back to the original resolution $H \times W$ using interpolation to obtain $\mathbf{f}_s$ [S1].
3.  **Aggregation:** Compute the final feature map by averaging the features from all scales:
    $$
    \mathbf{f}_{img}(I, r) = \frac{1}{|S|} \sum_{s \in S} \mathbf{f}_s
    $$
    where $|S|$ denotes the number of scales [G].
4.  **Distillation Target:** The resulting $\mathbf{f}_{img}(I, r)$ is used as the target feature map for training the 3D feature field (e.g., NeRF or Gaussian Splatting) [S1].

**Parameters:**
*   **Image Encoder:** ViT-L/16 [S1].
*   **Text Encoder:** CLIP ViT-B/32 [S1].
*   **Interpolation Method:** Not given in the sources. Standard bilinear or bicubic interpolation is implied by "resizing... via interpolation" [G].

**Edge Cases and Pitfalls:**
*   **Out-of-Distribution (OOD) Regions:** LSeg performs poorly in OOD regions and queries due to training dataset bias, particularly towards traffic scenes [S1]. Small objects or parts are often non-discriminative [S1].
*   **Scale Selection:** Large inference scales increase effective resolution but lose context information, potentially producing noisy features with incorrect semantic understanding [S1].

## Subtopics

### [LSeg Teacher Network for Feature Distillation](12082-lseg-teacher-network-for-feature-distillation.md)
Uses LSeg as a teacher to distill semantic features into 3D representations, leveraging pretrained CLIP models. It differs from global embedding approaches by providing pixel-level semantic supervision for localized editing. Choose this method when pixel-level semantic editing or segmentation within a 3D scene is required.

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Provides dense, pixel-level semantic supervision, enabling fine-grained semantic editing and segmentation [S1]. Multi-scale inference stabilizes features and reduces artifacts from discrete patch processing [S1].
*   **Limitations:** Susceptible to bias in training datasets (e.g., traffic scenes), leading to poor performance on small objects or OOD regions [S1]. Large inference scales can introduce noise and loss of context [S1].
*   **Usage:** Use when pixel-level semantic supervision is needed for 3D feature distillation [S1]. Avoid when processing out-of-distribution scenes or small objects due to dataset bias [S1].

## Background
The specific implementation described uses the official LSeg demo model, which combines a ViT-L/16 image encoder with a CLIP ViT-B/32 text encoder [S1]. It is trained on seven datasets: ADE20K, BDD, Cityscapes, COCO-Panoptic, IDD, Mapillary Vistas, and SUN RGBD [S1]. The method is used in feature field distillation to transfer 2D semantic knowledge to 3D scenes [S1].

## Sources
[S1] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
