# LSeg Feature Encoding

Also called: LSeg

## Overview
LSeg Feature Encoding generates semantic feature maps from 2D input images using a vision-language model [S1]. It provides pixel-level or patch-level semantic supervision rather than global embeddings [S1].

## How it works
**Inputs and Outputs:**
The input is a 2D image $I$ of resolution $H \times W$ [S1]. The output is a semantic feature map $\mathbf{f}_{img}(I, r)$ resized to the original resolution $H \times W$ via interpolation [S1].

**Data Structures:**
The model uses two primary encoders: an image encoder (ViT-L/16) and a text encoder (CLIP’s ViT-B/32) [S1].

**Steps:**
1. Define a list of multi-scale inference scales $S$ [S1]. For the Replica dataset, use $S = [0.75, 0.83, 0.92, 1.0, 1.08, 1.17, 1.25]$ [S1]. For other datasets, use $S = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25]$ [S1].
2. For each scale $s \in S$, resize the input image $I$ to dimensions $(H \cdot s, W \cdot s)$ [S1].
3. Pass the resized image through the image encoder to obtain patch-level features [S1].
4. Resize the resulting reduced-size feature map back to the original resolution $H \times W$ using interpolation to obtain $\mathbf{f}_s$ [S1].
5. Aggregate the features across all scales by averaging them to produce the final feature map $\mathbf{f}_{img}(I, r)$ [G].

**Formulas:**
$$
\mathbf{f}_{img}(I, r) = \frac{1}{|S|} \sum_{s \in S} \mathbf{f}_s
$$
where $|S|$ denotes the number of scales [G].

**Parameters:**
The image encoder is ViT-L/16 [S1]. The text encoder is CLIP ViT-B/32 [S1]. The interpolation method is not given in the sources [S1].

**Edge Cases and Pitfalls:**
LSeg performs poorly in out-of-distribution regions and queries due to training dataset bias, particularly towards traffic scenes [S1]. Small objects or parts are often non-discriminative [S1]. Large inference scales increase effective resolution but lose context information, potentially producing noisy features with incorrect semantic understanding [S1]. Multi-scale inference stabilizes features and alleviates artifacts due to discrete patch processing in ViT [S1].

## Subtopics

### [LSeg Teacher Network for Feature Distillation](12082-lseg-teacher-network-for-feature-distillation.md)
This method uses LSeg as a teacher network to distill semantic features into 3D representations. It differs from global embedding approaches by providing pixel-level semantic supervision for localized editing. Choose this method when pixel-level semantic editing or segmentation within a 3D scene is required.

## Operating characteristics
The computational complexity is not given in the sources [S1]. Measured performance is not given in the sources [S1]. Multi-scale inference stabilizes features and reduces artifacts from discrete patch processing [S1]. The method is susceptible to bias in training datasets, leading to poor performance on small objects or out-of-distribution regions [S1]. Large inference scales can introduce noise and loss of context [S1]. Usage guidelines are not given in the sources [S1].

## Background
The specific implementation uses the official LSeg demo model, which combines a ViT-L/16 image encoder with a CLIP ViT-B/32 text encoder [S1]. It is trained on seven datasets: ADE20K, BDD, Cityscapes, COCO-Panoptic, IDD, Mapillary Vistas, and SUN RGBD [S1].

## Sources
[S1] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
