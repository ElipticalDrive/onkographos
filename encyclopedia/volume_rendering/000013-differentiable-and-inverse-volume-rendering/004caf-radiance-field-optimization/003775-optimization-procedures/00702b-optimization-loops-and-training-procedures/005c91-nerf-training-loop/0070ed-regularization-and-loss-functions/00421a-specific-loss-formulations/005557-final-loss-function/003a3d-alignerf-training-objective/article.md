# AligNeRF Training Objective

Also called: Alignment-Aware Patch Matching Loss + High-Frequency Aware Loss

## Overview
AligNeRF replaces the standard per-pixel Mean Squared Error (MSE) loss with a composite objective combining patch-based MSE and a shallow VGG feature-space loss [S1]. This approach addresses the degradation of high-frequency details caused by misalignment between rendered images and ground truth in dynamic or unbounded scenes [S1]. Unlike standard losses that penalize pixel-wise deviations regardless of spatial shift, this method accounts for local misalignment and preserves real textures [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Rendered image $I_{render}$, ground truth image $I_{gt}$, and a weight hyperparameter $w$ [S1].
*   **Outputs:** Scalar loss value $L_{total}$ [S1].

**Data Structures:**
*   Images are represented as tensors of shape $(C, H, W)$, where $C$ is channels, $H$ is height, and $W$ is width [G].
*   VGG features are extracted from the first block of a pre-trained VGG-19 model, resulting in feature maps with dimensions $C, W, H$ [S1].

**Steps:**
1.  **Compute Patch-Based MSE ($L_{PM}$):** Calculate the MSE loss using local patches rather than individual pixels [S1]. This accounts for misalignment by comparing local neighborhoods [S1]. The specific patch size and stride are not defined in the sources [G].
2.  **Compute High-Frequency Loss ($L_{HF}$):** Extract shallow features from the rendered and ground truth images using the first block of a pre-trained VGG-19 model [S1]. Compute the MSE loss between these feature maps [S1]. Let $F(I)$ denote the VGG feature extraction function [S1].
    $$ L_{HF} = \frac{1}{C \cdot W \cdot H} \sum_{c=1}^{C} \sum_{h=1}^{H} \sum_{w=1}^{W} (F(I_{render})_{c,h,w} - F(I_{gt})_{c,h,w})^2 $$
    where $C, W, H$ are the dimensions of the extracted feature maps [S1].
3.  **Combine Losses:** Compute the total loss using the weighted sum [S1].
    $$ L_{total} = L_{PM} + w \cdot L_{HF} $$
    where $w$ is the weight for the high-frequency loss [S1].

**Parameters:**
*   $w$: Weight for the high-frequency loss. Typical value: 0.05 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_patches(image, patch_size=3, stride=1):
    # Extracts local patches from an image tensor
    # Exact patch size and stride are not specified in sources [G]
    patches = []
    for i in range(0, image.shape[1] - patch_size + 1, stride):
        for j in range(0, image.shape[2] - patch_size + 1, stride):
            patches.append(image[:, i:i+patch_size, j:j+patch_size])
    return stack(patches, dim=0)

def vgg_block1_forward(image):
    # Extracts features from the first block of a pre-trained VGG-19 model
    # Standard VGG-19 first block outputs 64 channels [G]
    # Forward pass through conv1_1 and conv1_2 layers [G]
    return standard_vgg19_block1(image)

def alignerf_loss(rendered_image, ground_truth_image, w=0.05):
    # 1. Compute Patch-Based MSE (L_PM)
    patches_rendered = extract_patches(rendered_image)
    patches_gt = extract_patches(ground_truth_image)
    l_pm = mean((patches_rendered - patches_gt) ** 2)

    # 2. Compute High-Frequency Loss (L_HF)
    features_rendered = vgg_block1_forward(rendered_image)
    features_gt = vgg_block1_forward(ground_truth_image)
    l_hf = mean((features_rendered - features_gt) ** 2)

    # 3. Combine Losses
    l_total = l_pm + w * l_hf
    return l_total
```

**Edge Cases and Pitfalls:**
*   **Misalignment:** Standard per-pixel MSE fails to recover high-frequency detail when rendered and ground truth images are misaligned [S1]. The patch-based approach mitigates this issue [S1].
*   **Tensor Shape Mismatch:** Ensure tensor shapes match before computing MSE [G].

## Subtopics

### [2D Mask Matching](10596-2d-mask-matching.md)
2D Mask Matching aligns 2D instance masks predicted from different camera views to a consistent set of 3D instances detected by a NeRF-based detector (specifically NeRF-RCNN). It solves the problem of inconsistent instance labeling across views, where the same physical object might receive different instance IDs or be missed entirely in different images. Unlike standard per-pixel losses, this method establishes a one-to-one correspondence between predicted 2D masks and 3D instances using Intersection over Union (IoU), ensuring multi-view consistency for the instance field.

## Operating characteristics
*   **Performance:** AligNeRF allows the recovery of much more high-frequency detail compared to standard mip-NeRF 360, even when scaling up the MLP channels [S1].
*   **Complexity:** Adds the computational cost of VGG feature extraction and patch-based MSE calculation to the standard NeRF training loop [S1].
*   **Strengths:** Improves high-frequency details while preserving real textures [S1]. It acts as a simple plug-and-play modification [S1].
*   **Limitations:** Requires a pre-trained VGG-19 model [S1]. Effectiveness depends on the alignment strategy (e.g., warping) used to align training data [S1].

## Background
AligNeRF was introduced in the paper "AligNeRF: High-Fidelity Neural Radiance Fields via Alignment-Aware Training" [S1]. It builds on mip-NeRF 360 [S1], replacing its standard per-pixel MSE loss to address challenges in unbounded real-world scenes with complex texture details and subtle scene motion [S1]. The method was tested on outdoor scenes from the mip-NeRF 360 dataset, including "bicycle", "flowers", "treehill", "garden", and "stump" [S1].

## Sources
[S1] AligNeRF: High-Fidelity Neural Radiance Fields via Alignment-Aware Training, https://doi.org/10.1109/cvpr52729.2023.00013, fetched 2026-10-26
