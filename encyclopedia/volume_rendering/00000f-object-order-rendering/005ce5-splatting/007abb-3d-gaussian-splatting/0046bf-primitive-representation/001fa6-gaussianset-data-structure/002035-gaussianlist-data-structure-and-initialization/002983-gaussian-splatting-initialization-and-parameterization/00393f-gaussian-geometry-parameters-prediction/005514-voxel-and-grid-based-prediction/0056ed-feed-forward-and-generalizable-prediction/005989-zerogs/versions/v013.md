# ZeroGS
## Overview
ZeroGS is a pipeline for training 3D Gaussian Splatting (3DGS) from hundreds of unposed and unordered images without requiring Structure-from-Motion (SfM) tools like COLMAP [S1, unofficial]. It differs from its siblings by leveraging a pretrained foundation model (Spann3R) as a neural scene representation and an incremental training buffer to progressively register images and refine poses [S1, unofficial]. Unlike ACE0, it predicts dense pointmaps and 3D Gaussians using transformers rather than sparse points with CNNs [S1, unofficial]. Unlike InstantSplat and Splatt3R, it regresses points in the global coordinate frame of a seed image without aligning dense pairwise pointmaps, followed by incremental registration [S1, unofficial].

## How it works
**Inputs:** A set of unposed, unordered images. A single seed image is selected to initialize the global coordinate frame. [S1, unofficial]
**Outputs:** A set of 3D Gaussians $G$ and camera poses $P$ for all registered images. [S1, unofficial]

**Data Structures:**
*   **Training Buffer:** A collection of registered images and their associated poses and 3D Gaussians. [S1, unofficial]
*   **Spatial Feature Memory:** Used by Spann3R to store features from registered images for global coordinate regression. [S1, unofficial]

**Parameters:**
*   **Batch Size:** Image pairs are processed in batches. ZeroGS registers a batch of images at once rather than individually. [S1, unofficial]
*   **Hardware:** Runs on a 24GB consumer-level GPU for hundreds of images. [S1, unofficial]

**Steps:**
1.  **Initialization:** Initialize the pipeline from a pretrained model (Spann3R) and one seed image. [S1, unofficial]
2.  **Feature Extraction:** For an input image pair $(I_i, I_j)$, use a Vision Transformer (ViT) shared encoder $V$ to extract features:
    $$f_{ie}, f_{je} = V(I_i, I_j)$$
    where $f_{ie}$ and $f_{je}$ are the encoded features for images $i$ and $j$. [S1, unofficial]
3.  **Decoder Processing:** Pass the encoded features through reference and target transformer decoders $D_{ref}$ and $D_{tgt}$:
    $$f_{id} = D_{ref}(f_{ie}, f_{je})$$
    $$f_{jd} = D_{tgt}(f_{je}, f_{ie})$$
    where $f_{id}$ and $f_{jd}$ are the decoder features. [S1, unofficial]
4.  **Pointmap Prediction:** Use projection heads $H_{ref}$ and $H_{tgt}$ to map decoder features to pointmaps:
    $$X_{i,i}, X_{j,i} = H_{ref}(f_{id}), H_{tgt}(f_{jd})$$
    where $X_{i,j}$ is the pointmap of image $j$ expressed in camera $i$'s coordinate frame. [S1, unofficial]
    ZeroGS uses Spann3R, which predicts pointmaps $(X_{i,g}, X_{j,g})$ in a global coordinate frame using a fused feature from spatial feature memory, avoiding the time-consuming and memory-intensive pairwise alignment required by DUSt3R for more than two images. [S1, unofficial]
5.  **Gaussian Prediction:** Predict 3D Gaussians $G_k$ from the image pair using the same network architecture. [S1, unofficial]
6.  **Coarse Pose Estimation:** Compute coarse camera poses using RANSAC and a Perspective-n-Point (PnP) solver on the 2D-3D correspondences from the predicted pointmaps. [S1, unofficial]
7.  **Pose Refinement:** Refine the coarse camera poses by minimizing a point-to-camera ray consistency loss between the 3D points and camera centers. [S1, unofficial]
8.  **Rendering and Loss:** Rasterize the 3D Gaussians with the refined poses to render images. Compute an RGB loss for back-propagation. [S1, unofficial]
9.  **Buffer Update:** At the end of each training epoch, update the training buffer by registering new images with RANSAC and PnP. [S1, unofficial]
10. **Iteration:** Repeat the pipeline until all images are registered or no more images can be registered. [S1, unofficial]

**Edge Cases and Pitfalls:**
*   **Memory Limits:** DUSt3R's post-processing for more than two images aligns pairwise dense pointmaps to a global frame, which is time-consuming and can exceed GPU memory limits. [S1, unofficial]
*   **Textureless Areas:** 3DGS can face difficulty identifying Gaussians in textureless areas. ZeroGS mitigates this by initializing and finetuning the pretrained model from a seed image. [S1, unofficial]

## Operating characteristics
*   **Time and Memory Complexity:** Runs on a 24GB consumer-level GPU for hundreds of images. [S1, unofficial]
*   **Performance:** Recovers more accurate camera poses than state-of-the-art pose-free NeRF/3DGS methods and renders higher quality images than 3DGS with COLMAP poses. [S1, unofficial]
*   **Strengths:** Handles unposed and unordered images; does not require COLMAP; scalable to hundreds of images. [S1, unofficial]
*   **Limitations:** Relies on the accuracy of the pretrained foundation model; finetuning is challenging due to the lack of ground-truth 3D points in unseen scenes. [S1, unofficial]

## Background
ZeroGS was proposed to address the limitation of traditional SfM in handling unordered or densely captured images. [S1, unofficial] It builds on [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md) by using a pretrained foundation model (Spann3R) as the neural scene representation. [S1, unofficial] It is evaluated on the LLFF, MipNeRF360, and Tanks-and-Temples datasets. [S1, unofficial]

## Sources
[S1] ZeroGS: Training 3D Gaussian Splatting from Unposed Images, https://doi.org/10.48550/arxiv.2411.15779, fetched 2026-10-26 (unofficial)
