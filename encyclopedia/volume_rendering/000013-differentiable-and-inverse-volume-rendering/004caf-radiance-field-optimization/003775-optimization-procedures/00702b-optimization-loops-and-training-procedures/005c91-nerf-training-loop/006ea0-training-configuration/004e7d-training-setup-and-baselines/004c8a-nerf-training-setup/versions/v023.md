# NeRF Training Setup

Also called: Control-NeRF Training Setup, Nerfstudio Training

## Overview
This article describes the training configuration for NeRF-based models using the Nerfstudio library, specifically leveraging NerfAcc and Instant-NGP for fast convergence on static scenes [S2]. It also covers the specific architectural and optimization details of the Control-NeRF method, which replaces standard positional encoding of 3D positions with sampled feature vectors [S1]. This setup builds on the core differentiable volume rendering pipeline defined in [NeRF Training Loop](1522-training-loop-setup.md) [G].

## How it works
The training process optimizes a neural radiance field using a two-stage sampling strategy and specific input encodings [S1, S2].

**Inputs and Outputs:**
*   **Inputs:** Multi-view images (e.g., LLFF datasets scaled to 504 × 378 [S1] or 128 × 128 images for the lego dataset [S3, unofficial]), camera poses, and a pre-computed feature volume $V_s$ [S1].
*   **Outputs:** Optimized network parameters for the coarse network $\hat{C}_c$ and fine network $\hat{C}_f$, which produce rendered colors and opacities [S1].

**Data Structures:**
*   **Feature Volume ($V_s$):** A 3D volume storing 64-dimensional feature vectors, accessed via trilinear sampling $S(V_s, \mathbf{p})$ [S1].
*   **Ray Bundle:** A collection of rays sampled from the image plane, each associated with a camera pose [S2].
*   **Network Input:**
    *   *Control-NeRF:* A 64-dimensional sampled feature vector $\mathbf{v}_s$ and a direction vector $\mathbf{d}$ [S1].
    *   *Standard NeRF (for comparison):* A positionally encoded 3D position $\mathbf{p}$ and direction $\mathbf{d}$ [S1].

**Numbered Steps:**
1.  **Ray Sampling:** Sample 1024 rays per batch from the training images [S1]. For Image-Based NeRF, sample random pixels and construct ray bundles [S3, unofficial].
2.  **Coarse Network Optimization:** Optimize a coarse network $\hat{C}_c(\mathbf{r})$ that samples 64 points from evenly spaced bins along the ray length [S1].
3.  **Fine Network Sampling:** Sample 64 additional points for a fine network $\hat{C}_f(\mathbf{r})$ using the coarse network's opacity results to prioritize relevant portions of the scene volume [S1].
4.  **Feature Extraction (Control-NeRF only):** For each point $\mathbf{p}$, obtain the 64-dimensional feature vector $\mathbf{v}_s = S(V_s, \mathbf{p})$ via trilinear sampling [S1].
5.  **Direction Encoding:** Apply positional encoding to the direction vector $\mathbf{d} \in \mathbb{R}^3$ [S1]. The encoding function is:
    $$ \gamma(\mathbf{p}) = [\sin(2^0\pi\mathbf{p}), \cos(2^0\pi\mathbf{p}), \dots, \sin(2^{L-1}\pi\mathbf{p}), \cos(2^{L-1}\pi\mathbf{p})] $$
    where $\mathbf{p}$ is each dimension of $\mathbf{d}$ and $L=4$ [S1].
6.  **Network Forward Pass:**
    *   *Control-NeRF:* Pass $\mathbf{v}_s$ and $\gamma(\mathbf{d})$ to the radiance function $F_\Theta$ [S1]. Note that $\mathbf{v}_s$ receives **no** positional encoding [S1].
    *   *Standard NeRF:* Pass positionally encoded position and direction (typically $L=10$, 60 parameters) [S1].
7.  **Volume Rendering:** Compute the rendered color $C(\mathbf{r})$ using the discretized approximation of the integral:
    $$ C(\mathbf{r}) = \int_{t_n}^{t_f} T(t)\sigma(\mathbf{v}_s)c(\mathbf{v}_s, \mathbf{d})dt $$
    where the transmittance $T(t)$ is:
    $$ T(t) = \exp \left( -\int_{t_n}^{t} \sigma(\mathbf{v}_s)ds \right) $$
    Here, $\sigma$ is density and $c$ is color [S1].
8.  **Loss Computation:** Compute color loss as mean squared error (MSE) between predicted and ground truth colors [S3, unofficial]. Add Eikonal loss for geometry regularization (Image-Based NeRF) [S3, unofficial].
9.  **Optimization:** Update network weights and learning rate using a scheduler after each epoch [S3, unofficial].

**Parameters:**
*   **Positional Encoding Depth ($L$):** 4 for direction encoding in Control-NeRF [S1]. (Standard NeRF uses $L=10$ [S1]).
*   **Batch Size:** 1024 rays [S1].
*   **Image Resolution:** 504 × 378 (LLFF) [S1] or 128 × 128 (Lego) [S3, unofficial].
*   **Epochs:** 250 (Image-Based NeRF) [S3, unofficial].
*   **Hardware:** Single RTX A6000 GPU, 128 GB RAM [S2].

**Edge Cases and Pitfalls:**
*   **Feature Vector Encoding:** In Control-NeRF, applying positional encoding to the sampled feature vector $\mathbf{v}_s$ is incorrect; it must be passed directly [S1].
*   **Scene Dynamics:** The Nerfstudio/Instant-NGP setup is designed for static scenes with minimal moving organs or tools [S2].

## Subtopics

### Image-Based NeRF Training
Training a NeRF using RGB images as ground truth, optimizing both geometry (via Eikonal loss) and appearance (via color loss) [S3, unofficial]. It uses `get_nerf_datasets` to load data, samples random pixels for ray bundles, and runs for 250 epochs on 128x128 images [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Fast convergence is achieved using Instant-NGP and NerfAcc [S2].
*   **Memory Complexity:** Depends on the feature volume size (64-dim per voxel) and network capacity [S1].
*   **Performance:** Evaluated on LLFF datasets [S1] and surgical video frames [S2].
*   **Strengths:** Fast training on static scenes [S2]; flexible input via feature volumes [S1].
*   **Limitations:** Not designed for highly dynamic scenes without modification [S2].

## Background
The Control-NeRF method was introduced in 2022 [S1]. The Nerfstudio library and its integration with NerfAcc and Instant-NGP are used for efficient training [S2]. Image-based NeRF training with Eikonal regularization is discussed in academic assignments [S3, unofficial].

## Sources
[S1] Control-NeRF: Editable Feature Volumes for Scene Rendering and Manipulation, https://arxiv.org/abs/2204.10850, fetched 2026-10-26
[S2] Towards Abdominal 3-D Scene Rendering from Laparoscopy Surgical Videos Using NeRFs, https://doi.org/10.1007/978-3-031-45673-2_9, fetched 2026-10-26
[S3] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
