# SHARE

Also called: Pose-free 3D Gaussian splatting via shape-ray estimation

## Overview
SHARE is a pose-free framework for generalizable 3D Gaussian splatting that estimates camera poses via predicted rays and uses anchor-aligned coarse-to-fine geometry estimation to predict 3D Gaussian parameters without ground-truth poses [S1]. It sets itself apart from sibling methods like [HFGaussian](16422-hfgaussian.md) and [ZeroGS](16425-zerogs.md) by explicitly integrating pose awareness into the cost volume aggregation process through Plücker ray conditioning, thereby mitigating the sensitivity to pose inaccuracies that plagues standard generalizable 3D Gaussian Splatting (g-3DGS) methods [S1].

## How it works
SHARE predicts 3D Gaussian parameters ($\mu, \Sigma, \alpha, c$) via a neural network conditioned on input views, bypassing the per-scene optimization loop [S1]. The method operates in three main phases: pose-aware cost volume construction, canonical volume fusion, and anchor-aligned Gaussian prediction [S1].

### Inputs and Outputs
*   **Inputs:** $M$ input images $\{I_i\}_{i=1}^M$ [S1]. For DTU, $M=4$ (3 context, 1 target); for RealEstate10K, $M=5$ (2 context, 3 targets) [S1]. Input resolution is $256 \times 256$ [S1].
*   **Outputs:** A set of 3D Gaussians $\{G_{i,k}\}$ for each pixel anchor $i$ and offset $k$, defined by mean $\mu_{i,k}$, covariance $\Sigma_{i,k}$, opacity $\alpha_{i,k}$, and spherical harmonic coefficients $c_{i,k}$ [S1].

### Data Structures
1.  **Cost Volume ($C_i$):** For each view $i$, a cost volume of shape $\mathbb{R}^{H/4 \times W/4 \times D}$ is constructed, where $D$ is the number of depth hypothesis planes [S1].
2.  **Spatial Weight Volume ($W_i$):** A volume of shape $\mathbb{R}^{H/4 \times W/4}$ estimating reliability per spatial location to account for view-dependent effects [S1].
3.  **Canonical Geometry Volume ($V_g$):** Shape $\mathbb{R}^{H/4 \times W/4 \times C}$, fusing refined cost volumes [S1].
4.  **Canonical Feature Volume ($V_f$):** Shape $\mathbb{R}^{H \times W \times C}$, constructed from upsampled multi-view features [S1].

### Steps

1.  **Feature Extraction and Cost Volume Construction:** Extract features from input images [S1]. Construct initial cost volumes $C_i$ for each view $i$ by aggregating warped features from other viewpoints [S1].
    $$ C_i = \frac{F_i \cdot F_{j \to i}}{\sqrt{C}} \in \mathbb{R}^{H/4 \times W/4 \times D} $$
    where $F_i$ are features, $F_{j \to i}$ are warped features, $C$ is the channel dimension, and $D$ is the number of depth hypothesis planes [S1].

2.  **Pose-Aware Cost Aggregation:** Refine cost volumes using patch-wise cross-attention conditioned on predicted Plücker rays [S1]. This embeds pose awareness into the cost volumes by introducing geometric bias based on locally defined rays [S1].

3.  **Spatial Weight Estimation:** Estimate a spatial weight volume $W_i \in \mathbb{R}^{H/4 \times W/4}$ for each cost volume to account for occlusion, lighting, and other view-dependent variations [S1].

4.  **Canonical Volume Fusion:** Fuse refined cost volumes $C'_i$ and weights $W_i$ into the canonical geometry volume $V_g$ [S1]. Let $\bar{C}'$ be the average of all cost volumes [S1]. The fusion is defined as [S1]:
    $$ V_g = \sum_{i=1}^M W_i C'_i + \phi \left( \bigoplus_{i=1}^M (C'_i - \bar{C}')^2 \right) $$
    where $\oplus$ denotes channel-wise concatenation and $\phi$ is a CNN layer for channel projection [S1]. A mean and variance-based volume is also added following previous MVS techniques [S1]. Similarly, construct the canonical feature volume $V_f \in \mathbb{R}^{H \times W \times C}$ using the same aggregation method with upsampled multi-view features [S1].

5.  **Coarse Depth Estimation:** Compute initial coarse depth $z$ as the expected value over depth hypothesis planes $D \in \mathbb{R}^D$ using a lightweight MLP depth head $f_g$ and softmax [S1]:
    $$ z = \text{softmax}(f_g(V_g)) \cdot D $$
    The estimated 3D anchor position $p_i$ for pixel $i$ is:
    $$ p_i = o + z_i d_i $$
    where $o$ is the ray origin and $d_i$ is the ray direction [S1].

6.  **Offset Prediction:** Estimate $K$ offset vectors for each anchor using the canonical feature volume $V_f$ via an offset prediction MLP head $f_o$ [S1]:
    $$ \Delta p_{i,k} = f_o(V_f) $$
    where $K=3$ is the number of Gaussian primitives per anchor [S1].

7.  **Gaussian Parameter Prediction:** Define Gaussian means and predict remaining parameters using an MLP head $f_p$ [S1]:
    $$ \mu_{i,k} = p_i + \Delta p_{i,k} $$
    $$ \{\alpha_{i,k}, \Sigma_{i,k}, c_{i,k}\} = f_p(\text{PE}(\Delta p_{i,k}), V_f) $$
    where $\text{PE}(\cdot)$ denotes positional encoding [S1].

8.  **Rendering:** Rasterize the predicted Gaussians into 2D space to render the image [S1].

### Parameters
*   **Number of context/target images:** 3 context + 1 target (DTU); 2 context + 3 targets (RealEstate10K) [S1].
*   **Input resolution:** $256 \times 256$ [S1].
*   **Gaussians per anchor:** $K=3$ [S1].
*   **Training iterations:** 140K (DTU), 300K (RealEstate10K) [S1].
*   **Optimizer:** Adam [S1].
*   **Hardware:** NVIDIA RTX 4090 GPU [S1].

### Edge Cases and Pitfalls
*   **Pose Sensitivity:** Standard g-3DGS methods are highly sensitive to pose inaccuracies; even minor Gaussian noise ($\sigma = 0.01$) causes significant degradation in sparse-view settings [S1]. SHARE mitigates this via pose-aware fusion [S1].
*   **Depth Discontinuities:** Coarse depth estimation along pixel-aligned rays may lead to over-smooth geometry in regions with depth discontinuities or complex surfaces [S1]. The anchor-aligned offset mechanism addresses this [S1].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** On the DTU dataset with predicted poses (DUSt3R), SHARE achieves PSNR 19.36, SSIM 0.61, LPIPS 0.31 [S1]. On RealEstate10K with predicted poses, it achieves PSNR 21.23, SSIM 0.64, LPIPS 0.26 [S1].
*   **Robustness:** SHARE outperforms generalizable 3D Gaussian splatting (PixelSplat, MVSplat) under noisy pose conditions and achieves LPIPS/SSIM scores comparable to ground-truth poses [S1].
*   **Generalization:** Cross-dataset evaluations show models trained on RealEstate10K and DTU generalize to ACID and BlendedMVS respectively [S1].

## Background
SHARE was introduced in "Pose-free 3D Gaussian splatting via shape-ray estimation" [S1]. It addresses the limitation of existing generalizable 3D Gaussian Splatting methods, which rely on accurate camera poses and degrade significantly under pose uncertainty [S1]. The method builds on the principles of feed-forward generalizable reconstruction [16746-feed-forward-generalizable-reconstruction.md] but introduces pose-free ray estimation and anchor-aligned Gaussian prediction to improve geometric consistency [S1].

## Sources
[S1] Pose-free 3D Gaussian splatting via shape-ray estimation, https://arxiv.org/abs/2505.22978, fetched 2026-10-26
