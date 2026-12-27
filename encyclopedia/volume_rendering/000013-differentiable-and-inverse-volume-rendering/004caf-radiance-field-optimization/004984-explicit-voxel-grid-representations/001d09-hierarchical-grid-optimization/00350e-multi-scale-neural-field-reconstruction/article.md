# Multi-scale Neural Field Reconstruction

Also called: Multi-scale radiance fields, Pyramid-structured encoding volumes

## Overview
Multi-scale Neural Field Reconstruction is a framework that constructs pyramid-structured encoding volumes to provide geometric information at all scales for Neural Radiance Fields (NeRF), addressing the limitation of single-scale volumes in scenes with diverse object sizes [S1, unofficial]. It sets itself apart from its siblings by explicitly separating the learning of an encoding volume from the reconstruction of density and radiance fields, utilizing multi-scale geometric information acquired during training (rendering at each level) but used only at the final level during testing [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A reference view image $I_0$ and $N$ additional source images $\{I_i\}_{i=1}^N$ with known camera intrinsics $K, K_i$ and relative transformations $T_i$ [S1, unofficial].
*   **Outputs:** A synthesized view (pixel color $\tilde{c}$) and optionally depth $\tilde{d}$ [S1, unofficial].

**Data Structures:**
1.  **Feature Pyramid Maps:** $\{F_l\}_{l=1}^L$, where $L$ is the number of levels [S1, unofficial].
2.  **Encoding Volumes:** $\{V_l\}_{l=1}^L$. Each $V_l$ is a 3D voxel grid storing features [S1, unofficial].
3.  **MLPs:** $MLP_1$ is a two-layer MLP for density and hidden feature regression, and $MLP_2$ is a MLP for blending weight regression [S1, unofficial].
Exact layouts, sizes, and bit packing are not given in the sources [S1, unofficial].

**Numbered Steps:**

1.  **Feature Pyramid Construction:** Apply a shared eight-layer 2D CNN to extract deep features for all source images $\{I_i\}_{i=1}^N$ [S1, unofficial]. Use a Feature Pyramid Network to extract hierarchical feature maps $F_1, \dots, F_L$ with different spatial resolutions [S1, unofficial].
2.  **Encoding Volume Construction (Variance):** For each level $l$ and each pixel $p$ in the reference view, sample points $S^A_l$ within the depth range $R_l$ [S1, unofficial]. For each sample point with pixel coordinate $p$ and depth $d$, warp it to the $i$-th source view via inverse warping:
    $$ p_i = K_i T_i (d \cdot K^{-1} p) $$
    where $K, K_i$ are intrinsics and $T_i$ is the relative transformation [S1, unofficial]. Compute the encoding volume $\bar{V}_l$ by calculating the variance of multi-view source features:
    $$ \bar{V}_l = \text{Var}(F^1_l[p_1], \dots, F^N_l[p_N]) $$
    where $F^N_l[p_N]$ is the bilinearly interpolated feature at the $l$-th level feature map of the $N$-th source image [S1, unofficial].
3.  **Density Field Reconstruction:** For a ray passing through pixel $p$ of level $l$, sample points $S^B_l$ [S1, unofficial]. For each point $s_b \in S^B_l$ at 3D position $x$, regress volume feature $f_v$ by trilinearly interpolating from the $l$-th level encoding volume $V_l$ at position $x$ [S1, unofficial]. Compute direction differences $\Delta d = \text{Concat}(d_1 - d, \dots, d_N - d)$, where $d$ is the ray direction under the reference view and $d_i$ are ray directions from source views [S1, unofficial]. Regress volume density $\sigma$ and hidden features $f_h$ using $MLP_1$:
    $$ \sigma, f_h = MLP_1(f_v, \Delta d) $$
    where $MLP_1$ is a two-layer MLP [S1, unofficial].
4.  **Radiance Field Reconstruction:** Obtain source view colors $c_i$ and image features $f_i$ at the projected position of location $x$ in the $i$-th source view [S1, unofficial]. Regress blending weights $w_i$ for source view colors using $MLP_2$:
    $$ w_i = MLP_2(\Delta d, f_h, c_i, f_i) $$
    [S1, unofficial]. Blend color $r$ via soft-argmax:
    $$ r = \frac{\sum_{i=1}^N \exp(w_i)c_i}{\sum_{i=1}^N \exp(w_i)} $$
    [S1, unofficial].
5.  **Volume Rendering:** Perform differentiable ray marching based on reconstructed radiance fields $\sigma_l, r_l$ [S1, unofficial]. For level $l$, calculate pixel color $\tilde{c}_l$ and depth $\tilde{d}_l$ by accumulating radiance of sampling points $s_b \in S^B_l$:
    $$ \tilde{c}_l = \sum_{k=1}^{|S^B_l|} \tau_k (1 - \exp(-\sigma_k)) r_k $$
    $$ \tilde{d}_l = \frac{\sum_{k=1}^{|S^B_l|} \sigma_k z_k}{\sum_{k=1}^{|S^B_l|} \sigma_k} $$
    where $\tau_k = \exp(-\sum_{j=1}^{k-1} \sigma_j)$ is volume transmittance and $z_k$ is the depth value of point $s_b \in S^B_l$ in the reference view [S1, unofficial].
6.  **Final Synthesis:** Combine the reconstructed radiance fields from all scales to perform final volume rendering for view synthesis [S1, unofficial]. During training, the pixel is rendered at each level to facilitate the acquisition of multi-scale geometric information [S1, unofficial]. Conversely, during testing, the pixel is solely rendered at the final level [S1, unofficial].

**Parameters:**
*   $N$: The number of additional source images provided as input [S1, unofficial].
*   $L$: The number of levels in the feature pyramid and encoding volumes [S1, unofficial].
*   $R_l$: The depth range for sampling points at level $l$, which can differ per pixel [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** Building pyramid encoding volumes without depth prior guidance is a massive challenge for GPU memory usage and rendering rate, as it requires sampling enough points across the entire depth range for each scale volume [S1, unofficial].
*   **Scale Limitation:** A single-scale encoding volume is inadequate for scenes with diverse object sizes, as low-resolution volumes capture large structures while high-resolution volumes focus on small-scale details [S1, unofficial].

## Subtopics

### [Depth-Guided Adaptive Neighbor Feature Fusion](7569-depth-guided-adaptive-neighbor-feature-fusion.md)
A module that enhances point volume features by fusing features from nearby points on the same surface, selected adaptively using the predicted depth map. It addresses the inaccuracy of geometric information in point volume features caused by occlusion or lighting variations. It sets itself apart from standard feature aggregation by using the predicted depth map to guide the selection of neighbors on the *same* surface, rather than relying solely on spatial proximity or fixed sampling planes.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Building pyramid encoding volumes without depth prior guidance is a massive challenge for GPU memory usage [S1, unofficial].
*   **Measured Performance and Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Provides geometric information at all scales, addressing the limitation of single-scale volumes in scenes with diverse object sizes [S1, unofficial]. The low-resolution encoding volume provides more geometric information for large objects/structures, while the high-resolution encoding volume focuses on small-scale objects [S1, unofficial].
*   **Limitations:** High memory consumption if depth priors are not used to reduce depth ranges [S1, unofficial].
*   **When to use:** Scenes with diverse object sizes where single-scale volumes are inadequate [S1, unofficial].
*   **When not to use:** During testing, multi-scale rendering is disabled; the pixel is solely rendered at the final level to save computation [S1, unofficial].

## Background
The method was proposed by Jingliang Li, Qiang Zhou, Chaohui Yu, Zhengda Lu, Jun Xiao, Zhibin Wang, and Fan Wang [S1, unofficial]. It was presented at Conference’23, October 2023, Ottawa, Ontario, Canada [S1, unofficial]. The work is inspired by recent coarse-to-fine multi-view stereo (MVS) approaches [S1, unofficial]. It builds on [Radiance-field optimization](44-radiance-field-optimization.md) [G].

## Sources
[S1] Improved Neural Radiance Fields Using Pseudo-depth and Fusion, https://core.ac.uk/download/577699041.pdf, fetched 2026-10-30 (unofficial)
