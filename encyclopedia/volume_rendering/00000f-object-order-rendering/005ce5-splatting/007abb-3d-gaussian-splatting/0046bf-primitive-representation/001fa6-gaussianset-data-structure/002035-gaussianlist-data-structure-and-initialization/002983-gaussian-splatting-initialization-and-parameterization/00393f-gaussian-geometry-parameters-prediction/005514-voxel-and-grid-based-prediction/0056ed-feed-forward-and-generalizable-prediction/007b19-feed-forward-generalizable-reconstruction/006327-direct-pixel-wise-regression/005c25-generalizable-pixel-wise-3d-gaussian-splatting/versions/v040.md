# Generalizable Pixel-Wise 3D Gaussian Splatting

Also called: G-3DG, Generalizable 3D Gaussian Splatting, Generalizable 3D-Gaussians

## Overview
Generalizable Pixel-Wise 3D Gaussian Splatting (GPS-Gaussian) is a feed-forward method for real-time novel view synthesis of humans from sparse camera views [S1]. It predicts pixel-wise Gaussian parameter maps (position, color, rotation, scaling, opacity) for selected source views, unprojects them to 3D, aggregates them, and renders the target view using differentiable Gaussian splatting [S1]. Unlike original 3D Gaussian Splatting which requires per-subject optimization, or implicit methods like ENeRF that recompute modules for every novel view, GPS-Gaussian eliminates fine-tuning by regressing parameters directly from source images [S1]. It differs from sibling methods like [FineSplat](15257-finesplat.md) and [SparSplat](15813-sparsplat.md) by defining Gaussian parameters on 2D source view planes and using a joint depth estimation and regression pipeline optimized for diffuse human scenes [S1].

## How it works
**Inputs:** $N$ source RGB images $\{I_n\}_{n=1}^N$ with known camera poses $\{C_n\}_{n=1}^N$ and scene center $O$ [S1]. A target novel view camera pose $C_{tar}$ [S1].
**Outputs:** Rendered image $I_{tar}$ at the target viewpoint [S1].

**Data Structures:**
1.  **Feature Maps:** $f^s \in \mathbb{R}^{H/2^s \times W/2^s \times D_s}$ for $s \in \{1, 2, 3\}$ [S1].
2.  **Correlation Volume:** $C \in \mathbb{R}^{H/2 \times W/2 \times W/2}$ [S1].
3.  **Depth Maps:** $D_l, D_r \in \mathbb{R}^{H \times W}$ [S1].
4.  **Gaussian Parameter Maps:** Defined on the image plane for each foreground pixel $x$:
    *   Position Map: $M_p(x)$
    *   Color Map: $M_c(x)$
    *   Rotation Map: $M_r(x)$
    *   Scaling Map: $M_s(x)$
    *   Opacity Map: $M_\alpha(x)$
5.  **Gaussian Points:** Set $\mathbb{G} = \{g_k\}_k$ in 3D space, where each $g_k = (\mu_k, \Sigma_k, \alpha_k, S_k)$ [S2].

**Parameters:**
*   $S=3$: Number of feature scales [S1].
*   $\beta=0.8$: Weight for L1 loss [S1].
*   $\gamma=0.2$: Weight for SSIM loss [S1].
*   $\mu=0.9$: Exponential decay weight for depth supervision [S1].
*   Initial Learning Rate: $2 \times 10^{-4}$ (AdamW) [S1].
*   Batch Size: 2 [S1].
*   Input Resolution: $1024 \times 1024$ [S1].
*   $T$: Number of iterative depth estimation steps [S1].
*   $M \times M$: Patch size for Local Self-Attention [S2].

**Steps:**

1.  **View Selection:**
    Compute view vectors $V_n = C_n - O$ for all source views and $V_{tar} = C_{tar} - O$ for the target view [S1]. Calculate dot products between $V_{tar}$ and all $V_n$ [S1]. Select the two source views with the highest dot products as the working set: left view $I_l$ and right view $I_r$ [S1].

2.  **Feature Extraction:**
    Feed rectified source images $I_l, I_r$ into a shared image encoder $E_{img}$ [S1]. The encoder uses residual blocks and downsampling [S1]. The first convolution layer has kernel size $5 \times 5$ (changed from $7 \times 7$ in RAFT-Stereo), and batch normalization is replaced with group normalization [S1]. Extract dense feature maps $f^s_l, f^s_r \in \mathbb{R}^{H/2 \times W/2 \times D_s}$ for $s=1, 2, 3$, where $D_1=32, D_2=48, D_3=96$ [S1].
    $$ \langle \{f^s_l\}_{s=1}^3, \{f^s_r\}_{s=1}^3 \rangle = E_{img}(I_l, I_r) \quad \text{(Eq. 5 in S1)} $$

3.  **Cost Volume Construction:**
    Compute a 3D correlation volume $C$ from the finest feature maps $f^1_l, f^1_r$ using matrix multiplication [S1]:
    $$ C(f^1_l, f^1_r), \quad C_{ijk} = \sum_{h} (f^1_l)_{ijh} \cdot (f^1_r)_{ikh} \quad \text{(Eq. 6 in S1)} $$
    where $i,j$ are spatial coordinates and $k$ is the disparity index [S1].

4.  **Iterative Depth Estimation:**
    Predict a sequence of depth estimations $\{d^t_l\}_{t=1}^T$ and $\{d^t_r\}_{t=1}^T$ by looking up in volume $C$ [S1]. The final outputs $(d^T_l, d^T_r)$ are upsampled to full image resolution $(D_l, D_r)$ via convex upsampling [S1].
    $$ \langle D_l, D_r \rangle = \Phi_{depth}(f^1_l, f^1_r, K_l, K_r) \quad \text{(Eq. 7 in S1)} $$
    where $K_l, K_r$ are camera intrinsics [S1].

5.  **Geometric Feature Fusion:**
    Construct a depth encoder $E_{depth}$ taking $D_l$ (or $D_r$) as input to complement geometric awareness [S1]. Fuse image features from $E_{img}$ and spatial features from $E_{depth}$ using a U-Net like decoder $D_{parm}$ to regress Gaussian features $\Gamma \in \mathbb{R}^{H \times W \times D_G}$ [S1]:
    $$ \Gamma = D_{parm}(E_{img}(I) \oplus E_{depth}(D)) \quad \text{(Eq. 11 in S1)} $$
    where $\oplus$ denotes concatenation at all feature levels [S1].

6.  **Gaussian Parameter Map Generation:**
    For each foreground pixel $x$, predict parameters from $\Gamma(x)$ [S1]:
    *   **Position:** Unproject using predicted depth $D(x)$ and projection matrix $P$:
        $$ M_p(x) = \Pi^{-1}_P(x, D(x)) \quad \text{(Eq. 10 in S1)} $$
    *   **Color:** For diffuse human scenes, use source RGB directly:
        $$ M_c(x) = I(x) \quad \text{(Eq. 9 in S1)} $$
    *   **Rotation:** Predict via head $h_r$ and normalize:
        $$ M_r(x) = \text{Norm}(h_r(\Gamma(x))) \quad \text{(Eq. 12 in S1)} $$
    *   **Scaling:** Predict via head $h_s$ and apply Softplus:
        $$ M_s(x) = \text{Softplus}(h_s(\Gamma(x))) \quad \text{(Eq. 13 in S1)} $$
    *   **Opacity:** Predict via head $h_\alpha$ and apply Sigmoid:
        $$ M_\alpha(x) = \text{Sigmoid}(h_\alpha(\Gamma(x))) \quad \text{(Eq. 13 in S1)} $$

7.  **Aggregation and Rendering:**
    Unproject Gaussian parameter maps from both source views $I_l$ and $I_r$ to 3D space to create sets of 3D Gaussians [S1]. Aggregate the Gaussians from both views [S1]. Render the target viewpoint using differentiable Gaussian splatting [S1].

**Alternative Pipeline (G-3DG variant [S2]):**
For large scene generalization, the method may process image pairs $(I^i_r, I^{i+1}_r)$ with relative poses $T_{i \to i+1}$ [S2].
1.  **Epipolar Sampling:** For pixel $u^i$ in $F^i_r$, find epipolar line $\ell$ in $F^{i+1}_r$ [S2].
2.  **Feature Augmentation:** Concatenate sampled features with positional encoding of depth:
    $$ S(F^{i+1}_r) = F^{i+1}_r[u^{i+1}_\ell] \oplus \mathcal{PE}(D^{i+1}_\ell) \quad \text{(Eq. 3 in S2)} $$
3.  **Cross-Attention:** Compute per-pixel correspondence:
    $$ \hat{F}^i_r = F^i_r + \mathcal{CA}(q=F^i_r, k=S(F^{i+1}_r), v=S(F^{i+1}_r)) \quad \text{(Eq. 4 in S2)} $$
4.  **Local Self-Attention (LSA):** Split $\hat{F}^i_r$ into $M \times M$ patches [S2]. Apply self-attention $\mathcal{SA}$ to each patch independently [S2]. Add positional encoding $\mathcal{PE}(H,W)$:
    $$ \tilde{F}^i_r = \mathcal{LSA}(\hat{F}^i_r) = \hat{F}^i_r + \begin{bmatrix} \mathcal{SA}(\hat{F}^i_{r,1,1}) & \cdots \\ \vdots & \ddots \end{bmatrix} + \mathcal{PE}(H, W) \quad \text{(Eq. 5 in S2)} $$
5.  **Gaussian Prediction:** Predict Gaussian points $G_i$ from $\tilde{F}^i_r$ following pixelSplat implementation [S2].
6.  **Concatenation:** Concatenate all Gaussian points generated by image pairs:
    $$ \mathbb{G} = \{G_1, G_2, ..., G_{N-1}\} \quad \text{(Eq. 6 in S2)} $$

**Training:**
Jointly train the depth estimation module and Gaussian parameter regression module on human scan data [S1].
*   **Rendering Loss:**
    $$ L_{render} = \beta L_{mae} + \gamma L_{ssim} \quad \text{(Eq. 14 in S1)} $$
*   **Depth Supervision Loss:**
    $$ L_{disp} = \sum_{t=1}^T \mu^{T-t} \|d^{gt} - d^t\|_1 \quad \text{(Eq. 15 in S1)} $$
*   **Total Loss:**
    $$ L = L_{render} + L_{disp} $$
Pre-train the depth estimation module for 40k iterations to mitigate unstable depth estimation in early steps [S1].

## Operating characteristics
*   **Time Complexity:** The source view computation (depth estimation and Gaussian parameter map regression) dominates the runtime [S1]. Novel view rendering is extremely fast [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** On an RTX 3090 GPU with $1024 \times 1024$ source images, the source view computation takes 14 ms, and novel view rendering takes 0.8 ms per view [S1]. For 10 concurrent novel views, total time is 35 ms [S1].
*   **Scaling:** Rendering multiple novel views is efficient because source view computation is shared; $T = T_{src} + n \times T_{novel}$ [S1].
*   **Strengths:** Real-time performance (2K resolution > 25 FPS); no per-subject optimization required; handles sparse camera setups better than original 3D-GS; robust to occlusion via learned human priors [S1].
*   **Limitations:** Performance depends on the quality of depth estimation; unstable depth estimation in early training impacts Gaussian regression [S1].
*   **When to use:** Real-time novel view synthesis of humans from sparse views where instant inference is required [S1].
*   **When not to use:** Limited to diffuse human scenes due to direct RGB color mapping [S1].

## Background
GPS-Gaussian was introduced in 2024 by Zheng et al. [S1]. It addresses the limitations of original 3D Gaussian Splatting, which requires per-subject optimization taking several minutes and produces noisy results in sparse camera setups [S1]. It also improves upon implicit methods like ENeRF and IBRNet which recompute modules for every novel view [S1]. The method leverages human priors learned from large-scale human scan data (Twindom and THuman2.0) [S1].

## Sources
[S1] GPS-Gaussian: Generalizable Pixel-Wise 3D Gaussian Splatting for Real-Time Human Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.01861, fetched 2026-10-26
[S2] GGRt: Towards Pose-Free Generalizable 3D Gaussian Splatting in Real-Time, https://doi.org/10.1007/978-3-031-73209-6_19, fetched 2026-10-29
