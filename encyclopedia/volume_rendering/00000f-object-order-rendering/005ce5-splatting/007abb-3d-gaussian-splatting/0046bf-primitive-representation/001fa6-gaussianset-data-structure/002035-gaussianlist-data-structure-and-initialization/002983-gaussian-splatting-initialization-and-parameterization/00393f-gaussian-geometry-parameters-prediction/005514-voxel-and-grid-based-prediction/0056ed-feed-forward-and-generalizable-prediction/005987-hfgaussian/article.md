# HFGaussian

Also called: Human Feature Gaussian

## Overview
HFGaussian is a generalizable, feed-forward framework for real-time 3D human avatar reconstruction that simultaneously estimates photometric appearance, geometric structure, and integrated biomechanical features (3D pose, 3D keypoints, and dense pose) from sparse input images [S1]. It distinguishes itself from sibling methods by decoupling human feature representation from standard Gaussian parameters via "feature splatting," allowing different frequencies of human attributes to be optimized independently, and by leveraging a subset of Gaussians as a point cloud for direct pose regression without per-subject fine-tuning [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** $N$ sparse source RGB images $I_l, I_r$ (typically $N=2$ nearest views, resolution $H \times W$) and their corresponding camera parameters [S1].
*   **Output:** A set of 3D Gaussians $\mathcal{G}$ representing the human, rendered novel view images, 3D pose keypoints, and continuous surface embeddings (dense pose) [S1].

**Data Structures:**
The scene is represented as a set of 3D Gaussians $\mathcal{G} = \{X, c, r, s, \alpha, f\}$ [S1]:
*   $X \in \mathbb{R}^3$: 3D position.
*   $c \in \mathbb{R}^3$: Color (RGB).
*   $r \in \mathbb{R}^4$: Rotation (quaternion).
*   $s \in \mathbb{R}^3$: Scaling.
*   $\alpha \in [0, 1]$: Opacity.
*   $f \in \mathbb{R}^k$: Human feature vector (decoded to continuous surface embeddings) [S1].

**Method Steps:**

1.  **Feature Extraction:** Select the two nearest source views, $I_l$ and $I_r$ [S1]. Feed them into a shared image encoder $\epsilon_{img}$ to generate multiscale image features $f_l^s$ and $f_r^s$ for each scale $s$ [S1].

2.  **Depth Estimation:** Generate a cost volume $C$ by correlating the feature maps $(f_l^s, f_r^s)$ of the source views [S1]. Use an iterative update mechanism on $C$ to estimate depth maps $D_l$ and $D_r$ corresponding to each source view [S1].

3.  **Gaussian Feature Generation:** Encode the depth maps $D_l, D_r$ using an encoder $\epsilon_{depth}$ [S1]. Combine the encoded depth features with the image features $f_{l/r}^s$ and pass them through a U-Net-like decoder $\epsilon_{params}$ to generate a Gaussian feature map $\Gamma$ [S1]:
    $$ \Gamma = \epsilon_{params}(\epsilon_{img}(I) \oplus \epsilon_{depth}(I)) $$
    where $\oplus$ represents concatenation [S1].

4.  **Parameter Prediction:** Use four separate convolutional prediction heads on $\Gamma$ to estimate Gaussian parameter maps for foreground pixels $x$ [S1]:
    *   Rotation map $M_r$
    *   Scaling map $M_s$
    *   Opacity map $M_\alpha$
    *   Human feature map $M_f$
    
    The feature map is defined as:
    $$ M_f = \text{Sigmoid}(h_f(\Gamma(x))) $$
    where $h_f$ is the feature head [S1].
    
    Map 2D pixel coordinates $x$ to 3D space $X$ using predicted depth and camera parameters via $M_p$ [S1]. Set color $c$ directly from source image RGB values via $M_c$ [S1].

5.  **Pose Regression Network:** Generate point clouds $P_l, P_r$ from depth maps $D_l, D_r$ and camera parameters [S1]. Extract human point clouds using 2D masks [S1]. Combine point clouds from both views into a single context [S1]. Randomly sample 2048 points to form point cloud $P_c$ [S1]. Input $P_c$ into a pose regression network (based on DGCNN and PointNet) to estimate 3D pose keypoints [S1].

6.  **Feature Splatting (Rendering Human Features):** To render human features, splat Gaussian features $f_i$ in the image plane and blend using alpha composition [S1]:
    $$ f_p = \sum_{i \in N} f_i \alpha'_i \prod_{j=1}^{i-1} (1 - \alpha'_j) $$
    where $N$ is the set of splatted Gaussians, and $\alpha'_i$ is the resulting alpha from opacity $\alpha_i$ multiplied by the 2D Gaussian [S1]. Decode the blended feature vectors $f_p$ using an MLP with two linear layers (ReLU activation) followed by a final sigmoid layer to render continuous surface embeddings [S1].

7.  **Photometric Rendering:** Project Gaussians into 2D space using view transformation matrix $W$ and Jacobian $J$ of the affine approximation of the projective transform [S1]. Calculate the 2D covariance matrix $\Sigma'$:
    $$ \Sigma' = J W \Sigma W^T J^T $$
    where $\Sigma$ is the 3D covariance matrix [S1]. Render final pixel colors $C$ using alpha blending:
    $$ C = \sum_{i \in N} c_i \alpha'_i \prod_{j=1}^{i-1} (1 - \alpha'_j) $$
    where $c_i$ is the learned color and $\alpha'_i$ is opacity $\alpha_i$ multiplied by the 2D Gaussian [S1].

**Training:** The model is trained in two stages [S1]. Train the depth estimator module on both source views for 40,000 iterations [S1]. Jointly train the Gaussian parameter estimator, feature estimator MLP, and 3D pose estimator for 100,000 iterations [S1].

**Loss Function:** The combined loss is:
$$ \mathcal{L} = \mathcal{L}_{image} + \mathcal{L}_{depth} + \mathcal{L}_{pose} + \mathcal{L}_{feature} $$
*   $\mathcal{L}_{image} = \beta \mathcal{L}_{MAE} + \gamma \mathcal{L}_{SSIM}$ with $\beta=1.6, \gamma=0.4$ [S1].
*   $\mathcal{L}_{depth} = \sum_{t=1}^{T} \mu^{T-t} \|d_{gt} - d_t\|_1$ with $\mu=0.9$ [S1].
*   $\mathcal{L}_{pose}$ is the L2 loss between ground truth and estimated 3D keypoints [S1].
*   $\mathcal{L}_{feature}$ is the L1 loss between ground truth and predicted human features (continuous surface embeddings) [S1].

**Parameters:** Learning rate: $2 \times 10^{-4}$ [S1]. Weight decay: $1 \times 10^{-5}$ [S1]. Batch size: 4 [S1]. Dataset resolution: $512 \times 512$ [S1]. Source views: 8 images rendered in a circle at 45-degree intervals [S1]. Target views: 3 random viewpoints [S1]. Keypoints: 19 (nose, neck, shoulders, elbows, wrists, pelvis, hips, knees, ankles, eyes, ears) [S1].

## Operating characteristics
*   **Performance:** Achieves 25 FPS rendering speed [S1].
*   **Accuracy:** Achieves a PSNR of 32.43 on novel view synthesis, closely matching GPS-Gaussian's 32.55 [S1].
*   **Strengths:** Generalizes to unseen human data without fine-tuning; simultaneously estimates RGB, 3D pose, and dense pose; integrates biomechanical features directly via Gaussian splatting [S1].
*   **Limitations:** Performance depends on the accuracy of the initial depth estimation [S1].
*   **When to use:** Real-time 3D human avatar reconstruction for AR/VR where biomechanical data (pose/dense pose) is required alongside visual fidelity [S1].
*   **When not to use:** When per-subject optimization is acceptable and higher visual fidelity is prioritized over real-time inference speed [S1].

## Background
HFGaussian was introduced by Arnab Dey, Cheng-You Lu, Andrew I. Comport, Jean Martinet, Srinath Sridhar, and Chin-Teng Lin in arXiv:2411.03086v1 on November 5, 2024 [S1]. It builds on GPS-Gaussian [S1] to address the limitation that existing Gaussian splatting methods for humans either rely on parametric body models (SMPL/STAR) or fail to incorporate underlying biomechanical features [S1]. It is implemented using PyTorch and the AdamW optimizer [S1].

## Sources
[S1] HFGaussian: Learning Generalizable Gaussian Human with Integrated Human Features, https://doi.org/10.48550/arXiv.2411.03086, fetched 2026-10-26
