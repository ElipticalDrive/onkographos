# DepthSplat


## Overview
DepthSplat is a feed-forward method for 3D Gaussian Splatting reconstruction that connects Gaussian splatting with depth estimation by leveraging pre-trained monocular depth features to augment multi-view feature matching [S1]. It solves the problem of artifacts and scale ambiguities in multi-view reconstruction by using monocular features only as an augmentation to multi-view matching, rather than relying on them for coarse depth refinement [S1]. Unlike TranSplat, which refines coarse depth and is vulnerable to error propagation, DepthSplat combines cost volumes and monocular features early in the pipeline [S1]. Unlike GS-LRM, which discards explicit feature matching and requires massive compute, DepthSplat uses feature matching and is significantly cheaper to train [S1].

## How it works
**Inputs:** $N$ input images $\{I_i\}_{i=1}^N$ with corresponding projection matrices $\{P_i\}_{i=1}^N$, where $P_i \in \mathbb{R}^{3 \times 4}$ contains intrinsic and extrinsic parameters [S1].
**Outputs:** A set of 3D Gaussians $\mathcal{G} = \{\mu_j, \alpha_j, \Sigma_j, c_j\}$ for each pixel $j$ in the reference views, and rendered novel views [S1].

**Data Structures:**
1.  **Monocular Features:** Extracted per-view using a Vision Transformer (ViT). Dimensions: $H/s \times W/s \times C$, where $C$ is the feature dimension and $s$ is the downsampling factor [S1].
2.  **Cost Volume:** $C_i \in \mathbb{R}^{H/s \times W/s \times D}$ for each view $i$, where $D$ is the number of depth candidates [S1].
3.  **Depth Map:** $D_i \in \mathbb{R}^{H \times W}$, dense per-pixel depth predicted by the U-Net [S1].
4.  **Gaussian Parameters:** Predicted in parallel for each pixel: mean $\mu_j \in \mathbb{R}^3$, opacity $\alpha_j \in \mathbb{R}$, covariance $\Sigma_j \in \mathbb{R}^{3 \times 3}$ (or parameterized equivalent), and color $c_j \in \mathbb{R}^3$ [S1].

**Numbered Steps:**
1.  **Monocular Feature Extraction:** For each input image $I_i$, extract per-view features $F_i$ using a pre-trained ViT (Monocular Branch) [S1].
2.  **Cost Volume Construction (Multi-View Branch):**
    a. For each view $i$, uniformly sample $D$ depth candidates $\{d_m\}_{m=1}^D$ from the near and far depth ranges [S1].
    b. For each neighboring view $j$ (selected as top-2 nearest if $N>2$), warp the features $F_j$ to view $i$ using $P_i$ and each depth candidate $d_m$ to obtain warped features $\{F_{j \to i}^m\}_{m=1}^D$ [S1].
    c. Measure feature correlations via dot-product between $F_i$ and warped features $F_{j \to i}^m$ [S1].
    d. Stack correlations to build cost volume $C_i$ of size $H/s \times W/s \times D$ [S1].
    e. If $N > 2$, compute correlations for the top-2 nearest views and combine values with averaging [S1].
3.  **Feature Concatenation:** Concatenate the multi-view cost volumes $C_i$ with the extracted monocular features [S1].
4.  **Depth Regression:** Perform depth regression using a 2D U-Net architecture followed by a softmax layer to predict dense per-pixel depth $D_i$ [S1].
5.  **Gaussian Unprojection:** Unproject the predicted depth maps $D_i$ to 3D space using camera parameters $P_i$ to obtain Gaussian centers $\mu_j$ [S1].
6.  **Parameter Prediction:** Predict remaining Gaussian parameters (opacity $\alpha_j$, covariance $\Sigma_j$, color $c_j$) using an additional lightweight network/head in parallel with the depth regression [S1].
7.  **Rendering:** Render novel views using the splatting operation with the predicted 3D Gaussians [S1].

**Formulas:**
*   **Cost Volume Correlation:** $C_i(u,v,m) = F_i(u,v) \cdot F_{j \to i}^m(u,v)$, where $\cdot$ denotes the dot-product over the channel dimension [S1].
*   **Depth Prediction:** $D_i(u,v) = \sum_{m=1}^D \text{softmax}(L_i(u,v,m)) \cdot d_m$, where $L_i$ is the U-Net output logits and $d_m$ are the sampled depth candidates [S1].
*   **Gaussian Unprojection:** $\mu_j = P_i^{-1}([u, v, 1, 1]^\top \cdot D_i(u,v))$, mapping 2D pixel coordinates and predicted depth to 3D space [G].

**Parameters:**
*   **Downsampling factor $s$:** Controlled by the number of stride-2 $3 \times 3$ convolutions in the feature extraction. $s=4$ if two convolutions are used; $s=8$ if three are used [S1].
*   **Depth candidates $D$:** Uniformly sampled from near/far depth ranges [S1].
*   **Multi-view Transformer:** Contains six stacked self- and cross-attention layers [S1].
*   **Neighbor views:** For $N > 2$, the top-2 nearest neighboring views are selected based on camera distance to the reference view [S1].

**Edge Cases and Pitfalls:**
*   **Occlusions, Low-texture, Non-Lambertian:** Multi-view depth estimation fails in these areas. DepthSplat mitigates this by augmenting multi-view cost volumes with monocular features [S1].
*   **Scale Ambiguity:** Monocular depth estimation suffers from scale ambiguities. DepthSplat maintains multi-view consistency by using monocular features only as an augmentation to multi-view matching [S1].
*   **Error Propagation:** Unlike TranSplat, which uses monocular features to refine coarse depth (vulnerable to error propagation), DepthSplat combines cost volume and monocular features early [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def depthsplat(input_images, projection_matrices, near=1.0, far=100.0):
    N = len(input_images)
    H, W, _ = input_images[0].shape
    s = 4  # Downsampling factor (4 or 8 based on stride-2 conv count)
    D = 128  # Number of depth candidates
    C = 256  # Feature dimension (Not given in the sources.)

    # 1. Monocular Feature Extraction
    monocular_features = []
    for i in range(N):
        # Pre-trained ViT forward pass
        # Output shape: (H//s, W//s, C)
        F_i = extract_monocular_features(input_images[i])
        monocular_features.append(F_i)

    # 2. Cost Volume Construction
    cost_volumes = []
    for i in range(N):
        # Select top-2 nearest neighbors based on camera distance
        if N > 2:
            cam_centers = np.array([P[:3, 3] for P in projection_matrices])
            dists = np.linalg.norm(cam_centers - cam_centers[i], axis=1)
            dists[i] = np.inf
            neighbor_indices = np.argsort(dists)[:2]
        else:
            neighbor_indices = [j for j in range(N) if j != i]

        # Sample depth candidates uniformly
        depth_candidates = np.linspace(near, far, D)

        # Initialize cost volume accumulator
        C_i = np.zeros((H//s, W//s, D))

        for j in neighbor_indices:
            F_j = monocular_features[j]
            warped_correlations = np.zeros((H//s, W//s, D))
            for m, d_m in enumerate(depth_candidates):
                # Plane-sweep warping: project pixels from view i at depth d_m to view j
                # F_{j->i}^m = warp(F_j, P_i, d_m)
                F_warped = warp_plane_sweep(F_j, projection_matrices[i], d_m, H//s, W//s)
                # Dot-product correlation
                corr = np.sum(F_i * F_warped, axis=-1) # Shape: (H//s, W//s)
                warped_correlations[:, :, m] = corr
            C_i += warped_correlations

        # Average correlations across selected neighbors
        C_i = C_i / len(neighbor_indices)
        cost_volumes.append(C_i)

    # 3. Concatenation and Depth Regression
    predicted_depths = []
    gaussian_params = []

    for i in range(N):
        # Concatenate cost volume and monocular features along channel dim
        combined = np.concatenate([cost_volumes[i], monocular_features[i]], axis=-1)

        # 2D U-Net architecture followed by softmax layer
        # U-Net outputs logits of shape (H//s, W//s, D)
        depth_logits = u_net_forward(combined)
        depth_probs = softmax(depth_logits, axis=-1)

        # Weighted sum to get dense depth map
        D_i = np.sum(depth_probs[..., np.newaxis] * depth_candidates, axis=-1)
        predicted_depths.append(D_i)

        # Parallel head predicts remaining Gaussian parameters
        # Input: combined features or depth map
        params = gaussian_prediction_head(combined)
        gaussian_params.append(params)

    # 4. Unprojection and Gaussian Generation
    gaussians = []
    for i in range(N):
        D_i = predicted_depths[i]
        P_i = projection_matrices[i]
        params = gaussian_params[i]
        # Unproject depth to 3D centers and assemble Gaussians
        G_i = unproject_depth_to_gaussians(D_i, P_i, params, H, W)
        gaussians.append(G_i)

    return gaussians

def render_novel_view(gaussians, target_camera):
    # Differentiable 2D Gaussian rasterization
    image = splatting_rasterize(gaussians, target_camera)
    return image

# Helper definitions
def extract_monocular_features(image):
    # Pre-trained ViT forward pass. Returns feature map of shape (H//s, W//s, C).
    # Not given in the sources.
    return np.zeros((H//s, W//s, C))

def warp_plane_sweep(F_j, P_i, depth, H_feat, W_feat):
    # Standard plane-sweep warping using inverse projection matrices [G]
    # Not given in the sources.
    return np.zeros_like(F_j)

def u_net_forward(x):
    # Standard 2D U-Net encoder-decoder with skip connections [G]
    # Not given in the sources.
    return np.zeros((x.shape[0], x.shape[1], 128))

def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def gaussian_prediction_head(x):
    # Lightweight network predicting alpha, Sigma, c in parallel [G]
    # Not given in the sources.
    return np.zeros((x.shape[0], x.shape[1], 10))

def unproject_depth_to_gaussians(D_i, P_i, params, H, W):
    # Unproject depth map D_i using P_i to get 3D centers mu
    # Assemble with alpha, Sigma, c from params
    # Not given in the sources.
    return []

def splatting_rasterize(gaussians, target_camera):
    # Differentiable 2D Gaussian rasterization [G]
    # Not given in the sources.
    return np.zeros((H, W, 3))
```

## Subtopics

### [Gaussian Graph Network](18863-gaussian-graph-network.md)
Gaussian Graph Network (GGN) is a feed-forward method that generates efficient and generalizable 3D Gaussian representations from multi-view images by modeling relations between Gaussian groups from different views using a Gaussian Graph structure. It solves the problem of artifacts and excessive memory costs caused by previous methods that simply combine pixel-aligned Gaussians from multiple views without capturing their inter-view relations. Unlike sibling methods that treat multi-view Gaussians as independent sets, GGN performs message passing and aggregation at the Gaussian level, allowing each Gaussian to benefit from connected groups in other views.

## Operating characteristics
*   **Reconstruction Speed:** 0.6 seconds for feed-forward reconstruction from 12 input views at 512x960 resolution [S1].
*   **Training Cost:** Trained in 2 days with 4 GPUs, compared to GS-LRM which requires 64 A100 GPUs for 2 days [S1].
*   **Scalability:** For $N > 2$ views, computation is tractable by selecting only the top-2 nearest neighboring views for cross-attention [S1].
*   **Strengths:** Robust to challenging situations (low-textured regions, reflective surfaces) due to monocular feature augmentation; efficient training; state-of-the-art performance on ScanNet, RealEstate10K, and DL3DV [S1].
*   **Limitations:** Relies on pre-trained monocular depth model features; multi-view depth estimation still fundamentally limited by occlusions and non-Lambertian surfaces, though mitigated [S1].
*   **When to Use:** Large-scale scene reconstruction from multiple views where efficiency and robustness are required [S1].

## Background
DepthSplat was introduced to connect Gaussian splatting and depth estimation, studying their interactions [S1]. It addresses the isolation of these two fields by leveraging pre-trained monocular depth features to augment multi-view feature matching [S1]. The method was validated on large-scale datasets including TartanAir, ScanNet, RealEstate10K, and DL3DV [S1]. It also demonstrates that Gaussian splatting can serve as an unsupervised pre-training objective for learning powerful depth models from large-scale multi-view posed datasets [S1].

## Sources
[S1] DepthSplat: Connecting Gaussian Splatting and Depth, https://doi.org/10.1109/cvpr52734.2025.01534, fetched 2026-10-26
