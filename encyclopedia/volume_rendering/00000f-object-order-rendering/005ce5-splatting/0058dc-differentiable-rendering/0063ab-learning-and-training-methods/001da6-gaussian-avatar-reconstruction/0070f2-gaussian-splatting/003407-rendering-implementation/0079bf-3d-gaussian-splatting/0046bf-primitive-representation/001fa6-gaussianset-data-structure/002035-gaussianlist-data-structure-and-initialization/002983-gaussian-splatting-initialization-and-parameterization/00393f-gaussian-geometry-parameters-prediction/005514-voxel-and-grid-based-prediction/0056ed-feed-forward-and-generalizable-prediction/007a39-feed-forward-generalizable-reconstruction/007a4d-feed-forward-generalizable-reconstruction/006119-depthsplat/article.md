# DepthSplat
## Overview
DepthSplat is a feed-forward method for 3D Gaussian Splatting reconstruction that connects Gaussian splatting with depth estimation by leveraging pre-trained monocular depth features to augment multi-view feature matching [S1]. It solves the problem of robust multi-view depth prediction in challenging scenarios (occlusions, low-textured areas, non-Lambertian surfaces) where standard multi-view stereo fails, while avoiding the scale ambiguities inherent in monocular depth estimation [S1]. Unlike sibling methods such as TranSplat, which use monocular features to refine coarse depth and suffer from error propagation, DepthSplat combines cost volumes and monocular features early in the pipeline to ensure multi-view consistency and robustness [S1].

## How it works
**Inputs:** $N$ input images $\{I_i\}_{i=1}^N$ with corresponding projection matrices $\{P_i\}_{i=1}^N$, where $P_i \in \mathbb{R}^{3 \times 4}$ contains intrinsic and extrinsic parameters, and image dimensions $H \times W$ [S1].

**Outputs:** A set of 3D Gaussians $\mathcal{G} = \{\mu_j, \alpha_j, \Sigma_j, c_j\}_{j=1}^{H \times W}$ per input view, where $\mu_j$ is the mean (position), $\alpha_j$ is opacity, $\Sigma_j$ is covariance, and $c_j$ is color [S1]. These Gaussians are rendered into novel views via splatting [S1].

**Data Structures:**
*   **Features:** Per-view feature maps $F_i \in \mathbb{R}^{\frac{H}{s} \times \frac{W}{s} \times C_f}$ extracted by a Vision Transformer (ViT), where $s$ is the downsampling factor and $C_f$ is the feature dimension [S1].
*   **Cost Volume:** $C_i \in \mathbb{R}^{\frac{H}{s} \times \frac{W}{s} \times D}$, where $D$ is the number of depth candidates [S1].
*   **Depth Map:** $D_i \in \mathbb{R}^{H \times W}$, predicted dense per-pixel depth [S1].

**Parameters:**
*   **Downsampling factor $s$:** Controlled by the number of stride-2 $3 \times 3$ convolutions in the feature extraction backbone. $s=4$ if two convolutions are used; $s=8$ if three are used [S1].
*   **Depth candidates $D$:** Uniformly sampled from near/far depth ranges [S1].
*   **Multi-view Transformer:** Contains six stacked self- and cross-attention layers [S1].
*   **Neighbor Selection:** For $N > 2$ views, the top-2 nearest neighboring views are selected based on camera distance to the reference view [S1].

**Steps:**
1.  **Feature Extraction:** Encode each input image $I_i$ into feature maps $F_i$ using a ViT backbone (Monocular Branch) [S1].
2.  **Cost Volume Construction (Multi-View Branch):**
    a. For each reference view $i$, uniformly sample $D$ depth candidates $\{d_m\}_{m=1}^D$ from the near and far depth ranges [S1].
    b. For each neighboring view $j$, warp the feature map $F_j$ to view $i$ using the camera projection matrix $P_i$ and each depth candidate $d_m$ to obtain warped features $\{F_{j \to i}^m\}_{m=1}^D$ [S1].
    c. Measure feature correlations via dot-product between $F_i$ and the warped features $F_{j \to i}^m$ [S1].
    d. Stack correlations to form the cost volume $C_i \in \mathbb{R}^{\frac{H}{s} \times \frac{W}{s} \times D}$ for image $i$ [S1].
    e. If $N > 2$, select the top-2 nearest neighboring views based on camera distance to view $i$. Compute correlations only for these views and combine the correlation values by averaging [S1].
3.  **Feature Concatenation:** Concatenate the multi-view cost volumes $C_i$ with the extracted monocular features $F_i$ [S1].
4.  **Depth Regression:** Perform depth regression using a 2D U-Net architecture followed by a softmax layer to predict dense per-pixel depth $D_i$ [S1].
5.  **Gaussian Unprojection:** Unproject the predicted depth maps $D_i$ to 3D space using camera parameters $P_i$ to obtain Gaussian centers $\mu_j$ [S1].
6.  **Parameter Prediction:** Predict remaining Gaussian parameters (opacity $\alpha_j$, covariance $\Sigma_j$, color $c_j$) using an additional lightweight network/head in parallel with the depth regression [S1].
7.  **Rendering:** Render novel views using the splatting operation with the predicted 3D Gaussians [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_splat(input_images, projection_matrices, near, far, D, s):
    """
    input_images: List of N images, shape (H, W, 3)
    projection_matrices: List of N matrices, shape (3, 4)
    near, far: float, depth range bounds
    D: int, number of depth candidates
    s: int, downsampling factor
    """
    N = len(input_images)
    H, W = input_images[0].shape[:2]
    C_f = 256  # Feature dimension
    gaussians_per_view = []

    # Step 1: Feature Extraction using ViT with stride-2 convolutions [S1]
    features = []
    for img in input_images:
        feat = zeros((H // s, W // s, C_f))
        # Standard ViT encoder with stride-2 3x3 convolutions [S1]
        features.append(feat)

    # Step 2: Cost Volume Construction
    cost_volumes = []
    depth_candidates = linspace(near, far, D)
    for i in range(N):
        neighbors = get_neighbors(i, projection_matrices, N)
        C_i = zeros((H // s, W // s, D))
        count = 0
        for j in neighbors:
            F_j = features[j]
            warped_features = []
            for m, d_m in enumerate(depth_candidates):
                F_warped = zeros((H // s, W // s, C_f))
                for u in range(H // s):
                    for v in range(W // s):
                        pixel_hom = [u, v, 1.0]
                        ray_3d = multiply(inv(projection_matrices[i]), pixel_hom) * d_m
                        proj_2d = multiply(projection_matrices[j], ray_3d)
                        u_j, v_j = proj_2d[0] / proj_2d[2], proj_2d[1] / proj_2d[2]
                        F_warped[u, v] = bilinear_sample(F_j, u_j, v_j)
                warped_features.append(F_warped)
            warped_tensor = stack(warped_features, axis=-1)
            F_ref = features[i]
            F_ref_expanded = expand_dims(F_ref, axis=-1)
            corr = sum(F_ref_expanded * warped_tensor, axis=2)
            C_i += corr
            count += 1
        if count > 0:
            C_i = C_i / count
        cost_volumes.append(C_i)

    # Step 3 & 4: Concatenation & Depth Regression
    depth_maps = []
    gaussian_params = []
    for i in range(N):
        combined = concatenate(cost_volumes[i], features[i], axis=-1)
        # Step 4: Depth regression via 2D U-Net and softmax [S1]
        logits = zeros((H // s, W // s, D))
        # 2D U-Net forward pass [G]
        probs = softmax(logits, axis=-1)
        depth_map = weighted_sum(probs, depth_candidates)
        depth_map_full = zeros((H, W))
        # Upsample to full resolution [G]
        depth_maps.append(depth_map_full)
        # Step 6: Predict remaining parameters in parallel [S1]
        params = zeros((H // s, W // s, 4))
        # Lightweight head forward pass [G]
        gaussian_params.append(params)

    # Step 5: Unprojection
    for i in range(N):
        centers = zeros((H, W, 3))
        for u in range(H):
            for v in range(W):
                pixel_hom = [u, v, 1.0]
                ray_3d = multiply(inv(projection_matrices[i]), pixel_hom)
                depth_val = depth_maps[i][u, v]
                centers[u, v] = ray_3d * depth_val
        gaussians_per_view.append(build_gaussians(centers, gaussian_params[i]))

    return gaussians_per_view

def get_neighbors(ref_idx, projection_matrices, N):
    """Returns indices of top-2 nearest neighbors based on camera distance [S1]."""
    if N <= 2:
        return [j for j in range(N) if j != ref_idx]
    distances = [camera_distance(projection_matrices[ref_idx], projection_matrices[j]) for j in range(N) if j != ref_idx]
    sorted_indices = sorted(range(len(distances)), key=lambda k: distances[k])
    return [sorted_indices[k] for k in range(2)]

def build_gaussians(centers, params):
    """Assembles Gaussian objects from centers and predicted parameters [S1]."""
    return [Gaussian(mu=centers[u, v], alpha=params['alpha'][u, v], 
                     sigma=params['sigma'][u, v], color=params['color'][u, v]) 
            for u in range(centers.shape[0]) for v in range(centers.shape[1])]
```

**Edge Cases and Pitfalls:**
*   **Occlusions, Low-Texture, Non-Lambertian Surfaces:** Multi-view depth estimation fails in these areas [S1]. DepthSplat mitigates this by augmenting multi-view cost volumes with monocular features [S1].
*   **Scale Ambiguity:** Monocular depth estimation suffers from scale ambiguities across multiple views [S1]. DepthSplat maintains multi-view consistency by using monocular features only as an augmentation to multi-view matching, not as the primary depth source [S1].
*   **Error Propagation:** Unlike TranSplat, which refines coarse depth with monocular features (vulnerable to error propagation), DepthSplat combines cost volume and monocular features early to avoid this issue [S1].

## Subtopics

### [Gaussian Graph Network](18863-gaussian-graph-network.md)
A feed-forward method that generates efficient and generalizable 3D Gaussian representations from multi-view images by modeling relations between Gaussian groups from different views using a Gaussian Graph structure. It solves the problem of artifacts and excessive memory costs caused by previous methods that simply combine pixel-aligned Gaussians from multiple views without capturing their inter-view relations. Unlike sibling methods that treat multi-view Gaussians as independent sets, GGN performs message passing and aggregation at the Gaussian level, allowing each Gaussian to benefit from connected groups in other views.

## Operating characteristics
*   **Time Complexity:** The method is feed-forward, enabling fast reconstruction [S1]. Reconstruction speed is 0.6 seconds for 12 input views at 512x960 resolution [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Achieves state-of-the-art performance on ScanNet, RealEstate10K, and DL3DV datasets [S1].
*   **Training Cost:** Cheaper to train than methods like GS-LRM; trained in 2 days with 4 GPUs compared to 64 A100 GPUs for GS-LRM [S1].
*   **Strengths:** Robustness in challenging scenarios (low-texture, reflective surfaces) due to monocular feature augmentation; multi-view consistency maintained; efficient training and inference [S1].
*   **Limitations:** Relies on pre-trained monocular depth features; performance may degrade if the monocular features are poor; limited to scenarios where camera poses are known [S1].
*   **When to Use:** Large-scale scene reconstruction from multiple views (e.g., 12 views) where robustness to textureless regions is required [S1].
*   **When Not to Use:** Single-image reconstruction (DepthSplat targets multi-view); scenarios with unknown camera poses [S1].

## Background
DepthSplat was introduced to connect Gaussian splatting and depth estimation, studying their interactions [S1]. It addresses the limitations of traditional multi-view stereo (which fails in occlusions, low-textured areas, and non-Lambertian surfaces) and monocular depth estimation (which suffers from scale ambiguities) by leveraging pre-trained monocular depth features to augment multi-view feature matching [S1]. The method was validated on large-scale datasets including TartanAir, ScanNet, RealEstate10K, and DL3DV [S1]. It also demonstrates that Gaussian splatting can serve as an unsupervised pre-training objective for learning powerful depth models from large-scale multi-view posed datasets [S1].

## Sources
[S1] DepthSplat: Connecting Gaussian Splatting and Depth, https://doi.org/10.1109/cvpr52734.2025.01534, fetched 2026-10-26
