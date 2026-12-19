# DepthSplat


## Overview
DepthSplat is a feed-forward method for 3D Gaussian Splatting reconstruction that connects multi-view depth estimation with Gaussian splatting by leveraging pre-trained monocular depth features to augment multi-view feature matching [S1]. It solves the problem of robust depth prediction in challenging scenarios (occlusions, low-textured areas, non-Lambertian surfaces) where standard multi-view stereo fails, while avoiding the scale ambiguities inherent in monocular depth estimation [S1]. Unlike sibling methods that either discard explicit feature matching (e.g., GS-LRM) or use monocular features only to refine coarse depth (e.g., TranSplat), DepthSplat combines cost volumes and monocular features early in the pipeline, enabling robust multi-view depth prediction and efficient feed-forward 3D Gaussian reconstruction [S1].

## How it works
**Inputs:** A set of $N$ input images $\{I_i\}_{i=1}^N$ with corresponding projection matrices $\{P_i\}_{i=1}^N$ [S1]. Each image $I_i \in \mathbb{R}^{H \times W \times 3}$ [S1]. The projection matrices $P_i \in \mathbb{R}^{3 \times 4}$ are computed from intrinsic and extrinsic camera parameters [S1].

**Outputs:** A set of 3D Gaussian primitives $\mathcal{G} = \{(\mu_j, \alpha_j, \Sigma_j, c_j)\}$ for each pixel location, where $\mu_j$ is the 3D position, $\alpha_j$ is opacity, $\Sigma_j$ is the covariance matrix, and $c_j$ is the color [S1].

**Data Structures:**
1.  **Monocular Features:** Extracted per-view using a Vision Transformer (ViT) [S1]. Shape: $\mathbb{R}^{N \times \frac{H}{s} \times \frac{W}{s} \times C}$, where $s$ is the downsampling factor and $C$ is the feature dimension [S1].
2.  **Cost Volumes:** For each view $i$, a 3D volume $C_i \in \mathbb{R}^{\frac{H}{s} \times \frac{W}{s} \times D}$, where $D$ is the number of depth candidates [S1].
3.  **Multi-View Aware Features:** Output of the Multi-View Transformer, shape $\mathbb{R}^{N \times \frac{H}{s} \times \frac{W}{s} \times C}$ [S1].
4.  **Depth Maps:** Dense per-pixel depth $D_i \in \mathbb{R}^{H \times W}$ predicted by the 2D U-Net [S1].

**Parameters:**
*   $N$: Number of input views.
*   $D$: Number of uniformly sampled depth candidates.
*   $s$: Downsampling factor. Controlled by the number of stride-2 $3 \times 3$ convolutions in feature extraction. $s=4$ if two convolutions are used; $s=8$ if three are used [S1].
*   Multi-View Transformer: Contains six stacked self- and cross-attention layers [S1].

**Steps:**
1.  **Monocular Feature Extraction:** For each input image $I_i$, extract per-view features $F_i$ using a pre-trained ViT-based monocular depth model [S1].
2.  **Depth Candidate Sampling:** For each view $i$, uniformly sample $D$ depth candidates $\{d_m\}_{m=1}^D$ from predefined near and far depth ranges [S1].
3.  **Feature Warping:** For each view $i$ and each neighboring view $j$, warp the features $F_j$ to view $i$ using the projection matrix $P_i$ and each depth candidate $d_m$ [S1]. This produces warped features $\{F_{j \to i}^m\}_{m=1}^D$ corresponding to the reference feature $F_i$ [S1].
4.  **Cost Volume Construction:** Measure feature correlations between $F_i$ and the warped features $F_{j \to i}^m$ using the dot-product operation [S1]. Stack these correlations to form the cost volume $C_i \in \mathbb{R}^{\frac{H}{s} \times \frac{W}{s} \times D}$ for image $i$ [S1].
5.  **Multi-View Selection (if $N > 2$):** Select the top-2 nearest neighboring views for each reference view $i$ based on camera distance [S1]. Compute correlations only for these selected views [S1]. Combine the correlation values from the selected views by averaging [S1].
6.  **Feature Concatenation:** Concatenate the multi-view cost volumes $C_i$ with the extracted monocular features $F_i$ [S1].
7.  **Depth Regression:** Perform depth regression on the concatenated features using a 2D U-Net architecture followed by a softmax layer to predict dense per-pixel depth maps $D_i$ [S1].
8.  **3D Unprojection:** Unproject the predicted depth maps $D_i$ to 3D space using the camera parameters $P_i$ to obtain the Gaussian centers $\mu_j$ [S1].
9.  **Parameter Prediction:** Predict the remaining Gaussian parameters (opacity $\alpha_j$, covariance $\Sigma_j$, color $c_j$) using an additional lightweight network/head operating in parallel with the depth regression [S1].
10. **Rendering:** Render novel views using the splatting operation with the predicted 3D Gaussians [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depthsplat(images, projections, near, far, D, s):
    N = len(images)
    H, W = images[0].shape[:2]
    H_s, W_s = H // s, W // s
    C = images[0].shape[-1]  # Feature dimension

    # Step 1: Monocular Feature Extraction
    F = [extract_monocular_features(img) for img in images]  # [G] Standard ViT encoder

    # Step 2-5: Cost Volume Construction
    cost_volumes = []
    for i in range(N):
        depth_candidates = [near + m * (far - near) / (D - 1) for m in range(D)]
        neighbors = get_top_k_neighbors(i, projections, k=2) if N > 2 else [j for j in range(N) if j != i]

        accumulated_corr = None
        for j in neighbors:
            warped_features = []
            for d in depth_candidates:
                # [G] Standard plane-sweep warping of F[j] to view i using P_i and depth d
                warped = warp_to_view(F[j], projections[i], d)
                warped_features.append(warped)

            # [G] Dot-product correlation over channel dimension C
            corrs = [dot_product(F[i], w) for w in warped_features]
            # Stack correlations to form (H_s, W_s, D)
            view_cost_vol = stack_depth(corrs)

            if accumulated_corr is None:
                accumulated_corr = view_cost_vol
            else:
                # Average correlations from selected views [S1]
                accumulated_corr = [[(accumulated_corr[h][w][d] + view_cost_vol[h][w][d]) / 2.0 
                                     for d in range(D)] for w in range(W_s) for h in range(H_s)]
        cost_volumes.append(accumulated_corr)

    # Step 6: Feature Concatenation
    cat_features = []
    for i in range(N):
        # Concatenate cost volume and monocular features along channel dimension [S1]
        cat_features.append(concat_channels(F[i], cost_volumes[i]))

    # Step 7: Depth Regression
    depth_maps = []
    for i in range(N):
        logits = depth_regression_net(cat_features[i])  # [G] 2D U-Net + linear layer
        probs = softmax(logits, axis=-1)
        # Soft-argmax for continuous depth prediction [G]
        depth_map = [sum(probs[h][w][d] * depth_candidates[d] for d in range(D)) 
                     for h in range(H) for w in range(W)]
        depth_maps.append(depth_map)

    # Step 8: 3D Unprojection
    centers = [unproject_depth_map(depth_maps[i], projections[i]) for i in range(N)]  # [G] Back-projection using P_i

    # Step 9: Parameter Prediction
    params = [predict_gaussian_params(cat_features[i]) for i in range(N)]  # [G] Lightweight parallel head

    return centers, params
```

**Edge Cases and Pitfalls:**
*   **Occlusions and Low-Texture:** Multi-view depth estimation fails in these areas [S1]. DepthSplat mitigates this by augmenting multi-view cost volumes with monocular features [S1].
*   **Scale Ambiguity:** Monocular depth estimation suffers from scale ambiguities [S1]. DepthSplat maintains multi-view consistency by using monocular features only as an augmentation to multi-view matching, not as the primary depth source [S1].
*   **Non-Lambertian Surfaces:** Standard multi-view stereo assumptions break down [S1]. The monocular feature augmentation helps robustness here [S1].
*   **Computational Cost with Many Views:** For $N > 2$, computing correlations with all views is expensive [S1]. DepthSplat selects only the top-2 nearest neighbors to maintain tractability [S1].

## Subtopics

### [Gaussian Graph Network](18863-gaussian-graph-network.md)
Gaussian Graph Network (GGN) is a feed-forward method that generates efficient and generalizable 3D Gaussian representations from multi-view images by modeling relations between Gaussian groups from different views using a Gaussian Graph structure. It solves the problem of artifacts and excessive memory costs caused by previous methods that simply combine pixel-aligned Gaussians from multiple views without capturing their inter-view relations. Unlike sibling methods that treat multi-view Gaussians as independent sets, GGN performs message passing and aggregation at the Gaussian level, allowing each Gaussian to benefit from connected groups in other views.

## Operating characteristics
*   **Reconstruction Speed:** 0.6 seconds for feed-forward reconstruction from 12 input views at 512x960 resolution [S1].
*   **Training Cost:** Trained in 2 days with 4 GPUs, compared to methods like GS-LRM which require 64 A100 GPUs for 2 days [S1].
*   **Scalability:** The method scales efficiently to a larger number of input views by selecting only the top-2 nearest neighbors for cost volume construction [S1].
*   **Strengths:** Robustness in challenging scenes (low-texture, occlusions, reflective surfaces) due to monocular feature augmentation; efficient training and inference; state-of-the-art performance on ScanNet, RealEstate10K, and DL3DV datasets [S1].
*   **Limitations:** Not given in the sources.
*   **When to Use:** When robust feed-forward 3D Gaussian reconstruction is needed from multiple views, especially in challenging environments where traditional multi-view stereo fails, and computational resources for training are limited compared to data-heavy methods [S1].

## Background
DepthSplat was introduced to connect Gaussian splatting and depth estimation, studying their interactions [S1]. It addresses the limitations of traditional multi-view stereo (failure in occlusions, low-texture, non-Lambertian surfaces) and monocular depth estimation (scale ambiguities) by combining them [S1]. The method was trained on the TartanAir, ScanNet, RealEstate10K, and DL3DV datasets [S1]. It demonstrates that Gaussian splatting can serve as an unsupervised pre-training objective for learning powerful depth models from large-scale multi-view posed datasets [S1]. The approach is more efficient to train than data-heavy methods like GS-LRM, requiring significantly fewer GPUs [S1]. It differs from TranSplat by combining cost volumes and monocular features early, avoiding error propagation from coarse depth refinement [S1].

## Sources
[S1] DepthSplat: Connecting Gaussian Splatting and Depth, https://doi.org/10.1109/cvpr52734.2025.01534, fetched 2026-10-26
