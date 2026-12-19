# Multi-View Stereo Cost Volume Construction

Also called: Cost Volume Construction, Feature Volume Construction

## Overview
Multi-View Stereo Cost Volume Construction aggregates 2D features from multiple reference views into a 3D structure to perceive coarse scene structure and provide scene priors for sampling [S1]. It solves the problem of establishing dense geometric correspondence by warping features from reference views to a target view's depth layers, allowing the system to skip blank areas and initialize geometry [S1].

## How it works
**Inputs:**
*   A set of $N$ reference views with known camera poses and images [S1].
*   A target view (or query points in 3D space) for which the cost volume is constructed [S1].
*   $L$: Number of depth layers in the cost volume. Typical value: 16 [S1].

**Outputs:**
*   A fused feature volume $f^e$ where each voxel contains a feature vector representing the aggregated information from the reference views [S1].

**Data Structures:**
*   **Feature Volumes $\{Vf_i\}$:** 3D tensors for each reference view $i \in \{1, \dots, N\}$, containing extracted features [S1].
*   **Cost Volume $V_c$:** Implicitly constructed during the warping and aggregation process [S1].
*   **Mixing Weights $\{w_i\}$:** Learned or computed scalar weights for each reference view [S1].

**Steps:**
1.  **Feature Extraction:** Extract features from each reference view $i$ to obtain feature vectors $f^e_i$ [S1].
2.  **Global Statistics Calculation:** Calculate the mean $\bar{f}^e$ and variance $f^{var}$ of the features across all $N$ reference views [S1].
3.  **Weight Inference:** Use a Multi-Layer Perceptron (MLP) $f^e$ to infer mixing weights $\{w_i\}$ for each view. The MLP takes as input the concatenation of the individual view feature $f^e_i$, the global mean $\bar{f}^e$, and the global variance $f^{var}$ [S1]:
    $$ \tilde{f}^e_i = \text{MLP}_{f^e}(f^e_i \oplus \bar{f}^e \oplus f^{var}) $$
4.  **Feature Fusion:** Compute the unique fused feature $f^e$ for each query point by combining the warped features from different views using the normalized mixing weights $\tilde{w}_i$ [S1]:
    $$ f^e = \sum_{i=1}^{N} \tilde{w}_i \tilde{f}^e_i $$
    where $\tilde{w}_i$ are the normalized mixing weights along the view dimension [S1].
5.  **Cost Volume Processing:** The resulting cost volume is processed by a UNet with residual architecture to extract 2D features [S1].

**Parameters:**
*   $L = 16$: Number of depth layers [S1].
*   Learning rate: $1 \times 10^{-3}$ for Res-UNet, $5 \times 10^{-4}$ for other parts [S1].
*   Batch size: 500 [S1].

**Edge Cases and Pitfalls:**
*   **Checkerboard Artifacts:** Deconvolution layers in the UNet processing the cost volume can cause checkerboard artifacts. This is mitigated by replacing deconvolution with combinations of upsampling and convolution layers [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def softmax(x, axis):
    max_val = max(x, axis=axis, keepdims=True)
    e_x = exp(x - max_val)
    return e_x / sum(e_x, axis=axis, keepdims=True)

def construct_cost_volume(reference_features, target_depth_layers, L=16):
    N = len(reference_features)
    H, W, C = reference_features[0].shape
    fused_volume = zeros((H, W, L, C))

    # Step 1 & 2: Global Statistics Calculation
    stacked_features = stack(reference_features, axis=0)
    mean_f = mean(stacked_features, axis=0)
    var_f = var(stacked_features, axis=0)

    # Step 3: Weight Inference and Feature Transformation
    transformed_features = []
    raw_weights = []
    for i in range(N):
        f_i = reference_features[i]
        # Concatenate individual feature, global mean, and global variance
        mlp_input = concat([f_i, mean_f, var_f], axis=-1)
        # MLP forward pass (standard dense layers + activation)
        transformed = mlp_forward(mlp_input)
        transformed_features.append(transformed)
        # Infer mixing weight (standard linear projection + scalar)
        w_i = dot(mlp_input, weight_vector)
        raw_weights.append(w_i)

    # Normalize weights along view dimension
    weights_tensor = stack(raw_weights, axis=0)
    normalized_weights = softmax(weights_tensor, axis=0)

    # Step 4: Feature Fusion via Warping and Aggregation
    for i in range(N):
        # Warp features from reference view i to target depth layers
        warped = warp_features(reference_features[i], target_depth_layers, i)
        weighted = normalized_weights[i] * warped
        fused_volume += weighted

    return fused_volume

def warp_features(feature_map, depth_layers, ref_idx):
    # Project 3D points defined by depth_layers and target camera pose
    # to reference view ref_idx's 2D image plane using camera poses.
    # Sample feature_map at projected coordinates using bilinear interpolation.
    # Returns tensor of shape (H, W, L, C)
    # Implementation uses standard projective geometry and interpolation.
    return zeros((H, W, L, C))
```

## Subtopics

### Single-Reference Cost-Volume MVS
A lightweight MVS stage using a single reference view per target to recover dense geometry under mobile budgets, addressing sparse tracking clouds [S2, unofficial]. It differs from multi-reference methods by selecting only one reference view to minimize memory usage, making it suitable for on-device training [S2, unofficial]. Choose this method when computational resources are limited and the input point cloud is sparse [S2, unofficial]. It uses the Census Transform for matching cost and Plane-Sweep Depth Estimation with SGM aggregation [S2, unofficial]. The reference view is selected to maximize a score $S_{ref}$ based on baseline and viewing angle [S2, unofficial].

## Operating characteristics
*   **Performance:** Trained on datasets like LLFF, IBRNet, and Google Scanned using an Nvidia GeForce RTX 3090 for 250,000 steps [S1].
*   **Strengths:** Provides coarse scene structure and scene priors, allowing for efficient sampling by skipping blank areas [S1]. Robust to illumination changes when using Census Transform [S2, unofficial].
*   **Limitations:** Requires accurate camera poses and depth resolution. Checkerboard artifacts can occur if deconvolution layers are not replaced [S1]. Single-reference methods may suffer from occlusion or poor parallax if the selected reference is not optimal [S2, unofficial].
*   **When to Use:** When dense geometric priors are needed for downstream tasks like NeRF training or 3D Gaussian Splatting initialization [S1][S2, unofficial].

## Background
Originated from Multi-View Stereo Matching techniques [S1][S2, unofficial]. The method is inspired by works [5, 15, 19] and utilizes MVSNet [41] for processing the cost volume [S1]. It is used in NeRF-SDP for efficient generalizable Neural Radiance Fields with Scene Depth Perception [S1] and in PocketGS for high-fidelity on-device training for 3D Gaussian Splatting [S2, unofficial].

## Sources
[S1] NeRF-SDP: Efficient Generalizable Neural Radiance Field with Scene Depth Perception, https://doi.org/10.1145/3595916.3626380, fetched 2026-10-30
[S2] PocketGS: High-Fidelity On-Device Training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2601.17354, fetched 2026-10-26 (unofficial)
