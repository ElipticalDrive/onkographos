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
1.  **Feature Extraction & Warping:** Warp the 3D volume to each reference view $i$ to extract features, obtaining $N$ feature vectors $\{f^e_i\}$ [S1].
2.  **Global Statistics Calculation:** Calculate the mean $\bar{f}^e$ and variance $f^{var}$ of the features across all $N$ reference views [S1].
3.  **Weight Inference:** Use a Multi-Layer Perceptron (MLP) $f^e$ to infer mixing weights $\{w_i\}$ for each view [S1]. The MLP takes as input the concatenation of the individual view feature $f^e_i$, the global mean $\bar{f}^e$, and the global variance $f^{var}$ [S1]:
    $$ \tilde{f}^e_i = \text{MLP}_{f^e}(f^e_i \oplus \bar{f}^e \oplus f^{var}) $$
4.  **Feature Fusion:** Compute the unique fused feature $f^e$ for each query point by combining the transformed features from different views using the normalized mixing weights $\tilde{w}_i$ [S1]:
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
import math

def softmax(x):
    max_val = max(x)
    exp_x = [math.exp(v - max_val) for v in x]
    sum_exp = sum(exp_x)
    return [v / sum_exp for v in exp_x]

def mlp_forward(x):
    # Simplified single-layer MLP with ReLU activation
    return [max(0.0, sum(x[c] * w[c] for c in range(len(x)))) for _ in range(1)]

def construct_cost_volume(warped_features, L=16):
    N = len(warped_features)
    H, W, C = warped_features[0].shape
    fused_volume = [[[0.0] * C for _ in range(L)] for _ in range(W)]

    # Step 2: Global Statistics Calculation
    mean_f = [[sum(warped_features[i][h][w][c] for i in range(N)) / N for c in range(C)] for w in range(W) for h in range(H)]
    var_f = [[sum((warped_features[i][h][w][c] - mean_f[h][w][c])**2 for i in range(N)) / N for c in range(C)] for w in range(W) for h in range(H)]

    # Step 3: Weight Inference & Feature Transformation
    transformed_features = []
    raw_weights = []
    for i in range(N):
        # Concatenate individual feature, global mean, and global variance
        mlp_input = warped_features[i] + mean_f + var_f
        transformed = mlp_forward(mlp_input)
        transformed_features.append(transformed)
        # Linear projection for mixing weight
        w_i = sum(mlp_input[c] * weight_vec[c] for c in range(len(mlp_input)))
        raw_weights.append(w_i)

    # Normalize weights along view dimension
    normalized_weights = softmax(raw_weights)

    # Step 4: Feature Fusion
    for i in range(N):
        for h in range(H):
            for w in range(W):
                for c in range(C):
                    fused_volume[h][w][0][c] += normalized_weights[i] * transformed_features[i][h][w][c]

    return fused_volume
```

## Subtopics

### Single-Reference Cost-Volume MVS
A lightweight MVS stage using a single reference view per target to recover dense geometry under mobile budgets, addressing sparse tracking clouds [S2, unofficial]. It differs from multi-reference methods by selecting only one reference view to minimize memory usage, making it suitable for on-device training [S2, unofficial]. Choose this method when computational resources are limited and the input point cloud is sparse [S2, unofficial]. It uses the Census Transform for matching cost and Plane-Sweep Depth Estimation with SGM aggregation [S2, unofficial]. The reference view is selected to maximize a score $S_{ref}$ based on baseline and viewing angle [S2, unofficial]. The score is $S_{ref} = \exp\left(-\frac{(b - b_{target})^2}{2\sigma_b^2}\right) \cdot \text{norm}\left(\frac{\alpha}{\alpha_{min}}, 1\right)$, where $b$ is the candidate baseline, $b_{target}$ is the preferred baseline, and $\alpha$ is the viewing angle [S2, unofficial]. Depth maps are filtered at a confidence threshold of 0.4 and fused into dense geometry $P$ [S2, unofficial]. The depth search range is set to $[q_{0.5} \cdot 0.5, q_{0.95} \cdot 1.5]$ based on 5% and 95% quantiles of projected sparse BA points [S2, unofficial].

## Operating characteristics
*   **Performance:** Trained on datasets like LLFF, IBRNet, and Google Scanned using an Nvidia GeForce RTX 3090 for 250,000 steps [S1].
*   **Strengths:** Provides coarse scene structure and scene priors, allowing for efficient sampling by skipping blank areas [S1]. Robust to illumination changes when using Census Transform [S2, unofficial].
*   **Limitations:** Requires accurate camera poses and depth resolution. Checkerboard artifacts can occur if deconvolution layers are not replaced [S1].
*   **When to Use:** When dense geometric priors are needed for downstream tasks like NeRF training or 3D Gaussian Splatting initialization [S1][S2, unofficial].

## Background
Originated from Multi-View Stereo Matching techniques [S1][S2, unofficial]. The method is inspired by works [5, 15, 19] and utilizes MVSNet [41] for processing the cost volume [S1]. It is used in NeRF-SDP for efficient generalizable Neural Radiance Fields with Scene Depth Perception [S1] and in PocketGS for high-fidelity on-device training for 3D Gaussian Splatting [S2, unofficial].

## Sources
[S1] NeRF-SDP: Efficient Generalizable Neural Radiance Field with Scene Depth Perception, https://doi.org/10.1145/3595916.3626380, fetched 2026-10-30
[S2] PocketGS: High-Fidelity On-Device Training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2601.17354, fetched 2026-10-26 (unofficial)
