# Multi-View Stereo Cost Volume Construction

Also called: Cost Volume Construction, Feature Volume Construction

## Overview
Multi-View Stereo Cost Volume Construction aggregates features from multiple reference views into a 3D volume to perceive coarse scene structure and provide scene priors for sampling, skipping blank areas [S1]. Builds on [Multi-view projection](5937-multi-view-projection.md) by computing per-voxel feature vectors rather than binary occupancy [G].

## How it works
**Inputs:**
*   $N$ reference views with known camera poses and images [G].
*   A target view (or query points) defining the region of interest [G].
*   Depth resolution parameter $L$ (number of depth layers). Typical value: $L=16$ [S1].

**Outputs:**
*   A cost volume $V_c$ containing fused feature vectors for each voxel [S1].

**Data Structures:**
*   **Feature Volume $\{Vf_i\}$:** A 3D tensor for each reference view $i$, storing extracted features [S1].
*   **Cost Volume $V_c$:** A 3D tensor of shape $(H, W, L)$, storing the final fused feature vector per voxel [S1].

**Steps:**
1.  **Feature Extraction:** Extract 2D features from each reference view $i$ using a convolutional network (e.g., Res-UNet) [S1]. Let $f_i^{fe}$ be the feature map for view $i$ [G].
2.  **Depth Warping:** For each depth layer $l \in \{1, \dots, L\}$, warp the features from each reference view $i$ to the target view's coordinate system based on the hypothesized depth [S1]. This produces warped feature vectors $\tilde{f}_i^{fe}$ for each view and depth layer [G].
3.  **Global Statistics Calculation:** Compute the mean $\bar{f}^{fe}$ and variance $f^{var}$ of the warped features across all $N$ reference views for each voxel [S1]:
    $$ \bar{f}^{fe} = \frac{1}{N} \sum_{i=1}^{N} \tilde{f}_i^{fe} $$
    $$ f^{var} = \frac{1}{N} \sum_{i=1}^{N} (\tilde{f}_i^{fe} - \bar{f}^{fe})^2 $$
    These statistics represent global information and inter-view differences [S1].
4.  **Weight Inference:** Use a Multi-Layer Perceptron (MLP) $f_e$ to infer mixing weights and compress features [S1]. The MLP takes the concatenated input of the warped feature, the mean feature, and the variance feature [S1]:
    $$ \tilde{f}_i^{fe} = \text{MLP}_{f_e}(f_i^{fe} \oplus \bar{f}^{fe} \oplus f^{var}) $$
    Here, $\oplus$ denotes concatenation [S1].
5.  **Feature Fusion:** Compute normalized mixing weights $\tilde{w}_i$ (e.g., via Softmax) and fuse the features to obtain the unique feature $f^{fe}$ for each query point/voxel [S1]:
    $$ f^{fe} = \sum_{i=1}^{N} \tilde{w}_i \tilde{f}_i^{fe} $$
    This $f^{fe}$ constitutes the value stored in the cost volume $V_c$ at the corresponding voxel location [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def construct_cost_volume(features: list, poses: list, L: int) -> torch.Tensor:
    """
    Construct a multi-view stereo cost volume from N reference views.
    features: List of N tensors, each of shape (H, W, C)
    poses: List of N camera pose matrices for reference views
    L: Number of depth layers
    Returns: Cost volume tensor of shape (H, W, L, C)
    """
    N = len(features)
    H, W, C = features[0].shape
    cost_volume = torch.zeros(H, W, L, C)

    for l in range(L):
        warped = []
        for i in range(N):
            # [G] Standard inverse projection: map 2D pixel grid to 3D rays,
            # offset by depth layer l, transform by inverse pose,
            # project to reference view i, and bilinearly sample features[i].
            w_feat = warp_to_target(features[i], poses[i], l, H, W, C)
            warped.append(w_feat)
        warped_tensor = torch.stack(warped, dim=0)  # Shape: (N, H, W, C)

        # Compute mean and variance across views
        mean_feat = torch.mean(warped_tensor, dim=0)  # Shape: (H, W, C)
        var_feat = torch.mean((warped_tensor - mean_feat.unsqueeze(0)) ** 2, dim=0)  # Shape: (H, W, C)

        # Concatenate warped feature, mean, and variance
        concat_input = torch.cat([warped_tensor, mean_feat.unsqueeze(0), var_feat.unsqueeze(0)], dim=-1)
        # [G] Standard MLP implementation for feature compression and weight inference
        trans_feats = apply_mlp(concat_input)  # Shape: (N, H, W, C)

        # Normalize mixing weights along the view dimension
        weights = torch.softmax(trans_feats.mean(dim=-1), dim=0)  # Shape: (N, H, W)
        weights = weights.unsqueeze(-1).unsqueeze(-1)  # Shape: (N, 1, 1)

        # Weighted fusion
        fused = torch.sum(weights * trans_feats, dim=0)  # Shape: (H, W, C)
        cost_volume[:, :, l, :] = fused
    return cost_volume

def warp_to_target(feature: torch.Tensor, pose: torch.Tensor, depth_layer: int, H: int, W: int, C: int) -> torch.Tensor:
    # [G] Standard computer vision projection routine
    pass

def apply_mlp(x: torch.Tensor) -> torch.Tensor:
    # [G] Standard feedforward network with ReLU activations
    pass
```

**Pitfalls:**
*   **Depth Resolution:** Depth resolution parameter $L$ (number of depth layers) controls granularity and memory usage [S1].
*   **Checkerboard Artifacts:** Using deconvolution (transposed convolution) layers in the UNet processing the cost volume can cause checkerboard artifacts. This is eliminated by replacing deconvolution with combinations of upsampling and convolution layers [S1].
*   **Precision:** Warping requires accurate depth-to-pixel mapping [G].
*   **Time Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1][S2, unofficial].

## Subtopics

### Single-Reference Cost-Volume MVS
A lightweight MVS stage using a single reference view per target to recover dense geometry under mobile budgets, addressing sparse tracking clouds [S2, unofficial]. It differs from the standard multi-reference approach by selecting only one reference view to minimize memory and compute, making it suitable for on-device training [S2, unofficial]. Choose this when computational resources are limited or when the input sparse point cloud is too sparse for reliable multi-view initialization [S2, unofficial]. It uses a probabilistic depth range estimation based on 5% and 95% quantiles of sparse BA points, set to $[q_{0.05} \cdot 0.5, q_{0.95} \cdot 1.5]$ [S2, unofficial]. Matching cost uses the Census Transform for illumination robustness, and depth estimation uses plane-sweep with Semi-Global Matching (SGM) aggregation [S2, unofficial]. The reference view is selected to maximize the score:
$$ S_{ref} = \exp\left(-\frac{(b - b_{target})^2}{2\sigma_b^2}\right) \cdot \text{norm}\left(\frac{\alpha}{\alpha_{min}}, 1\right) $$
where $b$ is the candidate baseline, $b_{target}$ is the preferred baseline, and $\alpha$ is the viewing angle [S2, unofficial]. Depth maps are filtered at a confidence threshold of 0.4 [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Performance:** Trained on Nvidia GeForce RTX 3090 with batch size 500 for 250,000 steps [S1].
*   **Strengths:** Provides rich geometric priors, skips blank areas, and handles illumination variations (with Census Transform) [S1][S2, unofficial].
*   **Limitations:** Requires accurate camera poses and depth ranges. Checkerboard artifacts if deconvolution is used improperly [S1].

## Background
Originated from generalizable Neural Radiance Field (NeRF) methods that use multi-view stereo matching to infer depth [S1]. Specifically, NeRF-SDP introduced this cost volume construction to provide scene priors for sampling [S1]. Later adapted for mobile 3D Gaussian Splatting (PocketGS) to initialize geometry from sparse tracking clouds [S2, unofficial].

## Sources
[S1] NeRF-SDP: Efficient Generalizable Neural Radiance Field with Scene Depth Perception, https://doi.org/10.1145/3595916.3626380, fetched 2026-10-30
[S2] PocketGS: High-Fidelity On-Device Training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2601.17354, fetched 2026-10-26 (unofficial)
