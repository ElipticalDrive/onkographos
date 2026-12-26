# Low-cost Cross-View Aggregation

Also called: Cross-View Aggregation

## Overview
Low-cost Cross-View Aggregation is a CNN-based framework designed to process extremely long input sequences for large-scale indoor whole-scene reconstruction [S1, S2]. It solves the problem of computationally intractable feature matching in long-sequence 3D Gaussian Splatting by constructing adaptive cost volumes among nearby views and aggregating features using a multi-scale structure [S2]. It sets itself apart from transformer-based alternatives by enabling efficient feature extraction and matching without global attention, thereby allowing long sequence reconstruction [S2].

## How it works
**Inputs:** A sparse sequence of input images $I_t$ [S2].
**Outputs:** Predicted depth maps $D_t$ and Gaussian triplets $(\mu_t, \omega_t, f_t)$ for each view [S2].

**Data Structures:**
*   **Image Feature ($F_t$):** Extracted from input image $I_t$ using an efficient 2D feature extraction backbone [S2]. Not given in the sources: exact layout, field sizes, and bit packing. [G]
*   **Cost Volume ($C$):** Constructed between a reference view and its nearest $N$ neighboring views [S2].
*   **Multi-Scale Feature Aggregation:** A structure used to broaden the receptive field of the cost volume [S2].

**Numbered Steps:**
1.  **Efficient 2D Feature Extraction:** Extract image features $F_t$ from the input sparse image sequence [S2].
2.  **Construct Adaptive Cost Volumes:** For each view $t$, construct cost volumes using its nearest $N$ neighboring views [S2]. This involves matching features between the reference view and neighbors [S2].
3.  **Multi-Scale Feature Aggregation:** Aggregate features from the cost volumes using a multi-scale structure to broaden the receptive field [S2]. This step processes the cost volume to capture context across different scales [S2].
4.  **Predict Depths and Gaussian Triplets:** From the aggregated features, predict the initial Gaussian triplets (mean $\mu$, weight $\omega$, feature $f$) and depth maps [S2].

**Formulas:**
*   Output Gaussian triplet for view $t$: $G_t = (\mu_t, \omega_t, f_t)$, where $\mu_t \in \mathbb{R}^3$ is the mean, $\omega_t \in \mathbb{R}$ is the weight, and $f_t \in \mathbb{R}^d$ is the feature vector [S2].
*   Depth map prediction: $D_t = \text{DepthNet}(F_{\text{agg}, t})$, where $F_{\text{agg}, t}$ is the aggregated feature for view $t$ [S2].

**Parameters:**
*   **Nearest $N$ views:** The number of nearby views used for cost volume construction [S2]. Typical values are not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   The method is designed to handle extremely long input sequences, avoiding the computational intractability of transformers [S2].
*   The effectiveness depends on the selection of nearby views, which typically relies on sequence order or spatial proximity heuristics [S2].
*   Precision, boundary handling, and degenerate input cases are not explicitly detailed in the sources. [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def low_cost_cross_view_aggregation(input_images, nearest_n):
    features = []
    for img in input_images:
        # Step 1: Efficient 2D Feature Extraction
        # Not given in the sources.
        F_t = img  # Extracted feature tensor
        features.append(F_t)

    aggregated_features = []
    for i, F_ref in enumerate(features):
        neighbor_indices = sorted(range(len(features)), key=lambda x: abs(x - i))[:nearest_n]
        neighbor_features = [features[j] for j in neighbor_indices]

        cost_volumes = []
        for F_neighbor in neighbor_features:
            # Step 2: Construct adaptive cost volumes among nearby views
            # Not given in the sources.
            C = F_ref  # Cost volume tensor
            cost_volumes.append(C)

        # Step 3: Aggregate features using a multi-scale structure to broaden receptive field
        # Not given in the sources.
        aggregated_F = cost_volumes[0]  # Aggregated feature tensor
        aggregated_features.append(aggregated_F)

    predictions = []
    for agg_F in aggregated_features:
        # Step 4: Predict Depths and Gaussian Triplets from aggregated features
        # Not given in the sources.
        depth = agg_F  # Depth map
        mu, omega, f = agg_F, agg_F, agg_F  # Gaussian triplet components
        predictions.append({'depth': depth, 'mu': mu, 'omega': omega, 'f': f})

    return predictions
```

## Subtopics

### [Pixel-wise Triplet Fusion](15156-pixel-wise-triplet-fusion.md)
Pixel-wise Triplet Fusion (PTF) is a module designed to adaptively fuse local Gaussian triplets predicted from multiple input views into a unified global representation, thereby avoiding Gaussian redundancy in overlapping regions. It distinguishes itself from earlier fusion mechanisms, such as the original FreeSplat implementation, by progressively aligning and updating triplets across a sequence rather than performing a single static fusion, and by incorporating a broader tile range check to more effectively remove floaters.

## Operating characteristics
*   **Time Complexity:** Low-cost compared to transformer-based global attention, as it uses CNN-based backbones and local cost volumes among nearby views [S1, S2].
*   **Memory Complexity:** Reduced memory footprint due to local cost volume construction rather than global feature matching [S1, S2].
*   **Performance:** Enables long sequence reconstruction and free-view synthesis across wide view ranges [S2].
*   **Strengths:** Efficient feature extraction and matching; suitable for large-scale indoor whole-scene reconstruction [S1, S2].
*   **Limitations:** Not explicitly detailed in the sources. [G]

## Background
Low-cost Cross-View Aggregation was introduced in the FreeSplat framework [S2] and further developed in FreeSplat++ [S1]. It addresses the challenges of generalizable 3D Gaussian Splatting for indoor scene reconstruction, particularly for long sequences [S1, S2]. The method leverages CNN-based backbones and adaptive cost volumes to achieve efficient feature matching [S2].

## Sources
[S1] FreeSplat++: Generalizable 3D Gaussian Splatting for Efficient Indoor Scene Reconstruction., https://doi.org/10.1109/tpami.2026.3665771, fetched 2026-10-26
[S2] FreeSplat: Generalizable 3D Gaussian Splatting Towards Free-View Synthesis of Indoor Scenes, https://doi.org/10.48550/arXiv.2405.17958, fetched 2026-10-29
