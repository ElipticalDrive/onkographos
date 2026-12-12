# Low-cost Cross-View Aggregation

Also called: Cross-View Aggregation

## Overview
Low-cost Cross-View Aggregation is a CNN-based framework designed to process extremely long input sequences for large-scale indoor whole-scene reconstruction [S1, S2]. It solves the problem of computationally intractable feature matching in long-sequence 3D Gaussian Splatting by constructing adaptive cost volumes among nearby views and aggregating features using a multi-scale structure [S2]. It sets itself apart from transformer-based alternatives by enabling efficient feature extraction and matching without global attention, thereby allowing long sequence reconstruction [S2].

## How it works
**Inputs:** A sparse sequence of input images $I_t$ [S2].
**Outputs:** Predicted Depths and Gaussian Triplets (mean $\mu$, weight $\omega$, feature $f$) for each view [S2].

**Data Structures:**
*   **Image Feature ($F_t$):** Extracted from input image $I_t$ using an efficient 2D feature extraction backbone [S2].
*   **Cost Volume ($C$):** Constructed between a reference view and its nearest $N$ neighboring views [S2].
*   **Multi-Scale Feature Aggregation:** A structure used to broaden the receptive field of the cost volume [S2].

**Parameters:**
*   **Nearest $N$ views:** The number of nearby views used for cost volume construction [S2]. Not given in the sources.

**Steps:**
1.  **Efficient 2D Feature Extraction:** Extract image features $F_t$ from the input sparse image sequence [S2].
2.  **Construct Adaptive Cost Volumes:** For each view $t$, construct cost volumes using its nearest $N$ neighboring views [S2]. This involves matching features between the reference view and neighbors [S2].
3.  **Multi-Scale Feature Aggregation:** Aggregate features from the cost volumes using a multi-scale structure to broaden the receptive field [S2]. This step processes the cost volume to capture context across different scales [S2].
4.  **Predict Depths and Gaussian Triplets:** From the aggregated features, predict the initial Gaussian triplets (mean $\mu$, weight $\omega$, feature $f$) and depth maps [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def low_cost_cross_view_aggregation(input_images, nearest_n):
    """
    input_images: List of input images I_t
    nearest_n: Integer N, number of nearby views for cost volume construction
    """
    # Step 1: Efficient 2D Feature Extraction
    # Extract features F_t for each image in the sequence
    features = []
    for img in input_images:
        # Efficient 2D feature extraction backbone
        F_t = extract_2d_features(img)
        features.append(F_t)

    # Step 2 & 3: Construct Adaptive Cost Volumes and Multi-Scale Feature Aggregation
    # For each view, construct cost volumes with nearest N views and aggregate
    aggregated_features = []
    for i, F_ref in enumerate(features):
        # Identify nearest N views
        neighbor_indices = get_nearest_indices(i, nearest_n, len(features))
        neighbor_features = [features[j] for j in neighbor_indices]
        
        # Construct adaptive cost volumes among nearby views
        # This involves matching features between F_ref and neighbor_features
        cost_volumes = []
        for F_neighbor in neighbor_features:
            # Construct cost volume between reference and neighbor
            C = construct_cost_volume(F_ref, F_neighbor)
            cost_volumes.append(C)
        
        # Aggregate features using a multi-scale structure to broaden receptive field
        # This processes the cost volumes to capture multi-scale context
        aggregated_F = multi_scale_feature_aggregation(cost_volumes)
        aggregated_features.append(aggregated_F)

    # Step 4: Predict Depths and Gaussian Triplets
    # From the aggregated features, predict initial Gaussian parameters
    predictions = []
    for agg_F in aggregated_features:
        # Predict Depths and Gaussian Triplets from aggregated features
        depth, mu, omega, f = predict_gaussian_triplets(agg_F)
        predictions.append({
            'depth': depth,
            'mu': mu,
            'omega': omega,
            'f': f
        })
    
    return predictions

def extract_2d_features(img):
    # Efficient 2D feature extraction backbone
    # Not given in the sources.
    pass

def get_nearest_indices(current_idx, nearest_n, total_views):
    # Select nearest N views based on sequence order or spatial proximity
    # Not given in the sources.
    pass

def construct_cost_volume(F_ref, F_neighbor):
    # Construct adaptive cost volume between reference and neighbor features
    # Not given in the sources.
    pass

def multi_scale_feature_aggregation(cost_volumes):
    # Aggregate features from cost volumes using a multi-scale structure
    # Not given in the sources.
    pass

def predict_gaussian_triplets(aggregated_features):
    # Predict Depths and Gaussian Triplets from aggregated features
    # Not given in the sources.
    pass
```

**Edge Cases and Pitfalls:**
*   **Long Sequences:** The method is designed to handle extremely long input sequences, avoiding the computational intractability of transformers [S2].
*   **Nearby Views:** The effectiveness depends on the selection of "nearest" views, which may require spatial or temporal proximity heuristics [S2].

## Subtopics

### [Pixel-wise Triplet Fusion](15156-pixel-wise-triplet-fusion.md)
Pixel-wise Triplet Fusion (PTF) is a module designed to adaptively fuse local Gaussian triplets predicted from multiple input views into a unified global representation, thereby avoiding Gaussian redundancy in overlapping regions. It distinguishes itself from earlier fusion mechanisms, such as the original FreeSplat implementation, by progressively aligning and updating triplets across a sequence rather than performing a single static fusion, and by incorporating a broader tile range check to more effectively remove floaters.

## Operating characteristics
*   **Time Complexity:** Low-cost compared to transformer-based global attention, as it uses CNN-based backbones and local cost volumes among nearby views [S1, S2].
*   **Memory Complexity:** Reduced memory footprint due to local cost volume construction rather than global feature matching [S1, S2].
*   **Performance:** Enables long sequence reconstruction and free-view synthesis across wide view ranges [S2].
*   **Strengths:** Efficient feature extraction and matching; suitable for large-scale indoor whole-scene reconstruction [S1, S2].
*   **Limitations:** Relies on the assumption that nearby views provide sufficient context; may struggle with very sparse or widely separated views [S2].

## Background
Low-cost Cross-View Aggregation was introduced in the FreeSplat framework [S2] and further developed in FreeSplat++ [S1]. It addresses the challenges of generalizable 3D Gaussian Splatting for indoor scene reconstruction, particularly for long sequences [S1, S2]. The method leverages CNN-based backbones and adaptive cost volumes to achieve efficient feature matching [S2].

## Sources
[S1] FreeSplat++: Generalizable 3D Gaussian Splatting for Efficient Indoor Scene Reconstruction., https://doi.org/10.1109/tpami.2026.3665771, fetched 2026-10-26
[S2] FreeSplat: Generalizable 3D Gaussian Splatting Towards Free-View Synthesis of Indoor Scenes, https://doi.org/10.48550/arXiv.2405.17958, fetched 2026-10-29
