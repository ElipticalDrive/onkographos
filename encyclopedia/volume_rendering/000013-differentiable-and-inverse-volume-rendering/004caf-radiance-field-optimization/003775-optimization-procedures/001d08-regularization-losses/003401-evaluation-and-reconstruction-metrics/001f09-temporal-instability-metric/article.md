# Temporal Instability Metric

Also called: Flicker Metric, TI Metric, Temporal Flicker, Temporal Variation in Reconstruction Error

## Overview
The Temporal Instability (TI) Metric quantifies temporal coherence in volume rendering and novel view synthesis by measuring frame-to-frame variation in reconstruction error [S1, unofficial]. It serves as a proxy for visual flickering artifacts by identifying oscillations in the rendered signal [S1, unofficial]. Unlike static metrics such as RMSE or PSNR, TI captures stability over time rather than per-frame accuracy [S1, unofficial]. It is distinct from feature-space flicker metrics by operating directly in the froxel/image error space, though both aim to penalize temporal inconsistency [S1, unofficial][S2].

## How it works
The method computes the temporal variation of the error signal between consecutive frames [S1, unofficial]. Two primary formulations exist in the literature: the froxel-space TI metric [S1, unofficial] and the feature-space Flicker metric [S2].

### Inputs and Outputs
*   **Inputs:**
    *   A sequence of predicted frames (or froxel volumes) $I(t)$ for $t = 1 \dots T$ [S1, unofficial][S2].
    *   A sequence of ground truth frames (or froxel volumes) $I^*(t)$ for $t = 1 \dots T$ [S1, unofficial][S2].
    *   $\Omega$: The region of interest (e.g., the image plane or specific froxels) [S1, unofficial].
    *   $E_i(t)$: The reconstruction error of element $i$ at frame $t$ [S1, unofficial].
*   **Outputs:**
    *   A scalar value representing the temporal instability [S1, unofficial][S2].
    *   Lower values indicate smoother temporal consistency [S1, unofficial][S2].

### Data Structures
*   **Error Map:** A 2D array (for images) or 3D array (for froxels) storing the error $E_i(t)$ for each spatial location $i$ and time step $t$ [S1, unofficial].
*   **Feature Maps:** Intermediate feature representations extracted from a pretrained network for the VGG-based variant [S2].

### Formulas and Steps

#### Variant 1: Froxel-Space TI Metric [S1, unofficial]
This variant measures the root-mean-square of the temporal gradient of the reconstruction error [S1, unofficial].

1.  **Compute Per-Frame Error:** For each frame $t$ and element $i \in \Omega$, calculate the error $E_i(t)$ [S1, unofficial].
2.  **Compute Temporal Difference:** For each element $i$ and frame $t > 1$, compute the squared difference between consecutive error values: $(E_i(t) - E_i(t-1))^2$ [S1, unofficial].
3.  **Aggregate:** Compute the mean squared temporal difference over all elements in $\Omega$ and all frames $T$:
    $$ \text{TI}^2 = \frac{1}{|\Omega|} \sum_{i \in \Omega} \frac{1}{T} \sum_{t=2}^{T} (E_i(t) - E_i(t-1))^2 $$
    The summation over $t$ runs from $2$ to $T$ to allow for the $t-1$ term, and the division by $T$ normalizes by the sequence length [S1, unofficial].
4.  **Finalize:** Take the square root to obtain the TI metric:
    $$ \text{TI} = \sqrt{\frac{1}{|\Omega|} \sum_{i \in \Omega} \frac{1}{T} \sum_{t=2}^{T} (E_i(t) - E_i(t-1))^2} $$
    All operations are performed component-wise, and the color channels are averaged at the very end to obtain the final scalar flicker value [S1, unofficial].

#### Variant 2: Feature-Space Flicker Metric [S2]
This variant measures the discrepancy in temporal feature variations between predicted and ground truth frames using a pretrained VGG network [S2].

1.  **Feature Extraction:** Pass predicted frame $I_t$ and ground truth frame $I^*_t$ through a pretrained VGG network $\phi$ to extract feature maps [S2].
2.  **Compute Temporal Feature Differences:**
    *   For the predicted sequence: $D_t = \|\phi(I_t) - \phi(I_{t-1})\|_2$ [S2].
    *   For the ground truth sequence: $D^*_t = \|\phi(I^*_t) - \phi(I^*_{t-1})\|_2$ [S2].
    *   Here, $\|\cdot\|_2$ denotes the L2 norm of the feature difference [S2].
3.  **Compute Frame-wise Flicker:** Calculate the absolute difference between the predicted and ground truth temporal feature variations:
    $$ \text{Flicker}_t = |D_t - D^*_t| $$
4.  **Aggregate:** Average $\text{Flicker}_t$ over the entire sequence to obtain the final score [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_froxel_ti(predicted_frames, ground_truth_frames, region_of_interest):
    """
    Computes the Temporal Instability (TI) metric as defined in [S1, unofficial].
    Args:
        predicted_frames: List of T frames, each a 2D/3D array of shape (H, W, C) or (D, H, W, C).
        ground_truth_frames: List of T frames, same shape.
        region_of_interest: Boolean mask or list of indices for elements i in Omega.
    Returns:
        TI: Scalar float.
    """
    T = len(predicted_frames)
    if T < 2:
        return 0.0

    # Initialize accumulator for squared temporal error differences
    # Shape matches a single frame's spatial dimensions
    error_diff_sq = [[0.0] * predicted_frames[0].shape[1] for _ in range(predicted_frames[0].shape[0])]

    for t in range(1, T):
        # 1. Compute per-frame error component-wise
        err_t = [[abs(predicted_frames[t][i][j][c] - ground_truth_frames[t][i][j][c]) for c in range(predicted_frames[0].shape[2])] for j in range(predicted_frames[0].shape[1])] for i in range(predicted_frames[0].shape[0])]
        err_t_minus_1 = [[abs(predicted_frames[t-1][i][j][c] - ground_truth_frames[t-1][i][j][c]) for c in range(predicted_frames[0].shape[2])] for j in range(predicted_frames[0].shape[1])] for i in range(predicted_frames[0].shape[0])]

        # 2. Compute temporal difference of error: (E_i(t) - E_i(t-1))^2
        for i in range(predicted_frames[0].shape[0]):
            for j in range(predicted_frames[0].shape[1]):
                for c in range(predicted_frames[0].shape[2]):
                    diff = err_t[i][j][c] - err_t_minus_1[i][j][c]
                    error_diff_sq[i][j][c] += diff ** 2

    # 3. Aggregate over T and Omega, averaging color channels at the end
    sum_diff_sq = 0.0
    num_elements = 0
    for i in range(len(error_diff_sq)):
        for j in range(len(error_diff_sq[0])):
            if region_of_interest[i][j]:
                # Average color channels at the very end
                channel_sum = sum(error_diff_sq[i][j])
                sum_diff_sq += channel_sum / len(error_diff_sq[i][j])
                num_elements += 1

    mean_sq_diff = sum_diff_sq / (num_elements * T)
    return (mean_sq_diff) ** 0.5

def compute_feature_flicker(predicted_frames, ground_truth_frames, vgg_network):
    """
    Computes the Flicker metric as defined in [S2].
    Args:
        predicted_frames: List of T frames (H, W, 3).
        ground_truth_frames: List of T frames (H, W, 3).
        vgg_network: Pretrained VGG network feature extractor phi.
    Returns:
        Flicker: Scalar float.
    """
    T = len(predicted_frames)
    if T < 2:
        return 0.0

    flicker_sum = 0.0
    for t in range(1, T):
        # 1. Extract features
        feat_pred_t = vgg_network(predicted_frames[t])
        feat_pred_prev = vgg_network(predicted_frames[t-1])
        feat_gt_t = vgg_network(ground_truth_frames[t])
        feat_gt_prev = vgg_network(ground_truth_frames[t-1])

        # 2. Compute temporal feature differences (L2 norm)
        D_t = sum((a - b) ** 2 for a, b in zip(feat_pred_t, feat_pred_prev)) ** 0.5
        D_t_star = sum((a - b) ** 2 for a, b in zip(feat_gt_t, feat_gt_prev)) ** 0.5

        # 3. Compute Flicker_t
        flicker_t = abs(D_t - D_t_star)
        flicker_sum += flicker_t

    # 4. Average over sequence
    return flicker_sum / (T - 1)
```

### Parameters
*   **$\phi$ (VGG Network):** A pretrained VGG network used for feature extraction in the feature-space variant [S2].
*   **$\lambda$ (Weight):** In optimization contexts, TI is added to the total loss with a scalar hyperparameter $\lambda$ [S1, unofficial].
*   **Percentile:** The 95th percentile of the TI signal is sometimes reported to omit large one-frame outliers and align better with visually perceived flicker [S1, unofficial].

### Edge Cases and Pitfalls
*   **Ground Truth Changes:** TI does not distinguish between rapid changes in the ground truth and slow responses in the reconstructed signal [S1, unofficial]. A slow-reacting algorithm facing a fast-changing ground truth will produce a high TI spike, even if the visual output is stable [S1, unofficial].
*   **Flicker vs. Instability:** High visual flicker implies high TI, but high TI does not necessarily imply visual flicker [S1, unofficial].
*   **Outliers:** Large one-frame outliers can skew the mean TI. Using the 95th percentile mitigates this [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** On the Neural3DVideo dataset, the full model achieved a flicker score of 2.916, compared to 5.714 for GS-LRM and 2.746 for 4DGS [S2]. On LongVolumetricVideo, the full model achieved 7.782, compared to 8.463 for GS-LRM and 6.528 for 4DGS [S2].
*   **Strengths:** Directly measures temporal stability and correlates with visual flicker [S1, unofficial].
*   **Limitations:** Does not account for perceptual quality beyond temporal consistency and is sensitive to ground truth dynamics [S1, unofficial]. 4D Gaussian Splatting yields slightly better flicker scores but produces poorer novel views and is impractical for online processing [S2].

## Background
The Temporal Instability Metric was introduced in the context of temporal anti-aliasing (TAA) for real-time rendering [S1, unofficial]. It was designed to measure estimator bias and signal variance in froxel-based rendering [S1, unofficial]. Later, a feature-space variant (Flicker Metric) was introduced for evaluating novel view streaming in dynamic scene reconstruction, specifically for 3D Gaussian Splatting methods [S2].

## Sources
[S1] Temporal Anti-Aliasing for Real-Time Froxel-Based Volumetric Rendering - Advances in volumetric temporal anti-aliasing for real-time ren dering of participating media, https://openalex.org/W7218067689, fetched 2026-11-01 (unofficial)
[S2] Learning Efficient Fuse-and-Refine for Feed-Forward 3D Gaussian Splatting, https://arxiv.org/abs/2503.14698v2, fetched 2026-10-27
