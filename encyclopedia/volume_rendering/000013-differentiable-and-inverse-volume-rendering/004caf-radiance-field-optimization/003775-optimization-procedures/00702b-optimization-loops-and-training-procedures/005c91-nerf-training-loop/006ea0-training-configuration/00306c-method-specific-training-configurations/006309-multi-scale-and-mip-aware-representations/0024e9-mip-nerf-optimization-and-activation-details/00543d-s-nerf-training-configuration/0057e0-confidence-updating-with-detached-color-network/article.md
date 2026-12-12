# Confidence Updating with Detached Color Network

Also called: Cn-based confidence scoring, Color Network w/o View Direction, Detached Color Network for Confidence, Isolated Color Network, PSNR-based confidence update

## Overview
This method distinguishes inlier and outlier camera poses by using a detached color network that omits the viewing direction as input, minimizing the impact of shape-radiance ambiguities that cause high PSNR for wrong poses [S1]. It solves the issue where outliers might have higher PSNR than inliers due to shape-radiance ambiguity, which traditional rendering metrics fail to detect [S1]. Unlike previous works using rendering metrics directly, this approach uses a detached network to provide reliable confidence scores for pose filtering [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of training images $V$, initial camera poses, a scene graph, and a primary NeRF model containing a geometry SDF $f$ and a traditional color network $C_o$ [S1].
*   **Outputs:** Updated confidence scores $CS(v_i)$ for each view $v_i \in V$, used to guide ray sampling [S1].

**Data Structures:**
*   **Confidence Score ($CS(v_i)$):** A scalar value representing the reliability of pose $v_i$, initialized from keypoint matches and updated iteratively [S1].
*   **Detached Color Network ($C_n$):** A shallow Multi-Layer Perceptron (MLP) identical in architecture to the primary color network $C_o$ but without viewing direction input [S1].
*   **PSNR Estimates:** $PSNR_o$ tracks rendering quality from $C_o$, and $PSNR_n$ tracks rendering quality from $C_n$ [S1].

**Parameters:**
*   $\lambda_c$: Weight for PSNR contribution to confidence update. Not given in the sources.
*   $\tau_1$: Inlier-outlier threshold for PSNR discrepancy between $C_o$ and $C_n$. Set to 9 [S1].
*   $\lambda$: Weight for regularization term in loss. Set to 0.1 [S1].

**Numbered Steps:**

1.  **Initialize Confidence Scores:**
    Calculate initial confidence scores $CS(v_i)$ based on keypoint matches from the scene graph [S1]. Let $|M_i|$ be the total number of edges (matches) for view $v_i$ [S1]. Normalize these scores to form a probability distribution:
    $$ CS(v_i) = \frac{|M_i|}{\sum_{v \in V} |M_v|} $$
    [S1]

2.  **Construct Detached Color Network ($C_n$):**
    Create a color network $C_n$ that takes only geometry features (from the SDF network) as input, explicitly excluding the viewing direction vector [S1]. Use the same sampling points and geometry features as the original color network $C_o$ [S1].

3.  **Detach Optimization Graph:**
    Detach all computations involving $C_n$ from the main pose-NeRF optimization graph [S1]. This ensures that the loss calculated from $C_n$ does not backpropagate to the SDF network or the primary color network $C_o$, maintaining the performance of the NSR backbone [S1].

4.  **Compute Rendering Losses:**
    For each training image $i$, compute the photometric loss $L_{color} = \|\hat{C} - C\|_1$ for both networks [S1]. Estimate $PSNR_o$ from $L_{color}(C_o)$ and $PSNR_n$ from $L_{color}(C_n)$ for efficiency [S1].

5.  **Update Confidence Scores:**
    Update the confidence score for each view $v_i$ using the PSNR estimated by the detached network $C_n$:
    $$ CS(v_i) = CS(v_i) + \lambda_c \cdot PSNR_n(v_i) $$
    [S1]

6.  **Normalize Confidence Scores:**
    After updating, normalize the confidence scores to form a probability distribution for ray sampling:
    $$ CS(v_i) = \frac{CS(v_i)}{\sum_{v \in V} CS(v)} $$
    This distribution guides the training to sample more rays from poses with higher confidence [S1].

7.  **Identify Outliers:**
    Monitor the discrepancy between $PSNR_o$ and $PSNR_n$ [S1]. If $|PSNR_o - PSNR_n| > \tau_1$ (where $\tau_1 = 9$), the pose is flagged as an outlier, indicating anomalous data due to shape-radiance ambiguity [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def initialize_confidence(views, match_counts):
    """Initialize confidence scores based on keypoint matches."""
    confidence = {v: match_counts[v] for v in views}
    total = sum(confidence.values())
    for v in views:
        confidence[v] /= total
    return confidence

def estimate_psnr_from_loss(loss_value):
    """Estimate PSNR from rendering loss for efficiency."""
    # Sources do not specify exact conversion; standard L1-to-PSNR approximation used [G].
    return 10.0 * math.log10(1.0 / max(loss_value, 1e-8))

def update_confidence(views, confidence, psnr_n_values, lambda_c):
    """Update confidence scores using PSNR from detached network and normalize."""
    for v in views:
        confidence[v] += lambda_c * psnr_n_values[v]
    total = sum(confidence.values())
    for v in views:
        confidence[v] /= total
    return confidence

def detect_outliers(psnr_o_values, psnr_n_values, threshold):
    """Identify outliers based on discrepancy between C_o and C_n PSNR."""
    outliers = []
    for v in psnr_o_values:
        if abs(psnr_o_values[v] - psnr_n_values[v]) > threshold:
            outliers.append(v)
    return outliers
```

**Edge Cases and Pitfalls:**
*   **Shape-Radiance Ambiguity:** Traditional color networks $C_o$ (with view direction) can render high-PSNR images even for wrong poses, leading to incorrect sampling if used for confidence [S1].
*   **Overfitting:** The detached network $C_n$ must not be coupled with the main optimization to prevent it from learning pose-specific artifacts that defeat its purpose [S1].
*   **Computational Cost:** While $C_n$ adds overhead, using a shallow MLP minimizes the impact on training time [S1].

## Operating characteristics
*   **Time Complexity:** Adds minimal computational overhead because $C_n$ is a shallow MLP, similar to the existing color network [S1]. Training time increases slightly but remains comparable to baseline NeuS/SG-NeRF (e.g., 13 hours for 150k iterations on SG-NeRF, 22 hours for 300k iterations on DTU on RTX 3090) [S1].
*   **Memory Complexity:** Requires storing parameters for an additional shallow MLP $C_n$ [S1].
*   **Performance:** Effectively differentiates inliers and outliers, leading to higher quality 3D reconstructions and accurate pose rectification [S1].
*   **Strengths:** Robust against shape-radiance ambiguity; simple rule-based thresholding ($\tau_1=9$) for outlier detection; does not complicate the joint pose-NeRF optimization [S1].
*   **Limitations:** Relies on the assumption that view-independent rendering quality correlates better with pose correctness than view-dependent rendering; requires careful tuning of $\lambda_c$ and $\tau_1$ [S1].

## Background
*   **Origin:** Introduced in "Robust SG-NeRF: Robust Scene Graph Aided Neural Surface Reconstruction" [S1].
*   **History:** Addresses limitations in SG-NeRF where heuristic confidence updating based solely on PSNR failed to distinguish inliers from outliers due to shape-radiance ambiguity [S1].
*   **Usage:** Used in object-level 3D surface reconstruction from unorganized inward-facing images, specifically on datasets like SG-NeRF and DTU [S1].

## Sources
[S1] Robust SG-NeRF: Robust Scene Graph Aided Neural Surface Reconstruction, https://arxiv.org/abs/2411.13620v1, fetched 2026-10-26
