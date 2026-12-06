# Multi-View Color Blending
## Overview
Multi-View Color Blending fuses RGB colors from $N$ source reference views into a query point $p$ for a target viewing direction $v$ using weights derived from updated multi-view features and view direction differences [S1, S3]. It directly blends original pixel colors rather than projecting aggregated latent features to color [S1].

## How it works
**Inputs:**
*   $N$: Number of source reference views. [S1]
*   $p$: The 3D query point in space. [S1]
*   $v$: The viewing direction vector for the target ray at point $p$. [S1]
*   $\{c_i\}_{i=1}^N$: The original RGB colors from the $N$ source views corresponding to the projection of $p$. [S1]
*   $\{f'_i\}_{i=1}^N$: Updated multi-view features for each source view. [S1]
*   $\{v_i\}_{i=1}^N$: The viewing directions of the $N$ source cameras. [S1]

**Outputs:**
*   $\eta_i$: Blending weight for the $i$-th source view. [S1]
*   $C(p, v)$: The final blended radiance (color) at point $p$ for direction $v$. [S1]

**Data Structures:**
*   Features $f'_i$: Vector of dimension $D_f$. [G]
*   Colors $c_i$: Vector of dimension 3 (RGB). [G]
*   Directions $v, v_i$: Unit vectors of dimension 3. [G]

**Steps:**
1.  **Feature Concatenation:** For each source view $i \in \{1, \dots, N\}$, compute the difference between the target viewing direction $v$ and the source view direction $v_i$ [S1]. Concatenate the updated multi-view feature $f'_i$ with this direction difference [S1].
    $$ \text{input}_i = [f'_i; v - v_i] $$
    [S1]

2.  **Weight Prediction:** Pass the concatenated input $\text{input}_i$ through a Multi-Layer Perceptron (MLP), denoted as $\mathcal{M}$, to produce a scalar logit [S1]. Apply the Softmax function across all $N$ views to obtain the blending weights $\eta_i$ [S1].
    $$ \eta_i = \frac{\exp(\mathcal{M}(\text{input}_i))}{\sum_{j=1}^N \exp(\mathcal{M}(\text{input}_j))} $$
    [S1]

3.  **Color Blending:** Compute the final radiance as the weighted sum of the source colors [S1].
    $$ C(p, v) = \sum_{i=1}^N \eta_i c_i $$
    [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def multi_view_color_blending(p, v, N, source_views):
    """
    Blends colors from N source views for a query point p and viewing direction v.
    
    Args:
        p: 3D query point (contextual, not explicitly used in blending formula)
        v: Target viewing direction vector (list/tuple of 3 floats)
        N: Number of source views
        source_views: List of N dictionaries containing:
            - 'c': Color vector (list/tuple of 3 floats)
            - 'f_prime': Updated multi-view feature vector (list of floats)
            - 'v_i': Source view direction vector (list/tuple of 3 floats)
            
    Returns:
        blended_color: Final RGB color (list of 3 floats)
    """
    blended_color = [0.0, 0.0, 0.0]
    logits = []
    
    for i in range(N):
        c_i = source_views[i]['c']
        f_prime_i = source_views[i]['f_prime']
        v_i = source_views[i]['v_i']
        
        # Step 1: Concatenate feature with direction difference
        direction_diff = [v[j] - v_i[j] for j in range(3)]
        input_vector = f_prime_i + direction_diff
        
        # Step 2: Predict weight via MLP and Softmax
        logit = mlp_forward(input_vector)  # MLP architecture not specified in sources [G]
        logits.append(logit)
        
    # Apply Softmax with numerical stability
    max_logit = max(logits)
    exp_logits = [math.exp(l - max_logit) for l in logits]
    sum_exp = sum(exp_logits)
    weights = [e / sum_exp for e in exp_logits]
    
    # Step 3: Weighted sum of colors
    for i in range(N):
        blended_color = [blended_color[j] + weights[i] * c_i[j] for j in range(3)]
        
    return blended_color

def mlp_forward(x):
    # Simple 2-layer MLP implementation with dummy weights for valid Python execution; exact architecture not provided [G]
    w1 = [[1.0, 0.0, 0.0]]
    b1 = [0.0]
    w2 = [1.0]
    b2 = 0.0
    h = [max(0.0, sum(w * xi for w, xi in zip(w1[0], x[:len(w1[0])])) + b1[0])]
    return sum(w * val for w, val in zip(w2, h)) + b2
```

**Parameters:**
*   MLP Architecture: Not specified in sources. [G] Typically involves 1-2 hidden layers with ReLU activations.
*   Feature Dimension $D_f$: Not specified in sources. [G] Depends on the preceding feature extractor.

**Edge Cases and Pitfalls:**
*   **Occlusion:** The method relies on feature similarity and view direction. If a source view is heavily occluded, the feature $f'_i$ may be unreliable [S1]. Visibility is explicitly noted as important in multi-view aggregation due to occlusions [S1].
*   **View Direction Difference:** The term $v - v_i$ assumes Euclidean difference [G]. If $v$ and $v_i$ are unit vectors, this difference magnitude relates to the angle between them [G].
*   **Softmax Numerical Stability:** Large logits can cause overflow; subtracting the max logit before exponentiation is required [G].

## Subtopics

### [Reference View Aggregator Transformer](19224-reference-view-aggregator-transformer.md)
The Reference View Aggregator Transformer predicts the color of a target ray by aggregating information from $K$ reference views. It blends actual pixel colors from all epipolar line samples across all reference views, weighted by learned attention mechanisms, rather than aggregating features in an abstract latent space. This direct blending of input pixel values is argued to improve generalization to novel scenes compared to feature-space aggregation. Choose this method when attention-based pixel-level fusion is preferred over lightweight MLP weighting.

### [Feature Blending](13099-feature-blending.md)
Feature Blending aggregates pixel-aligned features from multiple source views to provide a rich input representation for a neural radiance field (NeRF). It utilizes viewing directions and angular relationships relative to the source cameras. It differs from sibling methods like the Reference View Aggregator Transformer by employing a lightweight MLP to estimate blending weights based on feature similarity and view geometry, rather than attention mechanisms. Choose this method when generalizable neural rendering requires fusing original colors and features from $N$ reference views into query points using view-dependent weights.

## Operating characteristics
*   **Time Complexity:** Linear in the number of source views $N$ for the weight prediction and summation steps, assuming constant-time MLP evaluation [G].
*   **Memory Complexity:** Requires storing features and colors for $N$ views [G].
*   **Strengths:** Leverages explicit geometric cues (view direction differences) to handle visibility [S1, S3].
*   **Limitations:** Performance depends heavily on the quality of the updated multi-view features $\{f'_i\}$ [S1]. If features are noisy or occluded, weights may be incorrect [G].
*   **When to use:** When generalizing to novel scenes from sparse or multi-view inputs is required, and direct color fusion is preferred over latent space manipulation [S1].
*   **When not to use:** When computational resources are extremely limited and $N$ is large, as MLP evaluation per view adds overhead [G].

## Background
Multi-View Color Blending originates from generalizable neural radiance field (NeRF) methods that aim to reconstruct 3D scenes from a set of input images without per-scene optimization [G]. The specific formulation of concatenating updated multi-view features with view direction differences and using an MLP for Softmax weights is detailed in VolRecon [S1][S2, unofficial]. The method builds on earlier work in multi-view stereo and attention-based aggregation [S1, S3].

## Sources
[S1] VolRecon: Volume Rendering of Signed Ray Distance Functions for Generalizable Multi-View Reconstruction, https://doi.org/10.1109/cvpr52729.2023.01601, fetched 2026-10-26
[S2] [PDF] VolRecon: Volume Rendering of Signed Ray Distance Functions for ..., https://openaccess.thecvf.com/content/CVPR2023/papers/Ren_VolRecon_Volume_Rendering_of_Signed_Ray_Distance_Functions_for_Generalizable_CVPR_2023_paper.pdf, fetched 2026-10-26 (unofficial)
[S3] NeRF-SDP: Efficient Generalizable Neural Radiance Field with Scene Depth Perception, https://doi.org/10.1145/3595916.3626380, fetched 2026-10-30
