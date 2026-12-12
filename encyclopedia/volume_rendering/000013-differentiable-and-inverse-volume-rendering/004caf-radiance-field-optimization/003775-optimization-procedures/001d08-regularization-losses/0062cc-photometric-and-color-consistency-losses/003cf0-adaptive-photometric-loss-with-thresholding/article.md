# Adaptive Photometric Loss with Thresholding

Also called: Level-1 Photometric Loss, Opacity-Weighted Loss

## Overview
This method defines a composite photometric loss for differentiable volume rendering that combines a standard mean squared error term with a normalized error term to handle early ray termination [S1]. It addresses the problem of inaccurate color reconstruction in regions where volume rendering is truncated due to high opacity, ensuring the model covers the full color range even when rays do not reach the background [S1]. It sets itself apart from standard MSE losses by explicitly weighting the error based on remaining opacity and from simple thresholding methods by dynamically adjusting the influence of the normalization term over training epochs [S1].

## How it works
The method computes a total photometric loss $L_{rgb}$ by summing contributions from 5 grid levels ($l=1$ to $5$) [S1]. For each level, the loss is a weighted combination of two parts: a standard part and a normalized part [S1].

**Inputs and Outputs:**
*   **Inputs:**
    *   $R$: Set of rays in the current batch [S1].
    *   $\hat{C}(r)$: Predicted color for ray $r$, computed via standard volume rendering: $\hat{C}(r) = \sum_{i=1}^{N} T_i \alpha_i c_i$, where $T_i = \prod_{j=0}^{i-1} (1 - \alpha_j)$ [S1].
    *   $C(r)$: Ground truth color for ray $r$ [S1].
    *   $\hat{C}'(r)$: Predicted color for ray $r$ under a specific sampling scheme where rendering stops when remaining opacity $T' < 0.2$, computed as $\hat{C}'(r) = \sum_{\phi=1}^{N} T'_\phi \alpha_\phi c_\phi$ [S1].
    *   $T'_\phi$: Remaining opacity at step $\phi$ in the truncated rendering process [S1].
    *   $epoch$: Current training epoch [S1].
*   **Outputs:**
    *   $L_{rgb}$: Total photometric loss scalar [S1].

**Data Structures:**
Not given in the sources.

**Parameters:**
*   $\beta$: Weight for Part 1. Defined as $\beta = 0.8 \lfloor \frac{epoch}{10000} \rfloor$ [S1].
*   $f$: Threshold for sampling point selection. Defined as $f = \min\{0.3, \lfloor \frac{epoch - 10000}{10000} \rfloor \times 0.012\}$ for $epoch \ge 10000$, and $f=0$ for $epoch < 10000$ [S1].

**Steps:**
1.  **Calculate Part 1 Loss ($L^{part1}_{rgb}$):** Compute the mean squared error between the standard predicted color $\hat{C}(r)$ and ground truth $C(r)$ for all rays in $R$ [S1].
    $$L^{part1}_{rgb}(\theta, V_p) = \sum_{r \in R} (\hat{C}(r) - C(r))^2$$
    [S1]

2.  **Calculate Part 2 Loss ($L^{part2}_{rgb}$):** Compute the squared error between the normalized truncated color and ground truth [S1]. The normalization divides the truncated predicted color $\hat{C}'(r)$ by the remaining opacity $(1 - T'_\phi)$ to account for the fact that rendering stops early [S1].
    $$L^{part2}_{rgb}(\theta, V_p) = \sum_{r \in R} \left( \frac{\hat{C}'(r)}{1 - T'_\phi} - C(r) \right)^2$$
    [S1]
    *Note: In implementation, ensure $1 - T'_\phi$ is not zero. If $T'_\phi \approx 1$, add a small epsilon to the denominator or skip the ray to prevent numerical instability [G].*

3.  **Compute Weight $\beta$:**
    $$\beta = 0.8 \lfloor \frac{epoch}{10000} \rfloor$$
    [S1]
    *   If $epoch < 10000$, $\beta = 0$.
    *   If $10000 \le epoch < 20000$, $\beta = 0.8$.
    *   If $epoch \ge 20000$, $\beta$ continues to increase in steps of 0.8 [S1].

4.  **Compute Level-1 Loss:** Combine Part 1 and Part 2 using $\beta$ [S1].
    $$L^{level-1}_{rgb} = \beta L^{part1}_{rgb} + (1 - \beta) L^{part2}_{rgb}$$
    [S1]
    *Note: The source explicitly states that during the initial 10,000 epochs, the second component has no impact to align with traditional NeRF principles [S1]. However, the explicit formula yields $\beta=0 \Rightarrow L^{level-1}_{rgb} = L^{part2}_{rgb}$ [S1]. Implementers should follow the explicit formula [S1].*

5.  **Sum Levels:** Compute the total photometric loss by summing the level-1 loss across 5 grid levels ($l=1$ to $5$) [S1].
    $$L_{rgb} = \sum_{l=1}^{5} L^{level-1}_{rgb}$$
    [S1]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_photometric_loss(predicted_colors, ground_truth_colors,
                              truncated_predicted_colors, remaining_opacities,
                              epoch, num_levels=5):
    """
    Computes the Adaptive Photometric Loss with Thresholding for one grid level.
    
    Args:
        predicted_colors: array of shape (num_rays, 3), C(r)
        ground_truth_colors: array of shape (num_rays, 3), C(r)
        truncated_predicted_colors: array of shape (num_rays, 3), C'(r)
        remaining_opacities: array of shape (num_rays,), T'
        epoch: int
        num_levels: int, default 5 (used for total loss summation)
        
    Returns:
        Total photometric loss scalar.
    """
    num_rays = predicted_colors.shape[0]
    eps = 1e-6
    
    # Part 1: Standard MSE over rays and channels
    part1_loss = 0.0
    for r in range(num_rays):
        for c in range(3):
            part1_loss += (predicted_colors[r, c] - ground_truth_colors[r, c]) ** 2
            
    # Part 2: Normalized truncated loss
    part2_loss = 0.0
    for r in range(num_rays):
        denom = max(1.0 - remaining_opacities[r], eps)
        for c in range(3):
            norm_color = truncated_predicted_colors[r, c] / denom
            part2_loss += (norm_color - ground_truth_colors[r, c]) ** 2
            
    # Calculate beta
    beta = 0.8 * (epoch // 10000)
    
    # Calculate Level-1 Loss
    level1_loss = beta * part1_loss + (1 - beta) * part2_loss
    
    # Total Loss: Sum over 5 levels
    # [G] In practice, this function is called per level and the results are summed.
    total_loss = level1_loss * num_levels
    
    return total_loss
```

## Subtopics

### View Coverage Adjustment
An optimizing strategy based on view coverage to adjust the intensity of depth and variance loss, addressing view imbalance in regions with different attributes like texture and transparency [S2]. It is chosen when training data has uneven view coverage, such as in indoor scenes with occlusions or low-texture surfaces [S2]. It sets itself apart by dynamically weighting regularization losses based on how many training views observe a specific ray [S2].
*   **Definition:** Uses ray tracing and shadow mapping on a geometry scaffold to obtain a view coverage map $V_i$ for each image, where $V_i \in [1, N]$ is the number of times a pixel is observed [S2].
*   **Steps:**
    1.  Obtain view coverage map $V(\mathbf{r})$ for each ray [S2].
    2.  Calculate adjustment factor $\lambda(\mathbf{r})$ using a piecewise formula [S2].
    3.  Multiply depth and variance loss terms by $\lambda(\mathbf{r})$ [S2].
*   **Formula:**
    $$\lambda (\mathbf {r})=\left \{\begin {array}{ll} 1, & \text {if}\quad V(\mathbf {r})>\alpha \\ 1+\frac {\lambda _{max}-1}{\alpha -1}(\alpha -V(\mathbf {r})),&\text {otherwise} \end {array} \right .$$
    [S2]
*   **Parameters:**
    *   $\alpha$: Threshold constant, set to 9 [S2].
    *   $\lambda_{max}$: Maximum adjustment factor, set to 5 [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method improves rendering quality by concentrating opacity on specific meshes and compressing it towards the object, leading to improved results in later stages [S1].
*   **Strengths:** Handles early ray termination effectively by normalizing the error; dynamically balances between standard and normalized loss [S1].
*   **Limitations:** The source text contains a contradiction regarding initial epoch behavior; potential instability if remaining opacity approaches 1.0 without a numerical guard [S1].
*   **When to use:** When using volume rendering with early termination thresholds (e.g., stopping when remaining opacity drops below 0.2) and needing to enforce color consistency in the truncated region [S1].
*   **When not to use:** Not given in the sources.

## Background
The method originates from UE4-NeRF, which proposes a neural radiance field approach for real-time rendering of large-scale scenes [S1]. It was introduced to improve the proximity of triangle meshes to the object surface by designing a second component of the photometric loss that activates after an initial training phase [S1]. The approach aligns with traditional NeRF modeling principles in the early stages and shifts to a more constrained opacity representation in later stages [S1].

## Sources
[S1] UE4-NeRF: Neural Radiance Field for Real-Time Rendering of Large-Scale Scene, https://doi.org/10.48550/arXiv.2310.13263, fetched 2026-10-29
[S2] NeRFVS: Neural Radiance Fields for Free View Synthesis via Geometry Scaffolds, https://doi.org/10.1109/cvpr52729.2023.01588, fetched 2026-10-26
