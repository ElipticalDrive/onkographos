# Gaussian Pruning and Sampling

Also called: GRay pruning, Importance-based pruning, Weight pruning, Weight-Based Pruning

## Overview
Gaussian Pruning and Sampling is a density control strategy in 3D Gaussian Splatting that reduces the number of Gaussian primitives by removing those with minimal contribution to the rendered image [S1, S3][S4, unofficial]. It solves the problem of excessive Gaussian counts generated during densification, which increases memory usage and rendering latency without improving visual fidelity [S1, S3]. Unlike [Opacity Pruning](14627-opacity-pruning.md), which relies solely on transparency, or [Size-based Pruning](17737-size-based-pruning.md), which looks only at geometric extent, this method evaluates the accumulated blending weights (importance) of Gaussians across training views [S1, S3]. It builds on [Gaussian Splitting and Pruning](3304-gaussian-splitting-and-pruning.md) [G].

## How it works
**Inputs:** A set of 3D Gaussians $\{G_i\}$, a set of training views (cameras) $\{V\}$, and the rendered images or intermediate blending weights from the forward pass [S1][S2, unofficial].
**Outputs:** A reduced set of Gaussians $\{G_i'\}$ where low-importance primitives are removed [S1].

**Data Structures:**
*   **Gaussian List:** Each Gaussian $G_i$ stores its 3D mean $\mu_i$, covariance $\Sigma_i$ (or scale/rotation), opacity $\alpha_i$, and spherical harmonics coefficients [G].
*   **Importance Score Array:** A 1D array $I$ of size $N$ (number of Gaussians), where $I_i$ stores the accumulated importance score for $G_i$ [S1].

**Steps:**

1.  **Initialize Importance Scores:**
    Set $I_i = 0$ for all $i \in \{1, \dots, N\}$ [G].

2.  **Compute Importance Scores:**
    Iterate over all training views $v \in V$ [G]. For each view, iterate over all rays $r$ (pixels) in the view [G]. If Gaussian $G_i$ intersects ray $r$, add its blending weight $w_i(r)$ to $I_i$ [S1]. The blending weight $w_i(r)$ is defined as $T(r) \cdot \alpha_i(r)$, where $T(r)$ is the transmittance accumulated before $G_i$ and $\alpha_i(r)$ is the opacity-weighted 2D footprint contribution [S2, unofficial].
    
    *Formula (Standard Weight Accumulation) [S1]:*
    $$ I_i = \sum_{j=1}^{K} w_{ij} $$
    where $I_i$ is the importance score of Gaussian $G_i$, $w_{ij}$ is the blending weight of $G_i$ for ray $j$, and $K$ is the total number of rays intersected with $G_i$.
    
    *Alternative Formula (Global Importance) [S4, unofficial]:*
    $$ G_j = \sum_{i=1}^{MHW} I(G(X_j), r_i) \cdot \sigma_j \cdot \gamma_j(\Sigma) $$
    where $G_j$ is the global importance score for Gaussian $j$, $M$ is the number of training views, $H$ and $W$ are image height and width, $I(\cdot)$ is an indicator function (1 if Gaussian intersects ray $r_i$, 0 otherwise), $\sigma_j$ is the opacity of Gaussian $j$, and $\gamma_j(\Sigma)$ represents the volume factor [S4, unofficial].
    
    *Optimization Note:* In some implementations, the score $s_i$ is obtained via a single backward pass per view, computing the gradient of the summed rendering with respect to a unit scalar color assigned to every Gaussian [S2, unofficial].

3.  **Normalize Scores:**
    Some methods average the score over the number of views or pixels to prevent bias towards Gaussians seen by more cameras [S3].
    $$ \bar{I}_i = \frac{1}{|V_i| \cdot |v|} \sum_{v \in V_i} \sum_{r \in v} w_i(r) $$
    where $V_i$ is the set of views observing $G_i$, $|V_i|$ is the count of those views, $|v|$ is the number of rays in view $v$, and $w_i(r)$ is the accumulation weight [S3].

4.  **Pruning Decision:**
    Compare $I_i$ (or $\bar{I}_i$) against a threshold $\gamma_{\text{prune}}$ or select the top $K$ Gaussians [S1][S2, unofficial].
    
    *Threshold-based [S3]:*
    Remove $G_i$ if:
    $$ \bar{I}_i < \gamma_{\text{prune}} $$
    Typical value: $\gamma_{\text{prune}} = 10^{-7}$ [S3].
    
    *Count-based [S2, unofficial]:*
    Keep the $K = k \cdot N$ Gaussians with the highest scores, where $N$ is the number of context views and $k$ is a constant (e.g., $k=10,368$) [S2, unofficial]. Discard the rest [S2, unofficial].

5.  **Update Representation:**
    Remove pruned Gaussians from the list and re-index remaining Gaussians [G].

6.  **Re-optimization:**
    Optimize the remaining Gaussian parameters until convergence or for a fixed number of iterations [S1]. Note that optimization does not fully recover quality lost during pruning; for example, PSNR may still degrade from 25.2 dB to 24.9 dB after pruning and optimization [S1].

**Pseudocode (Threshold-based pruning):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_pruning(gaussians, views, blending_weights, gamma_prune):
    # gaussians: list of Gaussian objects
    # views: list of view objects with attribute num_rays
    # blending_weights: dict mapping (view_idx, ray_idx) -> list of (gaussian_idx, weight)
    # gamma_prune: float threshold, e.g., 1e-7
    N = len(gaussians)
    importance = [0.0] * N
    view_counts = [0] * N
    ray_counts = [0] * N

    for v_idx, view in enumerate(views):
        for r_idx in range(view.num_rays):
            for g_idx, w in blending_weights.get((v_idx, r_idx), []):
                importance[g_idx] += w
                ray_counts[g_idx] += 1
            view_counts[g_idx] += 1

    keep_indices = []
    for g_idx in range(N):
        if ray_counts[g_idx] == 0:
            continue
        avg_weight = importance[g_idx] / (view_counts[g_idx] * ray_counts[g_idx])
        if avg_weight >= gamma_prune:
            keep_indices.append(g_idx)

    return [gaussians[i] for i in keep_indices]
```

**Parameters:**
*   $\gamma_{\text{prune}}$: Pruning threshold. Default: $10^{-7}$ [S3].
*   Pruning Frequency: Every 500 iterations [S3].
*   $k$: Gaussians per view (for count-based). Default: 10,368 [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Overlapping/Under-reconstruction:** Pruning alone does not fix inefficient spatial distribution (clustering or gaps) and may degrade PSNR if too aggressive [S1].
*   **Opacity Bias:** Opacity-based pruning (thresholding $\alpha_i$) can remove geometrically critical Gaussians in low-texture regions or cause quality drops if thresholds are not carefully tuned (e.g., $\mu_{\text{prune}}^{\text{Opacity}}=0.100$ causes noticeable quality drop) [S1, S3][S4, unofficial].
*   **Information Loss:** Excessively high pruning ratios lead to significant detail loss and decline in visual fidelity [S4, unofficial].

## Subtopics

### [Contribution-based Pruning](9445-contribution-based-pruning.md)
Contribution-based Pruning is a density control strategy in 3D Gaussian Splatting that removes redundant Gaussian primitives by jointly evaluating their opacity and spatial scale attributes. It solves the problem of excessive Gaussian counts generated during densification, conserving computational resources and ensuring precise scene representation. Unlike [Opacity Pruning](14627-opacity-pruning.md), which relies solely on transparency, or [Size-based Pruning](17737-size-based-pruning.md), which looks only at geometric extent, this method requires a Gaussian to be both low-opacity and small-scale to be considered insignificant, balancing rendering quality and computational efficiency.

### [Influence Pruning](16884-influence-pruning.md)
Influence Pruning is a density control method for 3D Gaussian Splatting that removes Gaussians with low impact on the final rasterized image, thereby reducing memory usage and training time without degrading reconstruction quality. Unlike standard opacity reset, which only removes transparent Gaussians, this method identifies and discards Gaussians that are occluded (transmittance $T=0$) or have negligible scale, even if their intrinsic opacity is high.

### Global Importance Pruning
Global Importance Pruning is a technique that reduces the number of 3D Gaussians by removing those with the lowest contribution to the rendered image across all training views, preserving accuracy while reducing over-parameterization [S4, unofficial]. It calculates a global importance score $G_j$ for every Gaussian by iterating over all training pixels, considering both opacity and volume [S4, unofficial]. Gaussians are ranked by $G_j$ and the lowest scoring ones are proportionally pruned [S4, unofficial]. An excessively high pruning ratio is avoided to prevent significant information loss [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot R)$, where $N$ is the number of Gaussians and $R$ is the total number of rays (pixels) across all training views [G]. The backward pass method [S2, unofficial] reduces this to a single gradient computation per view.
*   **Memory Complexity:** $O(N)$ to store importance scores [G].
*   **Performance:**
    *   Pruning reduces Gaussian count significantly (e.g., 6.1M to 0.6M [S1]; 3.27M to 1.52M [S3]).
    *   **Quality:** Can degrade PSNR slightly (25.2 dB to 24.9 dB [S1]) or maintain/improve it with careful thresholding (26.42 dB to 26.47 dB [S3]). LPIPS may increase slightly (0.234 to 0.236 [S3]).
    *   **Speed:** Improves FPS (189 to 248 [S3]) and reduces optimization time (7:26 to 05:40 [S3]).
    *   **Comparison:** Outperforms opacity-based pruning in training overhead and final FPS [S3]. Opacity pruning requires higher thresholds and results in slower training and lower FPS [S3].
*   **Strengths:** Simple to implement; effective at removing redundant primitives; improves rendering speed.
*   **Limitations:** Does not address spatial distribution issues (clustering); aggressive pruning degrades quality; requires re-optimization to recover fidelity [S1].

## Background
Gaussian Pruning and Sampling originates from the analysis of redundancy in 3D Gaussian Splatting representations [S1]. It was introduced as a straightforward method to reduce the number of Gaussians by accumulating blending weights [S1]. Subsequent works like GRay [S3] and FineSplat [S2, unofficial] refined the importance metric to be view-averaged and occlusion-aware. EA-3DGS [S4, unofficial] proposed a global importance score incorporating volume factors.

## Sources
[S1] Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians, https://doi.org/10.1007/978-3-031-72980-5_10, fetched 2026-10-26
[S2] FineSplat: Fine Patches, Local Groups, Detailed Splats, https://arxiv.org/abs/2610.25011, fetched 2026-10-29 (unofficial)
[S3] GRay: Ray Tracing 3D Gaussians Near the Speed of Splats, https://doi.org/10.1145/3804496, fetched 2026-10-29
[S4] EA-3DGS: Efficient and Adaptive 3D Gaussians with Highly Enhanced Quality for outdoor scenes, https://doi.org/10.48550/arXiv.2505.10787, fetched 2026-10-30 (unofficial)
