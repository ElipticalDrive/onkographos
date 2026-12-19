# Opacity Pruning

Also called: Opacity Based Pruning, Opacity and Scale Pruning

## Overview
Opacity Pruning is a density control strategy in 3D Gaussian Splatting that removes Gaussian primitives with low opacity values, under the assumption that they contribute minimally to the final rendered image [S1]. It differs from gradient-based pruning by using the magnitude of the opacity attribute directly rather than optimization gradients to determine redundancy [S1]. While simple, it requires care to avoid removing essential geometry, as low opacity can sometimes indicate occlusion rather than insignificance [S1].

## How it works
**Inputs:**
- Set of 3D Gaussians $\mathcal{G} = \{g_i\}$, where each $g_i$ has opacity $\alpha_i \in [0, 1]$ [G].
- (Optional) A visibility mask $M$ indicating valid pixels in the training views [S2, unofficial].
- (Optional) Depth information $D$ for distance-based density control [S2, unofficial].
- Threshold $\tau$ (static) or distribution parameters (dynamic/learnable) [S1][S2, unofficial].

**Outputs:**
- Pruned set of Gaussians $\mathcal{G}' \subset \mathcal{G}$ [G].

**Data Structures:**
- Each Gaussian $g_i$ stores opacity $\alpha_i$ [S1].
- Binary mask $b_i \in \{0, 1\}$ indicating if $g_i$ is kept ($1$) or pruned ($0$) [S1].

**Steps:**
1. **Evaluate Opacity:** For each Gaussian $g_i$, retrieve its current opacity value $\alpha_i$ [S1].
2. **Apply Thresholding:**
   - **Static Threshold:** If $\alpha_i < \tau$, mark $g_i$ for removal [S1].
   - **Dynamic Threshold:** Calculate a percentile-based threshold from the current distribution of opacities, constrained by an upper limit [S1].
   - **Learnable Mask:** Use a straight-through estimator to learn a binary mask $b_i$ for each Gaussian, optimized via a sparsity-inducing loss term [S1].
3. **Visibility Filtering (Optional):** If a visible mask $M$ is provided, calculate the projection of each Gaussian onto the image plane. Prune Gaussians projected onto masked (invalid) pixels [S2, unofficial].
4. **Depth/Distance Filtering (Optional):** Use depth $D$ to prune Gaussians located in free space or adjust pruning density based on distance from the camera [S2, unofficial].
5. **Remove:** Discard all Gaussians marked for removal from the scene representation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def opacity_pruning(gaussians, threshold, visible_mask=None, depth_map=None):
    """
    Prune Gaussians based on opacity threshold, visibility mask, and depth.
    
    Args:
        gaussians: List of Gaussian objects with attributes: opacity, center, 
                   view_matrix, focal_length, principal_point_x, principal_point_y.
        threshold: Float, opacity below which Gaussians are pruned.
        visible_mask: Optional 2D boolean array, True for valid pixels.
        depth_map: Optional 2D float array, depth values for valid pixels.
        
    Returns:
        List of Gaussians that pass all pruning criteria.
    """
    pruned_gaussians = []
    
    for g in gaussians:
        # Step 1: Check opacity threshold
        if g.opacity < threshold:
            continue
            
        # Step 2: Optional visibility check
        if visible_mask is not None:
            cx, cy, cz = g.center
            # Apply view transformation
            vx = g.view_matrix[0][0]*cx + g.view_matrix[0][1]*cy + g.view_matrix[0][2]*cz + g.view_matrix[0][3]
            vy = g.view_matrix[1][0]*cx + g.view_matrix[1][1]*cy + g.view_matrix[1][2]*cz + g.view_matrix[1][3]
            vz = g.view_matrix[2][0]*cx + g.view_matrix[2][1]*cy + g.view_matrix[2][2]*cz + g.view_matrix[2][3]
            
            if vz <= 0.0:
                continue
                
            fx, fy = g.focal_length, g.focal_length
            px = int(fx * vx / vz + g.principal_point_x)
            py = int(fy * vy / vz + g.principal_point_y)
            
            if not (0 <= px < visible_mask.shape[1] and 0 <= py < visible_mask.shape[0]):
                continue
            if not visible_mask[py, px]:
                continue
                
        # Step 3: Optional depth check
        if depth_map is not None:
            if vz > 0.0:
                px = int(fx * vx / vz + g.principal_point_x)
                py = int(fy * vy / vz + g.principal_point_y)
                if 0 <= px < depth_map.shape[1] and 0 <= py < depth_map.shape[0]:
                    observed_depth = depth_map[py, px]
                    if vz > observed_depth + 0.05:
                        continue
                        
        pruned_gaussians.append(g)
        
    return pruned_gaussians
```

**Parameters:**
- $\tau$: Opacity threshold. Typical value: Not given in the sources.
- Pruning Iterations (for Recovery-Aware variant): $3300, 6300$ [S3].
- Pruning Percentage (for Recovery-Aware variant): Bottom $20\%$ [S3].

**Edge Cases and Pitfalls:**
- **Floaters:** Low opacity Gaussians may be "floaters" (noise artifacts) or redundant, but removing them requires care to maintain visual quality [S1].
- **Occlusion:** Low opacity may result from occlusion rather than insignificance. Pruning occluded Gaussians prematurely can cause holes in the scene [S1].
- **Overfitting:** In early training, some Gaussians may have low opacity due to overfitting to specific views. Standard opacity pruning might not distinguish these from truly insignificant Gaussians without additional context (e.g., Recovery-Aware Pruning) [S3].

## Subtopics

### [Moderate Pruning](15413-moderate-pruning.md)
Moderate Pruning extends opacity pruning by combining opacity thresholds with a multi-view, loss-driven contribution score. It solves the problem of aggressive performance degradation caused by standard opacity-only pruning, which often removes essential geometry. The method extends opacity pruning to partially and fully occluded Gaussians while restricting pruning to those that have had a chance to be seen.

### [Adaptive Opacity Pruning](15576-adaptive-opacity-pruning.md)
Adaptive Opacity Pruning dynamically adjusts the pruning threshold during 3D Gaussian Splatting optimization to accelerate training and reduce redundancy. It replaces the standard fixed opacity threshold with a dynamic percentile-based threshold constrained by an upper limit, eliminating visually insignificant primitives while preserving structurally important ones. Unlike standard 3DGS which uses a static threshold, this method adapts the pruning threshold based on the distribution of current opacities.

### Recovery-Aware Pruning
Recovery-Aware Pruning (RAP) is a technique to alleviate overfitting by removing potentially overfitted Gaussians early during the densification phase [S3]. It leverages differences in opacity recovery speed during early training stages [S3]. Specifically, it prunes the bottom $20\%$ of Gaussians ranked by opacity at iteration $3300$ and iteration $6300$ [S3]. The original 3DGS resets opacity at $3K, 6K, 9K, 12K$, whereas RAP uses opacity magnitude to prune rather than reset, targeting overfitted Gaussians that negatively impact generalization [S3]. Pruning stops after densification completes at $15K$ iterations [S3].

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of Gaussians, as it involves a single pass to evaluate opacity and apply thresholding [S1].
- **Memory Complexity:** $O(N)$ to store the Gaussian attributes and the binary mask if learnable [S1].
- **Performance:** Simple opacity pruning is computationally inexpensive but may require careful tuning to avoid visual artifacts [S1]. Learnable opacity masking improves pruning effectiveness compared to hard thresholding but adds training overhead due to the sparsity-inducing loss term [S1].
- **Strengths:** Effective at removing floaters and redundant Gaussians, especially when combined with gradient-based pruning [S1]. Can significantly reduce the number of Gaussians while maintaining high visual quality [S1].
- **Limitations:** May remove essential geometry if the threshold is too aggressive or if low opacity is due to occlusion [S1]. Does not account for gradient information, which may be a better indicator of redundancy in some cases [S1].
- **When to Use:** Use when computational efficiency is a priority and the scene has many redundant or noisy Gaussians. Best used in combination with other pruning methods (e.g., gradient-based) for robust results [S1].
- **When Not to Use:** Avoid using opacity pruning alone in scenes with complex occlusion or where low opacity Gaussians are critical for geometry reconstruction [S1].

## Background
First applied in methods like Trimming the Fat [25] and ELMGS [18] alongside gradient-based pruning to remove floaters and redundant Gaussians [S1]. Later, CompGS [22] and Compact 3D [20] introduced learnable opacity masking strategies to improve pruning effectiveness [S1]. Recovery-Aware Pruning [S3] further refined the approach by targeting overfitted Gaussians during the early densification phase.

## Sources
[S1] Compression in 3D Gaussian Splatting: A Survey of Methods, Trends, and Future Directions, https://doi.org/10.1109/TCSVT.2026.3676048, fetched 2026-10-26
[S2] GauStudio: A Modular Framework for 3D Gaussian Splatting and Beyond, https://doi.org/10.48550/arXiv.2403.19632, fetched 2026-10-30 (unofficial)
[S3] Improving Densification in 3D Gaussian Splatting for High-Fidelity Rendering, https://doi.org/10.48550/arxiv.2508.12313, fetched 2026-10-26
