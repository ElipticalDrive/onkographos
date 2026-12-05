# Average Contribution Criterion

Also called: Ours

## Overview
The Average Contribution Criterion is a densification strategy for 3D Gaussian Splatting that determines whether a Gaussian primitive should be split or cloned based on its mean blending weight per view rather than a binary view count or raw pixel coverage [S1, unofficial]. It solves the problem of occlusion bias inherent in standard 3D Gaussian Splatting, where fully occluded views inflate the denominator of the densification score, artificially suppressing the gradient magnitude and preventing necessary densification in complex, occluded scenes [S1, unofficial]. Unlike sibling methods that rely on distance scaling or pixel counts, this criterion is intrinsically self-limiting, producing fewer Gaussians at matched quality without requiring external guard rails [S1, unofficial].

## How it works
The method computes a scalar score $\gamma_i^{\text{Ours}}$ for each Gaussian $i$ by aggregating positional gradients across all views where the Gaussian contributes, normalized by the sum of mean blending weights in those views [S1, unofficial].

**Inputs:**
- Set of active Gaussians $\mathcal{G}$ [S1, unofficial].
- Training loss $L$ [S1, unofficial].
- Set of training views $V$ [S1, unofficial].
- For each Gaussian $i$ and view $v$:
  - $N_{i,v}$: Number of pixels where Gaussian $i$ contributes ($w_{i,p} > 0$) [S1, unofficial].
  - $w_{i,p}$: Blending weight of Gaussian $i$ at pixel $p$ in view $v$, defined as $w_{i,p} = \alpha_{i,p} T_{i,p}$, where $\alpha_{i,p}$ is opacity and $T_{i,p}$ is transmittance [S1, unofficial].
  - $g_{i,v}$: Gradient of the training loss with respect to the Gaussian's projected screen-space mean $\mu_i$ in view $v$ [S1, unofficial].

**Outputs:**
- Densification score $\gamma_i^{\text{Ours}}$ for each Gaussian [S1, unofficial].
- Boolean flag indicating if Gaussian $i$ should be densified [S1, unofficial].

**Data Structures:**
- Accumulators for each Gaussian $i$:
  - `sum_grad_norm`: Float, initialized to 0. Stores $\sum_v \|g_{i,v}\|$ [S1, unofficial].
  - `sum_mean_weight`: Float, initialized to 0. Stores $\sum_v \bar{w}_{i,v}$ [S1, unofficial].

**Parameters:**
- Densification threshold: $0.002$ [S1, unofficial].
- Denominator floor constant: $1$ [S1, unofficial].

**Steps:**
1. For each Gaussian $i \in \mathcal{G}$:
   a. Initialize `sum_grad_norm` = 0 and `sum_mean_weight` = 0 [S1, unofficial].
   b. For each view $v \in V$:
      i. Identify pixels $p$ where $w_{i,p} > 0$. Let this set be $P_{i,v}$ [S1, unofficial].
      ii. If $P_{i,v}$ is empty, continue to next view [S1, unofficial].
      iii. Compute the mean blending weight for view $v$:
          $$ \bar{w}_{i,v} = \frac{1}{|P_{i,v}|} \sum_{p \in P_{i,v}} w_{i,p} $$
      iv. Compute the per-view gradient $g_{i,v}$. The source defines this as the accumulated gradient of the loss with respect to the screen-space mean:
          $$ g_{i,v} = \sum_{p \in P_{i,v}} w_{i,p} s_{i,p} $$
          where $s_{i,p}$ is a weight-independent vector combining photometric residual, geometric steering, and local contrast [S1, unofficial]. In practice, this is the gradient $\frac{\partial L}{\partial \mu_i}$ computed during backpropagation for view $v$ [S1, unofficial].
      v. Add the gradient magnitude to the accumulator:
          `sum_grad_norm` += $\|g_{i,v}\|$
      vi. Add the mean blending weight to the accumulator:
          `sum_mean_weight` += $\bar{w}_{i,v}$
   c. Compute the final criterion score:
      $$ \gamma_i^{\text{Ours}} = \frac{\text{sum\_grad\_norm}}{1 + \text{sum\_mean\_weight}} $$
   d. If $\gamma_i^{\text{Ours}} > 0.002$, mark Gaussian $i$ for densification (split or clone) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_average_contribution_score(gaussians, views, loss_gradients, blending_weights_map):
    """
    Computes the Average Contribution Criterion score for each Gaussian.
    
    Args:
        gaussians: List of Gaussian objects, each having an ID.
        views: List of view indices.
        loss_gradients: Dictionary mapping (gaussian_id, view_index) to the 
                        gradient vector g_{i,v} (2D vector in screen space).
        blending_weights_map: Dictionary mapping (gaussian_id, view_index) to 
                              a list of blending weights w_{i,p} for contributing pixels.
        
    Returns:
        scores: Dictionary mapping gaussian_id to score gamma_i.
        to_densify: Set of gaussian_ids where score > 0.002.
    """
    scores = {}
    to_densify = set()
    threshold = 0.002
    floor = 1.0
    
    for g in gaussians:
        g_id = g.id
        sum_grad_norm = 0.0
        sum_mean_weight = 0.0
        
        for v in views:
            grad = loss_gradients.get((g_id, v))
            if grad is None:
                continue
                
            weights = blending_weights_map.get((g_id, v))
            if not weights:
                continue
                
            mean_weight = sum(weights) / len(weights)
            
            grad_norm = math.sqrt(grad[0]**2 + grad[1]**2)
            sum_grad_norm += grad_norm
            sum_mean_weight += mean_weight
            
        score = sum_grad_norm / (floor + sum_mean_weight)
        scores[g_id] = score
        
        if score > threshold:
            to_densify.add(g_id)
            
    return scores, to_densify
```

**Edge Cases and Pitfalls:**
- **Denominator Floor:** The constant $1$ in the denominator is critical [S1, unofficial]. Without it, rarely observed Gaussians (where $\sum_v \bar{w}_{i,v} \to 0$) would receive unbounded scores, causing training divergence [S1, unofficial].
- **Occlusion Handling:** The criterion is occlusion-aware because $\bar{w}_{i,v}$ includes transmittance $T_{i,p}$ [S1, unofficial]. The transmittance attenuates partial occlusion, grazing observations, and low-opacity views that leave a pixel count unchanged [S1, unofficial].
- **Threshold Calibration:** The threshold $0.002$ was calibrated on a subset of the Mip-NeRF360 dataset (bicycle, bonsai, counter, garden) and kept fixed for all experiments [S1, unofficial]. Deviating from this threshold can lead to under-densification (higher LPIPS) or over-densification (lower PSNR) [S1, unofficial].
- **Instability of Alternatives:** The raw pixel-count criterion (PixelGS without distance scaling) overdensifies past the $\sim 16.8$M trainable-count limit until training crashes on large Zip-NeRF scenes [S1, unofficial]. PixelGS with distance scaling systematically suppresses near-object detail because it relies on scene extent, which is unreliable on large scenes [S1, unofficial].

## Subtopics

### [Multi-View Density Control Criterion](5663-multi-view-density-control-criterion.md)
Uses a count of views where the Gaussian is visible, weighted by opacity. It is simpler but less sensitive to the degree of contribution within a view compared to the average contribution criterion.

### [Complexity-Aware Adaptive Density Control](16126-complexity-aware-adaptive-density-control.md)
Incorporates scene complexity metrics into the densification decision. It is chosen when scene geometry varies significantly in complexity, whereas the average contribution criterion is preferred for its simplicity and robustness in occluded scenes.

### [Frequency-Aware Adaptive Splat Spawning](19904-frequency-aware-adaptive-splat-spawning.md)
Prioritizes splitting based on high-frequency image details. It is used when preserving fine textures is critical, while the average contribution criterion is better for general densification in occluded areas.

### [Edge-Aware Score (EAS)](24002-edge-aware-score-eas.md)
Focuses on gradient magnitudes at edges. It is selected for sharp edge preservation, whereas the average contribution criterion provides a more holistic view of Gaussian visibility and contribution.

## Operating characteristics
- **Time Complexity:** The criterion requires iterating over all Gaussians and all views, computing blending weights and gradients. This is comparable to standard 3D Gaussian Splatting densification steps, adding minimal overhead as gradients and blending weights are already computed during training [S1, unofficial].
- **Memory Complexity:** Requires storing the sum of gradient norms and sum of mean blending weights per Gaussian, which is $O(|\mathcal{G}|)$ additional memory [S1, unofficial].
- **Performance:** On Zip-NeRF scenes (30k iterations), the method achieves 25.81 PSNR, 0.830 SSIM, 0.330 LPIPS, and 0.106 GMSD using 1.133 million Gaussians in 29.9 minutes [S1, unofficial]. On Zip-NeRF scenes (210k iterations), it achieves 26.60 PSNR, 0.852 SSIM, 0.282 LPIPS, and 0.087 GMSD using 2.495 million Gaussians in 262.9 minutes [S1, unofficial]. At 300k iterations, the Gaussian count stays bounded at 2.75M while continuing to improve in LPIPS and GMSD [S1, unofficial]. On the Deep Blending dataset (Reset variant), it achieves 29.90 PSNR, 0.902 SSIM, and 0.231 LPIPS using 1.656M Gaussians [S1, unofficial]. On the Deep Blending dataset (Decay variant), it achieves 30.03 PSNR, 0.905 SSIM, and 0.234 LPIPS using 0.894M Gaussians [S1, unofficial]. On the calibration subset, it achieves 28.31 PSNR, 0.875 SSIM, 0.160 LPIPS, and 0.073 GMSD with 1.79M Gaussians [S1, unofficial].
- **Strengths:** Intrinsically self-limiting; does not diverge on large scenes; produces fewer Gaussians (roughly 55–75% of other criteria's counts) at matched quality; robust to occlusion [S1, unofficial].
- **Limitations:** Requires calibration of the threshold; performance on very small scenes may be similar to other criteria as occlusion is less prevalent [S1, unofficial].
- **When to Use:** Recommended for scenes with significant occlusion or large scale where standard criteria (like PixelGS) diverge or require complex distance scaling [S1, unofficial].
- **When Not to Use:** For simple scenes with minimal occlusion, the benefit may be marginal compared to simpler criteria [S1, unofficial].

## Background
The Average Contribution Criterion was introduced in the paper "Counting Contributions, Not Views: Occlusion-Aware Densification for 3D Gaussian Splatting" [S1, unofficial]. It addresses limitations in the original 3D Gaussian Splatting densification criterion, which averages gradient magnitudes over the number of observed views, ignoring the degree of visibility within each view [S1, unofficial]. The method was developed to improve densification efficiency and robustness in complex, occluded environments, such as those found in the Zip-NeRF dataset [S1, unofficial].

## Sources
[S1] Counting Contributions, Not Views: Occlusion-Aware Densification for 3D Gaussian Splatting, https://arxiv.org/abs/2610.27108, fetched 2026-10-26 (unofficial)
