# Scale-Aware Consistency Loss with Hard Mining

Also called: Appendix A.1: Re-weighting, Appendix A.1: Resampling, Re-weighting

## Overview
Scale-Aware Consistency Loss with Hard Mining enforces semantic consistency between rendered and reference features by weighting pixel pairs based on shared mask coverage across scales and selectively sampling hard positive and negative examples [S1, unofficial]. It distinguishes itself from standard semantic consistency by explicitly classifying pairs via mask intersection sums and mining difficult cases where cosine similarity contradicts geometric ground truth [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Rendered semantic features $F \in \mathbb{R}^{C \times H \times W}$, binary masks $M_k \in \{0,1\}^{H_k \times W_k}$ for $k=1\dots K$ scales, and sampled ray indices $I \in \mathbb{Z}^N$ [S1, unofficial].
*   **Outputs:** A scalar loss value representing the semantic inconsistency [S1, unofficial].

**Data Structures**
*   **Features:** Multi-channel feature maps normalized to unit length along the channel dimension [S1, unofficial].
*   **Masks:** Binary tensors indicating valid pixels at each scale, projected to a common resolution for overlap computation [S1, unofficial].
*   **Correlation Matrix:** An $N \times N$ tensor storing pairwise cosine similarities between sampled feature vectors [S1, unofficial].

**Steps**

1.  **Feature Normalization and Regularization:** Compute the $L_2$ norm of the rendered features across the channel dimension and average it over spatial dimensions: $n = \frac{1}{HW} \sum_{c,h,w} \|F[c,h,w]\|_2$ [S1, unofficial]. Apply a regularization loss to encourage the feature magnitude to be close to 1: $L_{\text{norm}} = (1 - n)^2$ [S1, unofficial].
2.  **Scale Interpolation:** Interpolate the rendered features to the resolution of the masks using bilinear interpolation [S1, unofficial].
3.  **Scale Gating:** Apply scale-aware semantic feature gating to modulate features based on scale information [S1, unofficial]. (The exact gating mechanism is not detailed in the sources [G].)
4.  **Ray Sampling:** Extract features corresponding to the selected rays: $F_{\text{sampled}} = F_{\text{gated}}[:, :, I]$ [S1, unofficial].
5.  **Sample Normalization:** Normalize the sampled features to unit length along the channel dimension: $\hat{F} = \text{normalize}(F_{\text{sampled}}, \text{dim}=-1, p=2)$ [S1, unofficial].
6.  **Correlation Computation:** Compute the cosine similarity between all pairs of sampled rays, yielding an $N \times N$ matrix $C$ [S1, unofficial].
7.  **Pair Classification:** Determine the relationship between every pair of pixels $(i, j)$ based on their mask coverage across all scales [S1, unofficial]. Let $S_{ij}$ be the sum of mask intersections for the pair across all $K$ scales [S1, unofficial]. Classify pairs as:
    *   **Consistent Negative:** $S_{ij} = 0$ (no common mask coverage) [S1, unofficial].
    *   **Consistent Positive:** $S_{ij} = K$ (common mask coverage across all scales) [S1, unofficial].
    *   **Inconsistent:** Neither fully positive nor fully negative [S1, unofficial].
8.  **Hard Mining:** From the inconsistent set, calculate the number of samples to draw: $N_{\text{sample}} = \lfloor N_{\text{inconsistent}} / 2 \rfloor$ [S1, unofficial]. Randomly select positive samples from the consistent positive set and negative samples from the consistent negative set using uniform probability $N_{\text{sample}} / N_{\text{set}}$ [S1, unofficial]. Add hard positive samples (common masks but low cosine similarity $< 0.75$) and hard negative samples (no common masks but high cosine similarity $> 0.5$) [S1, unofficial].
9.  **Loss Calculation:** Compute the final loss using the mined hard positives and negatives [G].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def scale_aware_consistency_loss(rendered_features, masks, sampled_ray_indices, num_scales):
    """
    Compute Scale-Aware Consistency Loss with Hard Mining.
    
    Args:
        rendered_features: Tensor of shape (C, H, W)
        masks: List of Tensors of shape (1, H_k, W_k) for each scale
        sampled_ray_indices: Tensor of flat spatial indices (N,)
        num_scales: Integer K, total number of scales
        
    Returns:
        loss: Scalar tensor
    """
    # 1. Feature normalization and regularization
    feature_norm = torch.norm(rendered_features, dim=0, p=2).mean()
    norm_reg_loss = (1 - feature_norm) ** 2
    
    # 2. Interpolate to mask resolution
    target_h, target_w = masks[0].shape[-2:]
    features_interp = F.interpolate(
        rendered_features.unsqueeze(0), size=(target_h, target_w),
        mode='bilinear', align_corners=False
    ).squeeze(0)
    
    # 3. Apply scale gating (mechanism not detailed in sources [G])
    features_with_scale = features_interp
    
    # 4. Sample features at selected rays
    C, H, W = features_with_scale.shape
    features_flat = features_with_scale.view(C, -1)
    sampled_features = features_flat[:, sampled_ray_indices]  # (C, N)
    
    # 5. Normalize sampled features along channel dim
    sampled_features_T = sampled_features.T  # (N, C)
    scale_conditioned_features_sam = F.normalize(sampled_features_T, dim=-1, p=2)
    
    # 6. Compute cosine similarity between all pairs
    corr = torch.einsum('nc,mc->nm', scale_conditioned_features_sam, scale_conditioned_features_sam)
    
    # 7. Compute mask overlap sum across scales for each sampled ray
    gt_corrs = torch.zeros(corr.shape[0], corr.shape[0], device=corr.device)
    for m in masks:
        m_resized = F.interpolate(m, size=(target_h, target_w), mode='nearest').squeeze(0)
        m_flat = m_resized.view(-1)  # (H*W,)
        gt_corrs += torch.outer(m_flat, m_flat)
        
    # 8. Classify pairs
    consistent_negative = (gt_corrs == 0)
    consistent_positive = (gt_corrs == num_scales)
    inconsistent = torch.logical_not(torch.logical_or(consistent_negative, consistent_positive))
    
    # 9. Hard mining selection
    inconsistent_num = inconsistent.sum().item()
    sampled_num = inconsistent_num / 2
    
    pos_count = consistent_positive.count_nonzero()
    if pos_count > 0:
        rand_pos = torch.rand_like(consistent_positive.float())
        sampled_positive = torch.logical_and(consistent_positive, rand_pos < sampled_num / pos_count)
    else:
        sampled_positive = torch.zeros_like(consistent_positive, dtype=torch.bool)
        
    neg_count = consistent_negative.count_nonzero()
    if neg_count > 0:
        rand_neg = torch.rand_like(consistent_negative.float())
        sampled_negative = torch.logical_and(consistent_negative, rand_neg < sampled_num / neg_count)
    else:
        sampled_negative = torch.zeros_like(consistent_negative, dtype=torch.bool)
        
    # 10. Add hard samples
    hard_pos_mask = torch.any(torch.logical_and(corr < 0.75, gt_corrs == 1), dim=0)
    hard_neg_mask = torch.any(torch.logical_and(corr > 0.5, gt_corrs == 0), dim=0)
    
    # 11. Compute loss on mined pairs
    pos_indices = torch.nonzero(sampled_positive | hard_pos_mask, as_tuple=True)
    neg_indices = torch.nonzero(sampled_negative | hard_neg_mask, as_tuple=True)
    
    if pos_indices[0].numel() == 0 or neg_indices[0].numel() == 0:
        return norm_reg_loss
        
    pos_corrs = corr[pos_indices]
    neg_corrs = corr[neg_indices]
    
    # Contrastive-style loss: maximize positive similarity, minimize negative similarity [G]
    loss_pos = -pos_corrs.mean()
    loss_neg = torch.relu(neg_corrs - 0.5).mean()
    total_loss = loss_pos + loss_neg + norm_reg_loss
    
    return total_loss
```

**Parameters**
*   **Similarity Thresholds:** Hard positive threshold $< 0.75$, hard negative threshold $> 0.5$ [S1, unofficial].
*   **Sampling Ratio:** Half of the inconsistent samples are drawn for positive and negative sets [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Degenerate Masks:** If no pairs satisfy the consistent positive or negative criteria, the mining step yields no samples [S1, unofficial].
*   **Precision:** Cosine similarity calculations depend on feature magnitude. Features are normalized to unit length before similarity computation [S1, unofficial].
*   **Mask Resolution:** Interpolation artifacts can affect mask consistency checks [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by the correlation matrix computation $O(N^2)$ and the mask overlap summation $O(N^2 \cdot K)$, where $N$ is the number of sampled rays and $K$ is the number of scales [S1, unofficial].
*   **Memory Complexity:** $O(N^2)$ for storing the correlation matrix and mask consistency matrix [S1, unofficial].
*   **Strengths:** Focuses optimization on difficult samples where semantic similarity contradicts geometric ground truth, improving convergence in complex scenes [S1, unofficial].
*   **Limitations:** High memory usage for large $N$ due to the $N \times N$ pairwise matrix. Performance depends on accurate mask alignment across scales [G].
*   **When to Use:** When standard semantic consistency fails to capture fine-grained details or when the scene contains significant geometric inaccuracies [G].

## Background
The method is described in the context of Gaussian Splatting optimization, specifically within the `gaussian-splatting-lightning` repository [S1, unofficial]. It builds upon the principles of Semantic Feature Consistency, extending them with scale-aware gating and hard mining techniques [S1, unofficial].

## Sources
[S1] yzslab/gaussian-splatting-lightning, https://github.com/yzslab/gaussian-splatting-lightning, fetched 2026-10-27 (unofficial)
