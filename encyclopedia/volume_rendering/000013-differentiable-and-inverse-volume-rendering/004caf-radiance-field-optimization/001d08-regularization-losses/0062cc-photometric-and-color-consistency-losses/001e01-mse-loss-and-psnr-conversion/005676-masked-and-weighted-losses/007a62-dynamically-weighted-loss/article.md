# Dynamically-weighted Loss
Also called: Adaptive Masked Loss Weighting
## Overview
Dynamically-weighted Loss is a photometric loss function for differentiable volume rendering that adaptively adjusts the weight between losses associated with masked and non-masked regions, evolving with the training process to pay more attention to restored masked areas [S1]. It balances optimization between reliable unmasked observations and uncertain masked areas by introducing a time-varying weight parameter $\alpha$ [S1]. Unlike static masking which excludes masked regions entirely, this method gradually shifts focus from unmasked to masked regions as training progresses, implementing a curriculum learning strategy [S1]. It distinguishes itself from sibling methods like [Masked Volume Metrics](1927-masked-volume-metrics.md) by actively weighting the loss contribution of masked pixels rather than excluding them or treating them with fixed penalties [S1].
## How it works
The method computes a composite photometric loss by combining the Mean Squared Error (MSE) of rays hitting unmasked regions with the MSE of rays hitting masked regions, scaled by a dynamic coefficient $\alpha$ [S1].

**Inputs and Outputs:**
- Input: A batch of rays $\mathcal{R}$ (unmasked) and $\mathcal{M}$ (masked) [S1].
- Input: Predicted colors $\hat{C}(\mathbf{r})$ and ground truth colors $C(\mathbf{r})$ for unmasked rays [S1].
- Input: Predicted colors $\hat{C}(\mathbf{r})$ and ground truth colors $C_i(\mathbf{r})$ for masked rays [S1].
- Input: Current training iteration $t$ and total iterations $T_{max}$ [S1].
- Output: Scalar loss value $\mathcal{L}_{DW}$ [S1].

**Data Structures:**
- $\mathcal{R}$: Set of ray indices where ground truth is valid [S1].
- $\mathcal{M}$: Set of ray indices where ground truth is invalid or masked [S1].
- $\alpha$: Scalar float, initialized to 0.0 [S1].

**Parameters:**
- $\alpha$: Dynamic weight for masked region loss. Initialized to zero and increased linearly over the course of training [S1].
- Typical values: $\alpha(t) = t / T_{max}$ [S1].

**Steps:**
1. Initialize $\alpha = 0.0$ [S1].
2. For each training iteration $t$ from 0 to $T_{max}$:
   a. Update $\alpha$ linearly based on training progress [S1].
   b. Obtain predicted colors $\hat{C}(\mathbf{r})$ and ground truth colors $C(\mathbf{r})$ for unmasked rays, and $C_i(\mathbf{r})$ for masked rays [S1].
   c. Compute the unmasked loss term: $L_{\mathcal{R}} = \sum_{\mathbf{r} \in \mathcal{R}} \| \hat{C}(\mathbf{r}) - C(\mathbf{r}) \|_2^2$ [S1].
   d. Compute the masked loss term: $L_{\mathcal{M}} = \sum_{\mathbf{r} \in \mathcal{M}} \| \hat{C}(\mathbf{r}) - C_i(\mathbf{r}) \|_2^2$ [S1].
   e. Compute the dynamically weighted loss: $\mathcal{L}_{DW} = (1 - \alpha) L_{\mathcal{R}} + \alpha L_{\mathcal{M}}$ [S1].
   f. Backpropagate through $\mathcal{L}_{DW}$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_dynamically_weighted_loss(rays_unmasked, rays_masked, 
                                      pred_colors, gt_colors, 
                                      gt_masked_colors, 
                                      current_iter, total_iters):
    # Linear schedule for alpha as per source [S1]
    alpha = current_iter / total_iters if total_iters > 0 else 0.0
    
    # Compute unmasked loss term: sum of squared L2 norms
    unmasked_loss = 0.0
    for r in rays_unmasked:
        pred_c = pred_colors[r]
        gt_c = gt_colors[r]
        unmasked_loss += sum((pred_c - gt_c) ** 2)
        
    # Compute masked loss term: sum of squared L2 norms
    masked_loss = 0.0
    for r in rays_masked:
        pred_c = pred_colors[r]
        gt_m_c = gt_masked_colors[r]
        masked_loss += sum((pred_c - gt_m_c) ** 2)
        
    # Combine with dynamic weights
    loss = (1.0 - alpha) * unmasked_loss + alpha * masked_loss
    return loss
```

**Edge Cases and Pitfalls:**
- If $\mathcal{R}$ or $\mathcal{M}$ is empty, the corresponding loss term is 0 [G].
- The method assumes masked regions can be reconstructed from other views, leveraging the curriculum learning principle where coarse structure is learned first from unmasked data [S1].
- The source does not specify behavior for empty sets, but standard summation yields 0 [G].
## Subtopics

### [Multi-term Loss Optimization with Adaptive Weighting](24820-multi-term-loss-optimization-with-adaptive-weighting.md)
Generalizes dynamic weighting to multiple loss types (geometric, regularization) beyond just masked/unmasked photometric terms. Choose when optimizing complex objectives with competing gradients.

## Operating characteristics
- Time Complexity: $O(N)$ where $N$ is the number of rays, same as standard MSE loss, plus negligible overhead for computing $\alpha$ [G].
- Memory Complexity: $O(1)$ additional memory for $\alpha$ and loss accumulators [G].
- Strengths: Prevents the model from ignoring masked regions early in training; ensures gradual refinement of missing content [S1].
- Limitations: Requires a defined schedule for $\alpha$; performance depends on the quality of the masked target $C_i(\mathbf{r})$ [S1].
- When to use: Inpainting or restoration tasks in NeRF where parts of the scene are occluded or corrupted [S1].
- When not to use: When all data is valid and no masking is required [G].
## Background
Introduced in the NeRF-MIR method for high-quality restoration of masked images [S1]. The approach is inspired by curriculum learning [S1], where the model gradually evolves from coarse to fine learning by progressively increasing the weight of the masked region loss as training proceeds [S1]. It builds on the principle that preceding stage models refine subsequent stages, avoiding training from scratch [S1].
## Sources
[S1] NeRF-MIR: Toward High-Quality Restoration of Masked Images With Neural Radiance Fields., https://doi.org/10.1109/tnnls.2026.3651302, fetched 2026-10-27
