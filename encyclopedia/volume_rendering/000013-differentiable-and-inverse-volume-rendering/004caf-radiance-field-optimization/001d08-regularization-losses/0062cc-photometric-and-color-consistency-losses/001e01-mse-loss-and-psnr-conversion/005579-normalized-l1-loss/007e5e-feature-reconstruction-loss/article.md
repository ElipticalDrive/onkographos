# Feature Reconstruction Loss
Also called: Language Feature Loss Computation

## Overview
Feature Reconstruction Loss minimizes the discrepancy between predicted and ground-truth language features in differentiable volume rendering, enabling semantic alignment alongside photometric accuracy [S1, unofficial]. It sets itself apart from its sibling [Normalized L1 Loss](15480-normalized-l1-loss.md) by operating on high-dimensional semantic embeddings rather than raw pixel intensities, allowing the optimization to preserve object identity and spatial semantics [G].

## How it works
The method computes a loss by comparing predicted language features against ground-truth features derived from a dataset, restricted to valid regions via a binary mask [S1, unofficial].

**Inputs and Outputs**
*   **Inputs:**
    *   $F_{pred}$: Predicted language feature map of shape $(C, H, W)$, where $C$ is the feature dimension [S1, unofficial].
    *   $F_{gt}$: Ground-truth language feature map of shape $(C, H, W)$ [S1, unofficial].
    *   $M$: Binary language feature mask of shape $(H, W)$, where $1$ indicates valid regions and $0$ indicates invalid/background regions [S1, unofficial].
    *   `args.normalize`: Boolean flag for L2 normalization [S1, unofficial].
    *   `args.cos_loss`: Boolean flag for cosine similarity loss [S1, unofficial].
    *   `args.l1_loss`: Boolean flag for L1 reconstruction loss [S1, unofficial].
*   **Output:**
    *   `loss`: Scalar loss value [S1, unofficial].

**Data Structures**
*   **Language Feature Mask ($M$):** A binary tensor obtained from the viewpoint camera's dataset configuration [S1, unofficial]. It aligns with the spatial dimensions $(H, W)$ of the feature map [G].
*   **Feature Map ($F$):** A tensor where the first dimension corresponds to the feature channel (e.g., CLIP text embedding dimensions) [G].

**Steps**
1.  **Retrieve Ground Truth:** Obtain $F_{gt}$ and $M$ from the viewpoint camera's dataset loader, specifying the language feature directory and feature level [S1, unofficial].
2.  **Normalize (Optional):** If `args.normalize` is true, apply L2 normalization to $F_{pred}$ along the channel dimension:
    $$ F_{pred} = \frac{F_{pred}}{\|F_{pred}\|_2 + \epsilon} $$
    where $\epsilon = 10^{-10}$ prevents division by zero [S1, unofficial].
3.  **Mask Features:** Apply the mask to both predicted and ground-truth features using element-wise multiplication (Hadamard product):
    $$ F_{pred}^{masked} = F_{pred} \odot M $$
    $$ F_{gt}^{masked} = F_{gt} \odot M $$
    [S1, unofficial].
4.  **Compute Cosine Loss (Optional):** If `args.cos_loss` is true, compute the cosine loss between the masked features:
    $$ L_{cos} = \text{cos\_loss}(F_{pred}^{masked}, F_{gt}^{masked}) $$
    Add $L_{cos}$ to the total loss [S1, unofficial].
5.  **Compute L1 Loss (Optional):** If `args.l1_loss` is true, compute the L1 loss between the masked features:
    $$ L_{L1} = \text{l1\_loss}(F_{pred}^{masked}, F_{gt}^{masked}) $$
    Add $L_{L1}$ to the total loss [S1, unofficial].

**Formulas**
The core loss components are defined as:
$$ L_{cos} = \text{cos\_loss}(F_{pred} \odot M, F_{gt} \odot M) $$
$$ L_{L1} = \text{l1\_loss}(F_{pred} \odot M, F_{gt} \odot M) $$
[S1, unofficial].

**Parameters**
*   `language_feature_mask`: Binary mask indicating valid regions for comparison [S1, unofficial].
*   `args.normalize`: Boolean flag to enable L2 normalization of the predicted feature map before loss computation [S1, unofficial].
*   `args.cos_loss`: Boolean flag to enable cosine similarity loss [S1, unofficial].
*   `args.l1_loss`: Boolean flag to enable L1 reconstruction loss [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def feature_reconstruction_loss(F_pred, F_gt, M, args):
    """
    Compute Feature Reconstruction Loss.
    
    Args:
        F_pred: Tensor of shape (C, H, W), predicted language features.
        F_gt: Tensor of shape (C, H, W), ground truth language features.
        M: Tensor of shape (H, W), binary mask (1 for valid, 0 for invalid).
        args: Object containing boolean flags normalize, cos_loss, l1_loss.
        
    Returns:
        loss: Scalar tensor representing the computed loss.
    """
    loss = 0.0
    
    # Step 1: Normalize predicted features if enabled
    if args.normalize:
        # L2 normalization along channel dimension (dim=0)
        norm = torch.sqrt(torch.sum(F_pred**2, dim=0, keepdim=True))
        F_pred = F_pred / (norm + 1e-10)
        
    # Step 2: Apply mask to both predicted and ground truth features
    # M has shape (H, W), F has shape (C, H, W). Broadcast M to (1, H, W).
    F_pred_masked = F_pred * M[None, :, :]
    F_gt_masked = F_gt * M[None, :, :]
    
    # Step 3: Compute Cosine Loss if enabled
    if args.cos_loss:
        # Cosine similarity: dot product / (norms product)
        dot = torch.sum(F_pred_masked * F_gt_masked, dim=0, keepdim=True)
        norm_pred = torch.sqrt(torch.sum(F_pred_masked**2, dim=0, keepdim=True))
        norm_gt = torch.sqrt(torch.sum(F_gt_masked**2, dim=0, keepdim=True))
        cos_sim = dot / (norm_pred * norm_gt + 1e-10)
        L_cos = 1.0 - cos_sim.mean()
        loss = loss + L_cos
        
    # Step 4: Compute L1 Loss if enabled
    if args.l1_loss:
        L_l1 = torch.abs(F_pred_masked - F_gt_masked).mean()
        loss = loss + L_l1
        
    return loss
```

**Edge Cases and Pitfalls**
*   **Zero Mask:** If the mask $M$ is all zeros, the loss becomes zero regardless of prediction quality [G]. Implementers should ensure the mask contains valid regions for training [G].
*   **Normalization Stability:** The epsilon ($10^{-10}$) is critical to prevent NaN gradients when feature norms are near zero [G].
*   **Dimension Mismatch:** The mask $M$ must be broadcastable to the feature map dimensions [G]. If $F$ is $(H, W, C)$, the mask broadcasting logic must adjust accordingly [G].

## Subtopics

### Cosine Feature Loss
Focuses on angular similarity between feature vectors, robust to magnitude variations [G]. Choose when semantic direction is more important than absolute value [G].

### L1 Feature Loss
Focuses on absolute difference in feature space, promoting sparsity in errors [G]. Choose when precise feature value matching is required [G].

## Operating characteristics
*   **Time Complexity:** $O(C \cdot H \cdot W)$ for both L1 and Cosine loss computations, where $C$ is feature dimension, $H, W$ are spatial dimensions [G].
*   **Memory Complexity:** $O(C \cdot H \cdot W)$ to store masked feature tensors [G].
*   **Strengths:** Enables semantic consistency in 3D scenes; differentiable; works with pre-trained language models (e.g., CLIP) [G].
*   **Limitations:** Requires ground-truth language features, which may not be available for all datasets; sensitive to feature normalization choices [G].
*   **When to Use:** When semantic alignment is critical, such as in text-guided 3D generation or editing [G].
*   **When Not to Use:** When only photometric accuracy is needed, or when ground-truth language features are unavailable [G].

## Background
The method originates from LangSplatV2, an approach for language-guided 3D Gaussian Splatting [S1, unofficial]. It leverages pre-trained language models to extract features from text prompts and aligns them with rendered features during optimization [S1, unofficial]. The implementation is based on the LangSplatV2 repository [S1, unofficial].

## Sources
[S1] ZhaoYujie2002/LangSplatV2, https://github.com/ZhaoYujie2002/LangSplatV2, fetched 2026-12-26 (unofficial)
