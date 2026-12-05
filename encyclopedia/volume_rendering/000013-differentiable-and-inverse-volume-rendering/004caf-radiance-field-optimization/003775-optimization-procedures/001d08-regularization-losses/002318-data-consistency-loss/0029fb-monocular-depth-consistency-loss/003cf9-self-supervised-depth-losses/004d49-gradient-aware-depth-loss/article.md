# Gradient-Aware Depth Loss

Also called: Gradient Loss for Depth Smoothing, Gradient-weighted Depth Loss

## Overview
Gradient-Aware Depth Loss is a regularization term used in differentiable volume rendering and Gaussian Splatting to enforce geometric consistency between rendered depth maps and monocular depth estimates [S1, S2]. It addresses noisy or artifact-prone depth predictions by weighting the depth error based on local image texture complexity and aligning the spatial gradients of the predicted depth with those of a reference depth map [S1, S2]. It sets itself apart from standard L1 depth losses by incorporating RGB image gradients to suppress regularization in texture-rich regions [S1], and by explicitly penalizing gradient discrepancies rather than just absolute depth errors [S2].

## How it works
The method combines two distinct loss components: a gradient-weighted L1 depth consistency loss and a gradient alignment loss [S1, S2].

**Inputs and Outputs:**
*   **Inputs:**
    *   $\hat{D}$: Rendered depth map (predicted depth) [S1, S2].
    *   $D_{\text{ref}}$: Reference depth map (ground truth $D$ in [S1], or MiDaS estimate $D^*$ in [S2]) [S1, S2].
    *   $I$: The rendered or aligned RGB image corresponding to the view [S1].
    *   $\nabla I$: The gradient magnitude of the RGB image [S1].
    *   $N$: The number of adjacent ray/pixel pairs in the evaluation set [S2].
*   **Outputs:**
    *   $\mathcal{L}_{\text{total}}$: The combined scalar loss value [G].

**Data Structures:**
*   Depth maps $\hat{D}$ and $D_{\text{ref}}$ are 2D arrays of floating-point values, indexed by pixel coordinates or ray index [G].
*   RGB image $I$ is a 2D or 3D array of color values [G].
*   Gradient $\nabla I$ is computed as the magnitude of the spatial gradient of $I$ [G].

**Steps:**

1.  **Compute RGB Gradient Weight:**
    Calculate the gradient magnitude of the RGB image, $\nabla I$ [S1]. The weight $g_{\text{rgb}}$ is defined as:
    $$ g_{\text{rgb}} = \exp(-\nabla I) $$
    This weight suppresses the loss in regions with high texture complexity (high gradient), preventing the optimizer from overfitting to noisy texture details [S1].

2.  **Compute Gradient-Weighted Depth Loss ($\mathcal{L}_{\hat{D}}$):**
    Calculate the L1 difference between the predicted depth $\hat{D}$ and the reference depth $D_{\text{ref}}$ [S1]. Apply the logarithmic scaling and the RGB gradient weight:
    $$ \mathcal{L}_{\hat{D}} = g_{\text{rgb}} \frac{1}{|\hat{D}|} \sum_{p \in \hat{D}} \log(1 + |\hat{D}_p - (D_{\text{ref}})_p|) $$
    Where $|\hat{D}|$ is the total number of pixels in the depth map [S1]. The $\|\cdot\|_1$ notation in the source denotes the absolute difference for scalar pixel values [S1].

3.  **Compute Depth Gradient Differences:**
    For adjacent rays or pixels, compute the difference in depth values [S2]. Let $r_i$ and $r_{i+1}$ be two adjacent rays/pixels [S2]. The gradient difference for the predicted depth is:
    $$ \text{diff}(\hat{D}|r_i, r_{i+1}) = \hat{D}(r_i) - \hat{D}(r_{i+1}) $$
    Similarly, for the reference depth $D_{\text{ref}}$:
    $$ \text{diff}(D_{\text{ref}}|r_i, r_{i+1}) = D_{\text{ref}}(r_i) - D_{\text{ref}}(r_{i+1}) $$
    This represents the gradient of the depth map along the ray pair [S2].

4.  **Compute Gradient Alignment Loss ($\mathcal{L}_{\text{grad}}$):**
    Sum the absolute differences between the predicted depth gradients and the reference depth gradients over all adjacent pairs in the batch:
    $$ \mathcal{L}_{\text{grad}} = \frac{1}{N-1} \sum_{i=1}^{N-1} |\text{diff}(\hat{D}|r_i, r_{i+1}) - \text{diff}(D_{\text{ref}}|r_i, r_{i+1})|_1 $$
    Where $N$ is the number of rays in the batch, and $D_{\text{ref}}$ is the MiDaS predicted depth map in [S2] [S2].

5.  **Combine Losses:**
    The total loss is a weighted sum of $\mathcal{L}_{\hat{D}}$ and $\mathcal{L}_{\text{grad}}$ [G]. The specific weighting coefficients are not provided in the sources [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gradient_aware_depth_loss(rendered_depth, ref_depth, rgb_image):
    """
    Computes the Gradient-Aware Depth Loss.
    
    Args:
        rendered_depth (np.ndarray): 2D array of shape (H, W) with predicted depth values.
        ref_depth (np.ndarray): 2D array of shape (H, W) with reference/ground truth depth.
        rgb_image (np.ndarray): 3D array of shape (H, W, 3) with RGB values.
        
    Returns:
        float: Total loss value.
    """
    # Step 1: Compute RGB gradient magnitude and weight
    # Convert RGB to grayscale using standard luminance weights
    gray = 0.2989 * rgb_image[:, :, 0] + 0.5870 * rgb_image[:, :, 1] + 0.1140 * rgb_image[:, :, 2]
    
    # Compute spatial gradients using standard finite differences [G]
    grad_x, grad_y = np.gradient(gray)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    
    # Compute gradient weight g_rgb = exp(-grad_mag)
    g_rgb = np.exp(-grad_mag)
    
    # Step 2: Compute gradient-weighted depth loss
    # Calculate L1 difference between predicted and reference depth
    depth_diff = np.abs(rendered_depth - ref_depth)
    
    # Apply log scaling and gradient weight, then average over all pixels
    log_depth_diff = np.log(1 + depth_diff)
    weighted_loss = g_rgb * log_depth_diff
    l_depth = np.mean(weighted_loss)
    
    # Step 3 & 4: Compute gradient alignment loss
    # Compute depth gradients for predicted and reference maps
    depth_grad_x_pred, depth_grad_y_pred = np.gradient(rendered_depth)
    depth_grad_x_ref, depth_grad_y_ref = np.gradient(ref_depth)
    
    # Flatten gradients to simulate adjacent ray pairs
    pred_grads = np.concatenate([depth_grad_x_pred.flatten(), depth_grad_y_pred.flatten()])
    ref_grads = np.concatenate([depth_grad_x_ref.flatten(), depth_grad_y_ref.flatten()])
    
    # L1 difference of gradients
    grad_diff = np.abs(pred_grads - ref_grads)
    
    # Average over all gradient pairs (equivalent to sum / (N-1) in the formula)
    l_grad = np.mean(grad_diff)
    
    # Step 5: Combine
    # Weights are not specified in the sources [G]
    total_loss = l_depth + l_grad
    
    return total_loss
```

**Parameters:**
*   Gradient weight scaling: Not given in the sources [G].
*   Gradient alignment weight: Not given in the sources [G].
*   Gradient computation method: Finite differences are used for depth gradients [S2]. Standard central finite differences are used for $\nabla I$ [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Depth values can vary significantly in scale. Ensure consistent units between $\hat{D}$ and $D_{\text{ref}}$ [S1, S2].
*   **Boundaries:** Gradient computation at image boundaries requires padding or exclusion. The pseudocode uses `np.gradient` which handles boundaries with first-order differences [G].
*   **Degenerate Input:** If the RGB image is uniform ($\nabla I \approx 0$), $g_{\text{rgb}} \approx 1$, applying full depth loss [S1]. If the image is very noisy, $g_{\text{rgb}} \approx 0$, suppressing the loss [S1].

## Operating characteristics
*   **Time Complexity:** $O(HW)$ for computing gradients and losses, where $H$ and $W$ are image dimensions [G].
*   **Memory Complexity:** $O(HW)$ to store depth maps, RGB image, and gradients [G].
*   **Performance:** Reduces noise in predicted depth maps and results in smoother depth maps with fewer artifacts in rendered novel view images [S2].
*   **Strengths:** Aligns depth gradients with monocular estimates, improving geometric consistency. Suppresses regularization in textured regions to avoid blurring details [S1, S2].
*   **Limitations:** Relies on the quality of the monocular depth estimate (e.g., MiDaS) [S2]. Requires careful tuning of loss weights if combined with other terms [G].
*   **When to use:** When using self-supervised or semi-supervised depth estimation in volume rendering/Gaussian Splatting, especially when monocular depth priors are available [S1, S2].
*   **When not to use:** When ground truth depth is not available and monocular estimates are unreliable, or when computational resources are extremely limited [G].

## Background
*   **Origin:** The gradient-weighted depth loss component originates from DN-Splatter [S1]. The gradient alignment loss component originates from Dynamic View Synthesis From Small Camera Motion Videos [S2].
*   **History:** DN-Splatter introduced the gradient-aware depth loss to regularize depth in Gaussian Splatting by weighting the L1 loss with RGB image gradients [S1]. The gradient alignment loss was introduced to alleviate noise in dynamic scene depth maps by aligning gradients with MiDaS predictions [S2].
*   **Usage:** Used in Gaussian Splatting and dynamic view synthesis pipelines to improve depth map smoothness and geometric accuracy [S1, S2].

## Sources
[S1] DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing, https://doi.org/10.1109/wacv61041.2025.00241, fetched 2026-10-26
[S2] Dynamic View Synthesis From Small Camera Motion Videos, https://doi.org/10.1109/tvcg.2025.3565642, fetched 2026-10-27
