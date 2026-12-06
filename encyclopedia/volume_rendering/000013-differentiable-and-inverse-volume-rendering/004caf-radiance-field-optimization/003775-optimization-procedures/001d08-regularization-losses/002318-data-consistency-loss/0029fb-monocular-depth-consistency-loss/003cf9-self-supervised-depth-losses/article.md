# Self-Supervised Depth Losses
## Overview
Self-Supervised Depth Losses are regularization terms used in differentiable volume rendering to constrain estimated depth maps using monocular depth estimates and image gradients, addressing the lack of ground truth depth [S1]. They set themselves apart from standard L1 depth consistency losses by incorporating RGB image gradients to suppress regularization in texture-rich regions and by explicitly penalizing gradient discrepancies rather than just absolute depth errors [S1].
## How it works
**Inputs and Outputs:**
- Input: Rendered depth map $\hat{d}$, monocular depth estimate $\tilde{D}_{mono}$, RGB image $I_{GT}$, and a small constant $\epsilon$ [S1].
- Output: Scalar loss value $L_{smooth}$ [S1].

**Data Structures:**
- Depth maps are 2D arrays of floating-point values.
- Gradients are computed via finite differences.

**Steps:**
1. Compute horizontal and vertical gradients of the rendered depth map: $\partial_x \hat{d}$ and $\partial_y \hat{d}$ [S1].
2. Compute horizontal and vertical gradients of the RGB image: $\partial_x I_{GT}$ and $\partial_y I_{GT}$ [S1].
3. Compute horizontal and vertical gradients of the monocular depth estimate: $\partial_x \tilde{D}_{mono}$ and $\partial_y \tilde{D}_{mono}$ [S1].
4. Calculate the loss using the formula below [S1].

**Formula:**
$$
L_{smooth} = \frac{1}{HW} \sum_{r} \left( |\partial_x \hat{d}(r)| (e^{-|\partial_x I_{GT}(r)|} + e^{-|\partial_x \tilde{D}_{mono}(r)|}) + |\partial_y \hat{d}(r)| (e^{-|\partial_y I_{GT}(r)|} + e^{-|\partial_y \tilde{D}_{mono}(r)|}) \right)
$$
Where:
- $H, W$ are height and width of the image.
- $r$ iterates over all pixels.
- $\epsilon$ is a small constant (value not given in sources) [S1]. Note: The source text uses $e$ in the exponent, likely representing the base of natural logarithms or a typo for $\epsilon$. Given the context of "smoothness" and typical implementations, $e^{-|\cdot|}$ acts as a weight. If $e$ is Euler's number, the term is $e^{-|\nabla I|}$. If $\epsilon$ is the constant, it might be $\epsilon^{-|\nabla I|}$. The source explicitly writes $e^{-|\partial_x I_{GT}(r)|}$. We assume $e$ is Euler's number or a parameter. The source snippet shows `e − | |𝜕𝑥 𝐼 (r) | |`. This is ambiguous. However, standard smoothness losses often use $e^{-|\nabla I|}$. We will use $e$ as Euler's number based on the symbol `e` in the source [S1].

**Parameters:**
- $\epsilon$: Not given in the sources.

**Edge Cases:**
- Flat regions with zero gradients: The loss contribution becomes zero, which is intended to prevent over-smoothing in textureless areas [S1].
- High texture regions: The exponential term suppresses the loss, preventing the depth from being forced to match noisy monocular estimates in complex textures [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_self_supervised_depth_loss(rendered_depth, mono_depth, rgb_image, epsilon=1e-6):
    """
    Computes L_smooth loss.
    rendered_depth: HxW tensor
    mono_depth: HxW tensor
    rgb_image: HxWxC tensor (or HxW if grayscale)
    epsilon: small constant for numerical stability
    """
    # Compute gradients
    # Horizontal gradient
    dx_rendered = rendered_depth[:, 1:] - rendered_depth[:, :-1]
    dy_rendered = rendered_depth[1:, :] - rendered_depth[:-1, :]
    
    dx_mono = mono_depth[:, 1:] - mono_depth[:, :-1]
    dy_mono = mono_depth[1:, :] - mono_depth[:-1, :]
    
    # Compute RGB gradients (using L2 norm for color images)
    # Assuming rgb_image is HxWxC
    dx_rgb = rgb_image[:, 1:, :] - rgb_image[:, :-1, :]
    dy_rgb = rgb_image[1:, :, :] - rgb_image[:-1, :, :]
    
    # Magnitudes
    mag_dx_rendered = torch.sqrt(dx_rendered**2 + epsilon)
    mag_dy_rendered = torch.sqrt(dy_rendered**2 + epsilon)
    
    mag_dx_mono = torch.sqrt(dx_mono**2 + epsilon)
    mag_dy_mono = torch.sqrt(dy_mono**2 + epsilon)
    
    mag_dx_rgb = torch.sqrt(torch.sum(dx_rgb**2, dim=-1) + epsilon)
    mag_dy_rgb = torch.sqrt(torch.sum(dy_rgb**2, dim=-1) + epsilon)
    
    # Weights
    # Using Euler's number e as per source notation 'e'
    weight_dx = torch.exp(-mag_dx_rgb) + torch.exp(-mag_dx_mono)
    weight_dy = torch.exp(-mag_dy_rgb) + torch.exp(-mag_dy_mono)
    
    # Loss
    loss_dx = mag_dx_rendered * weight_dx
    loss_dy = mag_dy_rendered * weight_dy
    
    # Average over pixels
    # Note: Source sums over H*W, but gradients are H-1 x W-1
    # We assume the source implies averaging over the valid gradient region or padding
    # Standard implementation averages over the gradient map size
    num_pixels = loss_dx.numel()
    loss = (loss_dx.sum() + loss_dy.sum()) / num_pixels
    
    return loss
```
*Note: The source formula sums over $r$ and divides by $HW$. The pseudocode above averages over the gradient map size ($H-1)(W-1)$ which is standard. If strict adherence to $HW$ is required, the sum should be divided by $HW$.* [G]

## Subtopics

### [Gradient-Aware Depth Loss](13424-gradient-aware-depth-loss.md)
Gradient-Aware Depth Loss is a regularization term used in differentiable volume rendering and Gaussian Splatting to enforce geometric consistency between rendered depth maps and monocular depth estimates. It addresses noisy or artifact-prone depth predictions by weighting the depth error based on local image texture complexity and aligning the spatial gradients of the predicted depth with those of a reference depth map. It sets itself apart from standard L1 depth losses by incorporating RGB image gradients to suppress regularization in texture-rich regions, and by explicitly penalizing gradient discrepancies rather than just absolute depth errors.

## Operating characteristics
- **Time Complexity:** $O(HW)$ for gradient computation and loss aggregation.
- **Memory Complexity:** $O(HW)$ to store intermediate gradient maps.
- **Strengths:** Self-supervised, no ground truth depth required, robust to textureless regions.
- **Limitations:** Relies on the quality of monocular depth estimates; may fail if monocular estimates are biased.
- **When to use:** When ground truth depth is unavailable and monocular depth estimates are available.
- **When not to use:** When ground truth depth is available (use L1/L2 instead) or when monocular estimates are unreliable.
## Background
Originated in NeRF-SDP (2023) as auxiliary losses to constrain estimated depth in a self-supervised manner [S1].
## Sources
[S1] NeRF-SDP: Efficient Generalizable Neural Radiance Field with Scene Depth Perception, https://doi.org/10.1145/3595916.3626380, fetched 2026-10-30
