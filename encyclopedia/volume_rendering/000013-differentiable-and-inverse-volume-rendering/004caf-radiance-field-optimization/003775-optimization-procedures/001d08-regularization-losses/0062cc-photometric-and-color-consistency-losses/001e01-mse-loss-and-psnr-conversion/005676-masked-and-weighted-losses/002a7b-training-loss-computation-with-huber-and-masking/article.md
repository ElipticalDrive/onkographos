# Training Loss Computation with Huber and Masking

Also called: NeRF training loss, RGB and TV loss calculation

## Overview
This method computes a photometric training loss for radiance fields by applying a Huber loss to predicted RGB values, masked by ray validity, and aggregates it with other loss components [S1, unofficial]. It builds on the masked loss aggregation framework from [Masked and Weighted Losses](15713-masked-and-weighted-losses.md) [G]. It differs from plain MSE loss by reducing sensitivity to large errors, and from unmasked loss by excluding invalid rays from the gradient update [S1, unofficial].

## How it works
**Inputs:**
- `pred_rgbds`: Tensor of shape $(N, 4)$ containing predicted RGB and depth values for $N$ rays [S1, unofficial].
- `gt_rgba_f32`: Ground truth RGBA image tensor [S1, unofficial].
- `bg`: Background color value passed to the blending function [S1, unofficial].
- `ray_is_valid`: Boolean mask of shape $(N,)$ indicating valid rays [S1, unofficial].
- `n_valid_rays`: Scalar count of valid rays [S1, unofficial].

**Outputs:**
- `loss`: Scalar total photometric loss [S1, unofficial].

**Data Structures:**
- `pred_rgbs`: Tensor of shape $(N, 3)$, extracted from the first 3 channels of `pred_rgbds` [S1, unofficial].
- `pred_depths`: Tensor of shape $(N, 1)$, extracted from the last channel of `pred_rgbds` [S1, unofficial].
- `gt_rgbs`: Tensor of shape $(N, 3)$, ground truth RGB values blended with background [S1, unofficial].

**Steps:**
1. **Render Predictions:** Compute predicted RGB and depth values for the current set of world-space rays using the radiance field model [S1, unofficial].
2. **Split Predictions:** Separate the predicted RGBD tensor into RGB and depth components [S1, unofficial].
3. **Blend Ground Truth:** Blend the ground truth RGBA image with the background color to match the rendering conditions of the predicted values [S1, unofficial].
4. **Compute Huber Loss:** Calculate the per-ray Huber loss between predicted RGB and blended ground truth RGB [S1, unofficial].
5. **Apply Mask:** Mask the per-ray loss. If a ray is invalid (`ray_is_valid` is False), the loss for that ray is set to 0 [S1, unofficial].
6. **Aggregate:** Sum the masked losses for all rays and divide by the number of valid rays to get the mean loss [S1, unofficial].
7. **Combine:** Add other loss components (e.g., TV loss, regularization) if present in the batch metrics [S1, unofficial].

**Formulas:**
$$ L_{huber}(p, g) = \begin{cases} \frac{1}{2}(p - g)^2 & \text{if } |p - g| \le \delta \\ \delta(|p - g| - \frac{1}{2}\delta) & \text{otherwise} \end{cases} $$
$$ L_{ray} = \frac{1}{3} \sum_{c=1}^{3} L_{huber}(p_c, g_c) $$
$$ L_{masked, ray} = \begin{cases} L_{ray} & \text{if } \text{ray\_is\_valid} \\ 0 & \text{otherwise} \end{cases} $$
$$ \text{loss\_rgb} = \frac{\sum_{i=1}^{N} L_{masked, ray}^{(i)}}{\max(1, \text{n\_valid\_rays})} $$
where $p_c$ and $g_c$ are the predicted and ground truth RGB channels, $\delta = 0.1$, and $N$ is the number of rays [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_huber_masked_loss(pred_rgbs, gt_rgbs, ray_is_valid, n_valid_rays, delta=0.1):
    huber_losses = []
    for p, g in zip(pred_rgbs, gt_rgbs):
        diff = p - g
        abs_diff = abs(diff)
        if abs_diff <= delta:
            huber_losses.append(0.5 * diff**2)
        else:
            huber_losses.append(delta * (abs_diff - 0.5 * delta))
    per_ray_loss = [sum(h) / 3.0 for h in huber_losses]
    masked_losses = [p if valid else 0.0 for p, valid in zip(per_ray_loss, ray_is_valid)]
    valid_count = sum(1 for v in ray_is_valid if v)
    if valid_count == 0:
        return 0.0
    return sum(masked_losses) / valid_count
```

**Parameters:**
- `delta`: Huber loss threshold, typically 0.1 [S1, unofficial].
- `bg`: Background color value passed to the blending function [S1, unofficial].

**Edge Cases:**
- **No Valid Rays:** If `n_valid_rays` is 0, the loss is set to 0.0 to prevent NaN gradients [G].
- **Saturated Pixels:** Saturated pixels (over- or undersaturation) lack reliable texture cues and act as outliers [S2]. Specific variants like SH Masking use explicit saturation masks [S2].

## Subtopics

### [SH Masking](9858-sh-masking.md)
SH Masking (SHM) is a regularization technique for differentiable volume rendering optimization that suppresses the influence of saturated pixels during loss computation. Saturated regions (over- or undersaturation) lack reliable texture cues and act as outliers that bias geometric and photometric recovery. It differs from hard binary masking by using a "leaky" quadratic transition at the saturation boundaries, which allows smoother gradient flow while still reducing bias. Choose it when training on images with significant over- or undersaturation to prevent gradient bias.

### Convergence Hinge Loss
A hinge loss on the mean mask value to ensure both foreground and background generators are used and cover a minimum fraction of the image [S2]. It prevents the model from collapsing to only foreground or only background [S2]. Choose it when training sparse voxel generators that require balanced scene coverage.

**Formula:**
$$ L_{cvg}^{fg} = \lambda_{cvg}^{fg} \max\left(0, \eta_{fg} - \frac{1}{|S|} \sum_{i \in S} \hat{m}_{mask}^{fg}[i]\right) $$
$$ L_{cvg}^{bg} = \lambda_{cvg}^{bg} \max\left(0, \eta_{bg} - \frac{1}{|S|} \sum_{i \in S} (1 - \hat{m}_{mask}^{bg}[i])\right) $$
where $\hat{m}_{mask}^{fg}[i]$ is the predicted foreground mask value for sample $i$, and $|S|$ is the number of samples [S2].

**Parameters:**
- Foreground minimum coverage ($\eta_{fg}$): 0.4 for AFHQ and FFHQ, 0.1 for Carla [S2].
- Background minimum coverage ($\eta_{bg}$): 0.1 [S2].
- Convergence loss weight ($\lambda_{cvg}^{fg}$): 0.1 [S2].
- Convergence loss weight ($\lambda_{cvg}^{bg}$): 0.1 [S2].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of rays, as it involves element-wise operations and a sum [S1, unofficial].
- **Memory Complexity:** $O(N)$ to store intermediate loss tensors [S1, unofficial].
- **Strengths:** Huber loss is more robust to outliers (e.g., noise, saturated pixels) than MSE [G]. Masking excludes invalid rays from the gradient update [S1, unofficial].
- **Limitations:** Requires a valid mask to be computed beforehand [S1, unofficial]. Huber loss is slightly more computationally expensive than MSE due to the conditional check [G].
- **When to use:** Standard for differentiable volume rendering optimization, especially when dealing with noisy data or saturated pixels [S1, unofficial][S2].
- **When not to use:** If computational resources are extremely limited and MSE is sufficient, or if no valid mask is available [S1, unofficial].

## Background
Originated in the context of differentiable volume rendering optimization, specifically in implementations like jaxngp [S1, unofficial]. Convergence hinge loss was introduced in VoxGRAF to ensure balanced foreground/background generation [S2].

## Sources
[S1] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S2] VoxGRAF: Fast 3D-Aware Image Synthesis with Sparse Voxel Grids, https://doi.org/10.52202/068431-2464, fetched 2026-10-26
