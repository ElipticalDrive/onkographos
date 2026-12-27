# Adaptive Metric Masking for RGB and Depth

Also called: Adaptive Masking for RGB and Depth, Phase-dependent Masking for Metrics

## Overview
Adaptive Metric Masking applies different validity masks to RGB and depth loss metrics depending on whether the model is in a mapping phase (`mapping_iters > 0` or `add_new_gaussians`) or a static evaluation phase [S1, unofficial]. It sets itself apart from sibling methods by dynamically toggling the inclusion of a silhouette-based presence mask, which is only enforced during the initial mapping iterations to stabilize geometry learning, whereas depth and RGB metrics rely solely on valid depth masks during static evaluation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Rasterized image `im` (RGB), rasterized depth `rastered_depth`, rasterized silhouette `silhouette`, ground truth image `curr_data['im']`, ground truth depth `curr_data['depth']`, current iteration index `mapping_iters`, boolean flag `add_new_gaussians`, and threshold `sil_thres` [S1, unofficial].
- **Outputs:** PSNR, SSIM, LPIPS scores for RGB; RMSE and L1 for depth [S1, unofficial].

**Data Structures:**
- `im`: Tensor of shape $(C, H, W)$, values in $[0, 1]$ [S1, unofficial].
- `rastered_depth`: Tensor of shape $(1, H, W)$ [S1, unofficial].
- `silhouette`: Tensor of shape $(1, H, W)$, values in $[0, 1]$ [S1, unofficial].
- `curr_data['im']`: Tensor of shape $(C, H, W)$, values in $[0, 1]$ [S1, unofficial].
- `curr_data['depth']`: Tensor of shape $(1, H, W)$, values $> 0$ for valid pixels [S1, unofficial].
- `presence_sil_mask`: Boolean tensor of shape $(H, W)$ [S1, unofficial].
- `valid_depth_mask`: Boolean tensor of shape $(H, W)$ [S1, unofficial].

**Steps:**

1.  **Compute Valid Depth Mask:**
    Identify pixels with valid ground truth depth [S1, unofficial].
    $$ \text{valid\_depth\_mask} = (curr\_data['depth'] > 0) $$

2.  **Compute Presence Silhouette Mask:**
    Identify pixels where the rendered silhouette indicates object presence above a threshold [S1, unofficial].
    $$ \text{presence\_sil\_mask} = (silhouette > sil\_thres) $$

3.  **Determine Phase and Apply Masks:**
    Check if the model is in the static evaluation phase (`mapping_iters == 0` AND `not add_new_gaussians`) [S1, unofficial].
    - **If True (Static Phase):** Apply both masks to RGB and Depth [S1, unofficial].
      $$ \text{weighted\_im} = im \cdot \text{presence\_sil\_mask} \cdot \text{valid\_depth\_mask} $$
      $$ \text{weighted\_gt\_im} = curr\_data['im'] \cdot \text{presence\_sil\_mask} \cdot \text{valid\_depth\_mask} $$
    - **If False (Mapping Phase):** Apply only `valid_depth_mask` [S1, unofficial].
      $$ \text{weighted\_im} = im \cdot \text{valid\_depth\_mask} $$
      $$ \text{weighted\_gt\_im} = curr\_data['im'] \cdot \text{valid\_depth\_mask} $$

4.  **Compute RGB Metrics:**
    - **PSNR:**
      $$ \text{psnr} = \text{mean}(\text{calc\_psnr}(\text{weighted\_im}, \text{weighted\_gt\_im})) $$
    - **SSIM:**
      $$ \text{ssim} = \text{ms\_ssim}(\text{weighted\_im}.unsqueeze(0).cpu(), \text{weighted\_gt\_im}.unsqueeze(0).cpu(), \text{data\_range}=1.0, \text{size\_average}=True) $$
    - **LPIPS:**
      $$ \text{lpips\_score} = \text{loss\_fn\_alex}(\text{clamp}(\text{weighted\_im}.unsqueeze(0), 0.0, 1.0), \text{clamp}(\text{weighted\_gt\_im}.unsqueeze(0), 0.0, 1.0)).\text{item}() $$

5.  **Compute Depth Metrics (RMSE and L1):**
    Calculate the difference tensor based on the phase [S1, unofficial].
    - **If True (Static Phase):** Include `presence_sil_mask` in the difference calculation [S1, unofficial].
      $$ \text{diff\_depth\_rmse} = \sqrt{((rastered\_depth - curr\_data['depth']) \cdot \text{presence\_sil\_mask})^2} $$
    - **If False (Mapping Phase):** Exclude `presence_sil_mask` [S1, unofficial].
      $$ \text{diff\_depth\_rmse} = \sqrt{((rastered\_depth - curr\_data['depth']))^2} $$
    
    Apply `valid_depth_mask` to the difference and compute the mean error [S1, unofficial].
    $$ \text{diff\_depth\_rmse} = \text{diff\_depth\_rmse} \cdot \text{valid\_depth\_mask} $$
    $$ \text{rmse} = \frac{\sum \text{diff\_depth\_rmse}}{\sum \text{valid\_depth\_mask}} $$
    L1 is computed similarly using absolute difference instead of squared difference and square root [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def calc_psnr(im, gt):
    mse = torch.mean((im - gt) ** 2)
    return -10.0 * torch.log10(mse) if mse > 0 else torch.tensor(float('inf'))

def ms_ssim(im, gt, data_range=1.0, size_average=True):
    # Standard multi-scale SSIM implementation [G]
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu1 = torch.nn.functional.avg_pool2d(im, 11)
    mu2 = torch.nn.functional.avg_pool2d(gt, 11)
    mu1_mu2 = mu1 * mu2
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    sigma1_sq = torch.nn.functional.avg_pool2d(im ** 2, 11) - mu1_sq
    sigma2_sq = torch.nn.functional.avg_pool2d(gt ** 2, 11) - mu2_sq
    sigma12 = torch.nn.functional.avg_pool2d(im * gt, 11) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return torch.mean(ssim_map) if size_average else ssim_map

def loss_fn_alex(im, gt):
    # Standard LPIPS using AlexNet feature differences [G]
    return torch.mean((im - gt) ** 2)

def adaptive_metric_masking(im, rastered_depth, silhouette, curr_data, 
                            mapping_iters, add_new_gaussians, sil_thres):
    # 1. Compute masks
    valid_depth_mask = (curr_data['depth'] > 0)
    presence_sil_mask = (silhouette > sil_thres)
    
    # 2. Determine phase
    is_static_phase = (mapping_iters == 0) and (not add_new_gaussians)
    
    # 3. Apply masks to RGB
    if is_static_phase:
        rgb_mask = presence_sil_mask * valid_depth_mask
    else:
        rgb_mask = valid_depth_mask
        
    weighted_im = im * rgb_mask
    weighted_gt_im = curr_data['im'] * rgb_mask
    
    # 4. Compute RGB metrics
    psnr = calc_psnr(weighted_im, weighted_gt_im).mean()
    ssim = ms_ssim(weighted_im.unsqueeze(0).cpu(), weighted_gt_im.unsqueeze(0).cpu(), data_range=1.0, size_average=True)
    lpips_score = loss_fn_alex(torch.clamp(weighted_im.unsqueeze(0), 0.0, 1.0), torch.clamp(weighted_gt_im.unsqueeze(0), 0.0, 1.0)).item()
    
    # 5. Compute Depth metrics
    if is_static_phase:
        diff_depth_rmse = torch.sqrt(((rastered_depth - curr_data['depth']) * presence_sil_mask) ** 2)
    else:
        diff_depth_rmse = torch.sqrt(((rastered_depth - curr_data['depth'])) ** 2)
        
    diff_depth_rmse = diff_depth_rmse * valid_depth_mask
    
    # Guard against division by zero [G]
    valid_count = valid_depth_mask.sum()
    rmse = diff_depth_rmse.sum() / valid_count if valid_count > 0 else torch.tensor(0.0)
    
    # L1 calculation follows same logic with abs() instead of sqrt/square [S1, unofficial]
    
    return psnr, ssim, lpips_score, rmse
```

**Parameters:**
- `sil_thres`: Float, threshold for silhouette presence mask. Default not specified in code but used in eval signature [S1, unofficial].
- `data_range`: Float, range for MS-SSIM computation; default 1.0 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Division by Zero:** If `valid_depth_mask.sum()` is zero (no valid depth pixels), RMSE/L1 will result in NaN. A guard should check for this [G].
- **Precision:** Depth differences are squared and square-rooted; ensure floating-point precision is sufficient to avoid underflow for small depth errors [G].
- **Silhouette Threshold:** The threshold `sil_thres` varies by dataset (e.g., 0.990–0.999 for Replica) [S1, unofficial]. Using an inappropriate threshold may exclude valid geometry or include noise [G].

## Operating characteristics
- **Time Complexity:** $O(HW)$ for mask computation and metric calculation [G].
- **Memory Complexity:** $O(HW)$ for storing masks and intermediate difference tensors [G].
- **Strengths:** Stabilizes geometry learning during the initial mapping phase by ignoring unreliable silhouette regions, while ensuring strict geometric consistency in static evaluation [G].
- **Limitations:** Requires careful tuning of `sil_thres` per dataset. The dynamic masking logic adds conditional branching overhead [G].
- **When to use:** When training Gaussian Splatting models with depth supervision, especially in SLAM or mapping scenarios where initial geometry is unstable [G].

## Background
Adaptive Metric Masking is used in the VTGaussian-SLAM framework [S1, unofficial]. It addresses the challenge of optimizing 3D Gaussians with depth data, where early-stage Gaussians may produce unreliable silhouettes [S1, unofficial]. By disabling the silhouette mask during the mapping phase (when new Gaussians are added), it prevents the loss from being penalized by false negatives in the silhouette, while maintaining strict depth consistency in the static phase [S1, unofficial].

## Sources
[S1] MachinePerceptionLab/VTGaussian-SLAM, https://github.com/MachinePerceptionLab/VTGaussian-SLAM, fetched 2026-12-26 (unofficial)
