# Masked PSNR Calculation

Also called: Masked PSNR, PSNR Metric

## Overview
Masked PSNR calculates the Peak Signal-to-Noise Ratio (PSNR) between rendered and ground truth images, restricted to pixels defined by a binary mask [S1, S2, unofficial]. It excludes background or invalid regions from the error computation by applying a foreground mask before computing the mean squared error [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - `pred`: Rendered image tensor of shape $(1, 3, H, W)$ with values in $[0, 1]$ [S2, unofficial].
  - `gt`: Ground truth image tensor of shape $(1, 3, H, W)$ with values in $[0, 1]$ [S2, unofficial].
  - `mask`: Optional foreground mask tensor of shape $(1, 1, H, W)$ [S2, unofficial].
- **Output:**
  - `psnr`: Scalar Peak Signal-to-Noise Ratio in decibels (dB) [S1, S2, unofficial].

**Data Structures:**
- The mask is thresholded to binary for computation, where values greater than $0.5$ are treated as foreground [S2, unofficial].

**Steps:**
1. **Normalization:** Normalize pixel values to $[0, 1]$ by dividing by $255.0$ if they are not already in this range [S1, unofficial].
2. **Mask Processing:** If a mask is provided, convert it to a float tensor $m$ where $m_{i,j} = 1.0$ if $\text{mask}_{i,j} > 0.5$, else $0.0$ [S2, unofficial].
3. **Squared Difference:** Compute the per-pixel squared error:
   $$ \text{diff} = (\text{pred} - \text{gt})^2 $$
4. **Mean Squared Error (MSE):**
   - If mask is provided:
     $$ \text{mse} = \frac{\sum (\text{diff} \cdot m)}{\max(\sum m, 1.0) \cdot C} $$
     where $C=3$ is the number of channels [S2, unofficial]. The denominator uses $\max(\sum m, 1.0)$ to prevent division by zero if the mask is empty [S2, unofficial].
   - If mask is not provided:
     $$ \text{mse} = \text{diff}.mean() $$
5. **PSNR Calculation:**
   - If $\text{mse} < 10^{-10}$, return $\infty$ [S2, unofficial].
   - Otherwise:
     $$ \text{psnr} = -10.0 \cdot \log_{10}(\text{mse}) $$
   - The dynamic range is assumed to be $1.0$ for normalized images [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def masked_psnr(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor = None) -> float:
    """
    Calculate Masked PSNR between predicted and ground truth images.
    
    Args:
        pred: (1, 3, H, W) tensor in [0, 1]
        gt: (1, 3, H, W) tensor in [0, 1]
        mask: (1, 1, H, W) optional foreground mask. Values > 0.5 are considered foreground.
        
    Returns:
        PSNR in dB. Returns inf if MSE is negligible.
    """
    # Ensure inputs are floats
    pred = pred.float()
    gt = gt.float()
    
    # Compute squared difference
    diff = (pred - gt) ** 2
    
    if mask is not None:
        # Convert mask to binary float tensor: 1.0 where mask > 0.5, else 0.0
        m = (mask > 0.5).float()
        
        # Sum of squared errors weighted by mask
        weighted_sum = (diff * m).sum()
        
        # Count of valid pixels (sum of mask values)
        valid_pixels = m.sum()
        
        # Clamp denominator to min 1.0 to avoid division by zero
        # Divide by valid_pixels * channels (3)
        mse = weighted_sum / (valid_pixels.clamp(min=1.0) * 3)
    else:
        # Standard MSE over all pixels
        mse = diff.mean()
        
    # Handle numerical stability
    if mse < 1e-10:
        return float('inf')
        
    # Calculate PSNR
    psnr = -10.0 * math.log10(mse)
    
    return psnr
```

**Parameters:**
- `data_range`: $1.0$ (assumed for normalized $[0, 1]$ images) [S1, unofficial].
- `mask_threshold`: $0.5$ (pixels with mask value $> 0.5$ are included) [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Empty Mask:** If the mask sums to zero, the denominator is clamped to $1.0$, preventing division by zero [S2, unofficial].
- **Zero MSE:** If the mean squared error falls below $10^{-10}$, the metric returns $\infty$ to avoid undefined logarithms [S2, unofficial].
- **Precision:** Inputs must be normalized to $[0, 1]$ to match the expected dynamic range for the logarithmic calculation [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The method is implemented in open-source repositories for 3D view synthesis and radiance field optimization [S1, S2, unofficial].

## Sources
[S1] Lewis-Stuart-11/3D-Plant-View-Synthesis, https://github.com/Lewis-Stuart-11/3D-Plant-View-Synthesis, fetched 2026-10-27 (unofficial)
[S2] nikolasrieger/radiance-field-project, https://github.com/nikolasrieger/radiance-field-project, fetched 2026-11-08 (unofficial)
