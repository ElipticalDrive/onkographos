# Median Depth Rendering

Also called: 50% transmittance depth, Depth Renderer (Median), DepthRenderer.method='median', Median Depth Calculation, Median Depth Visualization, Median termination depth, Visible Depth

## Overview
Median Depth Rendering computes the depth of a ray as the distance where the accumulated weight along the ray reaches a threshold of 0.5, effectively identifying the median interaction point [S1][S3, unofficial][S5]. Unlike Expected Term Rendering, which calculates a weighted average of all sample depths and is sensitive to residual density in free space, Median Depth Rendering provides a sharper, less biased geometric representation by selecting a specific sample index based on cumulative opacity [S5]. It is primarily used in differentiable volume rendering pipelines to generate depth maps for geometric regularization and inverse rendering tasks [S1, S5].

## How it works
**Inputs:**
- `weights`: Tensor of density/opacity weights for each sample along each ray, shape `(num_rays, num_samples)` [S4, S6, unofficial].
- `steps`: Tensor of sample depths (distances from camera origin) corresponding to the weights, shape `(num_rays, num_samples)` [S2, S3, unofficial].
- `threshold`: The accumulation threshold, typically 0.5 [S4, unofficial].

**Outputs:**
- `depth`: Tensor of median depth values for each ray, shape `(num_rays,)` [S4, unofficial].

**Data Structures:**
- The method assumes a regular grid of samples along each ray [G]. Packed representations (where rays have variable numbers of samples stored in a flattened array with `ray_indices` and `num_rays`) are not supported and raise a `NotImplementedError` [S2, S3, unofficial].

**Steps:**
1. **Compute Cumulative Weights:** Calculate the cumulative sum of the weights along the sample dimension for each ray [S2, S3, unofficial].
   $$ W_i = \sum_{j=0}^{i} w_j $$
   where $w_j$ is the weight of the $j$-th sample [G].
2. **Find Median Index:** Identify the first sample index $i$ where the cumulative weight $W_i$ exceeds or equals the threshold (0.5) [S2, S3, unofficial][S5].
   $$ i_{\text{median}} = \min \{ i \mid W_i \ge 0.5 \} $$
   In implementation, this is done using a `searchsorted` operation on the cumulative weights array [S3, unofficial].
3. **Handle Edge Cases:** If the cumulative weight never reaches 0.5 (e.g., the ray passes through transparent space), the method selects the last sample index along the ray [S1]. This is more accurate than defaulting to a fixed distance like 15 units [S1].
4. **Clamp Index:** Ensure the calculated index is within the valid range $[0, \text{num\_samples} - 1]$ [S2, S3, unofficial].
5. **Gather Depth:** Retrieve the depth value from the `steps` tensor at the calculated median index [S2, S3, S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def median_depth_rendering(weights: torch.Tensor, steps: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """
    Compute median depth for a batch of rays.
    
    Args:
        weights: Tensor of shape (num_rays, num_samples) containing sample weights.
        steps: Tensor of shape (num_rays, num_samples) containing sample depths.
        threshold: Accumulation threshold (default 0.5).
        
    Returns:
        depth: Tensor of shape (num_rays,) containing median depth values.
    """
    # Step 1: Compute cumulative weights
    cumulative_weights = torch.cumsum(weights, dim=-1)
    
    # Step 2: Find the first index where cumulative weight >= threshold
    median_indices = torch.searchsorted(cumulative_weights, threshold, side='left')
    
    # Step 3: Handle edge case where cumulative weight never reaches threshold
    num_samples = steps.shape[-1]
    median_indices = torch.clamp(median_indices, 0, num_samples - 1)
    
    # Step 4: Gather the depth values at the median indices
    depth = torch.gather(steps, dim=-1, index=median_indices.unsqueeze(-1)).squeeze(-1)
    
    return depth
```

**Parameters:**
- `threshold`: Default 0.5 [S4, unofficial].
- `method`: String identifier 'median' used in some renderers to select this strategy [S6, unofficial].

**Pitfalls:**
- **Packed Samples:** The method is not implemented for packed sample formats (where rays have different numbers of samples stored in a single flattened tensor with auxiliary indices). Attempting to use it with packed samples raises `NotImplementedError` [S2, S3, unofficial].
- **Gradient Discontinuity:** Because the method selects a discrete sample index, the depth output is piecewise constant with respect to the sample positions, leading to discontinuous gradients [G].

## Subtopics

### [Expected Depth Rendering](8816-expected-depth-rendering.md)
Computes the weighted average of sample depths, providing smoother gradients but being sensitive to free-space density.

### [Median Depth Estimation via Binary Search](23236-median-depth-estimation-via-binary-search.md)
A variant that uses binary search to find the median depth and its analytical gradients, suitable for Gaussian Splatting.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Less biased by residual density in empty space compared to expected depth [S5]. Provides a sharper geometric signal [S5]. Robust to outliers in density estimation [S1].
- **Limitations:** Not differentiable in the standard sense due to discrete index selection [G]. Not supported for packed samples [S2, S3, unofficial].
- **When to use:** When geometric accuracy is prioritized over smoothness, or when free-space density artifacts are problematic [S5].
- **When not to use:** Not given in the sources.

## Background
Median Depth Rendering was introduced as an alternative to the expected termination distance used in NeRF [S5]. It was notably used in Nerfies for deformable radiance fields to reduce bias from residual density in free space [S5]. It is also employed in 2D Gaussian Splatting for geometrically accurate radiance fields, where it is defined as the largest "visible" depth with a transmittance pivot of 0.5 [S1]. The method is implemented in open-source projects including SDFStudio [S3, unofficial] and nerfstudio [S2, unofficial].

## Sources
[S1] 2D Gaussian Splatting for Geometrically Accurate Radiance Fields, https://doi.org/10.1145/3641519.3657428, fetched 2026-10-27
[S2] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
[S3] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S4] google/nerfies, https://github.com/google/nerfies, fetched 2026-10-26 (unofficial)
[S5] Nerfies: Deformable Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00581, fetched 2026-10-26
[S6] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)
