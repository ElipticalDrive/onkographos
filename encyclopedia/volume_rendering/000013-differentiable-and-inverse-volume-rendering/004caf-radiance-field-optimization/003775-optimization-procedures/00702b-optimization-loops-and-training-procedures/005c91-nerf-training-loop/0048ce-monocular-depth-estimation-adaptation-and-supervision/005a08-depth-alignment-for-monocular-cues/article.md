# Depth Alignment for Monocular Cues
Also called: Least-squares Depth Alignment, Scale and Shift Alignment

## Overview
Depth Alignment for Monocular Cues aligns relative monocular depth estimates with metric depth rendered from a neural radiance field (NeRF) or signed distance function (SDF) by solving for scale and shift parameters per mini-batch via least-squares optimization [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Rendered depth map $\bar{D}$ from the NeRF/SDF representation; Monocular depth estimate $D^*$ from a frozen MDE network (e.g., Omnidata) [S1].
*   **Output:** Aligned depth parameters $w$ (scale) and $q$ (shift); Depth Consistency Loss $\mathcal{L}_{DC}$ [S1].

**Data Structures:**
*   $D^*$: 2D tensor of shape $(H, W)$, values in $[0, 1]$ [S1].
*   $\bar{D}$: 2D tensor of shape $(H, W)$, metric depth values [S1].
*   $w$: Scalar, scale parameter.
*   $q$: Scalar, shift parameter [S1].

**Steps:**
1.  **Render Depth:** Cast rays through the NeRF/SDF to obtain the mean depth $\bar{D}$ for each pixel [S1].
2.  **Estimate Monocular Depth:** Pass the input RGB image $I$ through the frozen MDE network to get $D^*$ [S1].
3.  **Compute Alignment Parameters:** Solve for $w$ and $q$ via least-squares optimization to minimize the difference between $w \cdot D^* + q$ and $\bar{D}$ [S1].
4.  **Calculate Loss:** Compute the Depth Consistency Loss (LDC) using the aligned depth [S1].

**Formulas:**
The alignment minimizes the squared error:
$$ \min_{w, q} \sum_{i=1}^{N} (w \cdot D^*_i + q - \bar{D}_i)^2 $$
where $N$ is the number of sampled pixels [S1].

The closed-form solution for $w$ and $q$ is derived from the least-squares problem [G]. Let $\mu_{D^*}$ and $\mu_{\bar{D}}$ be the means, and $\sigma_{D^*}$ and $\sigma_{\bar{D}}$ be the standard deviations of $D^*$ and $\bar{D}$ respectively, and $\rho$ be the correlation coefficient [G].
$$ w = \rho \frac{\sigma_{\bar{D}}}{\sigma_{D^*}} $$
$$ q = \mu_{\bar{D}} - w \mu_{D^*} $$

The Depth Consistency Loss is typically calculated as:
$$ \mathcal{L}_{DC} = \| (w \cdot D^* + q) - \bar{D} \|_1 \quad \text{or} \quad \| (w \cdot D^* + q) - \bar{D} \|_2 $$
These parameters are used to backproject depth and calculate the LDC [S1].

**Parameters:**
*   **Batch Size:** Per mini-batch [S1].
*   **MDE Model:** Omnidata [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Ensure $D^*$ is normalized to $[0, 1]$ before alignment as per [S1].
*   **Zero Variance:** If either depth map has near-zero variance, the correlation coefficient becomes undefined; a fallback of $w=1, q=\mu_{\bar{D}}-\mu_{D^*}$ is required [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_alignment(rendered_depth, monocular_depth):
    """
    Aligns monocular depth with rendered depth using least-squares optimization.
    
    Args:
        rendered_depth (list): Metric depth $\bar{D}$ from NeRF/SDF, flattened 1D list.
        monocular_depth (list): Relative depth $D^*$ from MDE, flattened 1D list, range [0, 1].
        
    Returns:
        w (float): Scale parameter.
        q (float): Shift parameter.
        loss (float): L1 loss between aligned depth and rendered depth.
    """
    N = len(rendered_depth)
    D_bar = rendered_depth
    D_star = monocular_depth
    
    # Compute means
    mu_bar = sum(D_bar) / N
    mu_star = sum(D_star) / N
    
    # Compute standard deviations
    var_bar = sum((x - mu_bar)**2 for x in D_bar) / N
    var_star = sum((x - mu_star)**2 for x in D_star) / N
    sigma_bar = var_bar**0.5
    sigma_star = var_star**0.5
    
    # Avoid division by zero
    if sigma_star < 1e-8 or sigma_bar < 1e-8:
        w = 1.0
        q = mu_bar - mu_star
    else:
        # Compute covariance and correlation
        cov = sum((D_bar[i] - mu_bar) * (D_star[i] - mu_star) for i in range(N)) / N
        rho = cov / (sigma_star * sigma_bar)
        w = rho * (sigma_bar / sigma_star)
        q = mu_bar - w * mu_star
        
    # Aligned depth
    D_aligned = [w * d + q for d in D_star]
    
    # Depth Consistency Loss (L1)
    loss = sum(abs(D_aligned[i] - D_bar[i]) for i in range(N)) / N
    
    return w, q, loss
```

## Subtopics

### Depth Normalization for Scale/Shift Invariance
A preprocessing step to normalize monocular depth estimates because monocular depth is not scale- and shift-invariant, allowing for meaningful comparison with rendered depth [S2]. It computes the mean $t(D)$ and mean absolute deviation $s(D)$ of the depth values $D$ over $N$ sampled pixels, then normalizes $D$ to $D^*$ [S2].
$$ t(D) = \frac{1}{N} \sum_{i=1}^N D_i $$
$$ s(D) = \frac{1}{N} \sum_{i=1}^N |D_i - t(D)| $$
$$ D^* = \frac{D - t(D)}{s(D)} $$

## Operating characteristics
Not given in the sources.

## Background
Originated in methods like MonoSDF [S1], which use monocular cues from pretrained models (e.g., Omnidata) to improve surface reconstruction in real-world indoor scenes [S1]. It addresses the challenge of inferring accurate zero-level sets in implicit representations from monocular inputs [S1].

## Sources
[S1] Sensing Surface Patches in Volume Rendering for Inferring Signed Distance Functions, https://doi.org/10.1609/aaai.v39i4.32426, fetched 2026-10-26
[S2] Incremental Joint Learning of Depth, Pose, and Implicit Scene Representation on Monocular Camera in Large-Scale Scenes, https://doi.org/10.1109/tase.2025.3617654, fetched 2026-10-29
