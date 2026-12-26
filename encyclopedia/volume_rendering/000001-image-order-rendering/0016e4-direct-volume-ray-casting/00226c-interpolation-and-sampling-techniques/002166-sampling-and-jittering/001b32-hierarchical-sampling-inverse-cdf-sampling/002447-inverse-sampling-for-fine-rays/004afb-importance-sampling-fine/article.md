# Importance Sampling (Fine)

Also called: Fine Importance Sampling, Fine Ray Importance Sampling

## Overview
This method generates secondary sample positions along a ray by leveraging the probability distribution derived from a prior coarse rendering pass [S1, unofficial]. It is used in hierarchical sampling strategies where coarse points are uniformly sampled and fine points are sampled based on the coarse probability estimation [S2, unofficial].

## How it works
**Inputs:**
- Coarse rendering weights matching the coarse sample count [S1, unofficial].
- Number of fine samples to generate, $N_{fine}$ (denoted as $K_f - K_{fd}$ in sources) [S1, unofficial].
- Number of coarse samples, $N_{coarse}$ [S2, unofficial].
- Batch size, $B$ [S1, unofficial].

**Outputs:**
- Sample positions (depths or disparities) along the ray [S1, unofficial].

**Data Structures:**
- `weights`: Coarse rendering weights [S1, unofficial].
- `pdf`: Normalized weights [S1, unofficial].
- `cdf`: Cumulative sum of PDF with a prepended zero [S1, unofficial].
- `u`: Uniform random numbers of size $B \times (K_f - K_{fd})$ [S1, unofficial].
- `indices`: Integer indices into the CDF [S1, unofficial].
- `z_steps`: Normalized positions computed by dividing by $N_{coarse}$ [S1, unofficial].

**Steps:**

1.  **Regularize Weights:** Add a small epsilon $\epsilon = 10^{-5}$ to all coarse weights to prevent division by zero [S1, unofficial].
    $$ w'_i = w_i + \epsilon $$
2.  **Compute PDF:** Normalize the regularized weights along the last dimension to form a probability distribution [S1, unofficial].
    $$ \text{pdf}_i = \frac{w'_i}{\sum_{j} w'_j} $$
3.  **Compute CDF:** Compute the cumulative sum of the PDF and prepend a zero to handle the first interval [S1, unofficial].
    $$ \text{cdf}_0 = 0 $$
    $$ \text{cdf}_{i+1} = \text{cdf}_i + \text{pdf}_i $$
4.  **Generate Random Numbers:** Generate $B \times (K_f - K_{fd})$ uniform random numbers $u$ [S1, unofficial].
5.  **Find Indices:** Find indices in the CDF corresponding to $u$ using `searchsorted` [S1, unofficial].
6.  **Clamp Indices:** Clamp indices to a minimum of 0 [S1, unofficial].
    $$ idx_k = \max(0, idx_k) $$
7.  **Compute Normalized Steps:** Add uniform noise to the index and divide by $N_{coarse}$ to obtain a continuous normalized position [S1, unofficial].
    $$ z_k = \frac{idx_k + \text{uniform}(0, 1)}{N_{coarse}} $$
8.  **Map to Depth/Disparity:** Map $z_{steps}$ to depth or disparity space using the same logic as coarse sampling [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def importance_sampling_fine(weights, n_coarse, n_fine, batch_size):
    """
    Perform fine importance sampling based on coarse weights.
    
    Args:
        weights: np.ndarray of shape (N_coarse,), coarse rendering weights.
        n_coarse: int, number of coarse samples.
        n_fine: int, number of fine samples to generate (Kf - Kfd).
        batch_size: int, batch dimension B.
        
    Returns:
        np.ndarray of shape (B, n_fine), normalized z_steps.
    """
    # 1. Regularize weights
    epsilon = 1e-5
    weights_reg = weights + epsilon
    
    # 2. Compute PDF
    pdf = weights_reg / np.sum(weights_reg)
    
    # 3. Compute CDF (prepend zero)
    cdf = np.zeros(n_coarse + 1)
    cdf[1:] = np.cumsum(pdf)
    
    # 4. Generate uniform random numbers
    u = np.random.uniform(0, 1, size=(batch_size, n_fine))
    
    # 5. Find indices in CDF
    u_flat = u.ravel()
    indices_flat = np.searchsorted(cdf, u_flat, side='left')
    indices = indices_flat.reshape(u.shape)
    
    # 6. Clamp indices to minimum 0
    indices = np.maximum(indices, 0)
    
    # 7. Compute normalized z_steps
    noise = np.random.uniform(0, 1, size=(batch_size, n_fine))
    z_steps = (indices + noise) / n_coarse
    
    # 8. Map z_steps to depth/disparity using the same logic as coarse sampling [G]
    # depths = map_to_depth(z_steps)
    return z_steps
```

**Parameters:**
- $N_{coarse}$: Number of coarse samples. Value: 64 [S2, unofficial].
- $N_{fine}$: Number of fine samples. Value: 64 [S2, unofficial].
- $\epsilon$: Epsilon for weight regularization. Value: $10^{-5}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Weights:** If all coarse weights are zero, the PDF becomes undefined; the epsilon addition prevents this [S1, unofficial].
- **Index Out of Bounds:** `searchsorted` may return an index equal to the CDF length if $u$ is near 1; clamp to `n_coarse - 1` to keep $z_{steps} < 1$ [G].
- **Precision:** Floating-point accumulation in the CDF may cause minor normalization drift [G].
- **Disparity vs Depth:** The mapping step depends on whether the ray is parameterized by depth or disparity; sources specify reusing the coarse sampling transformation logic [S1, unofficial].

## Subtopics

### Inverse Sampling for Fine Rays
The general technique of using inverse transform sampling to generate fine samples based on a probability distribution [S1, unofficial]. Importance Sampling (Fine) is a specific implementation of this technique using coarse weights [S2, unofficial]. It is chosen when hierarchical sampling is required to allocate more samples to regions with high coarse rendering weights [S2, unofficial]. [Link](3235-inverse-sampling-for-fine-rays.md)

## Operating characteristics
- Time and memory complexity: Not given in the sources.
- Measured performance: Source [S2, unofficial] provides mean error metrics across datasets (Scan, COLMAP, etc.) for the method (VolRecon).
- Strengths and limitations: Not given in the sources.
- When to use: Used in both training and testing as part of a hierarchical sampling strategy [S2, unofficial].

## Background
This method is part of the hierarchical sampling strategy used in volume rendering [S2, unofficial]. It samples fine positions along rays based on the probability distribution defined by coarse rendering weights using inverse transform sampling [S1, unofficial].

## Sources
[S1] sxyu/pixel-nerf, https://github.com/sxyu/pixel-nerf, fetched 2026-10-26 (unofficial)
[S2] [PDF] VolRecon: Volume Rendering of Signed Ray Distance Functions for ..., https://openaccess.thecvf.com/content/CVPR2023/papers/Ren_VolRecon_Volume_Rendering_of_Signed_Ray_Distance_Functions_for_Generalizable_CVPR_2023_paper.pdf, fetched 2026-10-26 (unofficial)
