# NeuS Hierarchical Sampling

Also called: Hierarchical SDF Sampling, NeuS hierarchical importance sampling

## Overview
NeuS Hierarchical Sampling is a stratified resampling strategy for Neural Implicit Surfaces that concentrates training points near the estimated surface by estimating alpha values from signed distance function (SDF) gradients [S1, unofficial]. It sets itself apart from uniform or simple stratified sampling by using the local SDF slope to predict opacity, allowing it to skip empty space and refine the surface boundary with higher fidelity [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** `dists` (array of ray distances), `sdfs` (array of SDF values), `num_sample_hierarchy` (integer, number of hierarchy levels) [S1, unofficial].
*   **Output:** Concatenated `dists` and `sdfs` arrays containing all coarse and fine samples across hierarchy levels [S1, unofficial].

**Data Structures**
*   `dists`: Array of ray distances, indexed along dimension 2 for samples [S1, unofficial].
*   `sdfs`: Array of SDF values aligned with `dists` [S1, unofficial].
*   `inv_s`: Scalar inverse sharpness parameter [S1, unofficial].

**Parameters**
*   `inv_s`: Inverse sharpness parameter for the SDF-to-alpha conversion. Typically initialized as $64 \times 2^h$ for hierarchy level $h$ [S1, unofficial].
*   `eps`: Small constant for numerical stability in the alpha denominator [S1, unofficial].

**Steps**
1.  Initialize `dists_all` with the input `dists` and `sdfs_all` with the input `sdfs` [S1, unofficial].
2.  For each hierarchy level $h$ from $0$ to `num_sample_hierarchy` - 1:
    a.  Compute `inv_s` for the current level: `inv_s = 64 * (2 ** h)` [S1, unofficial].
    b.  Call `sample_dists_hierarchical(dists_all, sdfs_all, inv_s)` to generate `dists_fine` [S1, unofficial].
    c.  Concatenate `dists_fine` to `dists_all` along dimension 2 [S1, unofficial].
    d.  Sort `dists_all` along dimension 2 to obtain `sorted_dists` and `sort_idx` [S1, unofficial].
    e.  Update `dists_all` to `sorted_dists` [S1, unofficial].
    f.  If $h$ is not the last level:
        i.  Query the neural network for SDF values at `dists_fine` to get `sdfs_fine` [S1, unofficial].
        ii. Concatenate `sdfs_fine` to `sdfs_all` [S1, unofficial].
        iii. Reorder `sdfs_all` using `sort_idx` to maintain alignment with distances [S1, unofficial].
3.  Return the final concatenated `dists_all` and `sdfs_all` [S1, unofficial].

**Sub-algorithm: `sample_dists_hierarchical`**
Given `dists`, `sdfs`, and `inv_s`:
1.  Extract `prev_dists` and `next_dists` from `dists` as adjacent samples [S1, unofficial].
2.  Extract `prev_sdfs` and `next_sdfs` from `sdfs` corresponding to the same indices [S1, unofficial].
3.  Compute mid-point SDF: `mid_sdfs = (prev_sdfs + next_sdfs) * 0.5` [S1, unofficial].
4.  Compute estimated gradient magnitude (cos_val):
    $$ \text{cos\_val} = \frac{\text{next\_sdfs} - \text{prev\_sdfs}}{\text{next\_dists} - \text{prev\_dists} + 10^{-5}} $$
    This represents the local slope of the SDF [S1, unofficial].
5.  **Robustness Check:** If robust mode is enabled:
    a.  Shift `cos_val` left by one element and prepend zeros to get `prev_cos_val` [S1, unofficial].
    b.  Compute `cos_val = min(prev_cos_val, cos_val)` element-wise [S1, unofficial].
6.  Compute distance intervals: `dist_intervals = next_dists - prev_dists` [S1, unofficial].
7.  Estimate SDF at the boundaries of the interval:
    a. `est_prev_sdf = mid_sdfs - cos_val * dist_intervals * 0.5` [S1, unofficial].
    b. `est_next_sdf = mid_sdfs + cos_val * dist_intervals * 0.5` [S1, unofficial].
8.  Compute Cumulative Distribution Function (CDF) values using the sigmoid function:
    a. `prev_cdf = sigmoid(est_prev_sdf * inv_s)` [S1, unofficial].
    b. `next_cdf = sigmoid(est_next_sdf * inv_s)` [S1, unofficial].
9.  Compute alpha (opacity) for the interval:
    $$ \alpha = \frac{\text{prev\_cdf} - \text{next\_cdf}}{\text{prev\_cdf} + \epsilon} $$
    Clip $\alpha$ to $[0, 1]$ [S1, unofficial].
10. Compute weights using alpha-compositing weights based on $\alpha$ [S1, unofficial].
11. Sample new distances `dists_fine` from the PDF defined by the weights within each interval [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))

def sample_dists_hierarchical(dists, sdfs, inv_s):
    """
    Samples new distances hierarchically based on SDF gradients.
    dists: [num_rays, num_samples, 1]
    sdfs: [num_rays, num_samples, 1]
    inv_s: float
    """
    # Extract adjacent samples
    prev_dists = F.pad(dists[:, :-1, :], (1, 0), value=0.0)
    next_dists = F.pad(dists[:, 1:, :], (0, 1), value=dists[:, -1, :])
    
    prev_sdfs = F.pad(sdfs[:, :-1, :], (1, 0), value=0.0)
    next_sdfs = F.pad(sdfs[:, 1:, :], (0, 1), value=sdfs[:, -1, :])
    
    # Mid SDF
    mid_sdfs = (prev_sdfs + next_sdfs) * 0.5
    
    # Gradient estimation with epsilon to prevent division by zero
    dist_diff = next_dists - prev_dists + 1e-5
    cos_val = (next_sdfs - prev_sdfs) / dist_diff
    
    # Robustness: min with previous gradient
    prev_cos_val = F.pad(cos_val[:, :-1, :], (1, 0), value=0.0)
    cos_val = torch.min(prev_cos_val, cos_val)
    
    # Interval width
    dist_intervals = next_dists - prev_dists
    
    # Estimated SDF at interval boundaries
    est_prev_sdf = mid_sdfs - cos_val * dist_intervals * 0.5
    est_next_sdf = mid_sdfs + cos_val * dist_intervals * 0.5
    
    # CDF calculation
    prev_cdf = sigmoid(est_prev_sdf * inv_s)
    next_cdf = sigmoid(est_next_sdf * inv_s)
    
    # Alpha calculation
    eps = 1e-8
    alphas = (prev_cdf - next_cdf) / (prev_cdf + eps)
    alphas = torch.clamp(alphas, 0.0, 1.0)
    
    # Compute weights for PDF sampling
    # Normalize alphas to form a valid PDF across intervals
    weights = alphas / (alphas.sum(dim=1, keepdim=True) + 1e-8)
    
    # Stratified sampling within intervals weighted by alphas
    # Generate uniform random numbers and map through inverse CDF of weights
    num_samples = dists.shape[1]
    u = torch.rand(dists.shape, device=dists.device)
    cum_weights = torch.cumsum(weights, dim=1)
    
    # Find which interval each random sample falls into
    indices = torch.searchsorted(cum_weights, u, right=True)
    indices = torch.clamp(indices, 0, num_samples - 2)
    
    # Linear interpolation within intervals
    t = (u - cum_weights.gather(1, indices)) / (cum_weights.gather(1, indices + 1) - cum_weights.gather(1, indices) + 1e-8)
    t = torch.clamp(t, 0.0, 1.0)
    
    dists_fine = prev_dists.gather(1, indices) + t * dist_intervals.gather(1, indices)
    
    return dists_fine

def neu_s_hierarchical_sampling(dists, sdfs, num_sample_hierarchy=2, query_sdf_fn=None):
    """
    Main hierarchical sampling loop.
    query_sdf_fn: callable to query SDF network [G]
    """
    if query_sdf_fn is None:
        query_sdf_fn = lambda x: torch.zeros_like(x) # [G] Placeholder for actual MLP forward pass
            
    dists_all = dists.clone()
    sdfs_all = sdfs.clone()
    
    for h in range(num_sample_hierarchy):
        inv_s = 64 * (2 ** h)
        
        # Sample fine distances
        dists_fine = sample_dists_hierarchical(dists_all, sdfs_all, inv_s)
        
        # Concatenate
        dists_all = torch.cat([dists_all, dists_fine], dim=1)
        
        # Sort
        dists_all, sort_idx = torch.sort(dists_all, dim=1)
        
        # If not last level, query SDF and reorder
        if h < num_sample_hierarchy - 1:
            # Query SDF for fine points
            sdfs_fine = query_sdf_fn(dists_fine)
            sdfs_all = torch.cat([sdfs_all, sdfs_fine], dim=1)
            
            # Reorder sdfs_all using sort_idx to match sorted dists_all
            # sort_idx applies to the concatenated tensor along dim 1
            sdfs_all = sdfs_all.gather(1, sort_idx.expand_as(sdfs_all))
            
    return dists_all, sdfs_all
```

**Edge Cases and Pitfalls**
*   **Division by Zero:** The denominator in `cos_val` calculation includes $10^{-5}$ to prevent division by zero when adjacent distances are identical [S1, unofficial].
*   **Invalid Opacity:** Alpha values are clipped to $[0, 1]$ to ensure valid opacity values for compositing [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot H)$, where $N$ is the number of samples and $H$ is the number of hierarchy levels. Each level requires sorting and SDF queries [G].
*   **Memory Complexity:** $O(N \cdot H)$ to store concatenated distances and SDFs [G].
*   **Performance:** Improves training efficiency by reducing the search space and concentrating samples near the surface [S1, unofficial].
*   **Strengths:** Higher fidelity surface reconstruction, efficient use of samples [S1, unofficial].
*   **Limitations:** Requires SDF queries at each hierarchy level, increasing computational cost per iteration [S1, unofficial].
*   **When to Use:** When training neural implicit surfaces with SDFs, especially in unconstrained Internet photo collections [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
NeuS Hierarchical Sampling was introduced in the context of Neural Implicit Surfaces (NeuS) to improve training efficiency. It builds on the concept of using SDF gradients to estimate alpha values, allowing for more intelligent sampling near the surface [S1, unofficial]. The method is part of a broader effort to enhance neural rendering techniques for unconstrained image collections [S1, unofficial].

## Sources
[S1] liulisixin/MLI-NeRF, https://github.com/liulisixin/MLI-NeRF, fetched 2026-11-08 (unofficial)
