# Importance Sampling via PDF Inversion

Also called: Inverse CDF Sampling, PDF Sampling

## Overview
Importance Sampling via PDF Inversion generates samples from a discrete target distribution by inverting its cumulative distribution function (CDF) [S1, unofficial]. It maps uniform random values to sample positions within defined bins, allowing non-uniform sampling based on provided weights [S1, unofficial].

## How it works
**Inputs:**
- `weights`: A 1D tensor of shape $(N)$ representing unnormalized probability weights for $N$ bins.
- `bins`: A 1D tensor of shape $(N)$ representing the bin boundaries or centers.
- `n_samples`: Integer, number of samples to generate.
- `det`: Boolean, if `True`, uses deterministic stratified samples; if `False`, uses uniform random samples.

**Outputs:**
- `samples`: A 1D tensor of shape $(n\_samples)$ containing sample positions interpolated within the bins.

**Data Structures:**
- `pdf`: Normalized weights tensor of shape $(N)$.
- `cdf`: Cumulative distribution tensor of shape $(N+1)$, padded with a leading zero.
- `u`: Uniform random or stratified values in $[0, 1]$.
- `inds`: Integer indices into the CDF.
- `below`, `above`: Integer indices for bin boundaries.
- `cdf_g`, `bins_g`: Gathered CDF and bin values for interpolation.
- `denom`: Denominator for normalized position calculation.
- `t`: Normalized position within the bin.

**Steps:**
1. **Regularize Weights:** Add a small epsilon ($1e-5$) to `weights` to prevent NaNs during normalization [S1, unofficial].
2. **Normalize to PDF:** Compute the PDF by dividing each weight by the sum of all weights:
   $$ \text{pdf}_i = \frac{\text{weights}_i + 1e-5}{\sum_{j=0}^{N-1} (\text{weights}_j + 1e-5)} $$
3. **Compute CDF:** Calculate the cumulative sum of the PDF:
   $$ \text{cdf}_i = \sum_{j=0}^{i} \text{pdf}_j $$
4. **Pad CDF:** Prepend a zero to the CDF to handle the lower bound of the first bin:
   $$ \text{cdf}_{\text{padded}} = [0, \text{cdf}_0, \text{cdf}_1, \dots, \text{cdf}_{N-1}] $$
   The shape is now $(N+1)$ [S1, unofficial].
5. **Generate Uniform Samples $u$:**
   - If `det` is `True`: Generate $n\_samples$ deterministic samples using linear spacing:
     $$ u_i = \frac{i + 0.5}{n\_samples}, \quad i = 0, \dots, n\_samples-1 $$
   - If `det` is `False`: Generate $n\_samples$ uniform random samples $u_i \sim \mathcal{U}(0, 1)$ [S1, unofficial].
6. **Find Bin Indices:** Use binary search (`searchsorted`) to find the index `inds` in the padded CDF such that:
   $$ \text{cdf}_{\text{padded}}[\text{inds}-1] \le u < \text{cdf}_{\text{padded}}[\text{inds}] $$
   Specifically, `inds = searchsorted(cdf_padded, u, right=True)` [S1, unofficial].
7. **Determine Bin Boundaries:** Identify the lower and upper indices for interpolation:
   $$ \text{below} = \max(0, \text{inds} - 1) $$
   $$ \text{above} = \min(N-1, \text{inds}) $$
   Note: `below` and `above` refer to indices in the original `bins` array (size $N$) [S1, unofficial].
8. **Gather CDF and Bin Values:** Retrieve the CDF values and bin boundaries corresponding to `below` and `above` using `torch.gather` [S1, unofficial].
9. **Compute Normalized Position $t$:** Calculate the relative position within the bin:
   $$ \text{denom} = \text{cdf}_g[1] - \text{cdf}_g[0] $$
   $$ t = \frac{u - \text{cdf}_g[0]}{\text{denom}} $$
   The denominator is clamped to $1e-5$ if near zero [S1, unofficial].
10. **Interpolate Sample Position:**
    $$ \text{sample} = \text{bins}_g[0] + t \times (\text{bins}_g[1] - \text{bins}_g[0]) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def importance_sampling_pdf_inversion(weights, bins, n_samples, det=True):
    """
    Generate samples from a discrete PDF defined by weights and bins.
    
    Args:
        weights (torch.Tensor): Shape (N,), unnormalized weights.
        bins (torch.Tensor): Shape (N,), bin boundaries/centers.
        n_samples (int): Number of samples to generate.
        det (bool): If True, use deterministic stratified samples.
        
    Returns:
        torch.Tensor: Shape (n_samples,), sampled positions.
    """
    # Step 1: Regularize weights
    weights = weights + 1e-5
    
    # Step 2: Normalize to PDF
    pdf = weights / torch.sum(weights, -1, keepdim=True)
    
    # Step 3: Compute CDF
    cdf = torch.cumsum(pdf, -1)
    
    # Step 4: Pad CDF with zero at the beginning
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)
    
    # Step 5: Generate uniform samples u
    if det:
        u = torch.linspace(0.5 / n_samples, 1 - 0.5 / n_samples, n_samples)
    else:
        u = torch.rand(n_samples)
        
    # Step 6: Find indices in CDF
    inds = torch.searchsorted(cdf, u, right=True)
    
    # Step 7: Determine bin boundaries
    below = torch.clamp(inds - 1, min=0)
    above = torch.clamp(inds, max=len(bins) - 1)
    
    # Step 8: Gather CDF and bin values
    cdf_g = torch.stack([torch.gather(cdf, 0, below), torch.gather(cdf, 0, above)], dim=-1)
    bins_g = torch.stack([torch.gather(bins, 0, below), torch.gather(bins, 0, above)], dim=-1)
    
    # Step 9: Compute normalized position t
    denom = cdf_g[:, 1] - cdf_g[:, 0]
    denom = torch.clamp(denom, min=1e-5)
    t = (u - cdf_g[:, 0]) / denom
    
    # Step 10: Interpolate sample position
    samples = bins_g[:, 0] + t * (bins_g[:, 1] - bins_g[:, 0])
    
    return samples
```

**Edge Cases and Pitfalls:**
- **Degenerate Bins:** If `denom` is zero (CDF values are identical), $t$ is undefined. Clamping `denom` to $1e-5$ avoids NaNs but may produce samples at bin edges [S1, unofficial].
- **Boundary Conditions:** `searchsorted` with `right=True` ensures that $u=1$ maps to the last bin. Clamping `above` to $N-1$ prevents index out-of-bounds errors [S1, unofficial].

## Subtopics

### [Filter Importance Sampling](24945-filter-importance-sampling.md)
Warps camera jitter through a filter's distribution and weights radiance by $f(x)/p(x)$, preserving per-pixel architecture. Choose when adaptive early-stop or inverse-variance blending is required.

## Operating characteristics
Not given in the sources.

## Background
The algorithmic steps and implementation details are derived from the `gradoptics` library [S1, unofficial].

## Sources
[S1] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
