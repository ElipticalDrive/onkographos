# Precise Importance Sampling

Also called: Importance Sampling for Fine Coarse

## Overview
Precise Importance Sampling is a method for drawing fine samples along rays in volume rendering using inverse-CDF importance sampling based on coarse volume rendering weights [S2, unofficial]. It serves as a direct replacement for the original `sample_pdf` function, solving the problem of efficiently sampling high-opacity regions for detail [S1]. It sets itself apart from its sibling [Piecewise-Constant PDF Sampling](12184-piecewise-constant-pdf-sampling.md) by using a reformulated CDF inversion that explicitly handles the concatenation of near/far planes and specific boundary clamping to ensure precise sample placement within bins [S1].

## How it works
**Inputs:**
- `bins`: Tensor of bin boundaries (depth values), shape `(batch, N_coarse_bins)`. Does not include near and far planes [S1].
- `weights`: Tensor of coarse rendering weights, shape `(batch, N_coarse_bins)` [S1].
- `near`: Scalar or tensor representing the near plane distance [S1].
- `far`: Scalar or tensor representing the far plane distance [S1].
- `N_samples`: Integer, number of fine samples to draw [S1].
- `det`: Boolean, if `True` use deterministic sampling (linspace), else random [S1].
- `zero_threshold`: Float, threshold for zero handling (default `1e-4`) [S1].
- `epsilon`: Float, epsilon value added to weights to avoid division by zero (default `1e-3`) [S1].

**Outputs:**
- `samples`: Tensor of sampled depths, shape `(batch, N_samples)` [S1].

**Data Structures:**
- `bins_ext`: Extended bin boundaries, shape `(batch, N_coarse_bins + 2)` [S1].
- `cdf`: Cumulative Distribution Function tensor, shape `(batch, N_coarse_bins + 1)` after padding [S1].

**Steps:**
1. **Extend Bins:** Concatenate `near` and `far` to `bins` along the last dimension [S1].
   $$ \text{bins\_ext} = \text{concat}([\text{near}, \text{bins}, \text{far}], \text{dim}=-1) $$
2. **Compute PDF and CDF:** Assign weights directly to PDF and compute the cumulative sum along the last dimension [S1].
   $$ \text{pdf} = \text{weights} $$
   $$ \text{cdf} = \text{cumsum}(\text{pdf}, \text{dim}=-1) $$
3. **Pad CDF:** Prepend a zero tensor to the CDF and force the last element to 1.0 to ensure the CDF spans $[0, 1]$ [S1].
   $$ \text{cdf} = \text{concat}([\text{zeros}(\text{cdf}[\dots,:1]), \text{cdf}], \text{dim}=-1) $$
   $$ \text{cdf}[\dots, -1] = 1.0 $$
4. **Generate Uniform Samples:** If `det` is `True`, generate samples using a linear space between 0 and 1; otherwise, generate random uniform values matching the batch dimensions [S1].
   $$ u = \begin{cases} \text{linspace}(0.0, 1.0, \text{steps}=N\_samples) & \text{if } \text{det} \\ \text{random\_uniform}(0.0, 1.0, \text{shape}=\text{cdf.shape[:-1]} + [N\_samples]) & \text{otherwise} \end{cases} $$
5. **Invert CDF:** Find the indices where $u$ falls in the CDF using binary search [S1].
   $$ \text{inds} = \text{searchsorted}(\text{cdf}, u, \text{right}=\text{True}) $$
6. **Determine Bin Boundaries:** Calculate lower and upper indices for interpolation, clamping to the valid range $[0, \text{cdf.shape}[-1]-1]$ [S1].
   $$ \text{below} = \max(\text{inds} - 1, 0) $$
   $$ \text{above} = \min(\text{inds}, \text{cdf.shape}[-1] - 1) $$
7. **Gather Values:** Gather CDF and extended bin values for the lower and upper bounds using the computed indices [S1].
   $$ \text{inds\_g} = \text{stack}([\text{below}, \text{above}], \text{dim}=-1) $$
   $$ \text{cdf\_g} = \text{gather}(\text{cdf}, \text{dim}=-1, \text{indices}=\text{inds\_g}) $$
   $$ \text{bins\_g} = \text{gather}(\text{bins\_ext}, \text{dim}=-1, \text{indices}=\text{inds\_g}) $$
8. **Interpolate:** Calculate the interpolation factor $t$ and the final sample position within the bin [S1].
   $$ \text{denom} = \text{cdf\_g}[\dots, 1] - \text{cdf\_g}[\dots, 0] $$
   Clamp small denominators to 1.0 to avoid division by zero [G].
   $$ t = (u - \text{cdf\_g}[\dots, 0]) / \text{denom} $$
   $$ \text{samples} = \text{bins\_g}[\dots, 0] + t \times (\text{bins\_g}[\dots, 1] - \text{bins\_g}[\dots, 0]) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def sample_pdf_reformulation(bins, weights, near, far, N_samples, det=False, zero_threshold=1e-4, epsilon=1e-3):
    """
    Precise Importance Sampling (sample_pdf_reformulation).
    
    Args:
        bins: (batch, N_coarse_bins) bin boundaries.
        weights: (batch, N_coarse_bins) coarse weights.
        near: scalar or (batch,) near plane.
        far: scalar or (batch,) far plane.
        N_samples: int, number of fine samples.
        det: bool, deterministic sampling.
        zero_threshold: float, threshold for zero handling.
        epsilon: float, epsilon for weight stability.
        
    Returns:
        samples: (batch, N_samples) sampled depths.
    """
    # Step 1: Extend bins with near and far
    near = near.expand(bins.shape[0]) if near.dim() == 0 else near
    far = far.expand(bins.shape[0]) if far.dim() == 0 else far
    bins_ext = torch.cat([near.unsqueeze(-1), bins, far.unsqueeze(-1)], dim=-1)
    
    # Step 2: Compute PDF and CDF
    pdf = weights
    cdf = torch.cumsum(pdf, dim=-1)
    
    # Step 3: Pad CDF
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)
    cdf[..., -1] = 1.0
    
    # Step 4: Generate uniform samples
    if det:
        u = torch.linspace(0., 1., steps=N_samples, device=bins.device)
        u = u.expand(list(cdf.shape[:-1]) + [N_samples])
    else:
        u = torch.rand(list(cdf.shape[:-1]) + [N_samples], device=bins.device)
    u = u.contiguous()
    
    # Step 5: Invert CDF
    inds = torch.searchsorted(cdf, u, right=True)
    
    # Step 6: Determine bin boundaries
    below = torch.max(torch.zeros_like(inds - 1), inds - 1)
    above = torch.min((cdf.shape[-1] - 1) * torch.ones_like(inds), inds)
    
    # Step 7: Gather values
    inds_g = torch.stack([below, above], dim=-1)
    cdf_g = torch.gather(cdf, dim=-1, index=inds_g)
    bins_g = torch.gather(bins_ext, dim=-1, index=inds_g)
    
    # Step 8: Interpolate
    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < zero_threshold, torch.ones_like(denom), denom)
    
    t = (u - cdf_g[..., 0]) / denom
    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])
    
    return samples
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** If `denom` is zero or very small, it is clamped to 1.0 to prevent NaNs [G].
- **Boundary Conditions:** The `searchsorted` with `right=True` combined with clamping ensures indices remain within valid bounds even when $u$ is exactly 0 or 1 [S1].
- **CDF Normalization:** The method assumes `weights` represent unnormalized probabilities; forcing `cdf[..., -1] = 1.0` absorbs any residual mass into the final bin [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Provides a direct drop-in replacement for `sample_pdf` that handles boundary conditions and precision issues more robustly [S1].
- **Limitations:** Requires computing the CDF from coarse weights, adding overhead.
- **When to use:** When using hierarchical sampling (coarse to fine) in NeRF-like architectures to improve detail in opaque regions [S2, unofficial].
- **When not to use:** If computational budget is extremely tight and coarse weights are not available or inaccurate [G].

## Background
Precise Importance Sampling, also known as `sample_pdf_reformulation`, was introduced in "NeRF Revisited: Fixing Quadrature Instability in Volume Rendering" [S1]. The method reformulates the CDF inversion to handle boundary conditions and precision issues more robustly [S1]. It is widely used in modern NeRF implementations that employ hierarchical sampling [S2, unofficial].

## Sources
[S1] NeRF Revisited: Fixing Quadrature Instability in Volume Rendering, https://doi.org/10.52202/075280-1139, fetched 2026-10-26
[S2] yuxi1023/nerf-novel-view-synthesis, https://github.com/yuxi1023/nerf-novel-view-synthesis, fetched 2026-10-31 (unofficial)
