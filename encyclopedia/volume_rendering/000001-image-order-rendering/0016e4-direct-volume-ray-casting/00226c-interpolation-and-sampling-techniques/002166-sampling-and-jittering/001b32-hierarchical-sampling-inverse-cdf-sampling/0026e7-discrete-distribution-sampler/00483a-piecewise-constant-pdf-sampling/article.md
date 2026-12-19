# Piecewise-Constant PDF Sampling

Also called: Original Piecewise Constant Opacity Importance Sampling, invert_cdf sampling

## Overview
Piecewise-Constant PDF Sampling generates sample coordinates from a discrete probability distribution defined by bin endpoints and logits by inverting the cumulative distribution function (CDF) [S2, S3, unofficial]. It differs from sibling methods by explicitly constructing a step-wise CDF from softmax-normalized weights and using inverse interpolation to map uniform random variables to bin centers or intervals, ensuring samples respect the learned probability mass of each bin [S2, S3, unofficial]. It builds on [Discrete Distribution Sampler](3906-discrete-distribution-sampler.md) and sits alongside [Multinomial Sampling Fallback](16543-multinomial-sampling-fallback.md) and [PMF Sampling](16828-pmf-sampling.md) [G].

## How it works
**Inputs:**
*   `t`: Tensor of shape `[..., num_bins + 1]` containing sorted bin endpoint coordinates [S2, S3, unofficial].
*   `w_logits`: Tensor of shape `[..., num_bins]` containing raw logits for bin weights [S2, S3, unofficial].
*   `num_samples`: Integer specifying the number of samples to draw [S2, S3, unofficial].
*   `rng`: Optional random number generator. If `None`, deterministic sampling is used [S2, S3, unofficial].
*   `deterministic_center`: Boolean. If `True`, deterministic samples are centered within bins; otherwise, they span the full range [S2, S3, unofficial].
*   `single_jitter`: Boolean. If `True`, all samples along a ray share the same jitter offset; if `False`, each sample gets independent jitter [S2, S3, unofficial].
*   `eps`: Machine epsilon for the dtype of `t`, used to prevent division by zero and boundary issues (e.g., `torch.finfo(t.dtype).eps`) [S2, S3, unofficial].

**Outputs:**
*   `t_samples`: Tensor of shape `[..., num_samples]` containing the sampled coordinates [S2, S3, unofficial].

**Data Structures:**
*   **CDF (`cw`)**: Cumulative sum of softmax weights, excluding the last bin, clamped to a maximum of 1. Shape `[..., num_bins - 1]` [S2, S3, unofficial].
*   **Full CDF (`cw0`)**: Concatenation of `0`, `cw`, and `1` along the last axis. Shape `[..., num_bins + 1]` [S2, S3, unofficial].

**Steps:**

1.  **Compute Probabilities**: Calculate the probability density function (PDF) weights `w` by applying softmax to `w_logits` along the last axis:
    $$ w = \text{softmax}(w_{\text{logits}}, \text{dim}=-1) $$
    [S2, S3, unofficial]

2.  **Construct CDF**: Compute the cumulative distribution function `cw` by taking the cumulative sum of the weights excluding the last bin, and clamp the maximum value to 1:
    $$ cw = \text{clamp}_{\max}(1, \text{cumsum}(w[..., :-1], \text{dim}=-1)) $$
    [S2, S3, unofficial]

3.  **Construct Full CDF**: Concatenate a zero tensor, `cw`, and a one tensor along the last axis:
    $$ cw0 = \text{concat}([0, cw, 1], \text{dim}=-1) $$
    [S2, S3, unofficial]

4.  **Generate Uniform Samples (`u`)**:
    *   **Deterministic (`rng` is `None`)**:
        *   If `deterministic_center` is `True`: Generate `u` using `linspace` over `[pad, 1 - pad - eps]`, where `pad = 1 / (2 * num_samples)` [S2, S3, unofficial].
        *   Else: Generate `u` using `linspace` over `[0, 1 - eps]` [S2, S3, unofficial].
    *   **Stochastic (`rng` is not `None`)**:
        *   Calculate `u_max = eps + (1 - eps) / num_samples` [S2, S3, unofficial].
        *   Calculate `max_jitter = (1 - u_max) / (num_samples - 1) - eps` [S2, S3, unofficial].
        *   Determine jitter dimension `d`: `1` if `single_jitter` is `True`, else `num_samples` [S2, S3, unofficial].
        *   Generate base linspace `u_base = \text{linspace}(0, 1 - u_{\text{max}}, \text{num\_samples})` [S2, S3, unofficial].
        *   Generate random jitter `j = \text{rand}(t.\text{shape}[:-1] + (d,))` [S2, S3, unofficial].
        *   Compute final `u`:
            $$ u = u_{\text{base}} + j \times \text{max\_jitter} $$
            [S2, S3, unofficial]

5.  **Interpolate Samples**: Map the uniform samples `u` to the coordinate space `t` using the inverse CDF via sorted interpolation:
    $$ t_{\text{samples}} = \text{sorted\_interp}(u, cw0, t) $$
    [S2, S3, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def piecewise_constant_pdf_sampling(t, w_logits, num_samples, rng=None, 
                                    deterministic_center=True, single_jitter=False, 
                                    eps=None):
    """
    Samples points from a piecewise-constant PDF defined by bin endpoints t and logits w_logits.
    
    Args:
        t: [..., num_bins + 1], sorted bin endpoint coordinates.
        w_logits: [..., num_bins], logits for bin weights.
        num_samples: int, number of samples to draw.
        rng: Optional random number generator. If None, uses deterministic linspace.
        deterministic_center: bool, if True, centers samples in bins for deterministic case.
        single_jitter: bool, if True, uses same jitter for all samples along a ray.
        eps: float, machine epsilon. If None, inferred from t.dtype.
        
    Returns:
        t_samples: [..., num_samples], sampled coordinates.
    """
    if eps is None:
        eps = torch.finfo(t.dtype).eps
        
    # Step 1: Compute PDF weights
    w = torch.softmax(w_logits, dim=-1)
    
    # Step 2: Construct CDF (excluding last bin, clamped to 1)
    cw = torch.cumsum(w[..., :-1], dim=-1).clamp_max(1.0)
    
    # Step 3: Construct Full CDF
    shape = cw.shape
    cw0 = torch.cat([torch.zeros(shape, device=cw.device), cw, torch.ones(shape, device=cw.device)], dim=-1)
    
    # Step 4: Generate Uniform Samples u
    if rng is None:
        # Deterministic sampling
        if deterministic_center:
            pad = 1.0 / (2.0 * num_samples)
            u = torch.linspace(pad, 1.0 - pad - eps, num_samples)
        else:
            u = torch.linspace(0.0, 1.0 - eps, num_samples)
        u = u.expand(*t.shape[:-1], num_samples)
    else:
        # Stochastic sampling
        u_max = eps + (1.0 - eps) / num_samples
        max_jitter = (1.0 - u_max) / (num_samples - 1) - eps
        d = 1 if single_jitter else num_samples
        
        u_base = torch.linspace(0.0, 1.0 - u_max, num_samples)
        jitter_shape = list(t.shape[:-1]) + [d]
        j = torch.rand(jitter_shape, device=t.device)
        
        u = u_base.expand(*t.shape[:-1], num_samples) + j * max_jitter
        
    # Step 5: Interpolate using Inverse CDF
    # Find bin indices where u falls in cw0
    inds = torch.searchsorted(cw0, u, side='right')
    below = torch.max(torch.zeros_like(inds - 1), inds - 1)
    above = torch.min((cw0.shape[-1] - 1) * torch.ones_like(inds), inds)
    
    # Linear interpolation between t[below] and t[above]
    cw_below = torch.gather(cw0, -1, below)
    cw_above = torch.gather(cw0, -1, above)
    t_below = torch.gather(t, -1, below)
    t_above = torch.gather(t, -1, above)
    
    denom = cw_above - cw_below
    denom = torch.where(denom == 0, 1.0, denom)
    t_samples = t_below + (u - cw_below) / denom * (t_above - t_below)
    
    return t_samples
```

**Edge Cases and Pitfalls:**
*   **Zero Probability Bins**: If a bin has zero weight, its contribution to the CDF is zero [S2, S3, unofficial].
*   **Boundary Precision**: Using `eps` prevents division by zero and ensures samples stay within `[0, 1]` for the uniform distribution, avoiding out-of-bounds interpolation [S2, S3, unofficial].
*   **Jittering**: If `single_jitter` is `False`, each sample gets independent jitter; if `True`, jitter is shared across samples along a ray [S2, S3, unofficial].

## Subtopics

### Weighted Percentile
Computes weighted percentiles of a step function defined by endpoints `t` and weights `w` (which must sum to 1) [S3, unofficial]. It computes the CDF `cw` using `integrate_weights(w)` [S3, unofficial]. It defines an interpolation function `fn` that maps CDF values to `t` values for a given percentile `ps`: `fn = lambda cw_i, t_i: math.sorted_interp(torch.tensor(ps, device=t.device) / 100, cw_i, t_i)` [S3, unofficial]. It reshapes `cw` and `t` to 2D matrices for batched processing, applies `fn` to get weighted percentiles, and reshapes the result back to the original leading dimensions plus the percentile dimension [S3, unofficial].

### Precise Importance Sampling
An importance sampling method for volume rendering that uses a reformulated CDF inversion, serving as a direct replacement for the original `sample_pdf` function [S1]. It concatenates near and far planes to bins: `bins = torch.cat([near, bins, far], -1)` [S1]. It computes PDF from weights and CDF by cumulative sum: `pdf = weights; cdf = torch.cumsum(pdf, -1)` [S1]. It prepends zero to CDF and sets last element to 1.0: `cdf = torch.cat([torch.zeros_like(cdf[...,:1]), cdf], -1); cdf[:,-1] = 1.0` [S1]. It generates uniform samples `u` using `linspace` or random numbers [S1]. It inverts CDF using `searchsorted`: `inds = torch.searchsorted(cdf, u, right=True)` [S1]. It determines bin boundaries: `below = torch.max(torch.zeros_like(inds-1), inds-1); above = torch.min((cdf.shape[-1]-1) * torch.ones_like(inds), inds)` [S1]. Parameters: `zero_threshold` (1e-4) and `epsilon` (1e-3) [S1].

### Precision Importance Sampling (Piecewise Linear Opacity)
A method to sample points along a ray from the volume rendering distribution using inverse transform sampling, assuming opacity (τ) varies linearly between samples, allowing for a closed-form invertible CDF [S1]. It adds a small `epsilon` (ϵ = 10^-6) to model output to ensure positive opacity (τ > 0) [S1].

## Operating characteristics
*   **Time and Memory Complexity**: Not given in the sources. [G]
*   **Measured Performance**: Not given in the sources. [G]
*   **Strengths and Limitations**: Not given in the sources. [G]
*   **When to Use / Not to Use**: Not given in the sources. [G]

## Background
Piecewise-Constant PDF Sampling is used in the context of neural volume rendering and Gaussian Splatting, specifically in implementations like DOFGS (Differentiable Oriented Gaussian Splatting) and density-bounded ray weights [S1][S2, S3, unofficial]. It serves as a baseline for comparison in importance sampling for piecewise constant opacity approximation [S1].

## Sources
[S1] NeRF Revisited: Fixing Quadrature Instability in Volume Rendering, https://doi.org/10.52202/075280-1139, fetched 2026-10-26
[S2] AlexSheldrick/density_bounded_ray_weights, https://github.com/AlexSheldrick/density_bounded_ray_weights, fetched 2026-10-27 (unofficial)
[S3] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
