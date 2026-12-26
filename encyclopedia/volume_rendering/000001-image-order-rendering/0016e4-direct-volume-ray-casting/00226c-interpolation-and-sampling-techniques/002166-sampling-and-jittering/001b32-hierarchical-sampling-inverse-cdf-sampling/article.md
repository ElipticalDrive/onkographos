# Hierarchical Sampling (Inverse CDF Sampling)

Also called: Inverse CDF Sampling, Inverse CDF, Invers CDF

## Overview

Hierarchical sampling (Inverse CDF Sampling) is a technique in direct volume ray casting that refines coarse sample positions by generating fine-grained depth samples concentrated in regions of high density or opacity [S1][S2, S3, S19, unofficial]. It solves the problem of inefficient uniform sampling by using the probability distribution derived from coarse rendering weights to guide importance sampling, thereby placing more samples where the scene contributes most to the final image [S5, S6, S13, unofficial]. Unlike [Uniform Ray Sampling](1261-uniform-ray-sampling.md) which distributes samples evenly, or [Stochastic Jittering](924-stochastic-jittering.md) which adds noise to uniform grids, this method explicitly models the scene's density to adaptively refine the sampling distribution [S2, S19, unofficial]. It builds on [Sampling and Jittering](2516-sampling-and-jittering.md) by introducing a two-stage process: an initial coarse pass followed by an importance-sampled fine pass [S1][S18, unofficial].

## How it works

**Inputs and Outputs:**
*   **Inputs:**
    *   `bins`: A tensor of shape `(B, N_c + 1)` containing the sorted depth boundaries (bin edges) of the coarse samples, where $B$ is the batch size (number of rays) and $N_c$ is the number of coarse samples [S4, S9, S16, unofficial].
    *   `weights`: A tensor of shape `(B, N_c)` containing the unnormalized importance weights (typically derived from volume density or opacity) for each coarse bin [S2, S4, S9, S16, unofficial].
    *   `N_samples` (or `N_importance`): An integer specifying the number of fine samples to generate per ray [S7, S19, unofficial].
    *   `det`: A boolean flag. If `True`, uses deterministic stratified sampling (uniform linspace); if `False`, uses random uniform sampling [S2, S16, unofficial].
*   **Outputs:**
    *   `samples`: A tensor of shape `(B, N_samples)` containing the new fine-grained depth values sampled from the importance distribution [S9, S19, unofficial].

**Data Structures:**
*   **Bins:** 1D array/tensor of size $N_c + 1$ per ray, representing the interval $[z_{near}, z_{far}]$ divided into $N_c$ bins [S4, S9, S16, unofficial].
*   **Weights:** 1D array/tensor of size $N_c$ per ray [S2, S4, S9, S16, unofficial].
*   **CDF:** 1D array/tensor of size $N_c + 1$ per ray, constructed from the normalized weights [S6, S7, S11, S13, S15, S16, unofficial].

**Steps:**

1.  **Stabilize Weights:** Add a small epsilon ($\epsilon = 10^{-5}$) to all weights to prevent division by zero during normalization [S3, S4, S5, S10, S13, S19, S20, unofficial].
    $$ w'_i = w_i + \epsilon $$
2.  **Compute PDF:** Normalize the stabilized weights along the last axis to form a Probability Density Function (PDF) [S5, S10, S13, S14, S16, S17, unofficial].
    $$ \text{pdf}_i = \frac{w'_i}{\sum_{j=1}^{N_c} w'_j} $$
3.  **Compute CDF:** Compute the Cumulative Distribution Function (CDF) by taking the cumulative sum of the PDF along the last axis. Prepend a zero tensor to the CDF to align indices with bin boundaries (since the CDF value at index $i$ represents the cumulative probability up to the end of bin $i-1$, or effectively the start of bin $i$ in the context of interpolation bounds) [S6, S7, S10, S11, S13, S15, S16, unofficial].
    $$ \text{cdf}_0 = 0 $$
    $$ \text{cdf}_i = \text{cdf}_{i-1} + \text{pdf}_{i-1} \quad \text{for } i > 0 $$
    *Note: Some implementations compute `cdf = cumsum(pdf)` and then prepend zeros, resulting in a CDF of size $N_c + 1$ where `cdf[0]=0` and `cdf[-1]=1` [S6, S7, S12, S13, unofficial].*
4.  **Generate Query Values:** Generate $N_{samples}$ uniform random numbers $u$ in the interval $[0, 1]$ [S6, S10, S16, S20, unofficial].
    *   If `det` is `False`: $u \sim \mathcal{U}[0, 1]$ [S6, S16, S20, unofficial].
    *   If `det` is `True`: Use deterministic stratified sampling, e.g., $u_i = \frac{i + 0.5}{N_{samples}}$ or linearly spaced values from $0$ to $1$ [S12, S16, S20, unofficial].
5.  **Find Bin Indices:** Use binary search (`searchsorted`) to find the index $k$ in the CDF such that $\text{cdf}_{k-1} \le u < \text{cdf}_k$. Specifically, find the rightmost index where `cdf` is less than or equal to `u` (or use `right=True` in `searchsorted` to find the first index where `cdf > u`) [S6, S10, S11, S14, S20, unofficial].
    $$ \text{inds} = \text{searchsorted}(\text{cdf}, u, \text{side}=\text{'right'}) $$
6.  **Determine Bin Boundaries:** Identify the lower and upper CDF values and bin boundaries for interpolation [S6, S10, S19, S20, unofficial].
    *   Lower index: $\text{below} = \max(0, \text{inds} - 1)$ [S6, S12, S17, S19, S20, unofficial].
    *   Upper index: $\text{above} = \min(N_c, \text{inds})$ (clamped to the size of the CDF/bins array) [S6, S17, S19, S20, unofficial].
    *   Gather CDF values: $\text{cdf}_{\text{low}} = \text{cdf}[\text{below}]$, $\text{cdf}_{\text{high}} = \text{cdf}[\text{above}]$ [S6, S9, S19, S20, unofficial].
    *   Gather Bin boundaries: $\text{bin}_{\text{low}} = \text{bins}[\text{below}]$, $\text{bin}_{\text{high}} = \text{bins}[\text{above}]$ [S6, S19, S20, unofficial].
7.  **Inverse CDF Interpolation:** Compute the relative position $t$ within the bin and interpolate the sample depth [S2, S19, S20, unofficial].
    *   Compute denominator: $\text{denom} = \text{cdf}_{\text{high}} - \text{cdf}_{\text{low}}$ [S2, S12, S19, S20, unofficial].
    *   Handle zero-width bins: If $\text{denom} < \epsilon$, set $\text{denom} = 1$ (or $\epsilon$) to prevent division by zero [S19, S2, S20, unofficial].
    *   Compute interpolation factor: $t = \frac{u - \text{cdf}_{\text{low}}}{\text{denom}}$ [S2, S3, S19, S20, unofficial].
    *   Compute sample depth: $z_{\text{sample}} = \text{bin}_{\text{low}} + t \times (\text{bin}_{\text{high}} - \text{bin}_{\text{low}})$ [S19, S20, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def hierarchical_sampling_inverse_cdf(bins, weights, N_samples, det=False, eps=1e-5):
    """
    Samples N_samples points along a ray using inverse CDF sampling based on coarse weights.
    
    Args:
        bins: Tensor of shape (B, N_c + 1), sorted bin boundaries.
        weights: Tensor of shape (B, N_c), unnormalized importance weights.
        N_samples: int, number of fine samples to generate.
        det: bool, if True uses deterministic stratified sampling, else random.
        eps: float, epsilon for numerical stability.
        
    Returns:
        samples: Tensor of shape (B, N_samples), sampled depths.
    """
    # 1. Stabilize weights
    weights = weights + eps
    
    # 2. Compute PDF
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    
    # 3. Compute CDF and prepend zero
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)
    
    # 4. Generate query values u
    if det:
        u = torch.linspace(0.0, 1.0, steps=N_samples, device=bins.device)
        u = u.expand(list(bins.shape[:-1]) + [N_samples])
    else:
        u = torch.rand(list(bins.shape[:-1]) + [N_samples], device=bins.device)
        
    # 5. Find bin indices
    inds = torch.searchsorted(cdf, u, side='right')
    
    # 6. Determine bin boundaries
    below = torch.max(torch.zeros_like(inds - 1), inds - 1)
    above = torch.min((cdf.shape[-1] - 1) * torch.ones_like(inds), inds)
    inds_g = torch.stack([below, above], -1)
    
    # Gather CDF values
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(bins.shape[0], N_samples, cdf.shape[-1]), 2, inds_g)
    # Gather bin boundaries
    bins_g = torch.gather(bins.unsqueeze(1).expand(bins.shape[0], N_samples, bins.shape[-1]), 2, inds_g)
    
    # 7. Inverse CDF Interpolation
    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < eps, torch.ones_like(denom), denom)
    t = (u - cdf_g[..., 0]) / denom
    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])
    
    return samples
```

**Parameters with Typical Values:**
*   `N_samples` (fine): 16–128 per iteration, often 16 in iterative schemes [S1][S5, S19, unofficial].
*   `eps`: $10^{-5}$ [S3, S4, S5, S19, unofficial].
*   `perturb`: 1.0 for full jittering, 0.0 for deterministic [S2, S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Weights:** If all weights are zero, normalization fails. Adding epsilon prevents this [S2, S19, S20, unofficial].
*   **Zero-Width Bins:** If `cdf_high == cdf_low` (empty bin), interpolation denominator is zero. Clamping the denominator prevents NaNs [S2, S19, S20, unofficial].
*   **Boundary Conditions:** Indices must be clamped to ensure they do not exceed the bounds of the `bins` and `cdf` arrays [S6, S17, S19, unofficial].

## Subtopics

### [Inverse Opacity Calculation](1099-inverse-opacity-calculation.md)
Inverse Opacity Calculation is a method for generating importance samples along a ray in volume rendering by inverting the cumulative distribution function (CDF) of the rendering contribution, which is mathematically equivalent to the transmittance function. It solves the problem of efficiently placing sample points in regions of high density without redundant radiance queries, enabling differentiable end-to-end optimization of neural radiance fields. Unlike standard hierarchical sampling which samples from a piecewise constant probability density defined by coarse weights, this method uses inverse transform sampling on a piecewise approximated density field (constant or linear), allowing gradients to back-propagate through the sampling process to the density parameters.

### [Proposal Network Sampling](1589-proposal-network-sampling.md)
Proposal Network Sampling is a hierarchical sampling strategy that uses a lightweight neural network (the proposal network) to estimate the probability density function (PDF) of significant contributions along a camera ray, enabling adaptive refinement of sample locations. Unlike spatial skipping methods that discard empty space entirely, proposal networks concentrate samples on high-contribution areas (surfaces) while spreading them in empty or occluded regions, providing more accurate transmittance estimation. It builds on [Hierarchical Sampling (Inverse CDF Sampling)](973-hierarchical-sampling-inverse-cdf-sampling.md) by replacing static bin weights with learned, ray-dependent PDFs.

### [RangeFineSampler](3141-rangefinesampler.md)
RangeFineSampler is a hierarchical sampling technique for direct volume ray casting that refines coarse samples by generating a dense uniform grid around the coarse sample with the highest weight, supplemented by random samples across the full ray extent. It addresses missing high-frequency details between coarse samples by concentrating computational effort near the most significant signal while maintaining global coverage through random jittering. Unlike [Inverse Opacity Calculation](1099-inverse-opacity-calculation.md) which derives samples from opacity gradients, or [Proposal Network Sampling](1589-proposal-network-sampling.md) which uses learned neural networks to predict sample locations, RangeFineSampler relies on a deterministic geometric expansion around the peak weight index combined with stochastic uniform sampling.

### [Inverse Sampling for Fine Rays](3235-inverse-sampling-for-fine-rays.md)
Inverse Sampling for Fine Rays is a hierarchical sampling technique in volume rendering that generates fine-grained sample positions along a ray by leveraging the probability distribution derived from a prior coarse rendering pass. It concentrates samples in regions of high importance rather than using uniform spacing [G]. It differs from its parent, [Hierarchical Sampling (Inverse CDF Sampling)](973-hierarchical-sampling-inverse-cdf-sampling.md), by explicitly mapping discrete coarse weights to continuous fine depths via inverse CDF interpolation [G]. It differs from [Inverse Opacity Calculation](1099-inverse-opacity-calculation.md) by operating on pre-computed coarse weights rather than deriving probabilities from opacity accumulation during the fine pass [G].

### [Discrete Distribution Sampler](3906-discrete-distribution-sampler.md)
The Discrete Distribution Sampler selects indices from a finite set of weighted choices or a probability density function tensor using a uniform random number. It differs from continuous interpolation methods by operating directly on discrete probability mass functions, supporting both stochastic sampling and deterministic top-k selection.

### [Hierarchical 3D Sampling](8510-hierarchical-3d-sampling.md)
Hierarchical 3D Sampling generates a sequence of points within a unit cube such that any prefix $\{P_0, \dots, P_{n-1}\}$ maintains uniform density and a minimum inter-point distance. This property enables density control for volume rendering, serving as an alternative to opacity control or managing the level of detail (LOD) by selecting a subset of pre-computed points. The method provides hierarchical point sets where the priority of a point is defined by its serial number (index) in the generation sequence. Ordered dithering produces regular patterns, while Poisson-disk variants produce irregular patterns to mitigate aliasing.

### Interval-based Discrete Sampling
Camera view sampler operating within a pre-defined interval with discrete probability allocation [S21, unofficial]. Set the probability within a specific interval to $r$ (experimentally $r=0.65$ to prevent the back part from failing to converge to a normal shape) and the probability in the remaining intervals to $1-r$ [S21, unofficial].

## Operating characteristics

*   **Measured Performance:** In NeRF, using 64 coarse samples and 16 fine samples per iteration (5 iterations) results in 144 total samples, significantly improving quality over uniform sampling with similar computational cost [S1].
*   **Strengths:** Concentrates samples in high-density regions, reducing noise and improving reconstruction quality for surfaces [S1][S19, unofficial]. Differentiable, allowing gradients to flow through the sampling process [S1].
*   **Limitations:** Requires a prior coarse pass to compute weights [S1][S19, unofficial]. Performance depends on the quality of the coarse density estimation [S19, unofficial].
*   **When to Use:** When the scene has sparse or complex geometry where uniform sampling wastes samples in empty space [S1][S19, unofficial].
*   **When Not to Use:** When the scene is uniformly dense or when a single-pass rendering is required without iterative refinement [S1].

## Background

Hierarchical sampling was introduced in the original NeRF paper (Mildenhall et al., 2020) as an importance sampling technique to refine coarse samples with fine samples [S3, S18, unofficial]. It builds on the idea that volume density is not uniform along a ray, and thus, more samples should be placed where the density is high [S1][S19, unofficial]. The method has become a standard component in Neural Radiance Field (NeRF) variants and other neural volume rendering techniques [S1][S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15, S16, S17, S18, S19, S20, unofficial].

## Sources

[S1] NeuralUDF: Learning Unsigned Distance Fields for Multi-View Reconstruction of Surfaces with Arbitrary Topologies, https://doi.org/10.1109/cvpr52729.2023.01996, fetched 2026-10-26
[S2] GreatDrake/reparameterized-volume-sampling, https://github.com/GreatDrake/reparameterized-volume-sampling, fetched 2026-10-26 (unofficial)
[S3] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
[S4] google/nerfies, https://github.com/google/nerfies, fetched 2026-10-26 (unofficial)
[S5] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S6] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S7] albertgassol1/vf-nerf, https://github.com/albertgassol1/vf-nerf, fetched 2026-10-26 (unofficial)
[S8] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S9] AlexSheldrick/density_bounded_ray_weights, https://github.com/AlexSheldrick/density_bounded_ray_weights, fetched 2026-10-27 (unofficial)
[S10] dgsmith7/nerf-mlp, https://github.com/dgsmith7/nerf-mlp, fetched 2026-10-27 (unofficial)
[S11] YoujiaZhang/NeMF, https://github.com/YoujiaZhang/NeMF, fetched 2026-10-27 (unofficial)
[S12] megvii-research/cv-master-ex, https://github.com/megvii-research/cv-master-ex, fetched 2026-10-27 (unofficial)
[S13] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
[S14] InanXR/FLASH, https://github.com/InanXR/FLASH, fetched 2026-10-27 (unofficial)
[S15] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
[S16] GitHub - nitthilan/neural_sparse_voxel_field: Neural scene ..., https://github.com/nitthilan/neural_sparse_voxel_field, fetched 2026-10-28 (unofficial)
[S17] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S18] NeRF — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-NeRF_SOTA_Updated.html, fetched 2026-10-29 (unofficial)
[S19] NeRF: A Volume Rendering Perspective | Yue Yu - GitHub Pages, https://yconquesty.github.io/blog/ml/nerf/nerf_rendering.html, fetched 2026-10-29 (unofficial)
[S20] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S21] DITTO-NeRF: Diffusion-based Iterative Text To Omni-directional 3D Model, https://arxiv.org/abs/2304.02827v1, fetched 2026-10-26 (unofficial)
