# NeRF Importance Sampling

Also called: Importance Sampling for NeRF, NeRF Integration, NeRF Sampling, Neural Radiance Field Rendering, Neural Volume Rendering Integration, Stratified Sampling with PDF Resampling

## Overview
NeRF Importance Sampling is a two-stage volume rendering strategy that refines the distribution of sample points along a ray by drawing additional samples from a probability distribution defined by the opacity weights of a coarse neural network pass [S1, unofficial]. It solves the inefficiency of uniform sampling by concentrating computational effort on regions with high expected density or opacity, thereby improving rendering quality with minimal overhead [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- Near and far clipping bounds, $z_{near}$ and $z_{far}$ [S1, unofficial].
- Coarse neural network model returning raw density $\sigma$ [S1, unofficial].
- Number of coarse samples $N_{samples}$ (default 64) [S1, unofficial].
- Number of importance samples $N_{importance}$ (default 0, disabling the fine stage) [S1, unofficial].
- Perturbation flag `perturb` [S1, unofficial].
- Noise standard deviation `noise_std` [S1, unofficial].
- Epsilon value `eps` for numerical stability (default $10^{-5}$) [S1, unofficial].

**Outputs:**
- Final depth values $z_{vals}$ sorted along the ray [S1, unofficial].
- 3D positions $\mathbf{x}$ corresponding to $z_{vals}$ [G].
- Rendered color, opacity, and depth via volumetric integration [Parent].

**Data Structures:**
- `z_vals`: Tensor of shape $(N_{rays}, N_{samples})$ storing depth values along rays [S1, unofficial].
- `z_vals_mid`: Tensor of shape $(N_{rays}, N_{samples}-1)$ storing midpoints between coarse samples [S1, unofficial].
- `weights`: Tensor of shape $(N_{rays}, N_{samples}-2)$ storing alpha compositing weights for sampling [S1, unofficial].
- `pdf`: Probability density function tensor computed from weights [S1, unofficial].
- `cdf`: Cumulative distribution function tensor computed from pdf [S1, unofficial].

**Steps:**

1. **Coarse Uniform Sampling:** Generate $N_{samples}$ depth values linearly spaced between $z_{near}$ and $z_{far}$ [S1, unofficial].
   $$ z_{steps} = \text{linspace}(0, 1, N_{samples}) $$
   $$ z_{vals} = z_{near} \cdot (1 - z_{steps}) + z_{far} \cdot z_{steps} $$
   [S1, unofficial]

2. **Perturbation:** If `perturb` is True, calculate midpoints $z_{vals\_mid} = 0.5 \cdot (z_{vals}[:, :-1] + z_{vals}[:, 1:])$ [S1, unofficial]. Define interval bounds as the midpoints, and add random noise scaled by `perturb` to each sample within its interval [S1, unofficial].

3. **Coarse Network Query:** Query the coarse model at positions $\mathbf{x} = \mathbf{o} + z_{vals} \cdot \mathbf{d}$ to obtain raw densities $\sigma$ [S1, unofficial].

4. **Alpha and Weight Calculation:** Compute deltas between samples, multiply by ray direction norm, add Gaussian noise scaled by `noise_std`, and compute $\alpha_i = 1 - \exp(-\Delta z_i \cdot \text{relu}(\sigma_i + \text{noise}))$ [S1, unofficial]. Compute transmittance using cumulative product of $1-\alpha$, then $\text{weights} = \alpha \cdot \text{cumprod}([1, 1-\alpha_1, 1-\alpha_2, \dots])[:-1]$ [S1, unofficial].

5. **Importance Sampling (Fine Stage):** If $N_{importance} > 0$, call `sample_pdf` using $z_{vals\_mid}$ and `weights[:, 1:-1]` to generate $z_{vals\_}$ [S1, unofficial]. Stop gradient on the sampled positions [S1, unofficial].

6. **Combine and Sort:** Concatenate coarse and fine depth values $\text{concat}(z_{vals}, z_{vals\_})$ and sort them to form the final $z_{vals}$ for the fine model inference [S1, unofficial].

7. **Fine Network Query:** Evaluate the fine network at the final sample points [S1, unofficial].

8. **Final Rendering:** Compute new deltas and midpoints for the combined sorted $z_{vals}$, compute final alphas and weights, and evaluate density (and optionally variance) at the final sample points [S1, unofficial]. Compute final volume integral: return $(\text{densities} \cdot \Delta z).\text{sum}(\text{dim}=1)$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def sample_pdf(bins, weights, N_importance, det=False, eps=1e-5):
    N_rays, N_samples_ = weights.shape
    weights = weights + eps
    pdf = weights / torch.sum(weights, -1, keepdim=True)
    cdf = torch.cumsum(pdf, -1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], -1)
    if det:
        u = torch.linspace(0, 1, N_importance, device=bins.device)
        u = u.expand(N_rays, N_importance)
    else:
        u = torch.rand(N_rays, N_importance, device=bins.device)
    inds = torch.searchsorted(cdf, u, side='right')
    below = torch.clamp_min(inds - 1, 0)
    above = torch.clamp_max(inds, N_samples_)
    inds_sampled = torch.stack([below, above], -1).view(N_rays, 2 * N_importance)
    cdf_g = torch.gather(cdf, 1, inds_sampled).view(N_rays, N_importance, 2)
    bins_g = torch.gather(bins, 1, inds_sampled).view(N_rays, N_importance, 2)
    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom[denom < eps] = 1
    samples = bins_g[..., 0] + (u - cdf_g[..., 0]) / denom * (bins_g[..., 1] - bins_g[..., 0])
    return samples

def render_nerf_importance_sampling(ray_o, ray_d, z_near, z_far, coarse_net, fine_net,
                                    N_samples=64, N_importance=0, perturb=True,
                                    noise_std=1e-4, eps=1e-5):
    # 1. Coarse Uniform Sampling
    z_steps = torch.linspace(0, 1, N_samples)
    z_vals = z_near * (1 - z_steps) + z_far * z_steps

    # 2. Perturbation
    if perturb:
        z_vals_mid = 0.5 * (z_vals[:, :-1] + z_vals[:, 1:])
        lower = z_vals_mid
        upper = z_vals_mid
        noise = torch.rand_like(z_vals)
        z_vals = z_vals + noise * (upper - lower)

    # 3. Coarse Network Query
    xyz_coarse = ray_o.unsqueeze(1) + z_vals.unsqueeze(2) * ray_d.unsqueeze(1)
    sigma_raw = coarse_net(xyz_coarse)

    # 4. Alpha and Weight Calculation
    deltas = z_vals[:, 1:] - z_vals[:, :-1]
    sigma_intervals = sigma_raw[:, :-1]
    sigma_noisy = torch.relu(sigma_intervals + torch.randn_like(sigma_intervals) * noise_std)
    alphas = 1 - torch.exp(-deltas * sigma_noisy)
    alpha_shifted = 1 - alphas
    alpha_shifted_padded = torch.cat([torch.ones_like(alpha_shifted[:, :1]), alpha_shifted], dim=-1)
    T = torch.cumprod(alpha_shifted_padded, -1)[:, :-1]
    weights = alphas * T

    # 5. Importance Sampling
    z_vals_sorted = z_vals
    if N_importance > 0:
        weights_sample = weights[:, 1:-1]
        z_vals_mid = 0.5 * (z_vals[:, :-1] + z_vals[:, 1:])
        z_samples = sample_pdf(z_vals_mid, weights_sample, N_importance, det=not perturb, eps=eps)
        z_samples = z_samples.detach()
        z_vals_combined = torch.cat([z_vals, z_samples], dim=-1)
        z_vals_sorted, _ = torch.sort(z_vals_combined, dim=-1)

    # 6. Fine Network Query
    xyz_fine = ray_o.unsqueeze(1) + z_vals_sorted.unsqueeze(2) * ray_d.unsqueeze(1)
    sigma_fine = fine_net(xyz_fine)

    # 7. Final Rendering
    deltas_fine = z_vals_sorted[:, 1:] - z_vals_sorted[:, :-1]
    sigma_fine_noisy = torch.relu(sigma_fine + torch.randn_like(sigma_fine) * noise_std)
    alphas_fine = 1 - torch.exp(-deltas_fine * sigma_fine_noisy)
    alpha_shifted_fine = 1 - alphas_fine
    alpha_shifted_fine_padded = torch.cat([torch.ones_like(alpha_shifted_fine[:, :1]), alpha_shifted_fine], dim=-1)
    T_fine = torch.cumprod(alpha_shifted_fine_padded, -1)[:, :-1]
    weights_fine = alphas_fine * T_fine
    return z_vals_sorted, weights_fine
```

**Parameters:**
- $N_{samples}$: Number of coarse samples per ray. Default: 64 [S1, unofficial].
- $N_{importance}$: Number of fine samples per ray. Default: 0 (disables fine stage) [S1, unofficial].
- `chunk`: Chunk size for batched inference to manage memory. Default: $1024 \times 32$ [S1, unofficial].
- `noise_std`: Standard deviation of Gaussian noise added to density. Default: Not given in the sources.
- `eps`: Epsilon for numerical stability in PDF/CDF calculation. Default: $10^{-5}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Division by Zero in PDF:** Weights can be zero. Add `eps` to weights before computing PDF [S1, unofficial].
- **Zero Denominator in Inverse CDF:** If `cdf_g[...,1] - cdf_g[...,0]` is less than `eps`, set it to 1 to avoid division by zero, as bins with zero weight are not sampled anyway [S1, unofficial].
- **Boundary Handling:** The first and last samples are excluded from importance sampling to avoid boundary artifacts [S1, unofficial].

## Subtopics

### [Hierarchical Sampling with Weight Modification](4795-hierarchical-sampling-with-weight-modification.md)
Refines the sampling distribution along rays by using alpha compositing weights from a coarse model to generate additional fine sample points, improving rendering quality with minimal overhead. It differs from standard NeRF importance sampling by applying a 2-tap max filter followed by a 2-tap blur filter (blurpool) and a bias term $\alpha$ to the coarse weights before inverse transform sampling, ensuring robust sampling in empty regions and a smoother weight envelope.

### [Importance Ray Sampling](16860-importance-ray-sampling.md)
Importance Ray Sampling is a technique used in neural volume rendering to refine the distribution of sample points along a ray. It uses initial density estimates (weights) to sample more densely from regions expected to have objects. The method partitions the ray into coarse bins, computes a probability mass function from the weights, samples bin indices, and interpolates within those bins.

## Operating characteristics
- **Time Complexity:** $O(N_{samples} + N_{importance})$ per ray for sampling and network queries [S1, unofficial]. The sorting step adds $O((N_{samples} + N_{importance}) \log (N_{samples} + N_{importance}))$ [S1, unofficial].
- **Memory Complexity:** $O(N_{rays} \cdot (N_{samples} + N_{importance}))$ to store depth values, weights, and intermediate tensors [S1, unofficial].
- **Measured Performance:** In the unofficial implementation [S1, unofficial], training on 8 GPUs finishes within 1 hour for synthetic datasets [S1, unofficial]. The speed is ~100x faster than the original NeRF repo on an RTX 2080 Ti, with reduced GPU memory usage (3.2 GB vs 8.5 GB) due to batched inference [S1, unofficial].
- **Strengths:** Improves rendering quality by focusing samples on opaque regions with minimal overhead compared to uniform sampling [S1, unofficial]. Simple to implement and integrate into existing NeRF pipelines [S1, unofficial].
- **Limitations:** Requires two network passes (coarse and fine) [S1, unofficial]. Performance gain depends on the scene's density distribution; uniform sampling may be sufficient for simple scenes [S1, unofficial].
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
NeRF Importance Sampling was introduced in the original NeRF paper (Mildenhall et al., 2020) [S1, unofficial]. It is a standard technique in neural volume rendering to address the inefficiency of uniform sampling [S1, unofficial].

## Sources
[S1] kwea123/nerf_pl, https://github.com/kwea123/nerf_pl, fetched 2026-10-26 (unofficial)
[S2] dgsmith7/nerf-mlp, https://github.com/dgsmith7/nerf-mlp, fetched 2026-10-27 (unofficial)
[S3] magis-slac/gradoptics, https://github.com/magis-slac/gradoptics, fetched 2026-10-27 (unofficial)
