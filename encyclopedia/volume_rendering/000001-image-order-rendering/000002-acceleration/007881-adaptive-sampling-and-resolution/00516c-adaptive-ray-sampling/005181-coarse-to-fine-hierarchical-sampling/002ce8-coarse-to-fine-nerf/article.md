# Coarse-to-Fine NeRF

Also called: Coarse-Fine NeRF, Hierarchical Rendering (Original NeRF), NeRF-H Sampling Comparison, Original NeRF-H sampling, Two-Stage NeRF

## Overview
Coarse-to-Fine NeRF is a hierarchical sampling strategy that improves the learning of high-frequency details in Neural Radiance Fields by decoupling the search for opaque regions from the detailed appearance modeling [S1, unofficial][S3, unofficial]. It solves the problem of inefficient uniform sampling, which wastes computation on empty space and misses fine structures, by first using a coarse network to uniformly sample and compute weights, then importance-sampling a fine network based on those weights [S3, unofficial]. Unlike siblings that adapt resolution spatially or focus on surface termination, this method clusters additional samples near opaque locations to help the NeRF model learn detail, building on the general [Coarse-to-Fine Hierarchical Sampling](14488-coarse-to-fine-hierarchical-sampling.md) framework [S1, unofficial].

## How it works
The method employs two separate Multi-Layer Perceptrons (MLPs), a coarse network and a fine network, which share the same architecture but have distinct parameters [S3, unofficial]. Both networks take positional encoding of 3D points and directional encoding of view vectors as input [S3, unofficial].

### Inputs and Outputs
**Inputs:**
*   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ for a batch of rays [S5].
*   Near and far clipping plane distances, $t_{near}$ and $t_{far}$ [S4, unofficial].
*   Hyperparameters: $N_c$ (coarse samples), $N_f$ (fine samples), `perturb` (boolean) [S4, unofficial]; `raw_noise_std` (float), `white_bkgd` (boolean) [S5].

**Outputs:**
*   Rendered RGB color $\mathbf{C}$ [S5].
*   Depth map $D$ [S5].
*   Accumulated alpha (opacity) map $A$ [S5].
*   Weights $W$ for each sample [S5].

### Data Structures
The implementation typically processes rays in batches [S5]. Key tensors include:
*   `rays_o`: Shape `(B, 3)`, ray origins.
*   `rays_d`: Shape `(B, 3)`, ray directions.
*   `z_vals`: Shape `(B, N)`, depth values along the ray.
*   `pts`: Shape `(B, N, 3)`, 3D coordinates of samples.
*   `raw`: Shape `(ray_count, sample_count, 4)`, raw network outputs (3 for RGB, 1 for density $\sigma$) [S5].
*   `weights`: Shape `(ray_count, sample_count)`, alpha compositing weights.

### Numbered Steps

1.  **Coarse Sampling:**
    Generate $N_c$ depth values $t_c$ uniformly spaced between $t_{near}$ and $t_{far}$ [S4, unofficial]. If `perturb` is True, add stratified noise to break symmetry and reduce aliasing [S4, unofficial][S5].
    $$ t_c^{(i)} = t_{near} + \frac{i}{N_c}(t_{far} - t_{near}) $$
    Convert to 3D points $\mathbf{p}_c = \mathbf{o} + t_c \mathbf{d}$ [S5].

2.  **Coarse Network Query:**
    Query the coarse MLP with $\mathbf{p}_c$ and view directions to obtain raw outputs $\mathbf{raw}_c$ of shape `(ray_count, sample_count, 4)` [S5]. The first 3 channels are RGB (sigmoided), the 4th is volume density $\sigma$ [S5].

3.  **Coarse Rendering (Alpha Compositing):**
    Compute distances between samples $\delta_i = z_{i+1} - z_i$ [S6, unofficial]. Append an infinite distance ($10^{10}$) to the last sample to ensure the transmittance at the far end is zero [S6, unofficial].
    $$ \delta_i := z_{i+1} - z_i $$
    $$ \delta_{last} := 10^{10} $$
    Calculate alpha for each sample using the volume density $\sigma$ and distance $\delta$:
    $$ \alpha = 1 - \exp(-\sigma \cdot \delta) $$
    Random noise $\mathcal{U}[0, 1]$ scaled by `raw_noise_std` is added to $\sigma$ before applying ReLU if `raw_noise_std` > 0 [S6, unofficial].
    Compute cumulative transmittance $T$:
    $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
    Compute weights $w_i$:
    $$ w_i = \alpha_i T_i $$
    Render coarse color via alpha compositing [S5].

4.  **Hierarchical (Fine) Sampling:**
    Use the coarse weights $w_c$ as a probability distribution to sample $N_f$ new depth values $t_f$ [S4, unofficial]. This is done via inverse transform sampling from the cumulative distribution function (CDF) of the coarse weights [S6, unofficial].
    *Note: The sampling operation is non-differentiable. The coarse weights and coarse samples must be detached from the computation graph before this step to prevent cyclic gradients [S4, unofficial][S5].*

5.  **Concatenation and Sorting:**
    Concatenate the coarse samples $t_c$ and the fine samples $t_f$, then sort them to produce $z_{vals_{fine}}$ [S4, unofficial][S6, unofficial]. The total number of samples per ray is $N_c + N_f$ [S4, unofficial].

6.  **Fine Network Query:**
    Convert $z_{vals_{fine}}$ to 3D points $\mathbf{p}_{fine}$ using ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [S6, unofficial]. Query the fine MLP with $\mathbf{p}_{fine}$ to obtain $\mathbf{raw}_{fine}$ [S6, unofficial].

7.  **Fine Rendering:**
    Apply the same alpha compositing logic (Step 3) to $\mathbf{raw}_{fine}$ to produce the final color, depth, and weights [S6, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def raw2outputs(raw, z_vals, rays_d, raw_noise_std=0.0, white_bkgd=False):
    """
    Converts raw network outputs to radiance and weights.
    raw: (ray_count, sample_count, 4) -> RGB (sigmoided) + sigma
    z_vals: (ray_count, sample_count)
    rays_d: (ray_count, 3)
    """
    # Calculate distances between samples
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    # Append infinite distance for the last segment
    dists = torch.cat([dists, torch.full_like(dists[..., :1], 1e10)], dim=-1)
    # Scale by ray direction norm (usually 1.0 for normalized rays)
    dists = dists * torch.norm(rays_d[..., None, :], dim=-1)
    
    # Extract RGB and Sigma
    rgb = torch.sigmoid(raw[..., :3])
    sigma = raw[..., 3]
    
    # Add noise to sigma if specified
    noise = 0.0
    if raw_noise_std > 0.0:
        noise = torch.randn_like(sigma) * raw_noise_std
        sigma = sigma + noise
        
    # Apply ReLU to sigma (implicit in NeRF implementation details)
    sigma = F.relu(sigma)
    
    # Compute alpha
    alpha = 1.0 - torch.exp(-sigma * dists)
    
    # Compute transmittance T
    # T_i = prod_{j<i} (1 - alpha_j)
    # Using cumprod on (1 - alpha)
    transmittance_prev = torch.cat([torch.ones_like(alpha[..., :1]), 
                                    1.0 - alpha + 1e-10], dim=-1)
    T = torch.cumprod(transmittance_prev, dim=-1)[:, :-1]
    
    # Compute weights
    weights = alpha * T
    
    # Render RGB
    rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
    
    # Render Depth
    depth_map = torch.sum(weights * z_vals, dim=-1)
    
    # Accumulated Alpha
    acc_map = torch.sum(weights, dim=-1)
    
    # Handle white background
    if white_bkgd:
        rgb_map = rgb_map + (1.0 - acc_map[..., None])
        
    return rgb_map, depth_map, acc_map, weights

def render_rays(rays_o, rays_d, coarse_net, fine_net, 
                near, far, n_coarse=64, n_fine=128, 
                perturb=True, raw_noise_std=0.0, white_bkgd=False):
    """
    Implements the Coarse-to-Fine NeRF rendering pipeline.
    """
    device = rays_o.device
    
    # 1. Coarse Sampling
    # Uniform stratified sampling
    t_vals = torch.linspace(near, far, n_coarse, device=device)
    t_vals = t_vals.expand(*rays_o.shape[:-1], n_coarse)
    
    if perturb:
        mid = (t_vals[..., :-1] + t_vals[..., 1:]) / 2.0
        upper = torch.cat([mid, t_vals[..., -1:]], dim=-1)
        lower = torch.cat([t_vals[..., :1], mid], dim=-1)
        t_vals = lower + (upper - lower) * torch.rand_like(t_vals)
        
    # Convert to 3D points
    pts_coarse = rays_o.unsqueeze(-2) + rays_d.unsqueeze(-2) * t_vals.unsqueeze(-1)
    dirs_coarse = rays_d.unsqueeze(-2).expand_as(pts_coarse)
    
    # 2. Coarse Network Query
    raw_coarse = coarse_net(pts_coarse, dirs_coarse)
    
    # 3. Coarse Rendering
    rgb_coarse, depth_coarse, acc_coarse, weights_coarse = raw2outputs(
        raw_coarse, t_vals, rays_d, raw_noise_std, white_bkgd
    )
    
    # 4. Hierarchical Sampling
    # Sample from coarse weights. Detach to break gradient flow.
    # Note: Inverse transform sampling from weights_coarse [S4, S6, unofficial]
    t_fine = sample_pdf(t_vals, weights_coarse.detach(), n_fine, perturb=perturb)
    
    # 5. Concatenate and Sort
    t_combined = torch.cat([t_vals, t_fine], dim=-1)
    t_combined, _ = torch.sort(t_combined, dim=-1)
    
    # 6. Fine Network Query
    pts_fine = rays_o.unsqueeze(-2) + rays_d.unsqueeze(-2) * t_combined.unsqueeze(-1)
    dirs_fine = rays_d.unsqueeze(-2).expand_as(pts_fine)
    
    raw_fine = fine_net(pts_fine, dirs_fine)
    
    # 7. Fine Rendering
    rgb_fine, depth_fine, acc_fine, weights_fine = raw2outputs(
        raw_fine, t_combined, rays_d, raw_noise_std, white_bkgd
    )
    
    return {
        'rgb_coarse': rgb_coarse,
        'depth_coarse': depth_coarse,
        'rgb_fine': rgb_fine,
        'depth_fine': depth_fine
    }

def sample_pdf(z_vals, weights, N_samples, perturb=True):
    """
    Inverse transform sampling from a discrete PDF defined by weights at z_vals [S4, S6, unofficial].
    """
    # Compute CDF
    # weights shape: (B, N_c)
    # z_vals shape: (B, N_c)
    
    # Add epsilon for stability
    weights = weights + 1e-5
    
    # Cumulative sum
    cdf = torch.cumsum(weights, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)
    
    # Normalize CDF to [0, 1]
    cdf = cdf / (cdf[..., -1:] + 1e-5)
    
    # Sample uniform random numbers
    u = torch.rand(*cdf.shape[:-1], N_samples, device=weights.device)
    
    # Inverse transform: find bin indices
    indices = torch.searchsorted(cdf[..., :-1], u, right=True)
    
    # Interpolate within bins
    z0 = z_vals[torch.arange(z_vals.shape[0]), indices]
    z1 = z_vals[torch.arange(z_vals.shape[0]), torch.clamp(indices + 1, max=z_vals.shape[1]-1)]
    
    # Linear interpolation
    cdf0 = cdf[torch.arange(cdf.shape[0]), indices]
    cdf1 = cdf[torch.arange(cdf.shape[0]), torch.clamp(indices + 1, max=cdf.shape[1]-1)]
    
    epsilon = 1e-5
    t = (u - cdf0) / (cdf1 - cdf0 + epsilon)
    t = torch.clamp(t, 0.0, 1.0)
    
    z_samples = z0 + t * (z1 - z0)
    
    if perturb:
        # Add small jitter
        mid = (z0 + z1) / 2.0
        upper = torch.cat([mid, z1[..., -1:]], dim=-1)
        lower = torch.cat([z0[..., :1], mid], dim=-1)
        z_samples = lower + (upper - lower) * torch.rand_like(z_samples)
        
    return z_samples
```

### Parameters
*   `n_coarse`: Number of samples in the coarse pass. Default: 64 [S4, unofficial].
*   `n_fine`: Number of samples in the fine pass. Default: 128 [S4, unofficial].
*   `perturb`: Boolean to enable stratified noise during coarse sampling. Default: True [S4, unofficial].
*   `raw_noise_std`: Standard deviation of noise added to density $\sigma$ before ReLU. Default: 0 [S5].
*   `white_bkgd`: Boolean to assume a white background for unaccounted transmittance. Default: False [S5].
*   `pos_levels`: Number of frequency octaves for positional encoding. Default: 10 [S3, unofficial].
*   `dir_levels`: Number of frequency octaves for directional encoding. Default: 4 [S3, unofficial].

### Edge Cases and Pitfalls
*   **Gradient Flow:** The hierarchical sampling step is non-differentiable [S4, unofficial]. Gradients must not flow back through the sampling of fine points to the coarse network's density predictions [S4, unofficial]. This is achieved by detaching the coarse weights and samples before passing them to the sampling function [S4, unofficial][S5]. Failure to detach creates a cyclic graph, causing backpropagation to fail [S5].
*   **Boundary Conditions:** An infinite distance ($10^{10}$) is appended to the last segment's $\delta$ to ensure the final transmittance is effectively zero, forcing the opacity of the last segment to 1 if the ray exits the volume [S5].
*   **Aliasing:** Without perturbation (`perturb=False`), uniform sampling can cause aliasing artifacts. Stratified sampling breaks this symmetry [S4, unofficial].

## Subtopics

### Single Multiscale MLP Architecture
A variant that uses a single MLP for both coarse and fine stages, enabled by Integrated Positional Encoding (IPE) which explicitly encodes scale into input features [S6, unofficial]. Unlike standard NeRF which requires two distinct MLPs because PE features only model one scale, this approach allows one MLP to learn a multiscale representation [S6, unofficial]. The optimization balances coarse and fine losses using a hyperparameter $\lambda$ (default 0.1) [S6, unofficial].

### Segmented Sampling
A strategy that selectively increases the sampling rate only within the bounding box of an object area [S7]. Standard uniform sampling results in sparse points on small objects relative to the scene, leading to missing areas in rendered images due to inaccurate PDF in the fine stage [S7]. Segmented sampling fixes this by boosting density locally without significantly increasing overall computational cost [S7].

### DONeRF PDF Sampling
A method where the output of a depth oracle network is treated as a piecewise-constant Probability Density Function (PDF) [S8]. Unlike NeRF, which builds a PDF from opacity outputs of a coarse shading network evaluated at multiple locations, DONeRF uses the output from a single oracle evaluation to sample along the inverse CDF, concentrating samples around high classification values [S8].

## Operating characteristics
*   **Complexity:** Time complexity is dominated by the MLP queries. Memory complexity is proportional to the number of samples and the batch size [G].
*   **Performance:** The original NeRF implementation uses $N_c=64$ and $N_f=128$, totaling 192 samples per ray [S4, unofficial].
*   **Strengths:** Significantly improves detail learning compared to uniform sampling by clustering samples in opaque regions [S1, unofficial]. It is computationally efficient because the coarse pass is cheap and guides the expensive fine pass [S2].
*   **Limitations:** Requires training two networks (or one network twice with different scales in variants). The hierarchical sampling step is non-differentiable, requiring careful graph management [S4, unofficial][S5].

## Background
Coarse-to-Fine NeRF, also known as Hierarchical Rendering, was introduced in the original NeRF paper by Mildenhall et al. in 2020 [S2][S3, unofficial]. It was designed to improve computational efficiency and rendering quality by using a two-network approach [S2]. The coarse network determines the opacity distribution, and the fine network uses this information to sample more densely in relevant areas [S1, unofficial]. In subsequent works, efforts to accelerate NeRF training and inference broadly fall into two categories: baked models that precompute MLP evaluations, and non-baked models that learn separate scene features [S2].

## Sources
[S1] Fourier Feature Networks and Neural Volume Rendering, https://github.com/matajoh/fourier_feature_nets, fetched 2026-10-26 (unofficial)
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S4] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S5] GRAM: Generative Radiance Manifolds for 3D-Aware Image Generation, https://doi.org/10.1109/cvpr52688.2022.01041, fetched 2026-10-27
[S6] NeRF: A Volume Rendering Perspective | Yue Yu - GitHub Pages, https://yconquesty.github.io/blog/ml/nerf/nerf_rendering.html, fetched 2026-10-29 (unofficial)
[S7] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
[S8] Relighting Scenes With Object Insertions in Neural Radiance Fields, https://doi.org/10.1109/TCSVT.2025.3535599, fetched 2026-10-29
