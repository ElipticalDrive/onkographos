# Coarse-to-Fine NeRF

Also called: Coarse-Fine NeRF, Hierarchical Rendering (Original NeRF), Two-Stage NeRF

## Overview
Coarse-to-Fine NeRF is a hierarchical sampling strategy that improves the learning of high-frequency details in Neural Radiance Fields by decoupling the search for opaque regions from the detailed appearance modeling [S1, S3, unofficial]. Unlike uniform sampling, which wastes queries on empty space, this method uses a coarse network to identify where the scene is opaque and then clusters a second set of samples around those regions to train a fine network [S1, S4, unofficial]. It sets itself apart from its siblings by using a two-network architecture (coarse and fine) where the coarse network's output directly guides the spatial distribution of the fine network's samples, whereas alternatives like [TermiNeRF](8828-terminerf.md) or [Two-Stage Sampling with Occupancy Grid and Nonlinear Function](9146-two-stage-sampling-with-occupancy-grid-and-nonlinear-functio.md) may use different data structures or oracle networks for guidance [S2, S8].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origins $\mathbf{o} \in \mathbb{R}^3$, ray directions $\mathbf{d} \in \mathbb{R}^3$, near bound $t_n$, far bound $t_f$ [S5, unofficial].
*   **Outputs:** Rendered color $\mathbf{C}(\mathbf{r})$, depth map, and accumulated alpha [S4, S5, unofficial].

**Data Structures:**
*   **Coarse Network ($N_c$):** An MLP with parameters $\Theta_c$ [S3, unofficial]. Takes positional encoding of 3D points and view direction [S3, unofficial]. Outputs raw color $\mathbf{c} \in \mathbb{R}^3$ and volume density $\sigma \in \mathbb{R}$ [S5, unofficial].
*   **Fine Network ($N_f$):** An MLP with parameters $\Theta_f$ (separate from $\Theta_c$) [S3, unofficial]. Same architecture as $N_c$ [S3, unofficial].
*   **Sample Arrays:**
    *   $t_c$: Coarse depth samples, shape $(N, N_c)$ [S5, unofficial].
    *   $t_f$: Fine depth samples, shape $(N, N_f)$ [S5, unofficial].
    *   $t_{all}$: Concatenated and sorted samples, shape $(N, N_c + N_f)$ [S4, S5, unofficial].
    *   $\mathbf{pts}$: 3D points corresponding to $t_{all}$, shape $(N, N_c + N_f, 3)$ [S5, unofficial].

**Parameters:**
*   $N_c$: Number of coarse samples per ray. Default: 64 [S4, S5, unofficial].
*   $N_f$: Number of fine samples per ray. Default: 128 [S4, S5, unofficial].
*   `perturb`: Boolean flag to enable jittering of uniform samples during the coarse pass. Default: True [S4, S5, unofficial].
*   `raw_noise_std`: Standard deviation of uniform noise added to volume density before ReLU. Default: 0 [S5, unofficial].
*   `white_bkgd`: Boolean flag. If True, adds unaccounted transmittance to RGB assuming a white background. Default: False [S5, unofficial].
*   `pos_levels`: Number of frequency octaves for positional encoding. Default: 10 [S3, unofficial].
*   `dir_levels`: Number of frequency octaves for directional encoding. Default: 4 [S3, unofficial].

**Steps:**
1.  **Coarse Sampling:** Generate $N_c$ samples $t_c$ uniformly along the ray between $t_n$ and $t_f$. If `perturb` is True, add stratified jitter to break symmetry and reduce aliasing [S4, S5, unofficial]. Convert $t_c$ to 3D points $\mathbf{pts}_c = \mathbf{o} + t_c \cdot \mathbf{d}$ [S5, unofficial].
2.  **Coarse Query:** Query the coarse network $N_c(\mathbf{pts}_c, \mathbf{d})$ to get raw outputs $\mathbf{raw}_c \in \mathbb{R}^{N \times N_c \times 4}$ [S4, S5, unofficial]. The first 3 channels are RGB, the 4th is density $\sigma$ [S5, unofficial].
3.  **Coarse Rendering:** Compute alpha compositing weights $w_c$ from $\mathbf{raw}_c$ [S4, S5, unofficial]:
    *   Calculate segment distances $\delta_i = t_{i+1} - t_i$. Append $\infty$ to the last segment to force the final opacity to 1 [S5, unofficial].
    *   Apply ReLU to density: $\hat{\sigma} = \text{ReLU}(\sigma + \mathcal{N}(0, \text{raw\_noise\_std}))$ [S5, unofficial].
    *   Compute opacity: $\alpha = 1 - \exp(-\hat{\sigma} \cdot \delta)$ [S5, unofficial].
    *   Compute transmittance: $T_i = \exp(-\sum_{j=1}^{i-1} \hat{\sigma}_j \delta_j)$ [S5, unofficial].
    *   Compute weights: $w_i = \alpha_i T_i$ [S5, unofficial].
    *   Render coarse color: $\mathbf{rgb}_c = \sum w_i \mathbf{c}_i$ [S5, unofficial].
4.  **Hierarchical Sampling:** Use the coarse weights $w_c$ to define a probability distribution. Use `sample_pdf` to generate $N_f$ new points $t_{fine}$ based on the weights from the coarse pass [S5, unofficial]. The coarse samples $t_c$ and weights $w_c$ must be detached from the computation graph to prevent gradients from flowing back through the sampling step to the coarse network [S4, S5, unofficial].
5.  **Fine Sampling Preparation:** Concatenate coarse and fine samples: $t_{all} = \text{sort}([t_c, t_{fine}])$ [S4, S5, unofficial]. Convert $t_{all}$ to 3D points $\mathbf{pts}_{all}$ [S5, unofficial].
6.  **Fine Query:** Query the fine network $N_f(\mathbf{pts}_{all}, \mathbf{d})$ to get $\mathbf{raw}_f$ [S4, S5, unofficial].
7.  **Fine Rendering:** Compute weights $w_f$ and render fine color $\mathbf{rgb}_f$ using the same alpha compositing logic as Step 3 [S4, S5, unofficial].
8.  **Loss Computation:** Supervise both coarse and fine predictions against the target pixel color $\mathbf{C}^*$ [S4, unofficial]:
    $$ L = \|\mathbf{rgb}_c - \mathbf{C}^*\|^2 + \|\mathbf{rgb}_f - \mathbf{C}^*\|^2 $$
    Backpropagate to update $\Theta_c$ and $\Theta_f$ [S4, unofficial].

**Formulas:**
*   Segment distance: $\delta_i := z_{i+1} - z_i$ [S5, unofficial].
*   Opacity: $\alpha = 1 - \exp(-\sigma \cdot \delta)$ [S5, unofficial].
*   Transmittance: $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ [S5, unofficial].
*   Weight: $w_i = \alpha_i T_i$ [S5, unofficial].

**Edge Cases and Pitfalls:**
*   Gradients must not flow back through the hierarchical sampling step to the coarse model's density predictions, as sampling is non-differentiable [S4, unofficial]. The code uses `.detach()` on weights and $t_c$ before passing to hierarchical sampling [S4, S5, unofficial].
*   The compute graph must be a directed acyclic graph (DAG). The coarse-to-fine edge must be cut to prevent cyclic definitions which cause backpropagation to fail [S5, unofficial].
*   An infinite distance ($1e10$) is appended to the last segment to maintain tensor shape and force the opacity of the last segment to 1 [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def raw2outputs(raw, z_vals, rays_d, raw_noise_std=0, white_bkgd=False):
    """
    Converts raw network outputs to radiance and weights.
    raw: (ray #, sample #, 4) -> RGB (sigmoided) and sigma
    z_vals: (ray #, sample #)
    rays_d: (ray #, 3)
    """
    # Calculate distances between samples
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    # Append infinite distance for the last segment to ensure full opacity
    dists = torch.cat([dists, torch.Tensor([1e10]).expand(dists[..., :1].shape).to(z_vals.device)], -1)
    # Scale by ray direction norm
    dists = dists * torch.norm(rays_d[..., None, :], dim=-1)
    
    # Extract RGB and Sigma
    rgb = torch.sigmoid(raw[..., :3])
    sigma_raw = raw[..., 3]
    
    # Add noise to sigma if specified
    noise = 0.
    if raw_noise_std > 0.:
        noise = torch.randn(sigma_raw.shape) * raw_noise_std
        
    # Apply ReLU and compute alpha
    sigma = F.relu(sigma_raw + noise)
    alpha = 1. - torch.exp(-sigma * dists)
    
    # Compute transmittance T_i = exp(-sum_{j=1}^{i-1} sigma_j * dist_j)
    # cumprod of (1 - alpha)
    transmittance = torch.cumprod(torch.cat([torch.ones((alpha.shape[0], 1), device=alpha.device),
                                            1. - alpha + 1e-10], -1), -1)[:, :-1]
    
    # Compute weights
    weights = alpha * transmittance
    
    # Render RGB
    rgb_map = torch.sum(weights[..., None] * rgb, -2)
    
    # Render Depth
    depth_map = torch.sum(weights * z_vals, -1)
    
    # Accumulated Alpha
    acc_map = torch.sum(weights, -1)
    
    # White background assumption
    if white_bkgd:
        rgb_map = rgb_map + (1. - acc_map[..., None])
        
    return rgb_map, depth_map, acc_map, weights

def sample_pdf(bins, weights, N_samples, detach=False):
    """
    Hierarchical sampling: sample N_samples from the distribution defined by weights on bins.
    bins: (ray #, N_coarse)
    weights: (ray #, N_coarse)
    """
    if detach:
        weights = weights.detach()
        bins = bins.detach()
        
    # Add small epsilon to weights to avoid division by zero
    weights = weights + 1e-5
    
    # Compute PDF (normalize weights along the sample dimension)
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    
    # Compute CDF
    cdf = torch.cumsum(pdf, dim=-1)
    
    # Ensure CDF ends at 1
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)
    cdf = cdf[..., 1:] # Remove the leading zeros
    
    # Sample uniform values
    u = torch.rand(list(weights.shape[:-1]) + [N_samples], device=weights.device)
    
    # Inverse transform sampling
    # Find which bin each u falls into
    indices = torch.searchsorted(cdf, u, right=True)
    
    # Clip indices to valid range
    indices = torch.clamp(indices, 0, weights.shape[-1] - 1)
    
    # Interpolate within bins
    # Get lower and upper bin edges
    bin_lower = bins[torch.arange(weights.shape[0]), indices]
    bin_upper = bins[torch.arange(weights.shape[0]), torch.clamp(indices + 1, max=weights.shape[-1]-1)]
    
    # Return midpoints of the selected bins
    samples = (bin_lower + bin_upper) / 2.0
    
    return samples

def render_rays(rays_o, rays_d, near, far, n_coarse, n_fine, 
                network_coarse, network_fine, 
                pos_enc, dir_enc, perturb=True, raw_noise_std=0, white_bkgd=False):
    """
    Coarse-to-Fine NeRF rendering.
    """
    device = rays_o.device
    
    # 1. Coarse Sampling
    # Uniform stratified sampling
    t_vals = torch.linspace(near, far, n_coarse, device=device)
    t_vals = t_vals.expand(rays_o.shape[0], n_coarse)
    
    if perturb:
        mid = (t_vals[..., :-1] + t_vals[..., 1:]) / 2
        upper = torch.cat([mid, t_vals[..., -1:]], dim=-1)
        lower = torch.cat([t_vals[..., :1], mid], dim=-1)
        t_vals = lower + (upper - lower) * torch.rand_like(t_vals)
        
    # Convert to 3D points
    pts_coarse = rays_o.unsqueeze(-2) + rays_d.unsqueeze(-2) * t_vals.unsqueeze(-1)
    dirs_coarse = rays_d.unsqueeze(-2).expand_as(pts_coarse)
    
    # 2. Coarse Query
    # Encode positions and directions
    pos_enc_coarse = pos_enc(pts_coarse)
    dir_enc_coarse = dir_enc(dirs_coarse)
    raw_coarse = network_coarse(torch.cat([pos_enc_coarse, dir_enc_coarse], dim=-1))
    
    # 3. Coarse Rendering
    rgb_coarse, _, _, weights_coarse = raw2outputs(raw_coarse, t_vals, rays_d, raw_noise_std, white_bkgd)
    
    # 4. Hierarchical Sampling
    # Detach to break gradient flow through sampling
    weights_coarse_detached = weights_coarse.detach()
    t_vals_detached = t_vals.detach()
    
    # Sample fine points based on coarse weights
    t_fine = sample_pdf(t_vals_detached, weights_coarse_detached, n_fine, detach=True)
    
    # 5. Fine Sampling Preparation
    # Concatenate and sort
    t_all = torch.cat([t_vals, t_fine], dim=-1)
    t_all, _ = torch.sort(t_all, dim=-1)
    
    pts_fine = rays_o.unsqueeze(-2) + rays_d.unsqueeze(-2) * t_all.unsqueeze(-1)
    dirs_fine = rays_d.unsqueeze(-2).expand_as(pts_fine)
    
    # 6. Fine Query
    pos_enc_fine = pos_enc(pts_fine)
    dir_enc_fine = dir_enc(dirs_fine)
    raw_fine = network_fine(torch.cat([pos_enc_fine, dir_enc_fine], dim=-1))
    
    # 7. Fine Rendering
    rgb_fine, depth_fine, acc_fine, _ = raw2outputs(raw_fine, t_all, rays_d, raw_noise_std, white_bkgd)
    
    return {
        'rgb_coarse': rgb_coarse,
        'rgb_fine': rgb_fine,
        'depth_fine': depth_fine,
        'acc_fine': acc_fine
    }
```

## Subtopics

### Single Multiscale MLP Architecture
A variant that uses a single MLP with parameters $\Theta$ for both coarse and fine stages, enabled by Integrated Positional Encoding (IPE) which explicitly encodes scale into input features [S6]. Unlike the standard two-MLP approach, this allows one network to learn a multiscale representation, cutting model size in half and simplifying the algorithm [S6]. The optimization balances coarse and fine losses with a hyperparameter $\lambda$ (default 0.1) [S6].

### Segmented Sampling
A strategy that selectively increases the sampling rate only within the bounding box of an object area to ensure detailed sampling without significantly increasing overall computational cost [S7]. It addresses the pitfall of standard uniform sampling where small objects may have sparse points, leading to missing areas in rendered images due to inaccurate PDF in the fine stage [S7].

### DONeRF PDF Sampling
A method used in DONeRF to translate depth oracle classification outputs into sample locations [S8]. It treats the classified depth output vector as a piecewise-constant Probability Density Function (PDF) and samples from its Cumulative Distribution Function (CDF) [S8]. Unlike standard NeRF which builds a PDF from opacity outputs of a coarse shading network evaluated at multiple locations, DONeRF uses the output from a single oracle network evaluation [S8].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Performance:** Significantly improves detail reconstruction compared to uniform sampling with the same total number of samples [S1, unofficial]. It allows the fine network to focus on high-density regions, reducing the number of samples needed to achieve high fidelity [S4, unofficial].
*   **Strengths:** Efficiently allocates computational budget to opaque regions; reduces aliasing and missing details in complex scenes [S1, S4, unofficial].
*   **Limitations:** Requires two network passes (or one pass with two sets of parameters); the coarse network must be trained well enough to provide useful guidance; non-differentiable sampling requires careful gradient handling [S4, S5, unofficial].
*   **When to use:** When high-frequency details are important and uniform sampling is too sparse or inefficient. [G]
*   **When not to use:** When computational resources are extremely limited and even two passes are too costly, or when the scene is very simple and uniform sampling suffices. [G]

## Background
Coarse-to-Fine NeRF, also known as Hierarchical Rendering, was introduced in the original NeRF paper by Mildenhall et al. [S2][S4, unofficial]. It was designed to improve computational efficiency and detail learning by using a coarse network to guide the sampling of a fine network [S2]. The method has become a standard component in many NeRF variants and subsequent works [S2].

## Sources
[S1] Fourier Feature Networks and Neural Volume Rendering, https://github.com/matajoh/fourier_feature_nets, fetched 2026-10-26 (unofficial)
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S4] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S5] NeRF: A Volume Rendering Perspective | Yue Yu - GitHub Pages, https://yconquesty.github.io/blog/ml/nerf/nerf_rendering.html, fetched 2026-10-29 (unofficial)
[S6] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
[S7] Relighting Scenes With Object Insertions in Neural Radiance Fields, https://doi.org/10.1109/TCSVT.2025.3535599, fetched 2026-10-29
[S8] DONeRF: Towards Real‐Time Rendering of Compact Neural Radiance Fields using Depth Oracle Networks, https://doi.org/10.1111/cgf.14340, fetched 2026-10-26
