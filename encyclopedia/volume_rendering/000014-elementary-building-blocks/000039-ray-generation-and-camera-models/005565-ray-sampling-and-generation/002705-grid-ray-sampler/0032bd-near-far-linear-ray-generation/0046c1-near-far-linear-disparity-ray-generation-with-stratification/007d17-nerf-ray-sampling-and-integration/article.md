# NeRF Ray Sampling and Integration

Also called: Coarse/Fine Volume Rendering, Stratified Sampling with Importance Resampling

## Overview
NeRF Ray Sampling and Integration is a two-stage volume rendering method that combines stratified depth sampling with importance resampling to reconstruct continuous radiance fields from sparse 2D images [S1, unofficial]. It differs from single-pass stratified sampling by introducing a coarse network pass to estimate density weights, which then guide a fine network pass to sample more densely in regions of high opacity, thereby reducing aliasing and improving detail [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   `ray_batch`: Tensor of shape `[N_rays, 8]` or `[N_rays, 11]` [S1, unofficial].
    *   Columns 0-2: Ray origins `rays_o` (x, y, z) [S1, unofficial].
    *   Columns 3-5: Ray directions `rays_d` (x, y, z) [S1, unofficial].
    *   Columns 6-7: Near and far bounds `near`, `far` [S1, unofficial].
    *   Columns 8-10 (optional): View directions `viewdirs` [S1, unofficial].
*   `network_query_fn`: Function querying the neural network(s) given points and view directions [S1, unofficial].
*   `N_samples`: Number of coarse samples per ray. Default: 64 [S1, unofficial].
*   `N_importance`: Number of additional fine samples per ray. Default: 0 [S1, unofficial].
*   `perturb`: Jitter magnitude. 0.0 for no jitter, 1.0 for full jitter. Default: 1.0 [S1, unofficial].
*   `raw_noise_std`: Standard deviation of noise added to sigma output. Default: 0.0 [S1, unofficial].
*   `lindisp`: Boolean. If true, sample linearly in disparity rather than depth. Default: False [S1, unofficial].
*   `white_bkgd`: Boolean. If true, composite RGB against white background. Default: False [S1, unofficial].

**Outputs:**
*   `rgb_map`: Rendered RGB image [S1, unofficial].
*   `disp_map`: Disparity map [S1, unofficial].
*   `acc_map`: Accumulated alpha (opacity) map [S1, unofficial].
*   `weights`: Per-sample weights used for compositing [S1, unofficial].
*   `depth_map`: Expected depth [S1, unofficial].
*   (If `N_importance > 0`): `rgb0`, `disp0`, `acc0` (coarse outputs), and `z_std` (standard deviation of fine samples) [S1, unofficial].

### Data Structures
The method operates on tensors where the first dimension is `N_rays` [S1, unofficial].
*   `z_vals`: Depth values along the ray, shape `[N_rays, N_samples]` or `[N_rays, N_samples + N_importance]` [S1, unofficial].
*   `pts`: 3D points corresponding to `z_vals`, shape `[N_rays, N_samples, 3]` [S1, unofficial].
*   `raw`: Raw network output, shape `[N_rays, N_samples, 4]` (RGB + sigma) [S1, unofficial].
*   `weights`: Alpha weights, shape `[N_rays, N_samples]` [S1, unofficial].

### Step-by-Step Method

1.  **Ray Parameter Initialization**: Extract `rays_o`, `rays_d`, `near`, `far`, and `viewdirs` from `ray_batch` [S1, unofficial].
2.  **Coarse Depth Sampling**:
    *   Generate $N_{samples}$ values $t_{vals}$ linearly spaced between 0 and 1 [S1, unofficial].
    *   If `lindisp` is false, compute depths:
        $$z_{vals} = near \times (1 - t_{vals}) + far \times t_{vals}$$
    *   If `lindisp` is true, compute depths using disparity:
        $$z_{vals} = \frac{1}{\frac{1}{near}(1 - t_{vals}) + \frac{1}{far}t_{vals}}$$
    *   [S1, unofficial]
3.  **Stratified Jitter (Optional)**:
    *   If `perturb > 0`:
        *   Compute midpoints: $mids = 0.5 \times (z_{vals}[:, 1:] + z_{vals}[:, :-1])$ [S1, unofficial].
        *   Define bounds: $lower = [z_{vals}[:, 0], mids]$, $upper = [mids, z_{vals}[:, -1]]$ [S1, unofficial].
        *   Generate random $t_{rand} \sim U[0,1]$ of shape `[N_rays, N_samples]` [S1, unofficial].
        *   Update $z_{vals} = lower + (upper - lower) \times t_{rand}$ [S1, unofficial].
    *   [S1, unofficial]
4.  **Coarse Network Query**:
    *   Compute 3D points: $pts = rays_o + rays_d \times z_{vals}$ [S1, unofficial].
    *   Query network: $raw = network\_query\_fn(pts, viewdirs)$ [S1, unofficial].
    *   Decode raw outputs to get RGB, sigma, and weights using `raw2outputs` [S1, unofficial].
5.  **Fine Sampling (If `N_importance > 0`)**:
    *   Save coarse outputs (`rgb0`, `disp0`, `acc0`) [S1, unofficial].
    *   Compute midpoints of coarse intervals: $z_{vals\_mid} = 0.5 \times (z_{vals}[:, 1:] + z_{vals}[:, :-1])$ [S1, unofficial].
    *   Extract weights for intervals: $weights_{intervals} = weights[:, 1:-1]$ [S1, unofficial].
    *   Perform importance resampling: $z_{samples} = sample\_pdf(z_{vals\_mid}, weights_{intervals}, N_{importance}, det=(perturb==0))$ [S1, unofficial].
    *   [S1, unofficial]
6.  **Fine Network Query**:
    *   Concatenate coarse and fine depths: $z_{vals\_final} = \text{sort}([z_{vals}, z_{samples}], \text{dim}=-1)$ [S1, unofficial].
    *   Recompute 3D points: $pts_{final} = rays_o + rays_d \times z_{vals\_final}$ [S1, unofficial].
    *   Query network (using `network_fine` if provided, otherwise `network_query_fn`): $raw_{final} = network\_query\_fn(pts_{final}, viewdirs)$ [S1, unofficial].
    *   Decode final outputs to get `rgb_map`, `disp_map`, `acc_map`, `weights`, `depth_map` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def raw2outputs(raw, z_vals, rays_d, raw_noise_std=0.0, white_bkgd=False):
    """Decodes raw network output to RGB, depth, and weights."""
    rgb = raw[..., :3]
    sigma = raw[..., 3:]
    
    noise = torch.randn_like(sigma) * raw_noise_std
    sigma = sigma + noise
    
    deltas = z_vals[..., 1:] - z_vals[..., :-1]
    delta_inf = 1e10
    deltas = torch.cat([deltas, delta_inf * torch.ones_like(deltas[..., :1])], dim=-1)
    
    alpha = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=-1)
    weights = alpha * T[..., :-1]
    
    rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
    depth_map = torch.sum(weights * z_vals, dim=-1)
    acc_map = torch.sum(weights, dim=-1)
    
    return rgb_map, depth_map, acc_map, weights

def sample_pdf(bins, weights, N_importance, det=False):
    """Importance resampling."""
    weights = weights + 1e-5
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)
    
    if det:
        u = torch.linspace(0.0, 1.0, N_importance).unsqueeze(0).expand(cdf.shape[0], -1)
    else:
        u = torch.rand(cdf.shape[0], N_importance)
        
    u = u.contiguous()
    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.max(torch.zeros_like(inds - 1), inds - 1)
    above = torch.min((cdf.shape[1] - 1) * torch.ones_like(inds), inds)
    inds_g = torch.stack([below, above], -1)
    
    matched_shape = [inds_g.shape[0], inds_g.shape[1], cdf.shape[1]]
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(matched_shape), 2, inds_g)
    bins_g = torch.gather(bins.unsqueeze(1).expand(matched_shape), 2, inds_g)
    
    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_g[..., 0]) / denom
    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])
    
    return samples

def nerf_ray_sampling_and_integration(rays_o, rays_d, near, far, network_query_fn, 
                                      N_samples=64, N_importance=0, perturb=1.0, 
                                      lindisp=False, raw_noise_std=0.0, white_bkgd=False):
    N_rays = rays_o.shape[0]
    
    t_vals = torch.linspace(0., 1., N_samples)
    if not lindisp:
        z_vals = near * (1. - t_vals) + far * t_vals
    else:
        z_vals = 1. / (1. / near * (1. - t_vals) + 1. / far * t_vals)
        
    if perturb > 0.:
        mids = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
        upper = torch.cat([mids, z_vals[..., -1:]], -1)
        lower = torch.cat([z_vals[..., :1], mids], -1)
        t_rand = torch.rand(z_vals.shape)
        z_vals = lower + (upper - lower) * t_rand
        
    pts = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals.unsqueeze(2)
    raw = network_query_fn(pts)
    
    rgb0, disp0, acc0, weights0 = raw2outputs(raw, z_vals, rays_d, raw_noise_std, white_bkgd)
    
    if N_importance > 0:
        z_vals_mid = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
        z_samples = sample_pdf(z_vals_mid, weights0[..., 1:-1].detach(), N_importance, det=(perturb==0))
        
        z_vals = torch.sort(torch.cat([z_vals, z_samples], -1), -1)[0]
        
        pts = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals.unsqueeze(2)
        raw = network_query_fn(pts)
        
    rgb, disp, acc, weights = raw2outputs(raw, z_vals, rays_d, raw_noise_std, white_bkgd)
    
    return {
        'rgb_map': rgb,
        'disp_map': disp,
        'acc_map': acc,
        'weights': weights,
        'z_vals': z_vals,
        'rgb0': rgb0 if N_importance > 0 else None,
        'disp0': disp0 if N_importance > 0 else None,
        'acc0': acc0 if N_importance > 0 else None
    }
```

### Edge Cases and Pitfalls
*   **Numerical Errors**: Check for NaN or Inf in all output tensors. If found, halt or log warning [S1, unofficial].
*   **Near/Far Bounds**: Incorrect bounds lead to sampling outside the scene or missing geometry. For LLFF datasets, bounding box depth bounds (`bds`) are scaled by 0.9 and 1.0 for near/far if NDC is off, or 0 and 1 if NDC is on [S1, unofficial]. For Blender datasets, fixed near=2.0, far=6.0 are used [S1, unofficial].
*   **NDC Rays**: For forward-facing scenes, rays are projected to Normalized Device Coordinates (NDC) to handle infinite depth, requiring specific origin and direction transformations [S1, unofficial].
*   **View Directions**: If `viewdirs` are not provided in `ray_batch`, they must be computed from `rays_o`, `rays_d`, and camera parameters [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
*   **Time**: $O(N_{rays} \times (N_{samples} + N_{importance}))$ network queries. The fine sampling step adds overhead but improves quality [S1, unofficial].
*   **Memory**: $O(N_{rays} \times (N_{samples} + N_{importance}))$ for storing points, raw outputs, and weights [S1, unofficial].

### Measured Performance
*   **Hardware**: Typically run on GPUs. Batch size `N_rand` (default 4096) and chunk size `chunk` (default 32768) control memory usage during training and inference [S1, unofficial].
*   **Resolution**: Performance scales with image resolution. Higher resolutions require more rays and thus more memory/time [S1, unofficial].
*   **Scaling**: The method scales linearly with the number of rays and samples. Importance sampling reduces the number of samples needed for high-quality results compared to uniform sampling [S1, unofficial].

### Strengths and Limitations
*   **Strengths**: High-quality novel view synthesis, handles complex lighting and geometry, robust to sparse input views [S1, unofficial].
*   **Limitations**: Computationally expensive, requires careful tuning of hyperparameters (e.g., `perturb`, `N_importance`), sensitive to near/far bounds [S1, unofficial].

### When to Use
*   Use for high-quality novel view synthesis from sparse views [S1, unofficial].
*   Use when computational resources are available for training and inference [S1, unofficial].
*   Do not use for real-time applications or resource-constrained environments [S1, unofficial].

## Background

### Origin
The method is used in training pipelines for synthetic datasets (Blender, LLFF, DeepVoxels, LINEMOD) [S1, unofficial].

### History and Development
The method has been widely adopted and extended in computer vision and graphics research [S1, unofficial].

### Usage
NeRF is used for novel view synthesis, 3D reconstruction, and scene representation [S1, unofficial].

## Sources

[S1] yuxi1023/nerf-novel-view-synthesis, https://github.com/yuxi1023/nerf-novel-view-synthesis, fetched 2026-10-31 (unofficial)
