# NeRFAll


## Overview
NeRFAll is a PyTorch module implementing a neural radiance field rendering pipeline that supports standard NeRF and 'c2f' (coarse-to-fine) modes, with optional kernel-based rendering via a separate `kernelsnet` [S1, unofficial]. It manages coarse and fine MLP networks for volumetric rendering, performing importance sampling to refine depth estimates and aggregating results using either naive ray marching or kernel-weighted aggregation [S1, unofficial]. It distinguishes itself from standard NeRF by integrating a kernel network that can modify ray sampling and weight aggregation, and by supporting specific architectural variants like `NeRFSmall_ray` and `NeRFSmall_voxel` [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `ray_batch` tensor of shape `[batch_size, ...]` containing ray origins (`rays_o`), directions (`rays_d`), viewing directions (`viewdirs`), and near/far bounds [S1, unofficial]. Additional arguments include `N_samples` (coarse samples), `N_importance` (fine samples), `perturb` (noise level), `lindisp` (inverse depth flag), and `raw_noise_std` [S1, unofficial].
*   **Output:** Dictionary containing `rgb_map`, `depth_map`, `acc_map` [S1, unofficial]. If `N_importance > 0`, also includes `rgb0`, `depth0`, `acc0` (coarse results), and `z_std` [S1, unofficial].

**Data Structures:**
*   **Networks:**
    *   `mlp_coarse`: Initialized as `NeRFSmall_ray` (in 'c2f' mode) or `NeRF` (in 'nerf' mode) [S1, unofficial].
    *   `mlp_fine`: Initialized as `NeRFSmall_voxel` (in 'c2f' mode) or `NeRF` (in 'nerf' mode) [S1, unofficial].
    *   `kernelsnet`: Optional network for kernel-based rendering [S1, unofficial].
*   **Activation Functions:** Mapped from string arguments:
    *   `'relu'`: `torch.relu`
    *   `'sigmoid'`: `torch.sigmoid`
    *   `'exp'`: `torch.exp`
    *   `'none'`: Identity
    *   `'sigmoid1'`: $1.002 / (\exp(-x) + 1) - 0.001$
    *   `'softplus'`: `Softplus(x - 1)` [S1, unofficial]
*   **Output Channels:** 5 if `N_importance > 0` (RGB + sigma + raw noise), else 4 (RGB + sigma) [S1, unofficial].

**Parameters:**
*   `args.multires`: Resolution for positional encoding of positions [S1, unofficial].
*   `args.kernel_type`: String specifying the kernel type, e.g., 'PBE' [S1, unofficial].
*   `args.mode`: String specifying the rendering mode, either 'c2f' or 'nerf' [S1, unofficial].
*   `args.use_viewdirs`: Boolean flag to enable view-dependent encoding [S1, unofficial].
*   `args.N_importance`: Integer number of additional samples for importance sampling in the fine pass [S1, unofficial].

**Steps:**
1.  **Initialization:** In `__init__`, initialize `mlp_coarse` and `mlp_fine` based on `args.mode` [S1, unofficial]. In 'c2f' mode, use `NeRFSmall_ray` and `NeRFSmall_voxel` with specific bounding boxes, layer counts, and feature dimensions [S1, unofficial]. In 'nerf' mode, use `NeRF` instances with specified depths, widths, and activations [S1, unofficial].
2.  **Ray Extraction:** Extract `rays_o`, `rays_d`, `viewdirs`, and `near`, `far` bounds from `ray_batch` [S1, unofficial].
3.  **Sampling:**
    *   Compute `t_vals` linearly spaced in $[0, 1]$ with `N_samples` steps [S1, unofficial].
    *   Compute `z_vals`:
        *   Linear: $z_{val} = near \times (1 - t_{val}) + far \times t_{val}$ [S1, unofficial].
        *   Inverse depth (`lindisp`): $z_{val} = 1 / (1/near \times (1 - t_{val}) + 1/far \times t_{val})$ [S1, unofficial].
    *   If `perturb > 0`, compute midpoints, upper/lower bounds, generate random `t_rand`, and update `z_vals = lower + (upper - lower) * t_rand` [S1, unofficial].
4.  **Point Generation:** Compute 3D points `pts0` as $rays_o + rays_d \times z_{val}$ [S1, unofficial].
5.  **Coarse Rendering:**
    *   **'c2f' mode:** Sample features from `mlp_coarse` and `mlp_fine` at `pts0` [S1, unofficial]. Concatenate features [S1, unofficial]. Pass to `mlp_coarse` to get `rgb_map_0`, `depth_map_0`, `acc_map_0`, and `weights_coarse` [S1, unofficial].
    *   **'nerf' mode:** Pass `pts0` to `mlp_coarse` to get `rgb_map`, `depth_map`, `acc_map`, and `weights` [S1, unofficial].
6.  **Importance Sampling:**
    *   Compute midpoints `z_vals_mid` of `z_vals` [S1, unofficial].
    *   Sample new `z_samples` using `sample_pdf` on `weights` (excluding first/last elements) [S1, unofficial].
    *   Detach gradients from `z_samples` [S1, unofficial].
    *   Sort combined `z_vals` and `z_samples` to get final `z_vals` and `order` [S1, unofficial].
7.  **Fine Rendering:**
    *   Compute new points `pts1` from `z_samples` [S1, unofficial].
    *   **'c2f' mode:** Sample features from `mlp_coarse` and `mlp_fine` at `pts1` [S1, unofficial]. Reorder coarse features from `pts0` and fine features from `pts1` according to `order` [S1, unofficial]. Concatenate coarse and fine features [S1, unofficial]. Pass to `mlp_fine` to get final `rgb_map`, `depth_map`, `acc_map`, and `weights_fine` [S1, unofficial].
    *   **'nerf' mode:** Pass sorted `z_vals` and points to `mlp_fine` to get final results [S1, unofficial].
8.  **Kernel Rendering (Optional):** If `kernelsnet` is active and not `force_baseline`:
    *   Generate `new_rays` and `weights` using `kernelsnet` [S1, unofficial].
    *   **'PBE' mode:**
        *   Render coarse rays using `new_rays0`, reshape to `[ray_num, pt_num, 3]`, and aggregate RGB by summing `rgb0_pts * weight0[..., None]` over the point dimension [S1, unofficial].
        *   Render fine rays using `new_rays` and features from coarse pass, aggregate RGB using `weight1` [S1, unofficial].
        *   Average coarse and fine RGB results [S1, unofficial].
9.  **Loss Computation:** If mode is 'c2f', compute TV loss [S1, unofficial]. If `align_loss` is not None, add it to `other_loss` [S1, unofficial].
10. **Return:** Return dictionary with results [S1, unofficial]. Check for NaN/Inf values and print warnings if found [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def render_rays(ray_batch, N_samples, mlp_coarse, mlp_fine, kernelsnet, mode, 
                N_importance=0, perturb=0., lindisp=False, raw_noise_std=0., 
                embed_fn=None, embeddirs_fn=None, pytest=False, training=True):
    """
    Volumetric rendering pipeline for NeRFAll.
    """
    N_rays = ray_batch.shape[0]
    rays_o = ray_batch[:, 0:3]
    rays_d = ray_batch[:, 3:6]
    viewdirs = ray_batch[:, -3:] if ray_batch.shape[-1] > 8 else None
    bounds = torch.reshape(ray_batch[..., 6:8], [-1, 1, 2])
    near, far = bounds[..., 0], bounds[..., 1]

    t_vals = torch.linspace(0., 1., steps=N_samples).type_as(rays_o)
    if not lindisp:
        z_vals = near * (1. - t_vals) + far * t_vals
    else:
        z_vals = 1. / (1. / near * (1. - t_vals) + 1. / far * t_vals)
    z_vals = z_vals.expand([N_rays, N_samples])

    if perturb > 0.:
        mids = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
        upper = torch.cat([mids, z_vals[..., -1:]], -1)
        lower = torch.cat([z_vals[..., :1], mids], -1)
        t_rand = torch.rand(z_vals.shape).type_as(rays_o)
        z_vals = lower + (upper - lower) * t_rand

    pts0 = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]

    if mode == 'c2f':
        ft_coarse = mlp_coarse.sample(pts0)
        ft_fine = mlp_fine.sample(pts0)
        ft_comb0 = torch.cat([ft_coarse, ft_fine], -1)
        
        rgb_map_0, depth_map_0, acc_map_0, weights_coarse, _ = mlp_coarse(
            pts0, viewdirs, ft_coarse, embed_fn, embeddirs_fn, z_vals, rays_d, raw_noise_std, training)
        
        z_vals_mid = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
        z_samples = sample_pdf(z_vals_mid, weights_coarse[..., 1:-1], N_importance, det=(perturb == 0.), pytest=pytest)
        z_samples = z_samples.detach()
        
        z_vals, order = torch.sort(torch.cat([z_vals, z_samples], -1), -1)
        pts1 = rays_o[..., None, :] + rays_d[..., None, :] * z_samples[..., :, None]
        
        ft_coarse1 = mlp_coarse.sample(pts1)
        pts = torch.cat([pts0, pts1], 1)[torch.arange(pts1.shape[0]).unsqueeze(1), order]
        ft_fine1 = mlp_fine.sample(pts1)
        ft_comb1 = torch.cat([ft_coarse1, ft_fine1], -1)
        ft_comb = torch.cat([ft_comb0, ft_comb1], 1)[torch.arange(pts1.shape[0]).unsqueeze(1), order]
        
        rgb_map, depth_map, acc_map, weights_fine = mlp_fine(
            pts, viewdirs, ft_comb, embed_fn, embeddirs_fn, z_vals, rays_d, raw_noise_std, training)
    else:
        rgb_map, depth_map, acc_map, weights, _ = mlp_coarse(
            pts0, viewdirs, embed_fn, embeddirs_fn, z_vals, rays_d, raw_noise_std, training)
        rgb_map_0, depth_map_0, acc_map_0 = rgb_map, depth_map, acc_map
        
        z_vals_mid = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
        z_samples = sample_pdf(z_vals_mid, weights[..., 1:-1], N_importance, det=(perturb == 0.), pytest=pytest)
        z_samples = z_samples.detach()
        
        z_vals, _ = torch.sort(torch.cat([z_vals, z_samples], -1), -1)
        pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]
        
        rgb_map, depth_map, acc_map, weights, _ = mlp_fine(
            pts, viewdirs, embed_fn, embeddirs_fn, z_vals, rays_d, raw_noise_std, training)

    ret = {'rgb_map': rgb_map, 'depth_map': depth_map, 'acc_map': acc_map}
    if N_importance > 0:
        ret['rgb0'] = rgb_map_0
        ret['depth0'] = depth_map_0
        ret['acc0'] = acc_map_0
        ret['z_std'] = torch.std(z_samples, dim=-1, unbiased=False)

    for k in ret:
        if torch.isnan(ret[k]).any():
            print(f"! [Numerical Error] {k} contains nan.")
        if torch.isinf(ret[k]).any():
            print(f"! [Numerical Error] {k} contains inf.")
    return ret

def sample_pdf(bins, weights, N_importance, det=False, pytest=False):
    """
    Importance sampling function.
    Standard inverse CDF sampling implementation [G].
    """
    weights = weights + 1e-5
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)
    u = torch.linspace(0., 1., N_importance).type_as(weights)
    if not det:
        u = torch.rand(weights.shape[0], N_importance).type_as(weights)
    indices = torch.searchsorted(cdf[..., 1:-1], u, right=True)
    bin_low = bins.gather(1, indices)
    bin_high = bins.gather(1, indices + 1)
    t = (u - bin_low) / (bin_high - bin_low + 1e-5)
    samples = bin_low + t * (bin_high - bin_low)
    return samples
```

**Edge Cases and Pitfalls:**
*   **Numerical Errors:** NaN or Inf values in output tensors are detected and printed during `render_rays` [S1, unofficial].
*   **Mode Specifics:** 'c2f' mode requires feature concatenation and specific network types (`NeRFSmall_*`), while 'nerf' mode uses standard `NeRF` networks without feature concatenation [S1, unofficial].
*   **Kernel Mode:** If `kernelsnet` is active, the rendering logic diverges significantly, requiring specific handling for 'PBE' kernel types and weight aggregation [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The implementation scales linearly with `N_samples` for the coarse pass and `N_samples + N_importance` for the fine pass [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. Stores features for coarse and fine networks, intermediate points, and weights, with 'c2f' mode requiring storage for both networks at multiple sampling stages [S1, unofficial].
*   **Strengths:** Supports multiple rendering modes ('c2f', 'nerf'), integrates kernel-based rendering for potentially improved quality or efficiency, and provides detailed debugging for numerical stability [S1, unofficial].
*   **Limitations:** Complexity increases with kernel rendering and 'c2f' mode [S1, unofficial].
*   **When to Use:** Use 'c2f' mode for higher quality rendering with adaptive sampling [S1, unofficial]. Use 'nerf' mode for standard NeRF rendering [S1, unofficial].

## Background
The implementation originates from the cpeng93/PDRF repository [S1, unofficial]. It extends the original NeRF framework by incorporating coarse-to-fine rendering strategies and optional kernel-based rendering modules, aiming to improve rendering quality and flexibility [S1, unofficial].

## Sources
[S1] cpeng93/PDRF, https://github.com/cpeng93/PDRF, fetched 2026-12-26 (unofficial)
