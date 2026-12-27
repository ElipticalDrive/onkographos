# DVGO Volume Rendering Forward Pass

Also called: DVGO forward, Direct Voxel Grid Optimization rendering

## Overview
The DVGO forward pass renders a 3D scene represented by a direct voxel grid of density and color features into a 2D image by querying the grid along camera rays and compositing the results [S1, unofficial]. It builds on [Neural volume rendering](1576-neural-volume-rendering.md) by replacing the standard MLP query with a direct voxel grid lookup, enabling significantly faster training and inference [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   `rays_o`: Origin of each ray, shape $(N, 3)$, where $N$ is the number of pixels (rays) [S1, unofficial].
*   `rays_d`: Direction of each ray, shape $(N, 3)$ [S1, unofficial].
*   `near`, `far`: Near and far distances along the ray for sampling [S1, unofficial].
*   `stepsize`: Distance between sample points along the ray [S1, unofficial].
*   `render_kwargs`: Dictionary containing optional flags (`render_features`, `render_diffuse`, `render_depth`) and background color `bg` [S1, unofficial].

**Outputs:**
*   `rgb_marched`: Final rendered RGB image, shape $(N, 3)$ [S1, unofficial].
*   `alphainv_last`: Accumulated transmittance at the end of the ray, shape $(N)$ [S1, unofficial].
*   `weights`: Per-sample weights used for compositing, shape $(M)$, where $M$ is the number of valid samples [S1, unofficial].
*   `raw_alpha`: Raw alpha values before weighting, shape $(M)$ [S1, unofficial].
*   `raw_rgb`: Raw RGB values before weighting, shape $(M, 3)$ [S1, unofficial].
*   `ray_id`: Mapping from sample index to ray index, shape $(M)$ [S1, unofficial].
*   `depth` (optional): Weighted average depth, shape $(N)$ [S1, unofficial].
*   `diffuse_marched` (optional): Rendered diffuse color, shape $(N, 3)$ [S1, unofficial].

### Data Structures
*   **Model Attributes**: The forward pass relies on model fields including `mask_cache`, `density` (density field function), `diffuse` (diffuse color field function, if enabled), `rgbnet` (optional MLP), `voxel_size_ratio`, `act_shift`, `fast_color_thres`, `use_diffuse_color`, `rgbnet_full_implicit`, and `rgbnet_direct` [S1, unofficial].
*   **Mask Cache**: A boolean grid or hash map indicating free space, used to skip empty regions [S1, unofficial].

### Parameters
*   `interval`: Sampling interval for density-to-alpha conversion. Calculated as `stepsize * voxel_size_ratio` [S1, unofficial].
*   `act_shift`: Shift parameter for the density activation function [S1, unofficial].
*   `fast_color_thres`: Threshold for early ray termination. If alpha or weight exceeds this, subsequent samples are skipped [S1, unofficial].
*   `use_diffuse_color`: Boolean flag to enable diffuse color rendering [S1, unofficial].
*   `rgbnet_full_implicit`: Boolean flag determining if view direction is concatenated with features before the RGB network [S1, unofficial].
*   `rgbnet_direct`: Boolean flag determining if diffuse color is added directly to the network output [S1, unofficial].

### Steps

1.  **Ray Sampling**: Sample query points on rays using `self.sample_ray` with inputs `rays_o`, `rays_d`, `near`, `far`, and `stepsize`. This returns `ray_pts` (M, 3), `ray_id` (M), and `step_id` (M) [S1, unofficial].
2.  **Free Space Culling**: If `mask_cache` is not None, filter `ray_pts`, `ray_id`, and `step_id` by keeping only points where `mask_cache(ray_pts)` is true [S1, unofficial].
3.  **Density Query**: Query the density field for the sampled points: `density = self.density(ray_pts)` [S1, unofficial].
4.  **Density to Alpha**: Convert density to alpha using `self.activate_density(density, interval)`. This applies the `Raw2Alpha` function with `self.act_shift` and `interval` [S1, unofficial].
5.  **Early Termination (Alpha)**: If `fast_color_thres > 0`, filter points where `alpha > fast_color_thres`. Update `ray_pts`, `ray_id`, `step_id`, `density`, and `alpha` to keep only these points [S1, unofficial].
6.  **Weight Computation**: Compute accumulated transmittance weights using `Alphas2Weights.apply(alpha, ray_id, N)`. This returns `weights` and `alphainv_last` [S1, unofficial].
7.  **Early Termination (Weight)**: If `fast_color_thres > 0`, filter points where `weights > fast_color_thres`. Update `weights`, `alpha`, `ray_pts`, `ray_id`, and `step_id` to keep only these points [S1, unofficial].
8.  **Color Query**: If `use_diffuse_color` is true, query the diffuse color field: `diffuse = self.diffuse(ray_pts)` [S1, unofficial].
9.  **RGB Computation**: If `rgbnet` is None, set `rgb = torch.sigmoid(diffuse)`. Otherwise, compute view-dependent color: flatten viewdirs with positional embedding, concatenate with `k0` (if `not self.rgbnet_full_implicit`), pass through `rgbnet`, and apply sigmoid (with or without diffuse addition based on `self.rgbnet_direct`) [S1, unofficial].
10. **Compositing**: Compute final RGB via ray marching: `rgb_marched = segment_coo(src=(weights.unsqueeze(-1) * rgb), index=ray_id, out=torch.zeros([N, 3]), reduce='sum')` [S1, unofficial]. Add background color: `rgb_marched += (alphainv_last.unsqueeze(-1) * render_kwargs['bg'])` [S1, unofficial].
11. **Optional Outputs**: If `render_features`, compute `features_marched` by summing `weights * k0` grouped by `ray_id` using `segment_coo` [S1, unofficial]. If `render_diffuse`, compute `diffuse_marched` by summing `weights * torch.sigmoid(diffuse)` grouped by `ray_id` using `segment_coo` [S1, unofficial]. If `render_depth`, compute `depth` by summing `weights * step_id` grouped by `ray_id` using `segment_coo` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def dvgo_forward_pass(rays_o, rays_d, near, far, stepsize, model, render_kwargs):
    N = int(rays_o.shape[0])
    # 1. Ray Sampling
    # In practice, this uses model.sample_ray(rays_o, rays_d, near, far, stepsize)
    # Returns ray_pts (M, 3), ray_id (M), step_id (M)
    num_samples = int((far - near) / stepsize)
    t_vals = torch.linspace(0., 1., num_samples, device=rays_o.device)
    t_vals = near + t_vals * (far - near)
    ray_pts = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.unsqueeze(2)
    M = N * num_samples
    ray_pts_flat = ray_pts.reshape(-1, 3)
    ray_id = torch.arange(N, device=rays_o.device, dtype=torch.long).unsqueeze(1).expand(-1, num_samples).reshape(-1)
    step_id = torch.arange(num_samples, device=rays_o.device, dtype=torch.long).unsqueeze(0).expand(N, -1).reshape(-1)

    # 2. Free Space Culling
    if model.mask_cache is not None:
        valid_mask = model.mask_cache(ray_pts_flat)
        ray_pts_flat = ray_pts_flat[valid_mask]
        ray_id = ray_id[valid_mask]
        step_id = step_id[valid_mask]
        M = ray_pts_flat.shape[0]
        if M == 0:
            return {
                'rgb_marched': torch.zeros(N, 3, device=rays_o.device) + render_kwargs['bg'],
                'alphainv_last': torch.ones(N, device=rays_o.device),
                'weights': torch.zeros(0, device=rays_o.device),
                'raw_alpha': torch.zeros(0, device=rays_o.device),
                'raw_rgb': torch.zeros(0, 3, device=rays_o.device),
                'ray_id': torch.zeros(0, dtype=torch.long, device=rays_o.device)
            }

    # 3. Density Query
    density = model.density(ray_pts_flat)

    # 4. Density to Alpha
    interval = stepsize * model.voxel_size_ratio
    alpha = model.activate_density(density, interval)

    # 5. Early Termination (Alpha)
    if model.fast_color_thres > 0:
        keep_mask = alpha > model.fast_color_thres
        ray_pts_flat = ray_pts_flat[keep_mask]
        ray_id = ray_id[keep_mask]
        step_id = step_id[keep_mask]
        density = density[keep_mask]
        alpha = alpha[keep_mask]
        M = ray_pts_flat.shape[0]

    # 6. Weight Computation
    # Sort by ray_id and step_id to ensure correct transmittance accumulation
    sort_idx = torch.argsort(ray_id * 100000 + step_id)
    ray_id = ray_id[sort_idx]
    step_id = step_id[sort_idx]
    alpha = alpha[sort_idx]
    density = density[sort_idx]

    one_minus_alpha = 1.0 - alpha
    T = torch.ones(M, device=rays_o.device)
    # Compute transmittance T per ray
    for j in range(1, M):
        if ray_id[j] != ray_id[j-1]:
            T[j] = 1.0
        else:
            T[j] = T[j-1] * one_minus_alpha[j-1]
    weights = T * alpha

    # Compute alphainv_last per ray
    counts = torch.bincount(ray_id, minlength=N)
    ray_starts = torch.cat([torch.tensor([0], device=ray_id.device), torch.cumsum(counts[:-1], dim=0)])
    last_indices = ray_starts + counts - 1
    alphainv_last_per_ray = T[last_indices] * (1 - alpha[last_indices])

    # 7. Early Termination (Weight)
    if model.fast_color_thres > 0:
        weight_mask = weights > model.fast_color_thres
        ray_pts_flat = ray_pts_flat[weight_mask]
        ray_id = ray_id[weight_mask]
        step_id = step_id[weight_mask]
        alpha = alpha[weight_mask]
        weights = weights[weight_mask]
        T = T[weight_mask]
        density = density[weight_mask]
        M = ray_pts_flat.shape[0]
        counts = torch.bincount(ray_id, minlength=N)
        ray_starts = torch.cat([torch.tensor([0], device=ray_id.device), torch.cumsum(counts[:-1], dim=0)])
        last_indices = ray_starts + counts - 1
        alphainv_last_per_ray = T[last_indices] * (1 - alpha[last_indices])

    # 8. Color Query
    diffuse = torch.zeros(M, 3, device=rays_o.device)
    if model.use_diffuse_color:
        diffuse = model.diffuse(ray_pts_flat)

    # 9. RGB Computation
    rgb = torch.zeros(M, 3, device=rays_o.device)
    if model.rgbnet is None:
        if model.use_diffuse_color:
            rgb = torch.sigmoid(diffuse)
    else:
        viewdirs = rays_d[ray_id]
        viewdirs_pe = positional_encoding(viewdirs)
        # k0 is the output of model.density or a separate feature query; 
        # here we assume model.density returns features if rgbnet is used, or we query a feature field [G]
        k0 = model.density(ray_pts_flat) 
        if not model.rgbnet_full_implicit:
            input_color = torch.cat([k0, viewdirs_pe], dim=-1)
        else:
            input_color = viewdirs_pe
        raw_rgb = model.rgbnet(input_color)
        rgb = torch.sigmoid(raw_rgb)
        if model.rgbnet_direct and model.use_diffuse_color:
            rgb = rgb + torch.sigmoid(diffuse)

    # 10. Compositing
    rgb_marched = segment_coo(
        src=weights.unsqueeze(-1) * rgb,
        index=ray_id,
        out=torch.zeros(N, 3, device=rays_o.device),
        reduce='sum'
    )
    bg = render_kwargs['bg'].to(rays_o.device)
    rgb_marched = rgb_marched + alphainv_last_per_ray.unsqueeze(-1) * bg

    # 11. Optional Outputs
    extras = {}
    if render_kwargs.get('render_features', False):
        extras['features_marched'] = segment_coo(
            src=weights.unsqueeze(-1) * k0,
            index=ray_id,
            out=torch.zeros(N, k0.shape[1], device=rays_o.device),
            reduce='sum'
        )
    if model.use_diffuse_color and render_kwargs.get('render_diffuse', False):
        extras['diffuse_marched'] = segment_coo(
            src=weights.unsqueeze(-1) * torch.sigmoid(diffuse),
            index=ray_id,
            out=torch.zeros(N, 3, device=rays_o.device),
            reduce='sum'
        )
    if render_kwargs.get('render_depth', False):
        extras['depth'] = segment_coo(
            src=weights.unsqueeze(-1) * step_id.unsqueeze(-1).float(),
            index=ray_id,
            out=torch.zeros(N, 1, device=rays_o.device),
            reduce='sum'
        ).squeeze(-1)

    return {
        'rgb_marched': rgb_marched,
        'alphainv_last': alphainv_last_per_ray,
        'weights': weights,
        'raw_alpha': alpha,
        'raw_rgb': rgb,
        'ray_id': ray_id,
        **extras
    }

def positional_encoding(x, min_deg=0, max_deg=10, scale=1, base_freq=2.0):
    """Standard sinusoidal positional encoding [G]."""
    num_bands = max_deg - min_deg
    freq_bands = scale * (2.0 ** torch.arange(min_deg, max_deg, device=x.device).float())
    scaled_x = x.unsqueeze(-1) * freq_bands.unsqueeze(0)
    encoded = torch.cat([torch.sin(scaled_x), torch.cos(scaled_x)], dim=-1)
    return encoded.reshape(x.shape[0], -1)

def segment_coo(src, index, out, reduce='sum'):
    """PyTorch segment reduction using scatter_add_."""
    if reduce == 'sum':
        # Ensure index is long for scatter_add_
        index = index.to(torch.long)
        index_expanded = index.unsqueeze(-1).expand_as(src)
        out.scatter_add_(0, index_expanded, src)
        return out
    else:
        raise NotImplementedError("Only 'sum' reduction is supported.")
```

### Edge Cases and Pitfalls
*   **Zero Density Initialization**: DVGO initializes the density grid with zeros, resulting in nearly zero entropy initially. This prevents guiding the agent to choose the next-best view with highest information gain in active vision tasks [S2, unofficial].
*   **Boundaries**: Ray points outside the voxel grid bounds must be clamped or filtered to avoid out-of-bounds memory access [G].

## Subtopics

### Entropy Volume Initialization
An additional entropy volume $V(E,c)$ introduced to overcome the zero-entropy initialization issue of DVGO's density volume, allowing information gain calculation at the start. It stores $\alpha(E,c)$, initialized with 0.5 to represent highest entropy. For voxels of $V(\sigma,c)$ that have been updated in the reconstruction stage, $\alpha(E,c)$ is synchronized with $\alpha(\sigma,c)$ [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] gkouros/ref-dvgo, https://github.com/gkouros/ref-dvgo, fetched 2026-10-28 (unofficial)
[S2] ActiveRMAP: Radiance Field for Active Mapping And Planning, https://doi.org/10.48550/arxiv.2211.12656, fetched 2026-10-26 (unofficial)
