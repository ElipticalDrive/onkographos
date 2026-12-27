# Instant-NSR-PL Forward Pass

Also called: Instant-NSR-PL rendering, Neural SDF rendering with finite difference gradients

## Overview
The Instant-NSR-PL Forward Pass renders scenes by marching rays through a neural Signed Distance Function (SDF) and accumulating color, normals, depth, and opacity along each ray [S1, unofficial]. It computes the composite RGB image, surface normals, depth, and opacity by querying a geometry network for SDF values and gradients, computing opacity from the SDF and ray direction, and accumulating results along the ray [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- `rays_o`: Tensor of ray origins.
- `rays_d`: Tensor of ray directions.
- `t_starts`: Tensor of near clipping distances for each ray.
- `t_ends`: Tensor of far clipping distances for each ray.
- `ray_indices`: Tensor mapping sample indices to ray indices for accumulation.
- `n_rays`: Integer, total number of rays.
- `config`: Configuration object containing `geometry.grad_type` ('finite_difference' or 'analytical'), `learned_background`, `background_color`, `randomized`, and `ray_chunk` [S1, unofficial].
- `geometry`: Neural network querying SDF, gradients, features, and optionally Laplacians.
- `texture`: Neural network computing RGB from features, ray direction, and normal.

**Outputs:**
- Dictionary containing:
  - `comp_rgb`: Composite RGB color.
  - `comp_normal`: Composite surface normal.
  - `opacity`: Composite opacity.
  - `depth`: Composite depth.
  - `rays_valid`: Boolean mask indicating rays that hit geometry (`opacity > 0`).
  - `num_samples`: Number of samples per ray.
  - (Training only) Intermediate tensors: `sdf_samples`, `sdf_grad_samples`, `weights`, `points`, `intervals`, `ray_indices`, and optionally `sdf_laplace_samples` [S1, unofficial].

### Data Structures
- Intermediate values (`sdf`, `sdf_grad`, `feature`, `normal`, `alpha`, `rgb`, `weights`, `midpoints`, `dists`) are stored as tensors matching the batch/sample dimensions [S1, unofficial].
- Accumulation uses scatter-add operations indexed by `ray_indices` [S1, unofficial].

### Steps
1. **Extract Ray Data**: Retrieve origins `t_origins = rays_o[ray_indices]` and directions `t_dirs = rays_d[ray_indices]` for the current batch [S1, unofficial].
2. **Compute Sample Positions**: Calculate segment distances `dists = t_ends - t_starts` [S1, unofficial]. Calculate midpoints `midpoints = (t_starts + t_ends) / 2.` [S1, unofficial]. Calculate world positions `positions = t_origins + t_dirs * midpoints` [S1, unofficial].
3. **Query Geometry Network**: If `config.geometry.grad_type` is 'finite_difference', call `geometry(positions, with_grad=True, with_feature=True, with_laplace=True)` to obtain SDF $S$, gradient $G$, feature $F$, and Laplacian $L$ [S1, unofficial]. Otherwise, call `geometry(positions, with_grad=True, with_feature=True)` to obtain $S$, $G$, and $F$ [S1, unofficial].
4. **Compute Normals**: Normalize the gradient to obtain surface normals: $N = \text{normalize}(G)$ [S1, unofficial].
5. **Compute Opacity**: Compute alpha for each sample using $S$, $N$, $D$, and $dists$: $\alpha = \text{get\_alpha}(S, N, D, dists)$ [S1, unofficial].
6. **Compute Color**: Compute RGB color using $F$, $D$, and $N$: $RGB = \text{texture}(F, D, N)$ [S1, unofficial].
7. **Compute Rendering Weights**: Compute weights from alpha values using `render_weight_from_alpha` [S1, unofficial].
8. **Accumulate Results**: Accumulate opacity: $Opacity = \sum w_i$ [S1, unofficial]. Accumulate depth: $Depth = \sum w_i \times midpoints_i$ [S1, unofficial]. Accumulate RGB: $CompRGB = \sum w_i \times RGB_i$ [S1, unofficial]. Accumulate normal: $CompNormal_{raw} = \sum w_i \times N_i$ [S1, unofficial]. Normalize the composite normal: $CompNormal = \text{normalize}(CompNormal_{raw})$ [S1, unofficial].
9. **Construct Output**: Create a validity mask: $Valid = Opacity > 0$ [S1, unofficial]. If training, store intermediate tensors for gradient computation [S1, unofficial].
10. **Handle Background**: If `config.learned_background` is true, call `forward_bg_(rays)` [S1, unofficial]. Otherwise, create a background output with RGB set to `config.background_color` and zeroed sample counts/validity [S1, unofficial]. Combine foreground and background: $FinalRGB = CompRGB + BackgroundRGB \times (1.0 - Opacity)$ [S1, unofficial]. Update `num_samples` by addition and `rays_valid` by logical OR [S1, unofficial].
11. **Return Output**: Return the combined output dictionary [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def forward_pass(rays_o, rays_d, t_starts, t_ends, ray_indices, n_rays, config, geometry_net, texture_net, background_color):
    # 1. Extract Ray Data
    t_origins = rays_o[ray_indices]
    t_dirs = rays_d[ray_indices]
    
    # 2. Compute Sample Positions
    dists = t_ends - t_starts
    midpoints = (t_starts + t_ends) / 2.0
    positions = t_origins + t_dirs * midpoints
    
    # 3. Query Geometry Network
    if config.geometry.grad_type == 'finite_difference':
        sdf, sdf_grad, feature, sdf_laplace = geometry_net(positions, with_grad=True, with_feature=True, with_laplace=True)
    else:
        sdf, sdf_grad, feature = geometry_net(positions, with_grad=True, with_feature=True)
        sdf_laplace = None
        
    # 4. Compute Normals
    normal = F.normalize(sdf_grad, p=2, dim=-1)
    
    # 5. Compute Opacity
    # The specific formula for get_alpha is not given in the sources [G]
    alpha = get_alpha(sdf, normal, t_dirs, dists)
    alpha = alpha[..., None]  # Shape: (..., 1)
    
    # 6. Compute Color
    rgb = texture_net(feature, t_dirs, normal)
    
    # 7. Compute Rendering Weights
    # The exact implementation is not given in the sources [G]
    weights = render_weight_from_alpha(alpha, ray_indices=ray_indices, n_rays=n_rays)
    
    # 8. Accumulate Results
    # The exact implementation is not given in the sources [G]
    opacity = accumulate_along_rays(weights, ray_indices, values=None, n_rays=n_rays)
    depth = accumulate_along_rays(weights, ray_indices, values=midpoints, n_rays=n_rays)
    comp_rgb = accumulate_along_rays(weights, ray_indices, values=rgb, n_rays=n_rays)
    
    comp_normal_raw = accumulate_along_rays(weights, ray_indices, values=normal, n_rays=n_rays)
    comp_normal = F.normalize(comp_normal_raw, p=2, dim=-1)
    
    # 9. Construct Output
    out = {
        'comp_rgb': comp_rgb,
        'comp_normal': comp_normal,
        'opacity': opacity,
        'depth': depth,
        'rays_valid': opacity > 0,
        'num_samples': torch.zeros(n_rays, dtype=torch.long, device=opacity.device)
    }
    
    # Training intermediates
    if config.training:
        out['sdf_samples'] = sdf
        out['sdf_grad_samples'] = sdf_grad
        out['weights'] = weights.view(-1)
        out['points'] = midpoints.view(-1)
        out['intervals'] = dists.view(-1)
        out['ray_indices'] = ray_indices.view(-1)
        if config.geometry.grad_type == 'finite_difference':
            out['sdf_laplace_samples'] = sdf_laplace
            
    # 10. Handle Background
    if config.learned_background:
        out_bg = forward_bg_(rays_o, rays_d, config)
    else:
        out_bg = {
            'comp_rgb': torch.full_like(comp_rgb, background_color),
            'opacity': torch.zeros_like(opacity),
            'rays_valid': torch.zeros_like(opacity, dtype=torch.bool),
            'num_samples': torch.zeros_like(opacity, dtype=torch.long)
        }
        
    # Combine foreground and background
    final_rgb = out['comp_rgb'] + out_bg['comp_rgb'] * (1.0 - out['opacity'])
    out['comp_rgb'] = final_rgb
    out['num_samples'] = out['num_samples'] + out_bg['num_samples']
    out['rays_valid'] = out['rays_valid'] | out_bg['rays_valid']
    
    return out

def get_alpha(sdf, normal, ray_dir, dists):
    # The specific formula for get_alpha is not given in the sources [G]
    pass

def render_weight_from_alpha(alpha, ray_indices, n_rays):
    # The exact implementation is not given in the sources [G]
    pass

def accumulate_along_rays(weights, ray_indices, values, n_rays):
    # The exact implementation is not given in the sources [G]
    pass

def forward_bg_(rays_o, rays_d, config):
    # Background rendering logic is external to the forward pass core [G]
    pass
```

### Parameters
- `config.geometry.grad_type`: String, 'finite_difference' or 'analytical'. Determines how SDF gradients are computed [S1, unofficial].
- `config.learned_background`: Boolean, whether to use a learned background model [S1, unofficial].
- `config.background_color`: Color value used for background if not learned [S1, unofficial].
- `config.ray_chunk`: Integer, batch size for ray processing during evaluation to manage memory [S1, unofficial].

### Edge Cases and Pitfalls
Not given in the sources.

## Subtopics

### Differentiable Silhouette Rendering
Renders binary silhouettes using SDFs. Choose when only shape boundary is needed, not color or normals. [Link](4322-differentiable-silhouette-rendering.md)

### SDF Direct Diffuse Integrator
Integrates diffuse shading directly from SDFs. Choose for physically based diffuse rendering without learned texture networks. [Link](4467-sdf-direct-diffuse-integrator.md)

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Measured Performance**: Not given in the sources.
- **Scaling**: Scales with the number of rays and samples. Chunking is used during evaluation to manage memory [S1, unofficial].
- **Strengths**: Differentiable, supports gradient computation with respect to scene parameters, handles complex geometry via SDFs [S1, unofficial].
- **Limitations**: Not given in the sources.
- **When to Use**: Not given in the sources.
- **When Not to Use**: Not given in the sources.

## Background
The Instant-NSR-PL Forward Pass is part of the Instant-Neural SDF Rendering (Instant-NSR) method, introduced by Guo et al. in the repository `bennyguo/instant-nsr-pl` [S1, unofficial]. The method supports both analytical and finite-difference gradients for the SDF, allowing for flexibility in training and inference [S1, unofficial].

## Sources
[S1] bennyguo/instant-nsr-pl, https://github.com/bennyguo/instant-nsr-pl, fetched 2026-10-27 (unofficial)
