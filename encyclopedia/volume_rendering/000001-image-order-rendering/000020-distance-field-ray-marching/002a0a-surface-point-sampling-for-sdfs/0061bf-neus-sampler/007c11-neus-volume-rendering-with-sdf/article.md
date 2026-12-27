# NeuS Volume Rendering with SDF

Also called: Neural Implicit Surface Rendering, NeuS Rendering

## Overview
NeuS Volume Rendering with SDF renders rays through a Signed Distance Field (SDF) network to produce silhouette, depth, and normal maps [S1, unofficial]. It uses NeuS interval weighting with a sharpness parameter to adaptively control surface opacity along each ray [S1, unofficial].

## How it works
**Inputs:**
- Ray batch: `rays.origin` (B, 3), `rays.direction` (B, 3).
- `coarse_depth`: (B, N_coarse) depths along rays.
- SDF network `phi`: implicit field volume tensor.
- `bounds`: (2, 3) min and max coordinates of the scene volume.
- `inverse_scale`: sharpness parameter for NeuS interval weighting.
- `importance_samples`: number of fine samples for importance sampling.
- `ray_valid`: boolean mask (B,) indicating valid rays.
- `training`: boolean for perturbation.
- `generator`: random number generator.

**Outputs:**
- `silhouette`: (B, 1) clamped opacity in [0, 1].
- `depth`: (B, 1) weighted mid-depth.
- `normal`: (B, 3) weighted average normal.

**Data Structures:**
- `RenderBatch`: Contains fields `silhouette`, `depth`, `normal`, `valid` [S1, unofficial].
- `coarse_depth`: (B, N_coarse) coarse depths.
- `fine_depth`: (B, N_fine) importance-sampled depths.
- `depths`: (B, N_total) sorted concatenated coarse and fine depths.
- `points`: (B, N_total, 3) 3D points along rays.
- `sdf`: (B, N_total) SDF values at points.
- `weights`: (B, N_total) NeuS interval weights.
- `mid_depth`: (B, N_total-1) midpoints between sorted samples.
- `gradient_volume`: precomputed gradient field.
- `point_gradient`: (B, N_total, 3) sampled gradients.
- `interval_normal`: (B, N_total-1, 3) normalized average gradients.

**Steps:**

1. **Coarse Sampling:**
   Compute coarse 3D points:
   $$ \text{coarse\_points} = \text{rays.origin}[:, \text{None}, :] + \text{rays.direction}[:, \text{None}, :] \times \text{coarse\_depth}[:, :, \text{None}] $$
   Sample SDF at coarse points:
   $$ \text{coarse\_sdf} = \text{sample\_sdf}(\phi, \text{bounds}, \text{coarse\_points}) $$
   Compute coarse weights using NeuS interval weighting:
   $$ \_, \text{coarse\_weights} = \_neus\_interval\_weights(\text{coarse\_sdf}, \text{inverse\_scale}, \text{ray\_valid}) $$

2. **Importance Sampling:**
   Generate fine depth samples via importance sampling on coarse depths and weights:
   $$ \text{fine\_depth} = \text{importance\_depths}(\text{coarse\_depth}, \text{coarse\_weights}, \text{importance\_samples}, \text{training}, \text{generator}) $$

3. **Fine Sampling:**
   Sort and concatenate coarse and fine depths:
   $$ \text{depths} = \text{sort}(\text{concat}(\text{coarse\_depth}, \text{fine\_depth}), \text{dim}=1).\text{values} $$
   Compute fine 3D points:
   $$ \text{points} = \text{rays.origin}[:, \text{None}, :] + \text{rays.direction}[:, \text{None}, :] \times \text{depths}[:, :, \text{None}] $$
   Sample SDF at fine points:
   $$ \text{sdf} = \text{sample\_sdf}(\phi, \text{bounds}, \text{points}) $$
   Compute fine weights:
   $$ \_, \text{weights} = \_neus\_interval\_weights(\text{sdf}, \text{inverse\_scale}, \text{ray\_valid}) $$

4. **Silhouette and Depth:**
   Compute mid-depths between sorted samples:
   $$ \text{mid\_depth} = 0.5 \times (\text{depths}[:, :-1] + \text{depths}[:, 1:]) $$
   Compute silhouette (opacity) by summing weights and clamping to [0, 1]:
   $$ \text{silhouette} = \text{clamp}(\sum \text{weights}, 0.0, 1.0) $$
   Compute depth by weighted sum of mid-depths:
   $$ \text{depth} = \sum (\text{weights} \times \text{mid\_depth}) $$

5. **Normal Estimation:**
   Compute voxel spacing:
   $$ \text{resolution\_xyz} = [\phi.\text{shape}[4]-1, \phi.\text{shape}[3]-1, \phi.\text{shape}[2]-1] $$
   $$ \text{spacing\_xyz} = (\text{bounds}[1] - \text{bounds}[0]) / \text{resolution\_xyz} $$
   Compute gradient volume using central differences:
   $$ \text{gradient\_volume} = \text{central\_gradient}(\phi, \text{spacing\_xyz}) $$
   Sample gradient volume at fine points:
   $$ \text{point\_gradient} = \text{sample\_volume}(\text{gradient\_volume}, \text{bounds}, \text{points}) $$
   Compute interval normals by averaging adjacent point gradients and normalizing:
   $$ \text{interval\_normal} = \text{normalize}(0.5 \times (\text{point\_gradient}[:, :-1, :] + \text{point\_gradient}[:, 1:, :]), \text{dim}=2, \text{eps}=10^{-8}) $$
   Compute normal by weighted sum of interval normals and normalizing:
   $$ \text{normal\_sum} = \sum (\text{weights}[:, :, \text{None}] \times \text{interval\_normal}, \text{dim}=1) $$
   $$ \text{normal} = \text{normalize}(\text{normal\_sum}, \text{dim}=1, \text{eps}=10^{-8}) $$

6. **Masking:**
   Zero out normal if silhouette is near zero (ray does not hit surface):
   $$ \text{normal} = \text{where}(\text{silhouette}[:, 0] > 10^{-4}, \text{normal}, \text{zeros}) $$
   Zero out depth, silhouette, and normal if ray is invalid:
   $$ \text{depth} = \text{where}(\text{ray\_valid}, \text{depth}, \text{zeros}) $$
   $$ \text{silhouette} = \text{where}(\text{ray\_valid}, \text{silhouette}, \text{zeros}) $$
   $$ \text{normal} = \text{where}(\text{ray\_valid}, \text{normal}, \text{zeros}) $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def neuus_volume_rendering(rays, phi, bounds, inverse_scale, importance_samples, ray_valid, training, generator):
    """
    NeuS Volume Rendering with SDF.
    
    Args:
        rays: dict with 'origin' (B, 3) and 'direction' (B, 3).
        phi: SDF volume tensor (C, D, H, W) or (C, D, H, W, 3).
        bounds: (2, 3) min and max coordinates.
        inverse_scale: float, sharpness parameter.
        importance_samples: int, number of fine samples.
        ray_valid: (B,) boolean mask.
        training: bool, whether to perturb samples.
        generator: torch.Generator for sampling.
        
    Returns:
        silhouette: (B, 1)
        depth: (B, 1)
        normal: (B, 3)
    """
    coarse_depth = rays.get('coarse_depth')
    if coarse_depth is None:
        raise ValueError("coarse_depth must be provided by parent NeuS Sampler")
        
    # Step 1: Coarse Sampling
    coarse_points = rays['origin'][:, None, :] + rays['direction'][:, None, :] * coarse_depth[:, :, None]
    coarse_sdf = sample_sdf(phi, bounds, coarse_points)
    _, coarse_weights = _neus_interval_weights(coarse_sdf, inverse_scale, ray_valid)
    
    # Step 2: Importance Sampling
    fine_depth = importance_depths(coarse_depth, coarse_weights, importance_samples, training, generator)
    
    # Step 3: Fine Sampling
    depths = torch.sort(torch.cat((coarse_depth, fine_depth), dim=1), dim=1).values
    points = rays['origin'][:, None, :] + rays['direction'][:, None, :] * depths[:, :, None]
    sdf = sample_sdf(phi, bounds, points)
    _, weights = _neus_interval_weights(sdf, inverse_scale, ray_valid)
    
    # Pitfall: Check for NaN or Inf in weights
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("NeuS weights contain NaN or Inf")
        
    # Step 4: Silhouette and Depth
    mid_depth = 0.5 * (depths[:, :-1] + depths[:, 1:])
    silhouette = torch.sum(weights, dim=1, keepdim=True).clamp(0.0, 1.0)
    depth = torch.sum(weights * mid_depth, dim=1, keepdim=True)
    
    # Step 5: Normal Estimation
    # Source uses phi.shape[4], phi.shape[3], phi.shape[2]
    resolution_xyz = torch.tensor([phi.shape[4] - 1, phi.shape[3] - 1, phi.shape[2] - 1], dtype=torch.float32, device=phi.device)
    spacing_xyz = (bounds[1] - bounds[0]) / resolution_xyz
    gradient_volume = central_gradient(phi, spacing_xyz)
    point_gradient = sample_volume(gradient_volume, bounds, points)
    interval_normal = F.normalize(0.5 * (point_gradient[:, :-1, :] + point_gradient[:, 1:, :]), dim=2, eps=1e-8)
    normal_sum = torch.sum(weights[:, :, None] * interval_normal, dim=1)
    normal = F.normalize(normal_sum, dim=1, eps=1e-8)
    
    # Step 6: Masking
    normal = torch.where((silhouette[:, 0] > 1e-4)[:, None], normal, torch.zeros_like(normal))
    depth = torch.where(ray_valid[:, None], depth, torch.zeros_like(depth))
    silhouette = torch.where(ray_valid[:, None], silhouette, torch.zeros_like(silhouette))
    normal = torch.where(ray_valid[:, None], normal, torch.zeros_like(normal))
    
    return silhouette, depth, normal

def _neus_interval_weights(sdf, inverse_scale, ray_valid):
    """NeuS interval weighting: alpha = sigmoid(sdf * inv_s), weight_i = alpha_i * (1 - alpha_{i-1})"""
    alpha = torch.sigmoid(sdf * inverse_scale)
    alpha_prev = torch.cat([torch.zeros_like(alpha[:, :1]), alpha[:, :-1]], dim=1)
    weights = alpha * (1.0 - alpha_prev)
    weights = torch.where(ray_valid[:, None], weights, torch.zeros_like(weights))
    return alpha, weights

def sample_sdf(phi, bounds, points):
    """Trilinear interpolation of SDF field. Expects phi (C, D, H, W), points (B, N, 3)."""
    grid_points = 2.0 * (points - bounds[0]) / (bounds[1] - bounds[0]) - 1.0
    grid_points = grid_points.clamp(-1.0, 1.0)
    grid_points = grid_points.unsqueeze(2).unsqueeze(3)
    phi_batch = phi.unsqueeze(0)
    sdf = F.grid_sample(phi_batch, grid_points, mode='trilinear', align_corners=False, padding_mode='border')
    return sdf.squeeze(0).squeeze(2).squeeze(2)

def importance_depths(coarse_depth, coarse_weights, sample_count, perturb, generator):
    """CDF-based importance sampling."""
    cdf = torch.cumsum(coarse_weights, dim=1)
    cdf = cdf / cdf[:, -1:]
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=1)
    u = torch.rand(coarse_depth.shape[0], sample_count, device=coarse_depth.device, generator=generator)
    if perturb:
        u = u + torch.rand_like(u) / 100.0
        u = u.clamp(0.0, 1.0)
    indices = torch.searchsorted(cdf, u, right=True) - 1
    indices = indices.clamp(0, coarse_depth.shape[1] - 2)
    t0 = coarse_depth.gather(1, indices)
    t1 = coarse_depth.gather(1, indices + 1)
    s0 = cdf.gather(1, indices)
    s1 = cdf.gather(1, indices + 1)
    t = t0 + (t1 - t0) * (u - s0) / (s1 - s0 + 1e-8)
    return t

def central_gradient(phi, spacing_xyz):
    """Central differences gradient. Expects phi (C, D, H, W)."""
    grad_d = torch.zeros_like(phi)
    grad_h = torch.zeros_like(phi)
    grad_w = torch.zeros_like(phi)
    grad_d[:, 1:-1, :, :] = (phi[:, 2:, :, :] - phi[:, :-2, :, :]) / (2.0 * spacing_xyz[0])
    grad_h[:, :, 1:-1, :] = (phi[:, :, 2:, :] - phi[:, :, :-2, :]) / (2.0 * spacing_xyz[1])
    grad_w[:, :, :, 1:-1] = (phi[:, :, :, 2:] - phi[:, :, :, :-2]) / (2.0 * spacing_xyz[2])
    return torch.stack([grad_d, grad_h, grad_w], dim=-1)

def sample_volume(volume, bounds, points):
    """Trilinear interpolation of gradient volume. Expects volume (C, D, H, W, 3), points (B, N, 3)."""
    grid_points = 2.0 * (points - bounds[0]) / (bounds[1] - bounds[0]) - 1.0
    grid_points = grid_points.clamp(-1.0, 1.0)
    grid_points = grid_points.unsqueeze(2).unsqueeze(3)
    vol_perm = volume.permute(0, 4, 1, 2, 3)
    grad = F.grid_sample(vol_perm, grid_points, mode='trilinear', align_corners=False, padding_mode='border')
    return grad.squeeze(0).permute(0, 3, 4, 2).contiguous()
```

**Parameters:**
- `inverse_scale`: Sharpness parameter for NeuS interval weighting. Typical values are not given in the sources. [S1, unofficial]
- `importance_samples`: Number of fine samples for importance sampling. Typical values are not given in the sources. [S1, unofficial]

**Edge Cases and Pitfalls:**
- Check for NaN or Inf in weights; raise `ValueError` if present. [S1, unofficial]
- Zero out normal if silhouette is near zero (ray does not hit surface). [S1, unofficial]
- Zero out depth, silhouette, and normal if ray is invalid. [S1, unofficial]

## Subtopics

### [D-NeuS Core Rendering](25135-d-neus-core-rendering.md)
D-NeuS Core Rendering is the primary volume rendering method for dynamic scenes in the D-NeuS framework, building on [NeuS Volume Rendering with SDF](24768-neus-volume-rendering-with-sdf.md). It renders the interior of a unit sphere by combining a Signed Distance Field (SDF) network with a color network, using a learned sharpness parameter (`inv_s`) to adaptively control the surface opacity. It differs from standard NeRF by using SDF-based alpha estimation rather than density integration, and from static NeuS by supporting time-dependent inputs. The method handles the transition to the background via a separate rendering pass.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Measured Performance:** Not given in the sources. [S1, unofficial]
- **Scaling:** Not given in the sources. [S1, unofficial]
- **Strengths:** Uses SDF-based alpha estimation, which can provide sharper surfaces than density-based methods. [S1, unofficial]
- **Limitations:** Requires careful tuning of `inverse_scale`. Sensitive to NaN/Inf in weights. [S1, unofficial]
- **When to use:** Not given in the sources. [S1, unofficial]
- **When not to use:** Not given in the sources. [S1, unofficial]

## Background
NeuS Volume Rendering with SDF is based on the NeuS (Neural Implicit Surface) method [S1, unofficial]. The source is an unofficial implementation from the BAKE-bread repository [S1, unofficial]. The original citation is not provided in the source [S1, unofficial]. The method is used in computer vision and graphics for 3D reconstruction [S1, unofficial].

## Sources
[S1] BAKE-bread/variational-level-set-vision-graphics, https://github.com/BAKE-bread/variational-level-set-vision-graphics, fetched 2026-11-06 (unofficial)
