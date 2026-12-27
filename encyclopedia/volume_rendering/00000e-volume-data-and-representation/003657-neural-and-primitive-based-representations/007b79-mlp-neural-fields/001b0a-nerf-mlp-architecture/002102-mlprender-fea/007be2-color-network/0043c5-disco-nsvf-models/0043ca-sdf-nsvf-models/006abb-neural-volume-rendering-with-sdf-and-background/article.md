# Neural Volume Rendering with SDF and Background

Also called: RISE-SDF Forward Pass

## Overview
This method performs a forward pass for neural volume rendering using a decoupled Signed Distance Function (SDF) geometry network and a radiance network, as implemented in RISE-SDF [S1, unofficial]. It computes surface normals from the SDF gradient, derives opacity from SDF values and ray intervals, accumulates volumetric fields along rays, and composites the result with a learned or constant background [S1, unofficial]. It differs from standard NeRF by relying on SDF gradients for explicit normal estimation and a dedicated alpha derivation function, while extending basic SDF rendering with full volumetric integration and background compositing [S1, unofficial].

## How it works
The method executes a forward pass that queries geometry and texture networks, computes opacity based on SDF properties, accumulates volumetric fields, and composites the result with a background [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `rays`: A dictionary or object containing ray origins, directions, and metadata (`t_dirs` for direction, `dists` for interval lengths, `midpoints` for sample positions, `ray_indices`, `n_rays`, `positions`) [S1, unofficial].
- `config`: Configuration object containing flags like `learned_background` and parameters like `ray_chunk`, `background_color` [S1, unofficial].

**Outputs:**
- A dictionary containing:
  - `comp_rgb_full`: Final composited RGB color [S1, unofficial].
  - `opacity`: Accumulated opacity of the foreground [S1, unofficial].
  - `depth`: Accumulated depth [S1, unofficial].
  - `comp_normal`: Accumulated and normalized surface normal [S1, unofficial].
  - `comp_rgb`: Foreground-only RGB [S1, unofficial].
  - `comp_rgb_bg`: Background RGB (if learned) [S1, unofficial].
  - `rays_valid`: Boolean mask indicating rays with non-zero opacity (`opacity > 0`) [S1, unofficial].
  - Auxiliary fields (during training): `sdf_samples`, `sdf_grad_samples`, `weights`, `points`, `intervals`, `ray_indices` [S1, unofficial].

### Data Structures
The implementation relies on the `sdf_radiance_field` structure from the parent [SDF NSVF Models](11064-sdf-nsvf-models.md) [S1, unofficial]. Key internal components include:
- `geometry`: An MLP that takes `positions` and returns `sdf` (scalar), `sdf_grad` (vector), and `feature` (vector) [S1, unofficial].
- `texture`: An MLP that takes `feature`, `t_dirs` (ray direction), and `normal` to return `rgb` [S1, unofficial].
- `get_alpha`: A function mapping `sdf`, `normal`, `t_dirs`, and `dists` to opacity $\alpha$ [S1, unofficial].

### Steps
1. **Query Geometry:** For each sample point along the ray, query the geometry network to obtain the signed distance, its gradient, and intermediate features: `sdf, sdf_grad, feature = geometry(positions, with_grad=True, with_feature=True)` [S1, unofficial].
2. **Compute Normals:** Normalize the SDF gradient to obtain the surface normal: `normal = sdf_grad / ||sdf_grad||_2` [S1, unofficial].
3. **Compute Opacity:** Calculate the opacity $\alpha$ for each sample using the SDF value, the computed normal, the ray direction, and the distance interval: `alpha = get_alpha(sdf, normal, t_dirs, dists)` [S1, unofficial].
4. **Compute RGB:** Estimate the color using the intermediate features, ray direction, and surface normal: `rgb = texture(feature, t_dirs, normal)` [S1, unofficial].
5. **Compute Ray Weights:** Calculate the weight $w_i$ for each sample based on its opacity and the transparency of preceding samples: $w_i = \alpha_i \prod_{j<i} (1-\alpha_j)$ [S1, unofficial].
6. **Accumulate Fields:** Accumulate opacity, depth, RGB, and normal along the rays using the computed weights: $opacity = \sum w_i$, $depth = \sum w_i \cdot midpoints_i$, $comp\_rgb = \sum w_i \cdot rgb_i$, $comp\_normal = \sum w_i \cdot normal_i$ [S1, unofficial].
7. **Normalize Composite Normal:** Normalize the accumulated normal vector: $comp\_normal = comp\_normal / ||comp\_normal||_2$ [S1, unofficial].
8. **Handle Background:** If `config.learned_background` is true, query the background network for `comp_rgb_bg`; otherwise, use a constant background color expanded to match the RGB shape [S1, unofficial].
9. **Composite Final RGB:** Combine the foreground and background: $comp\_rgb\_full = comp\_rgb + comp\_rgb\_bg \cdot (1.0 - opacity)$ [S1, unofficial].
10. **Construct Output:** Create the output dictionary. Set `rays_valid = opacity > 0`. If in training mode, include auxiliary data (`sdf_samples`, `sdf_grad_samples`, `weights`, `points`, `intervals`, `ray_indices`) for loss computation [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def forward(rays, config, training=False):
    if not training and config.ray_chunk is not None:
        return chunk_batch(forward_, config.ray_chunk, True, rays, config, training)
    return forward_(rays, config, training)

def forward_(rays, config, training=False):
    # 1. Query Geometry
    sdf, sdf_grad, feature = rays.geometry(rays.positions, with_grad=True, with_feature=True)
    
    # 2. Compute Normals
    normal = normalize(sdf_grad)
    
    # 3. Compute Opacity
    alpha = rays.get_alpha(sdf, normal, rays.t_dirs, rays.dists)
    
    # 4. Compute RGB
    rgb = rays.texture(feature, rays.t_dirs, normal)
    
    # 5. Compute Ray Weights
    weights = render_weight_from_alpha(alpha, rays.ray_indices, rays.n_rays)
    
    # 6. Accumulate Fields
    opacity = accumulate_along_rays(weights, values=None, ray_indices=rays.ray_indices, n_rays=rays.n_rays)
    depth = accumulate_along_rays(weights, values=rays.midpoints, ray_indices=rays.ray_indices, n_rays=rays.n_rays)
    comp_rgb = accumulate_along_rays(weights, values=rgb, ray_indices=rays.ray_indices, n_rays=rays.n_rays)
    comp_normal = accumulate_along_rays(weights, values=normal, ray_indices=rays.ray_indices, n_rays=rays.n_rays)
    
    # 7. Normalize Composite Normal
    comp_normal = normalize(comp_normal)
    
    # 8. Handle Background
    if config.learned_background:
        out_bg = forward_bg_(rays)
        comp_rgb_bg = out_bg['comp_rgb']
    else:
        comp_rgb_bg = np.ones_like(comp_rgb) * config.background_color
        
    # 9. Composite Final RGB
    comp_rgb_full = comp_rgb + comp_rgb_bg * (1.0 - opacity)
    
    # 10. Construct Output
    rays_valid = opacity > 0
    out = {
        'comp_rgb_full': comp_rgb_full,
        'opacity': opacity,
        'depth': depth,
        'comp_normal': comp_normal,
        'comp_rgb': comp_rgb,
        'comp_rgb_bg': comp_rgb_bg,
        'rays_valid': rays_valid
    }
    
    if training:
        out['sdf_samples'] = sdf
        out['sdf_grad_samples'] = sdf_grad
        out['weights'] = weights
        out['points'] = rays.positions
        out['intervals'] = rays.dists
        out['ray_indices'] = rays.ray_indices
        
    return out

def normalize(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-8) # Guard against zero gradient [G]
    return v / norm

def render_weight_from_alpha(alpha, ray_indices, n_rays):
    n_samples = alpha.shape[0]
    weights = np.zeros_like(alpha)
    for r in range(n_rays):
        indices = np.where(ray_indices == r)[0]
        if len(indices) == 0:
            continue
        transmittance = 1.0
        for idx in indices:
            weights[idx] = alpha[idx] * transmittance
            transmittance *= (1.0 - alpha[idx])
    return weights

def accumulate_along_rays(weights, values, ray_indices, n_rays):
    if values is None:
        return np.zeros(n_rays)
    accum = np.zeros(n_rays)
    for r in range(n_rays):
        indices = np.where(ray_indices == r)[0]
        if len(indices) > 0:
            accum[r] = np.sum(weights[indices] * values[indices])
    return accum

def chunk_batch(forward_fn, chunk_size, training, rays, config, training_flag):
    n_rays = rays.n_rays
    if n_rays <= chunk_size:
        return forward_fn(rays, config, training_flag)
    results = []
    for i in range(0, n_rays, chunk_size):
        chunk_rays = slice_rays(rays, i, i + chunk_size)
        results.append(forward_fn(chunk_rays, config, training_flag))
    return merge_results(results)

def slice_rays(rays, start, end):
    return rays[start:end]

def merge_results(results):
    merged = {}
    for key in results[0].keys():
        if isinstance(results[0][key], np.ndarray):
            merged[key] = np.concatenate([r[key] for r in results])
        else:
            merged[key] = results[0][key]
    return merged
```

### Parameters and Edge Cases
- **`learned_background`**: Boolean flag. If false, a constant color is used [S1, unofficial].
- **`ray_chunk`**: Integer specifying the number of rays to process in parallel during inference to prevent OOM errors [S1, unofficial].
- **Precision**: SDF gradients can be noisy near the surface; normalization helps stabilize normals [S1, unofficial].
- **Degenerate Input**: If `sdf_grad` is zero (e.g., inside a flat region or far from surface), normalization may produce NaNs. A small epsilon should be added to the denominator in normalization [G].
- **Background**: If the foreground is fully opaque, the background term vanishes. If the foreground is transparent, the background contributes proportionally to $(1.0 - opacity)$ [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of samples per ray and the number of rays [G]. Chunked batching reduces peak memory usage at the cost of increased overhead [S1, unofficial].
- **Memory Complexity**: Proportional to the number of samples stored for gradients and features during training. Inference can be memory-efficient via chunking [S1, unofficial].
- **Strengths**: Robust geometry representation via SDF; explicit normal estimation; handles transparent objects and background compositing [S1, unofficial].
- **Limitations**: Requires careful tuning of the `get_alpha` function; SDF queries can be computationally expensive if the geometry network is deep; background learning adds complexity [S1, unofficial].
- **When to use**: When high-quality novel view synthesis is required with explicit geometry and normal outputs, and when background handling is critical (e.g., transparent objects, incomplete scans) [S1, unofficial].
- **When not to use**: For simple opaque scenes where background is uniform or irrelevant, or when computational resources are extremely limited and a simpler NeRF variant suffices [G].

## Background
This method is part of the RISE-SDF framework, which extends Neural Surface Fields (NSVF) by integrating SDF-based geometry with neural radiance fields [S1, unofficial]. It builds on the [SDF NSVF Models](11064-sdf-nsvf-models.md) architecture, which separates geometry and appearance [S1, unofficial]. The approach addresses limitations of standard NeRF in representing sharp surfaces and estimating normals by leveraging the signed distance function [S1, unofficial].

## Sources
[S1] dehezhang2/RISE-SDF, https://github.com/dehezhang2/RISE-SDF, fetched 2026-10-27 (unofficial)
