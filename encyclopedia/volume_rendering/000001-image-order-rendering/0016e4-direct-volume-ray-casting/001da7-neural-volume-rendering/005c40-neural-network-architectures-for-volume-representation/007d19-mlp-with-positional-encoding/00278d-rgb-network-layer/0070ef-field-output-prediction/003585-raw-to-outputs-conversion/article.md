# Raw to Outputs Conversion

Also called: NeRF Rendering Equation, Volumetric Rendering (raw2outputs), raw2outputs

## Overview
Transforms raw neural network predictions (RGB and density) and sampled depths into semantically meaningful values like final RGB, depth, disparity, and accumulation maps using discrete volumetric integration [S2, unofficial]. It differs from sibling methods by explicitly handling the transition from latent field outputs to pixel-space observations via the volume rendering integral, including optional noise injection and background compositing [S2, unofficial].

## How it works
**Inputs:**
- `raw_rgb`: Tensor of shape `(N_samples, 3)` containing raw RGB predictions.
- `raw_sigma`: Tensor of shape `(N_samples,)` containing raw density ($\sigma$) predictions.
- `z_vals`: Tensor of shape `(N_samples,)` containing sample depths along the ray.
- `ray_dirs`: Tensor of shape `(3,)` containing the ray direction vector.
- `raw_noise_std`: Float, standard deviation for density noise.
- `white_bkgd`: Boolean, whether to composite onto a white background.

**Outputs:**
- `rgb`: Final RGB color map.
- `depth`: Weighted average depth.
- `disparity`: Inverse of depth.
- `accumulation`: Sum of weights (transparency).
- `weights`: Per-sample rendering weights.

**Data Structures:**
- `dists`: Tensor of shape `(N_samples,)` representing distances between consecutive samples, with the last interval extended to infinity.

**Steps:**
1. Extract RGB values from the first three channels of the raw output and apply a sigmoid activation to clamp them to $[0, 1]$ [S2, unofficial].
2. Compute distances between consecutive samples by subtracting adjacent depth values [S2, unofficial].
3. Append a large constant ($10^{10}$) to the end of the distance tensor to handle the final interval extending to infinity [S2, unofficial].
4. Scale the computed distances by the Euclidean norm of the ray direction vector to account for non-unit length rays [S2, unofficial].
5. If `raw_noise_std` is greater than zero, generate Gaussian noise with the specified standard deviation, add it to the raw density, and apply a ReLU activation to enforce non-negative values [S2, unofficial].
6. Compute the per-sample transmittance attenuation factor using the scaled density and distances [S2, unofficial].
7. Convert the attenuation factors into per-sample alpha values and compute rendering weights using cumulative transmittance [S2, unofficial].
8. Compute the final RGB map by summing the element-wise product of weights and RGB values [S1, unofficial].
9. Compute the depth map by summing the element-wise product of weights and sample depths [S1, unofficial].
10. Compute the disparity map as the inverse of the depth map, adding a small constant to the denominator to prevent division by zero [S2, unofficial].
11. Compute the accumulation map by summing all rendering weights [S1, unofficial].
12. If `white_bkgd` is enabled, add the difference between one and the accumulated alpha to the RGB map to composite the result onto a white background [S1, unofficial].

**Formulas:**
- Distance calculation: $\text{dists} = z_{\text{vals}}[1:] - z_{\text{vals}}[:-1]$ [S2, unofficial].
- Transmittance factor: $\text{exps} = \exp(-\sigma \cdot \text{dists})$ [S2, unofficial].
- Alpha values: $\alpha = 1 - \text{exps}$ [S2, unofficial].
- Rendering weights: $w_i = \alpha_i \prod_{j=0}^{i-1} (1 - \alpha_j)$ [S2, unofficial].
- RGB map: $\text{rgb} = \sum_{i=0}^{N-1} w_i \cdot \text{rgb}_i$ [S1, unofficial].
- Depth map: $\text{depth} = \sum_{i=0}^{N-1} w_i \cdot z_{\text{vals}, i}$ [S1, unofficial].
- Disparity map: $\text{disparity} = \frac{1}{\text{depth} + 10^{-8}}$ [S2, unofficial].
- Accumulation: $\text{accumulation} = \sum_{i=0}^{N-1} w_i$ [S1, unofficial].
- Background compositing: $\text{rgb} = \text{rgb} + (1 - \text{accumulation}) \cdot 1.0$ [S1, unofficial].

**Parameters:**
- `raw_noise_std`: Standard deviation of Gaussian noise added to density. Typical value: $0$ (no noise) or a small positive float [S2, unofficial].
- `white_bkgd`: Boolean flag to handle background color compositing [S2, unofficial].

**Edge Cases and Pitfalls:**
- Division by zero in disparity calculation is prevented by adding a minimum constant to the depth denominator [S2, unofficial].
- Non-unit ray directions require explicit distance scaling to maintain correct physical units [S2, unofficial].
- The final ray interval extends to infinity and must be approximated by appending a large constant to the distance tensor [S2, unofficial].
- Negative density values from noisy predictions are clamped to zero using ReLU to maintain valid transmittance [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def raw_to_outputs(raw_rgb, raw_sigma, z_vals, ray_dirs, raw_noise_std=0.0, white_bkgd=False):
    """
    Converts raw network outputs to final rendering results.
    
    Args:
        raw_rgb: (N_samples, 3) Raw RGB predictions.
        raw_sigma: (N_samples,) Raw density predictions.
        z_vals: (N_samples,) Sample depths.
        ray_dirs: (3,) Ray direction vector.
        raw_noise_std: Float, standard deviation for density noise.
        white_bkgd: Boolean, composite on white background.
        
    Returns:
        rgb: (3,) Final RGB color.
        depth: Float, Weighted average depth.
        disparity: Float, Inverse depth.
        accumulation: Float, Sum of weights.
        weights: (N_samples,) Rendering weights.
    """
    # 1. Extract and Scale RGB
    rgb = torch.sigmoid(raw_rgb)  # Clamp to [0, 1]
    
    # 2. Compute Distances
    dists = z_vals[1:] - z_vals[:-1]
    # Append large value for the last interval extending to infinity
    dists = torch.cat([dists, torch.tensor([1e10], device=dists.device, dtype=dists.dtype)], dim=0)
    
    # 3. Scale Distances by ray direction norm
    ray_norm = torch.norm(ray_dirs)
    if ray_norm > 0:
        dists = dists * ray_norm
        
    # 4. Add Noise and Ensure Non-negative Density
    if raw_noise_std > 0:
        noise = torch.randn_like(raw_sigma) * raw_noise_std
        sigma = F.relu(raw_sigma + noise)
    else:
        sigma = raw_sigma
        
    # 5. Compute Transmittance
    exps = torch.exp(-sigma * dists)
    
    # 6. Compute Alpha and Weights
    alphas = 1 - exps
    # Accumulated transmittance: T_i = product(1 - alpha_j) for j < i
    # T_0 = 1
    # T_i = T_{i-1} * (1 - alpha_{i-1})
    # Weights: w_i = alpha_i * T_i
    ones = torch.ones_like(alphas)
    alpha_shifted = torch.cat([ones[:1], 1 - alphas[:-1]])
    transmittance = torch.cumprod(alpha_shifted, dim=0)
    weights = alphas * transmittance
    
    # 7. Compute RGB Map
    rgb_map = torch.sum(weights.unsqueeze(-1) * rgb, dim=0)
    
    # 8. Compute Depth Map
    depth_map = torch.sum(weights * z_vals, dim=0)
    
    # 9. Compute Disparity Map
    disparity_map = 1.0 / (depth_map + 1e-8)
    
    # 10. Compute Accumulation
    accumulation = torch.sum(weights, dim=0)
    
    # 11. Background Compositing
    if white_bkgd:
        rgb_map = rgb_map + (1 - accumulation) * 1.0
        
    return rgb_map, depth_map, disparity_map, accumulation, weights
```

## Subtopics

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of samples $N$ [S2, unofficial].
- **Memory Complexity:** Linear with respect to $N$ [S2, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales linearly with the number of samples per ray [S2, unofficial].
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to use:** When converting raw NeRF outputs to final images [S2, unofficial].
- **When not to use:** Not given in the sources.

## Background
- **Origin:** Not given in the sources.
- **History:** Not given in the sources.
- **Usage:** Used in NeRF and related neural volume rendering methods [S2, unofficial].

## Sources
[S1] Xharlie/pointnerf, https://github.com/Xharlie/pointnerf, fetched 2026-10-26 (unofficial)
[S2] yawen891115/nerf-novel-view-synthesis, https://github.com/yawen891115/nerf-novel-view-synthesis, fetched 2026-11-08 (unofficial)
