# NerfingMVS

Also called: Guided NeRF Optimization for MVS, Guided Optimization of Neural Radiance Fields for Indoor Multi-View Stereo, NeRF with Depth Priors

## Overview
NerfingMVS is a method for indoor multi-view stereo that integrates conventional Structure-from-Motion/Multi-View Stereo (SfM/MVS) reconstruction with learning-based depth priors to supervise Neural Radiance Field (NeRF) optimization [S2, S3]. It addresses the shape-radiance ambiguity inherent in NeRFs for indoor scenes by using a scene-adapted monocular depth network to guide volumetric sampling [S2]. Unlike standard NeRF which samples uniformly or stratified along rays, NerfingMVS clamps ray bounds and weights sampling based on external depth estimates and their associated confidence maps [S4, unofficial].

## How it works
**Inputs:**
- A set of input RGB images $I$ with known camera poses (from COLMAP).
- A pre-trained monocular depth estimation (MDE) network (e.g., Mannequin Challenge) [S4, unofficial].
- Hyperparameters: depth network height/width ($H_d, W_d$), learning rate ($\eta_d$), number of depth adaptation iterations ($N_{iters}$), NeRF sampling steps ($N$), near/far bounds ($n, f$) [S4, unofficial].

**Outputs:**
- Optimized NeRF model (density $\sigma$ and color $c$).
- Per-view dense depth maps and confidence maps.

**Data Structures:**
- **NeRF Model:** A multi-layer perceptron (MLP) taking 3D position $\mathbf{x}$ and view direction $\mathbf{d}$, outputting density $\sigma$ and RGB color $\mathbf{c}$ [S4, unofficial].
- **Depth Prior:** A tensor $D^* \in \mathbb{R}^{H_d \times W_d}$ representing the monocular depth estimate.
- **Depth Confidence:** A tensor $C \in \mathbb{R}^{H_d \times W_d}$ representing pixel-wise confidence derived from image reconstruction errors [S3][S4, unofficial].
- **Ray Bins:** For each ray, $N$ sample points $z_i$ along the ray segment $[n, f]$.

**Steps:**

1. **Sparse Reconstruction:** Run COLMAP on the input images to obtain camera poses and a sparse 3D point cloud [S1, S2]. Project this point cloud to each view to generate sparse depth maps [S2].

2. **Depth Prior Adaptation:** Fine-tune the pre-trained MDE network on the target scene using the sparse depth maps from COLMAP as supervision [S2]. The loss function is a scale-invariant log loss to handle the lack of absolute scale:
   $$ L_{depth} = \frac{1}{n} \sum_{j=1}^n \left| \log D_p(j) - \log D_{sparse}(j) + \alpha(D_p, D_{sparse}) \right| $$
   where $D_p$ is the predicted depth, $D_{sparse}$ is the sparse ground truth, and $\alpha$ is a correction term ensuring scale invariance [S2]. This produces a scene-specific dense depth prior $D^*$ [S2].

3. **Confidence Map Generation:** Render the current NeRF to get an RGB image. Compute the pixel-wise error between the rendered RGB and the input RGB. Use this error to derive a confidence map $C$, where lower error yields higher confidence [S3][S4, unofficial].

4. **Guided Volume Rendering:** For each ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$:
   a. Retrieve the corresponding depth prior $d^*$ and confidence $c$ from $D^*$ and $C$ for the ray's pixel location [S4, unofficial].
   b. Clamp the near and far bounds of the ray sampling interval $[n, f]$ using the depth prior. Specifically, the effective sampling range is adjusted to focus on the depth $d^*$ weighted by confidence $c$ [S1][S4, unofficial].
   c. Sample $N$ points $z_i$ within the clamped bounds.
   d. Query the NeRF for density $\sigma_i$ and color $\mathbf{c}_i$ at each sample point [S4, unofficial].
   e. Compute weights $w_i$ using the standard volume rendering accumulation:
      $$ \alpha_i = 1 - \exp(-\sigma_i \delta_i) $$
      $$ w_i = \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
      where $\delta_i$ is the distance between sample points, adjusted by the ray direction norm [S4, unofficial].
   f. Compute the rendered color $\hat{\mathbf{C}}(\mathbf{r})$ and depth $\hat{D}(\mathbf{r})$:
      $$ \hat{\mathbf{C}}(\mathbf{r}) = \sum_{i=1}^N w_i \mathbf{c}_i $$
      $$ \hat{D}(\mathbf{r}) = \sum_{i=1}^N w_i z_i $$
      [S4, unofficial].

5. **Optimization:** Minimize the photometric loss between $\hat{\mathbf{C}}(\mathbf{r})$ and the input RGB image $I$ [S2]. The depth prior guides the geometry by constraining where samples are placed, reducing ambiguity [S2].

6. **Filtering:** Post-process the rendered depth maps using the confidence maps to filter out unreliable depth estimates [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def nerfingmvs_render(rays_o, rays_d, depth_priors, depth_confidences, 
                      nerf_model, N_samples, near_bound, far_bound):
    """
    Renders rays using NerfingMVS guided sampling.
    
    Args:
        rays_o: Ray origins, shape [num_rays, 3].
        rays_d: Ray directions, shape [num_rays, 3].
        depth_priors: Depth prior values for each ray, shape [num_rays].
        depth_confidences: Confidence values for each ray, shape [num_rays].
        nerf_model: The NeRF MLP model.
        N_samples: Number of samples per ray.
        near_bound: Absolute near bound.
        far_bound: Absolute far bound.
        
    Returns:
        rgb_map: Rendered RGB, shape [num_rays, 3].
        depth_map: Rendered depth, shape [num_rays].
        acc_map: Accumulated opacity, shape [num_rays].
    """
    # 1. Clamp ray bounds using depth priors and confidences
    # The effective near and far are adjusted based on the prior depth d* and confidence c.
    # If confidence is high, sample tightly around d*. If low, use broader bounds.
    # Simplified logic: use prior as center, confidence as width factor.
    # Note: Exact formula for clamping bounds from priors is implementation-specific.
    # We assume a function `clamp_bounds` that returns effective near/far per ray.
    eff_near, eff_far = clamp_bounds(rays_o, rays_d, depth_priors, depth_confidences, 
                                     near_bound, far_bound)
    
    # 2. Sample points along the clamped ray segment
    # Generate N_samples points uniformly between eff_near and eff_far
    t_vals = torch.linspace(0., 1., N_samples, device=rays_o.device)
    t_vals = t_vals.view(1, -1).expand(N_samples, -1).t() # [num_rays, N_samples]
    
    # Interpolate between eff_near and eff_far
    # eff_near, eff_far shape [num_rays, 1]
    z_vals = eff_near + t_vals * (eff_far - eff_near)
    
    # 3. Compute 3D positions
    # rays_o, rays_d shape [num_rays, 3]
    # z_vals shape [num_rays, N_samples]
    points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals.unsqueeze(2)
    points = points.view(-1, 3) # [num_rays * N_samples, 3]
    
    # 4. Query NeRF for density and color
    # Add view direction to input if required by model
    view_dirs = rays_d.unsqueeze(1).expand(-1, N_samples, -1).view(-1, 3)
    raw_density, raw_color = nerf_model(points, view_dirs)
    
    # 5. Compute weights
    # Compute distances between consecutive z_vals
    dists = z_vals[:, 1:] - z_vals[:, :-1]
    dists = torch.cat([dists, torch.tensor([1e10], device=dists.device).expand(dists.shape[0], 1)], dim=1)
    
    # Scale by ray direction norm
    ray_dir_norm = torch.norm(rays_d, dim=1, keepdim=True)
    dists = dists * ray_dir_norm
    
    # Convert density to alpha
    # raw_density[..., 0] is density, add noise if training
    noise = torch.randn_like(raw_density[..., 0]) * 0.01
    alpha = 1. - torch.exp(-F.relu(raw_density[..., 0] + noise) * dists)
    
    # Compute weights with numerical stability
    # weights[i] = alpha[i] * prod(1 - alpha[j] for j < i)
    ones = torch.ones_like(alpha)
    alpha_pad = torch.cat([ones[:, :1], alpha[:, :-1]], dim=1)
    accum_prod = torch.cumprod(1. - alpha_pad + 1e-10, dim=1)
    weights = alpha * accum_prod
    
    # 6. Compute outputs
    # Reshape for summation
    weights = weights.view(-1, N_samples)
    z_vals = z_vals.view(-1, N_samples)
    raw_color = raw_color.view(-1, N_samples, 3)
    
    rgb_map = torch.sum(weights.unsqueeze(-1) * raw_color, dim=1)
    depth_map = torch.sum(weights * z_vals, dim=1)
    acc_map = torch.sum(weights, dim=1)
    
    return rgb_map, depth_map, acc_map

def clamp_bounds(rays_o, rays_d, depth_priors, depth_confidences, near_bound, far_bound):
    """
    Clamps ray bounds based on depth priors and confidences.
    This is a placeholder for the specific clamping logic used in NerfingMVS.
    Typically, the prior depth d* is used to define a window [d*-delta, d*+delta]
    where delta is inversely proportional to confidence.
    """
    # Example heuristic:
    # If confidence is high, narrow window. If low, use default bounds.
    # This logic is inferred from [S1][S4, unofficial] but exact formula not provided.
    # We assume depth_priors are in the same scale as ray distances.
    
    # Normalize confidence to [0, 1] if not already
    conf = depth_confidences / (depth_confidences.max() + 1e-8)
    
    # Define a width based on confidence. High confidence -> small width.
    # Width could be a function of the depth itself to maintain relative accuracy.
    width = (1.0 - conf) * (far_bound - near_bound) + 0.1 * (far_bound - near_bound)
    
    # Center the bounds around the prior depth
    # Ensure bounds are within [near_bound, far_bound]
    eff_near = torch.clamp(depth_priors - width / 2, min=near_bound, max=far_bound)
    eff_far = torch.clamp(depth_priors + width / 2, min=near_bound, max=far_bound)
    
    # Ensure near < far
    eff_near, eff_far = torch.min(eff_near, eff_far), torch.max(eff_near, eff_far)
    
    return eff_near.unsqueeze(1), eff_far.unsqueeze(1)
```

**Edge Cases and Pitfalls:**
- **Numerical Stability:** When computing weights, add $10^{-10}$ to $(1-\alpha)$ in the cumulative product to prevent NaNs when $\alpha$ is close to 1 [S4, unofficial].
- **Division by Zero:** When computing disparity maps ($1/\text{depth}$), use $\max(10^{-10}, \text{depth})$ to avoid division by zero [S4, unofficial].
- **Scale Ambiguity:** MDE outputs are relative. The fine-tuning step using sparse COLMAP points is critical to align the scale [S2].
- **Efficiency:** The method is not suitable for real-time applications due to the iterative optimization and depth network inference [S3].

## Operating characteristics
- **Time Complexity:** Training time is significantly longer than standard NeRF due to the additional depth network fine-tuning and guided sampling overhead. The source notes the whole procedure takes about 3.5 hours on an NVIDIA GeForce RTX 2080 GPU for ScanNet scenes [S4, unofficial].
- **Memory Complexity:** Requires memory for the NeRF model, the MDE network, and storing depth priors and confidence maps for all rays. Chunked rendering is used to avoid OOM [S4, unofficial].
- **Strengths:** Improves geometry in indoor scenes with shape-radiance ambiguity by leveraging sparse SfM/MVS data and dense MDE priors [S2, S3].
- **Limitations:** Not real-time; relies on the quality of COLMAP reconstruction [S3][S4, unofficial].

## Background
NerfingMVS was introduced by Wei et al. in 2021 [S2]. It was designed to improve multi-view stereo in indoor environments where NeRFs suffer from shape-radiance ambiguity [S2]. The method combines conventional reconstruction (COLMAP) with learning-based priors (Monocular Depth Estimation) [S2, S3]. It is based on the NeRF-pytorch implementation [S4, unofficial].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Depth-Guided Optimization of Neural Radiance Fields for Indoor Multi-View Stereo, https://doi.org/10.1109/tpami.2023.3263464, fetched 2026-10-27
[S3] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S4] weiyithu/NerfingMVS, https://github.com/weiyithu/NerfingMVS, fetched 2026-10-27 (unofficial)
