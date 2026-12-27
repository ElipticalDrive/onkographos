# NeuS Volume Rendering

Also called: neus-volume-renderer

## Overview
NeuS Volume Rendering is a volume rendering method using Neural Implicit Surfaces (NeuS) that combines signed distance functions (SDF) with learned variance to compute alpha values for ray marching, supporting optional VolSDF density conversion and normal-based shading [S1, unofficial]. It distinguishes itself by using a learned inverse standard deviation parameter to compute alpha values from SDFs, allowing for differentiable rendering of soft boundaries while maintaining geometric consistency [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera parameters (view matrix $W$, projection matrix), ray origins $o$ and directions $d$, scene radius $R$, and configuration parameters (e.g., `num_samples_per_ray`, `estimator`) [S1, unofficial].
*   **Outputs:** Rendered color $C$, opacity $\alpha_{comp}$, depth $Z$, composite normal $N_{comp}$, and optionally perturbed normal $N_{perturb}$ [S1, unofficial].

**Data Structures:**
*   **Neural Network:** A Multi-Layer Perceptron (MLP) taking 3D position $x$ and viewing direction $d$ as input [S1, unofficial]. It outputs:
    *   Signed Distance Function value $sdf(x)$ [S1, unofficial].
    *   Feature vector $f(x)$ (used for color and normal computation) [S1, unofficial].
    *   Learned inverse standard deviation $\sigma^{-1}$ (via a `LearnedVariance` module) [S1, unofficial].
*   **Occupancy Grid (Optional):** If `estimator` is 'occgrid', a 3D grid of boolean flags indicating occupied space, initialized with resolution `occ_grid_res` [S1, unofficial].

**Numbered Steps:**

1.  **Configuration and Initialization:**
    *   Initialize the `LearnedVariance` module with `learned_variance_init` (default 0.3) [S1, unofficial].
    *   If `estimator` is 'occgrid', initialize an occupancy grid estimator with `roi_aabb`, `occ_grid_res` (default 32), and `levels=1` [S1, unofficial]. If `grid_prune` is False, fill `occs` and `binaries` with `True` [S1, unofficial].
    *   Calculate the render step size:
        $$ \Delta s = \frac{1.732 \times 2 \times R}{\text{num\_samples\_per\_ray}} $$
        where $R$ is the scene radius [S1, unofficial].
    *   If `estimator` is 'importance', initialize an `ImportanceEstimator` [S1, unofficial].

2.  **Sampling and Proposal Update:**
    *   Generate $N = \text{num\_samples\_per\_ray}$ samples along each ray within the near and far planes [S1, unofficial].
    *   If using an occupancy grid estimator, query the grid to skip empty space [S1, unofficial].
    *   If using an importance estimator, update the sampling distribution based on previous transmittance and loss [S1, unofficial]. During training, enable gradients for the proposal network via `proposal_requires_grad_fn`; otherwise, disable them [S1, unofficial]. If the estimator is 'proposal' (alias for importance), call `self.estimator.update_every_n_steps(trans, requires_grad, loss_scaler=1.0)` [S1, unofficial].

3.  **SDF and Variance Evaluation:**
    *   For each sample point $x_i$ on the ray, query the neural network to get $sdf_i = \text{MLP}(x_i, d_i)$ and $\sigma^{-1}_i = \text{LearnedVariance}(x_i)$ [S1, unofficial].
    *   Clamp $\sigma^{-1}$ to $[1.0 \times 10^{-6}, 1.0 \times 10^6]$ in the forward pass to prevent numerical instability [S1, unofficial].

4.  **Alpha Computation:**
    *   Compute the true cosine between the ray direction $d$ and the surface normal $n$:
        $$ \text{true\_cos} = d \cdot n $$
        [S1, unofficial].
    *   Compute the annealed cosine term `iter_cos` to handle front/back facing surfaces:
        $$ \text{iter\_cos} = -\left( \text{ReLU}\left(-\text{true\_cos} \cdot 0.5 + 0.5\right) \cdot (1.0 - \rho) + \text{ReLU}(-\text{true\_cos}) \cdot \rho \right) $$
        where $\rho$ is the `cos_anneal_ratio` [S1, unofficial].
    *   Estimate signed distances at the midpoints of the segment:
        $$ \hat{s}_{prev} = s_i - \text{iter\_cos} \cdot \Delta s \cdot 0.5 $$
        $$ \hat{s}_{next} = s_i + \text{iter\_cos} \cdot \Delta s \cdot 0.5 $$
        [S1, unofficial].
    *   Compute the cumulative distribution function (CDF) values:
        $$ F_{prev} = \sigma(\hat{s}_{prev} \cdot \sigma^{-1}) $$
        $$ F_{next} = \sigma(\hat{s}_{next} \cdot \sigma^{-1}) $$
        [S1, unofficial].
    *   The alpha value for the segment is:
        $$ \alpha_i = F_{next} - F_{prev} $$
        [G].
    *   **VolSDF Variant:** If `use_volsdf` is True, compute alpha using the VolSDF density function:
        $$ \alpha_i = \Delta s \cdot \text{volsdf\_density}(s_i, \sigma^{-1}) $$
        where:
        $$ \text{volsdf\_density}(s, \sigma^{-1}) = \sigma^{-1} \left( 0.5 + 0.5 \cdot \text{sign}(s) \cdot \expm1\left(-\frac{|s|}{1/\sigma^{-1}}\right) \right) $$
        [S1, unofficial].

5.  **Volume Rendering (Compositing):**
    *   Compute transmittance $T_i$ recursively:
        $$ T_0 = 1.0 $$
        $$ T_{i+1} = T_i \cdot (1 - \alpha_i) $$
        [G].
    *   Accumulate color $C$, depth $Z$, and opacity $\alpha_{comp}$:
        $$ C = \sum_{i=0}^{N-1} T_i \alpha_i c_i $$
        $$ Z = \sum_{i=0}^{N-1} T_i \alpha_i z_i $$
        $$ \alpha_{comp} = \sum_{i=0}^{N-1} T_i \alpha_i $$
        [G].

6.  **Normal Computation:**
    *   **Composite Normal:** Accumulate normals weighted by $\alpha_i T_i$ along the ray. Normalize the result:
        $$ N_{comp} = \text{Normalize}\left( \sum_{i=0}^{N-1} T_i \alpha_i n_i \right) $$
        [S1, unofficial].
    *   **Perturbed Normal (Optional):** If `return_normal_perturb` is True, compute a perturbed normal by evaluating the geometry network at $x_i + \epsilon$, where $\epsilon \sim \mathcal{N}(0, 10^{-2})$, and extracting the normal [S1, unofficial].

7.  **Post-Processing:**
    *   **Depth with Background:** Compute background depth $Z_{bg} = \text{camera\_distance} + R\sqrt{3}$. Final depth:
        $$ Z_{final} = Z \cdot \alpha_{comp} + (1 - \alpha_{comp}) \cdot Z_{bg} $$
        [S1, unofficial].
    *   **Disparity:** Normalize depth using `depth_normalization` with `target_min=20` and `pad_value=0` [S1, unofficial].
    *   **Visualization:** Convert normals to mask space:
        $$ \text{vis} = \frac{N_{comp} + 1.0}{2.0} \cdot \alpha_{comp} + (1 - \alpha_{comp}) \cdot N_{bg} $$
        where $N_{bg}$ is a background normal (e.g., `0.5 * torch.ones_like(comp_normal)` with `bg_normal[:, 2] = 1.0`) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
import math

def render_neus(
    positions: torch.Tensor,  # [num_rays, num_samples, 3]
    dirs: torch.Tensor,       # [num_rays, num_samples, 3]
    dists: torch.Tensor,      # [num_rays, num_samples] step sizes
    sdf_fn: callable,         # Returns (sdf, normal, color)
    variance_fn: callable,    # Returns inv_std from sdf
    use_volsdf: bool = False,
    cos_anneal_ratio: float = 0.0,
    radius: float = 1.0,
    camera_distances: torch.Tensor = None,
    c2w: torch.Tensor = None,
    return_normal_perturb: bool = False,
    return_comp_normal: bool = False
):
    # 1. Query network
    sdf, normal, color = sdf_fn(positions)
    inv_std = variance_fn(sdf)
    
    # Clamp inv_std for stability [S1, unofficial]
    inv_std = inv_std.clamp(1e-6, 1e6)
    
    # 2. Compute true_cos and iter_cos [S1, unofficial]
    true_cos = (dirs * normal).sum(dim=-1, keepdim=True)
    relu_term1 = F.relu(-true_cos * 0.5 + 0.5)
    relu_term2 = F.relu(-true_cos)
    iter_cos = -(relu_term1 * (1.0 - cos_anneal_ratio) + relu_term2 * cos_anneal_ratio)
    
    # 3. Estimated SDFs at segment midpoints [S1, unofficial]
    dists_exp = dists.unsqueeze(-1)
    sdf_exp = sdf.unsqueeze(-1)
    estimated_next_sdf = sdf_exp + iter_cos * dists_exp * 0.5
    estimated_prev_sdf = sdf_exp - iter_cos * dists_exp * 0.5
    
    # 4. Alpha computation [S1, unofficial]
    inv_std_exp = inv_std.unsqueeze(-1)
    if use_volsdf:
        inv_std_clamped = inv_std_exp.clamp(0.0, 80.0)
        beta = 1.0 / inv_std_clamped
        volsdf_density = inv_std_clamped * (0.5 + 0.5 * torch.sign(sdf_exp) * torch.expm1(-torch.abs(sdf_exp) / beta))
        alpha = dists_exp * volsdf_density
    else:
        prev_cdf = torch.sigmoid(estimated_prev_sdf * inv_std_exp)
        next_cdf = torch.sigmoid(estimated_next_sdf * inv_std_exp)
        alpha = next_cdf - prev_cdf
        
    alpha = alpha.clamp(0.0, 1.0)
    
    # 5. Volume Rendering (Compositing) [G]
    alpha_1m = 1.0 - alpha + 1e-10
    T = torch.cat([torch.ones_like(alpha_1m[:, :1, :]), torch.cumprod(alpha_1m[:, :-1, :], dim=1)], dim=1)
    weights = alpha * T
    
    composite_color = (weights * color).sum(dim=1)
    composite_opacity = weights.sum(dim=1)
    
    cumulative_dists = torch.cumsum(dists, dim=1)
    composite_depth = (weights * cumulative_dists).sum(dim=1)
    
    # 6. Composite Normal [S1, unofficial]
    composite_normal = (weights * normal).sum(dim=1)
    composite_normal = F.normalize(composite_normal, dim=-1)
    
    # 7. Perturbed Normal (Optional) [S1, unofficial]
    perturbed_normal = None
    if return_normal_perturb:
        noise = torch.randn_like(positions) * 1e-2
        perturbed_pos = positions + noise
        _, perturbed_normal, _ = sdf_fn(perturbed_pos)
        perturbed_normal = F.normalize(perturbed_normal, dim=-1)
        
    # 8. Post-Processing [S1, unofficial]
    if camera_distances is not None:
        depth_bg_max = camera_distances.reshape(-1, 1, 1) + radius * math.sqrt(3)
        composite_depth = composite_depth * composite_opacity + (1.0 - composite_opacity) * depth_bg_max
        
    vis_normal = None
    if return_comp_normal:
        bg_normal = 0.5 * torch.ones_like(composite_normal)
        bg_normal[:, 2] = 1.0
        vis_normal = (composite_normal + 1.0) / 2.0 * composite_opacity + (1.0 - composite_opacity) * bg_normal
        
    return {
        'color': composite_color,
        'opacity': composite_opacity,
        'depth': composite_depth,
        'normal': composite_normal,
        'normal_perturb': perturbed_normal,
        'vis_normal': vis_normal
    }
```

**Parameters:**
*   `num_samples_per_ray`: int = 512. Number of samples taken per ray during rendering [S1, unofficial].
*   `eval_chunk_size`: int = 160000. Batch size for evaluating geometry/material in chunks to manage memory [S1, unofficial].
*   `learned_variance_init`: float = 0.3. Initial value for the learned inverse standard deviation (variance) parameter [S1, unofficial].
*   `cos_anneal_end_steps`: int = 0. Number of steps over which the cosine annealing ratio grows from 0 to 1 [S1, unofficial].
*   `use_volsdf`: bool = False. If True, uses VolSDF density function instead of the standard NeuS alpha estimation [S1, unofficial].
*   `occ_grid_res`: int = 32. Resolution of the occupancy grid estimator [S1, unofficial].
*   `depth_norm_radius`: float = 1.0. Radius used for depth normalization calculations [S1, unofficial].
*   `near_plane`: float = 0.0. Near clipping plane distance [S1, unofficial].
*   `far_plane`: float = 1e10. Far clipping plane distance [S1, unofficial].
*   `estimator`: str = 'occgrid'. Type of sampling estimator, either 'occgrid' or 'importance' [S1, unofficial].
*   `grid_prune`: bool = True. If True, prunes the occupancy grid during training [S1, unofficial].
*   `prune_alpha_threshold`: bool = True. Flag for alpha threshold pruning [S1, unofficial].
*   `num_samples_per_ray_importance`: int = 64. Number of importance samples per ray [S1, unofficial].
*   `return_comp_normal`: bool = False. If True, computes and returns composite normal maps [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Numerical Instability:** `inv_std` must be clamped. In `volsdf_density`, it is clamped to $[0.0, 80.0]$ to prevent `expm1` overflow/underflow. In the forward pass, it is clamped to $[1.0 \times 10^{-6}, 1.0 \times 10^6]$ [S1, unofficial].
*   **Boundary Conditions:** The `iter_cos` calculation handles front/back facing surfaces to ensure stable integration across the surface [S1, unofficial].
*   **Empty Space:** If using an occupancy grid, empty space should be skipped to save computation. If `grid_prune` is False, the grid is fully populated, which may be inefficient for large scenes [S1, unofficial].

## Subtopics

### [NeuS Rendering and Loss Computation](25140-neus-rendering-and-loss-computation.md)
A training methodology that combines volume rendering with SDFs, using Eikonal regularization, bias loss, and feature loss to reconstruct 3D geometry and appearance.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] tet-splatting, https://github.com/LogosIntelligenceLab/tet-splatting, fetched 2026-11-08 (unofficial)
