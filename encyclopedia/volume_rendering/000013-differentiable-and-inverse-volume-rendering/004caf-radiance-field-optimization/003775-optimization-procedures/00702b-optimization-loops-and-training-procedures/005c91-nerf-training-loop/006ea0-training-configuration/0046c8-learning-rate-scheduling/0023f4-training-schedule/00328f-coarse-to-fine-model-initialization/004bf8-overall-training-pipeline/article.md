# Overall Training Pipeline

Also called: UP-NeRF training, coarse-to-fine with scheduling

## Overview
This pipeline defines the end-to-end training procedure for unconstrained neural radiance fields, specifically integrating pose estimation, transient artifact handling, and hierarchical sampling [S1, unofficial]. It solves the problem of training NeRFs on unposed, internet-scale image collections where initial camera poses are unknown and images contain transient objects (e.g., people, vehicles) [S1, unofficial]. It distinguishes itself from standard NeRF training by jointly optimizing camera poses and scene representation using a coarse-to-fine hierarchical sampling strategy, while explicitly decoupling transient artifacts via a dedicated transient network and depth-supervised scheduling [S1, unofficial].

## How it works
**Inputs:** A set of unordered, unposed images $I_u$; initial camera poses $P$ (typically identity); monocular depth estimates $D$ (from DPT [S1, unofficial]); deep features $F$ (from DINO [S1, unofficial]).
**Outputs:** Optimized camera poses $P^*$, scene representation (NeRF MLPs), and transient network parameters [S1, unofficial].

**Data Structures:**
1. **NeRF Model:** Two MLPs (coarse and fine) mapping $(x, d)$ to density $\sigma$ and color $\hat{C}$ [S1, unofficial].
2. **Transient Network ($T$):** MLP mapping $(x, d)$ to transient color $\hat{C}_i$, transient alpha $\alpha(\tau)$, and confidence weight $W_{depth}$ [S1, unofficial].
3. **Pose Parameters:** Per-image rotation and translation vectors [S1, unofficial].
4. **Depth Factors:** Per-image scaling $s_i$ and bias $t_i$ for depth supervision [S1, unofficial].

**Parameters:**
* Total iterations: 600,000 [S1, unofficial].
* Rays per step: 2,048 randomly sampled pixels [S1, unofficial].
* Sampling points per ray: 128 for both coarse and fine models [S1, unofficial].
* Learning rate (NeRF, TransientNet): $5 \times 10^{-4}$ decaying to $5 \times 10^{-5}$ [S1, unofficial].
* Learning rate (Pose, Depth factors): $2 \times 10^{-3}$ decaying to $1 \times 10^{-3}$ [S1, unofficial].
* Optimizer: Adam [S1, unofficial].
* Depth loss weight $\lambda_d$: 0.001 [S1, unofficial].
* Scheduling bounds $u=0.1, v=0.5$ [S1, unofficial].

**Steps:**
1. **Initialization:** Set all camera poses to identity transformation [S1, unofficial]. Extract deep features and monocular depth offline [S1, unofficial].
2. **Loss Composition:** Compute the total loss $\mathcal{L}$ combining RGB, feature, and depth losses, modulated by a scheduling factor $w_{u,v}$ [S1, unofficial]:
   $$ \mathcal{L} = w_{u,v} \mathcal{L}_{rgb} + (1 - w_{u,v}) (\mathcal{L}_{feat} + \lambda_d \mathcal{L}_{depth}) $$
   The factor $w_{u,v}$ transitions from 1 to 0 as training progresses, shifting reliance from depth/feature supervision to RGB reconstruction [S1, unofficial].
3. **Coarse Model Rendering:** Render the coarse view $\hat{C}_i(r)$ using the coarse NeRF [S1, unofficial]. Crucially, use **detached** transient outputs $\alpha(\tau)$ and $\hat{C}_i(\tau)$ to prevent transient network gradients from affecting the coarse NeRF directly [S1, unofficial]. The coarse RGB loss is:
   $$ \mathcal{L}_{coarse\_rgb} = \frac{1}{2} \| \hat{C}_i(r) - C_i(r) \|_2^2 $$
   Uncertainty is not used in the coarse model [S1, unofficial].
4. **Fine Model Sampling:** Compose the sample set for the fine model [S1, unofficial]. Unlike standard NeRF which uses only coarse density $\sigma$, this pipeline uses both the shared density $\sigma$ and the candidate density $\sigma_i$ (from the transient head) [S1, unofficial]. The usage depends on $w_{u,v}$: at the start, both are used; as $w_{u,v} \to 0$, only $\sigma$ is used [S1, unofficial].
5. **Fine Model Rendering & Loss:** Render the fine view [S1, unofficial]. Compute $\mathcal{L}_{rgb}$ using the fine model's output [S1, unofficial]. Detach the transient confidence weight $W_{depth}$ to prevent its parameters from affecting the NeRF directly [S1, unofficial].
6. **Optimization:** Update all parameters (NeRF, TransientNet, Poses, Depth factors) using the computed gradients [S1, unofficial]. TransientNet is optimized using the fine model alone [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def sample_rays(images, count=2048):
    """Randomly sample pixel coordinates and construct rays."""
    # Standard ray sampling from image grid
    return torch.rand(count, 4)  # [x, y, dx, dy]

def sample_points_along_rays(rays, num_points=128, density_fn=None):
    """Inverse CDF sampling along rays using the provided density function."""
    # Standard volumetric rendering sampling [G]
    depths = torch.sort(torch.rand(num_points, 1) * 2.0)[0]  # Placeholder depth bounds
    return torch.rand(num_points, 3), depths

def compute_scheduling_factor(step, total_steps=600000, u=0.1, v=0.5):
    """Linear decay from 1.0 to 0.0 between progress u and v."""
    progress = step / total_steps
    if progress <= u:
        return 1.0
    elif progress >= v:
        return 0.0
    return 1.0 - (progress - u) / (v - u)

def compute_depth_loss(poses, factors, rays, mono_depths):
    """Render depth and compare with scaled monocular depth."""
    rendered_depth = render_depth(poses, rays)  # Standard depth projection [G]
    return torch.mean((rendered_depth - (factors['s'] * mono_depths + factors['t']))**2)

def compute_feature_loss(rays, deep_features):
    """Render deep features and compare with DINO features."""
    rendered_feat = render_features(rays)  # Standard feature projection [G]
    return torch.mean((rendered_feat - deep_features)**2)

# Initialization
nerf_coarse = MLP()
nerf_fine = MLP()
transient_net = MLP()
poses = [torch.eye(3, 4) for _ in images]
depth_factors = [{'s': 1.0, 't': 0.0} for _ in images]
optimizer_nerf = torch.optim.Adam(list(nerf_coarse.parameters()) + list(nerf_fine.parameters()), lr=5e-4)
optimizer_transient = torch.optim.Adam(transient_net.parameters(), lr=5e-4)
optimizer_pose = torch.optim.Adam(poses + depth_factors, lr=2e-3)

for step in range(600000):
    # 1. Sample rays
    rays = sample_rays(images, 2048)

    # 2. Compute scheduling factor
    w_uv = compute_scheduling_factor(step)

    # 3. Coarse Model Pass
    coarse_pts, coarse_depths = sample_points_along_rays(rays, 128, nerf_coarse.sigma)
    with torch.no_grad():
        coarse_trans_out = transient_net(coarse_pts)
        alpha_tau = coarse_trans_out.alpha.detach()
        C_i_tau = coarse_trans_out.C.detach()
    coarse_color = nerf_coarse.render(coarse_pts, alpha=alpha_tau, C=C_i_tau)
    L_coarse_rgb = 0.5 * torch.mean((coarse_color - ground_truth_color)**2)

    # 4. Fine Model Sampling
    # Combine densities based on scheduling factor
    combined_density = lambda x: w_uv * transient_net.sigma_i(x) + (1 - w_uv) * nerf_coarse.sigma(x)
    fine_pts, fine_depths = sample_points_along_rays(rays, 128, combined_density)

    # 5. Fine Model Pass
    fine_color = nerf_fine.render(fine_pts)
    L_rgb = torch.mean((fine_color - ground_truth_color)**2)
    fine_trans_out = transient_net(fine_pts)
    W_depth = fine_trans_out.W_depth.detach()  # Manually detached [S1, unofficial]

    # 6. Auxiliary Losses
    L_depth = compute_depth_loss(poses, depth_factors, rays, monocular_depths)
    L_feat = compute_feature_loss(rays, deep_features)

    # 7. Total Loss
    L = w_uv * L_rgb + (1 - w_uv) * (L_feat + 0.001 * L_depth)

    # 8. Backward & Update
    optimizer_nerf.zero_grad()
    optimizer_transient.zero_grad()
    optimizer_pose.zero_grad()

    L.backward()

    # Linear LR decay
    lr_nerf = 5e-4 - (5e-4 - 5e-5) * (step / 600000)
    lr_pose = 2e-3 - (2e-3 - 1e-3) * (step / 600000)
    optimizer_nerf.param_groups[0]['lr'] = lr_nerf
    optimizer_transient.param_groups[0]['lr'] = lr_nerf
    optimizer_pose.param_groups[0]['lr'] = lr_pose

    optimizer_nerf.step()
    optimizer_transient.step()
    optimizer_pose.step()
```

## Subtopics

### [LU-NeRF Architecture and Training](17167-lu-nerf-architecture-and-training.md)
LU-NeRF estimates camera poses and neural scene representations from unordered, unposed image collections by processing them as local mini-scenes before global synchronization. It differs from prior unposed NeRF methods by operating in the general SE(3) pose setting without restrictive pose priors, using a compact view-independent 4-layer MLP without positional encoding, and resolving mirror-symmetry ambiguities through a dedicated secondary training stage.

## Operating characteristics
* **Time Complexity:** Not given in the sources [S1, unofficial].
* **Memory Complexity:** Not given in the sources [S1, unofficial].
* **Strengths:** Not given in the sources [S1, unofficial].
* **Limitations:** Not given in the sources [S1, unofficial].
* **When to use:** Not given in the sources [S1, unofficial].
* **When not to use:** Not given in the sources [S1, unofficial].

## Background
Originated in the UP-NeRF paper (2023) [S1, unofficial]. It builds on the BARF (Blending Artificially Realistic Feature) coarse-to-fine strategy [S1, unofficial] and NeRF-W [S1, unofficial], adapting them for unconstrained datasets. It addresses the limitations of prior methods that failed to converge when naively combining pose estimation with other enhancements [S1, unofficial].

## Sources
[S1] UP-NeRF: Unconstrained Pose-Prior-Free Neural Radiance Fields, https://arxiv.org/abs/2311.03784v2, fetched 2026-10-26 (unofficial)
