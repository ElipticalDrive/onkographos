# 2DGS Per-Scene Fitting
## Overview
2DGS Per-Scene Fitting is an optimization procedure that fits 2D Gaussian Splatting parameters (means, scales, quaternions, opacities, and spherical harmonic coefficients) to a specific scene using Structure-from-Motion (SfM) initialization and multi-view photometric and normal losses [S1, unofficial]. It builds on [Fixed-N Single-Image Optimization](24713-fixed-n-single-image-optimization.md) by extending gradient accumulation and loss computation to multiple views [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - `means_init`: $(N, 3)$ tensor of world-space point positions from SfM/UCO3D [S1, unofficial].
  - `sh0_init`: $(N, 3)$ tensor of SH-0 (base color) coefficients from SfM/UCO3D [S1, unofficial].
  - `view_data`: List of tuples, each containing `(vmats, K, gt_image, fg_mask, gt_normals, h, w)` representing the views used for evaluation and training [S1, unofficial].
  - `step_counts`: Sorted list of integers specifying the optimization steps at which to save checkpoints [S1, unofficial].
  - `loss_cfg`: A configuration object containing loss weights (e.g., `lambda_normal`) and settings (`normal_region`, `normal_loss_type`) [S1, unofficial].
  - `device`: The torch device for computation.
- **Outputs:**
  - A dictionary mapping each step count in `step_counts` to a tuple `(GaussianSplats, cumulative_fit_ms)`, where `GaussianSplats` contains the optimized parameters and `cumulative_fit_ms` is the time taken to reach that checkpoint [S1, unofficial].

**Data Structures:**
The `GaussianSplats` object stores the following fields:
- `means`: $(N, 3)$ tensor, world-space positions.
- `sh0`: $(N, 3)$ tensor, SH-0 coefficients.
- `scales`: $(N, 3)$ tensor. For 2DGS, the first two columns are learned log-scales, and the third column is a dummy zero column (ignored by the renderer) [S1, unofficial].
- `quats`: $(N, 4)$ tensor, unit quaternions representing orientation.
- `opacities`: $(N,)$ tensor, stored as logits.
- `shN`: Not used (None).
- `fg_mask`: Not used (None).

**Algorithm Steps:**
1. **Initialization:**
   - Clone `means_init` and `sh0_init` to device, setting `requires_grad=True` [S1, unofficial].
   - Initialize `log_scales_p` as an $(N, 2)$ tensor filled with $-3.5$ (corresponding to $\exp(-3.5) \approx 0.03$ world units) [S1, unofficial].
   - Initialize `quats_raw` as an $(N, 4)$ tensor with identity quaternions $[1.0, 0.0, 0.0, 0.0]$ per point, setting `requires_grad=True` [S1, unofficial].
   - Initialize `logit_ops_p` as an $(N,)$ tensor filled with $-4.0$ (corresponding to $\text{sigmoid}(-4) \approx 0.018$ opacity) [S1, unofficial].
   - Construct current splats by concatenating `log_scales_p` with a zero column of shape $(N, 1)$ to form $(N, 3)$ scales, and creating a `GaussianSplats` object with these parameters [S1, unofficial].
2. **Optimization Loop:**
   - Iterate `step` from $1$ to $\max(\text{step\_counts})$ [S1, unofficial].
   - Zero optimizer gradients.
   - Initialize `total_loss = 0.0`.
   - For each view in `view_data`:
     - Extract `vmats`, `K`, `gt_image`, `fg_mask`, `gt_normals`, `h`, `w` [S1, unofficial].
     - If `use_normals` (i.e., `loss_cfg.lambda_normal > 0`):
       - Render the view using the current splats with `output_type='2dgs'` and `ret_normals=True` to obtain `rendered_image` and `rendered_normals_world` [S1, unofficial].
       - Transform `rendered_normals_world` to camera space using `vmats` to get `normals_cam` [S1, unofficial].
       - Compute `depth_valid` mask: `gt_normals.norm(dim=1) > 0.5` [S1, unofficial].
       - Compute `normal_mask`:
         - If `loss_cfg.normal_region == NormalRegion.foreground`: `normal_mask = (fg_mask > 0.5).float() * depth_valid` [S1, unofficial].
         - Else: `normal_mask = depth_valid` [S1, unofficial].
       - Compute photometric loss: `photo_loss = _photometric_loss(rendered_image, gt_image, fg_mask, loss_cfg)` [S1, unofficial].
       - Compute normal loss `nloss`:
         - If `loss_cfg.normal_loss_type == NormalLossType.cosine`:
           - `dot = sum(normals_cam * gt_normals, dim=-1).clamp(-1.0, 1.0)` [S1, unofficial].
           - `nloss = mean((1.0 - dot) * normal_mask)` [S1, unofficial].
         - Else (L1):
           - `nloss = mean(|normals_cam * normal_mask - gt_normals * normal_mask|)` [S1, unofficial].
       - `view_loss = photo_loss + loss_cfg.lambda_normal * nloss` [S1, unofficial].
     - Else (no normals):
       - Render the view with `output_type='2dgs'` (no normals) [S1, unofficial].
       - `view_loss = _photometric_loss(rendered_image, gt_image, fg_mask, loss_cfg)` [S1, unofficial].
     - Add `view_loss / n_views` to `total_loss`, where `n_views` is the total number of views [S1, unofficial].
   - Backpropagate `total_loss` [S1, unofficial].
   - Call `optimizer.step()` [S1, unofficial].
   - If `step` is in `step_counts`:
     - Synchronize CUDA [S1, unofficial].
     - Record elapsed time [S1, unofficial].
     - Detach and clone parameters to create a checkpoint `GaussianSplats` object [S1, unofficial].
     - Store in the result dictionary [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.optim
import time

def _fit_2dgs_scene(means_init, sh0_init, view_data, step_counts, device, loss_cfg):
    N = means_init.shape[0]
    use_normals = loss_cfg.lambda_normal > 0
    n_views = len(view_data)

    # Initialize parameters
    means_p = means_init.clone().to(device).requires_grad_(True)
    sh0_p = sh0_init.clone().to(device).requires_grad_(True)
    log_scales_p = torch.full((N, 2), -3.5, device=device, requires_grad=True)
    quats_p = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(N, -1).requires_grad_(True)
    logit_ops_p = torch.full((N,), -4.0, device=device, requires_grad=True)

    # Create initial splats
    scales_p = torch.cat([log_scales_p, torch.zeros(N, 1, device=device)], dim=-1)
    splats = _GaussianSplats(means_p, sh0_p, scales_p, quats_p, logit_ops_p)

    # Initialize optimizer with specific learning rates
    optimizer = torch.optim.Adam([
        {'params': [means_p], 'lr': 1e-4},
        {'params': [sh0_p], 'lr': 2.5e-3},
        {'params': [log_scales_p], 'lr': 5e-3},
        {'params': [quats_p], 'lr': 1e-3},
        {'params': [logit_ops_p], 'lr': 5e-2}
    ])

    checkpoints = {}
    start_time = time.time()

    for step in range(1, max(step_counts) + 1):
        optimizer.zero_grad()
        total_loss = 0.0

        for vmats, K, gt_image, fg_mask, gt_normals, h, w in view_data:
            if use_normals:
                # Standard 2DGS differentiable rasterizer [G]
                rendered_image, rendered_normals_world = _render_view(splats, vmats, K, h, w, output_type='2dgs', ret_normals=True)
                normals_cam = torch.matmul(rendered_normals_world, vmats[:3, :3].transpose(0, 1))

                depth_valid = (gt_normals.norm(dim=1) > 0.5)
                if loss_cfg.normal_region == 'foreground':
                    normal_mask = (fg_mask > 0.5).float() * depth_valid
                else:
                    normal_mask = depth_valid

                photo_loss = torch.mean(torch.abs(rendered_image - gt_image) * fg_mask)

                if loss_cfg.normal_loss_type == 'cosine':
                    dot = torch.sum(normals_cam * gt_normals, dim=-1).clamp(-1.0, 1.0)
                    nloss = torch.mean((1.0 - dot) * normal_mask)
                else:
                    nloss = torch.mean(torch.abs(normals_cam * normal_mask - gt_normals * normal_mask))

                view_loss = photo_loss + loss_cfg.lambda_normal * nloss
            else:
                rendered_image = _render_view(splats, vmats, K, h, w, output_type='2dgs')
                view_loss = torch.mean(torch.abs(rendered_image - gt_image) * fg_mask)

            total_loss += view_loss / n_views

        total_loss.backward()
        optimizer.step()

        if step in step_counts:
            torch.cuda.synchronize()
            fit_ms = (time.time() - start_time) * 1000
            ckpt_splats = _GaussianSplats(
                means_p.detach().clone(),
                sh0_p.detach().clone(),
                torch.cat([log_scales_p.detach().clone(), torch.zeros(N, 1, device=device)], dim=-1),
                quats_p.detach().clone(),
                logit_ops_p.detach().clone()
            )
            checkpoints[step] = (ckpt_splats, fit_ms)

    return checkpoints

class _GaussianSplats:
    def __init__(self, means, sh0, scales, quats, opacities):
        self.means = means
        self.sh0 = sh0
        self.scales = scales
        self.quats = quats
        self.opacities = opacities

def _render_view(splats, vmats, K, h, w, output_type, ret_normals=False):
    # Standard 2DGS differentiable rasterizer [G]
    return torch.zeros(3, h, w, device=vmats.device), torch.zeros(h, w, 3, device=vmats.device) if ret_normals else None
```

**Parameters:**
- Learning rates: `means_p` = $10^{-4}$, `sh0_p` = $2.5 \times 10^{-3}$, `log_scales_p` = $5 \times 10^{-3}$, `quats_p` = $10^{-3}$, `logit_ops_p` = $5 \times 10^{-2}$ [S1, unofficial].
- Initial log-scales: $-3.5$ [S1, unofficial].
- Initial logit-opacities: $-4.0$ [S1, unofficial].

**Pitfalls:**
- 2DGS uses only 2 learned scales (`log_scales[:, :2]`). The third column of the `scales` tensor is a dummy zero column and is ignored by the renderer [S1, unofficial].
- Normal loss computation requires valid ground truth normals (`gt_normals.norm(dim=1) > 0.5`) [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of optimization steps and the number of views per step. Each step involves rendering all views and computing losses [S1, unofficial].
- **Memory Complexity:** Linear with respect to the number of Gaussians $N$ and the number of views, as gradients and intermediate renderings are stored [S1, unofficial].
- **Performance:** Typically optimized for 500, 1000, or 1500 steps [S1, unofficial]. Caching allows subsequent runs to be instant [S1, unofficial].
- **Strengths:** Provides a strong baseline for per-scene reconstruction using 2DGS, leveraging both photometric and normal information for better geometric accuracy [S1, unofficial].
- **Limitations:** Requires SfM initialization and ground truth normals for the normal loss component. The number of Gaussians $N$ is fixed during optimization [S1, unofficial].

## Background
2DGS Per-Scene Fitting is part of the radiance-field-project repository [S1, unofficial]. It is designed to fit 2D Gaussian Splatting parameters to scenes from the UCO3D dataset, using SfM initialization [S1, unofficial]. The method is used for evaluation benchmarks and as a baseline for comparing learned radiance field models [S1, unofficial].

## Sources
[S1] nikolasrieger/radiance-field-project, https://github.com/nikolasrieger/radiance-field-project, fetched 2026-11-08 (unofficial)
