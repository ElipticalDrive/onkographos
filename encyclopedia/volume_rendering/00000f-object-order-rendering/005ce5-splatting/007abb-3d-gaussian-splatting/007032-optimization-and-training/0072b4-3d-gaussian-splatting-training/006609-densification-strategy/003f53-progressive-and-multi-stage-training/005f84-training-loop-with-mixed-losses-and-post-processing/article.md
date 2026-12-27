# Training Loop with Mixed Losses and Post-Processing

Also called: Mixed Loss Training Loop, Post-Processing Training Step

## Overview
This method defines the iterative optimization cycle for 3D Gaussian Splatting, combining photometric reconstruction, depth supervision, and regularization terms into a unified loss function [S1, unofficial]. It distinguishes itself from sibling methods by explicitly handling multi-channel rendering, bilateral grid appearance refinement, and visibility-aware Adam optimization within a single training step [S1, unofficial].

## How it works
**Inputs:**
- Current training step index ($step$) [S1, unofficial].
- Gaussian splat parameters: means, scales, quaternions, opacities, and spherical harmonic coefficients stored in `splats` [S1, unofficial].
- Camera parameters and ground-truth images ($I_{gt}$) [S1, unofficial].
- Optional ground-truth depth maps ($D_{gt}$) [S1, unofficial].
- Configuration flags: $cfg.sh\_degree\_interval$, $cfg.sh\_degree$, $cfg.depth\_loss$, $cfg.use\_bilateral\_grid$, $cfg.random\_bkgd$, $cfg.use\_l1\_for\_real\_samples$, $cfg.ssim\_lambda$, $cfg.depth\_lambda$, $cfg.opacity\_reg$, $cfg.scale\_reg$, $cfg.visible\_adam$, $cfg.packed$, $cfg.save\_ply$, $cfg.app\_opt$ [S1, unofficial].
- Rasterizer output `info` containing `radii`, `gaussian_ids`, and `alphas` [S1, unofficial].
- Optional bilateral grid structure `bil_grids` and appearance module `app_module` [S1, unofficial].

**Outputs:**
- Updated Gaussian parameters and optimizer states [S1, unofficial].
- Optional PLY file export [S1, unofficial].

**Data Structures:**
- `splats`: Dictionary or tensor group containing means, scales, quats, opacities, and SH coefficients [S1, unofficial].
- `info`: Dictionary returned by the rasterizer, containing `radii` (visibility mask), `gaussian_ids` (packed indices), and `alphas` (transparency) [S1, unofficial].
- `bil_grids`: Optional bilateral grid structure for appearance refinement [S1, unofficial].

**Numbered Steps:**

1.  **Spherical Harmonic Degree Selection:**
    Calculate the active SH degree for the current step to progressively enable higher-frequency appearance details:
    $$
    sh\_degree\_to\_use = \min\left(\left\lfloor \frac{step}{cfg.sh\_degree\_interval} \right\rfloor, cfg.sh\_degree\right)
    $$
    [S1, unofficial]

2.  **Rasterization:**
    Rasterize the 3D Gaussians to the image plane. If $cfg.depth\_loss$ is true, render mode is set to 'RGB+ED' (RGB + Estimated Depth); otherwise, 'RGB' [S1, unofficial].

3.  **Render Decomposition:**
    Split the rendered output tensor. If the render has 4 channels (RGB+D):
    $$
    colors = renders[..., 0:3], \quad depths = renders[..., 3:4]
    $$
    Otherwise:
    $$
    colors = renders, \quad depths = \text{None}
    $$
    [S1, unofficial]

4.  **Bilateral Grid Slicing (Optional):**
    If $cfg.use\_bilateral\_grid$ is true, compute grid coordinates $grid\_xy$ from the camera view. Apply bilateral grid slicing to refine colors:
    $$
    colors = \text{slice}(self.bil\_grids, grid\_xy, colors, image\_ids)["rgb"]
    $$
    [S1, unofficial]

5.  **Random Background Compositing (Optional):**
    If $cfg.random\_bkgd$ is true, generate a random background color $bkgd \sim \mathcal{U}(0,1)$ with shape $(1,3)$. Composite the foreground render against this background:
    $$
    colors = colors + bkgd \cdot (1.0 - alphas)
    $$
    [S1, unofficial]

6.  **Pre-Backward Strategy Step:**
    Call `strategy.step_pre_backward(params, optimizers, state, step, info)` [S1, unofficial].

7.  **Reconstruction Loss Calculation:**
    Check if any valid samples exist (`not is_nerf_sample.any()`) [S1, unofficial]. Compute the photometric loss:
    - If $cfg.use\_l1\_for\_real\_samples$ is true, use L1 loss; otherwise, use L2 loss. Let this be $real\_recon\_loss$.
    - Compute Structural Similarity (SSIM) loss: $ssimloss$.
    - Combine:
    $$
    loss = real\_recon\_loss \cdot (1.0 - cfg.ssim\_lambda) + ssimloss \cdot cfg.ssim\_lambda
    $$
    [S1, unofficial]

8.  **Depth Loss Calculation (Optional):**
    If $cfg.depth\_loss$ is true and valid samples exist:
    - Normalize 3D points to $[-1, 1]$ coordinate space.
    - Sample depths from the ground-truth depth map $D_{gt}$ using bilinear interpolation.
    - Compute disparity from rendered depths: $disp = 1.0 / depths$ (where $depths > 0$).
    - Compute L1 loss between predicted and ground-truth disparity, scaled by scene scale:
    $$
    depthloss = F.l1\_loss(disp, 1.0 / depths\_gt) \cdot self.scene\_scale
    $$
    - Add to total loss:
    $$
    loss += depthloss \cdot cfg.depth\_lambda
    $$
    [S1, unofficial]

9.  **Bilateral Grid Total Variation (Optional):**
    If $cfg.use\_bilateral\_grid$ is true, add a total variation regularization term to prevent noisy grid artifacts:
    $$
    tvloss = 10 \cdot \text{total\_variation\_loss}(self.bil\_grids.grids)
    $$
    $$
    loss += tvloss
    $$
    [S1, unofficial]

10. **Opacity Regularization (Optional):**
    If $cfg.opacity\_reg > 0.0$, add a penalty on the mean sigmoid-transformed opacity to encourage transparency where appropriate:
    $$
    loss += cfg.opacity\_reg \cdot \text{mean}(\sigma(self.splats["opacities"]))
    $$
    [S1, unofficial]

11. **Scale Regularization (Optional):**
    If $cfg.scale\_reg > 0.0$, add a penalty on the mean exponential scale to prevent explosion:
    $$
    loss += cfg.scale\_reg \cdot \text{mean}(\exp(self.splats["scales"]))
    $$
    [S1, unofficial]

12. **Backward Pass:**
    Compute gradients:
    $$
    loss.backward()
    $$
    [S1, unofficial]

13. **Visibility Mask Computation (Optional):**
    If $cfg.visible\_adam$ is true, compute a mask to zero out gradients for invisible Gaussians:
    - If $cfg.packed$ is true: Create a zero tensor of shape equal to the number of opacities. Scatter 1s at indices `info["gaussian_ids"]`.
    - Else: Mask is `(info["radii"] > 0).all(-1).any(0)`.
    [S1, unofficial]

14. **Optimizer Step:**
    - If $cfg.visible\_adam$ is true, pass the `visibility_mask` to the optimizer: `optimizer.step(visibility_mask)`.
    - Else: `optimizer.step()`.
    - Zero gradients with `set_to_none=True`.
    - Step pose optimizers and bilateral grid optimizers, zeroing their gradients.
    [S1, unofficial]

15. **Scheduler Step:**
    Update learning rate schedulers: `schedulers.step()` [S1, unofficial].

16. **Post-Backward Strategy Step:**
    Call `strategy.step_post_backward`.
    - If `DefaultStrategy`: pass `packed=cfg.packed`.
    - If `MCMCStrategy`: pass `lr=schedulers[0].get_last_lr()[0]`.
    [S1, unofficial]

17. **PLY Export (Optional):**
    If saving is enabled (`step` in `cfg.ply_steps` or `step == max_steps - 1` and `cfg.save_ply`):
    - If $cfg.app\_opt$ is true: Bake appearance by evaluating the appearance module at the origin (view directions = zeros), add `self.splats["colors"]`, apply sigmoid, convert to SH0, and create empty SHN tensors.
    - Else: Use `self.splats["sh0"]` and `self.splats["shN"]` directly.
    - Export splats with means, scales, quats, opacities, sh0, shN.
    [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def training_step(step, splats, cameras, gt_images, gt_depths, cfg, strategy, optimizer, pose_optimizer, bil_grid_optimizer, scheduler, max_steps, scene_scale, is_nerf_sample, image_ids):
    # 1. SH Degree
    sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)
    
    # 2. Rasterize
    render_mode = 'RGB+ED' if cfg.depth_loss else 'RGB'
    renders, alphas, info = rasterize(splats, cameras, render_mode)
    
    # 3. Decompose
    if renders.shape[-1] == 4:
        colors = renders[..., 0:3]
        depths = renders[..., 3:4]
    else:
        colors = renders
        depths = None
        
    # 4. Bilateral Grid
    if cfg.use_bilateral_grid:
        grid_xy = compute_camera_grid_coordinates(cameras)
        colors = apply_bilateral_grid_slice(bil_grids, grid_xy.expand(colors.shape[0], -1, -1, -1), colors, image_ids.unsqueeze(-1))["rgb"]
        
    # 5. Random Background
    if cfg.random_bkgd:
        bkgd = torch.rand(1, 3, device=colors.device)
        colors = colors + bkgd * (1.0 - alphas)
        
    # 6. Pre-Backward
    strategy.step_pre_backward(splats, optimizer, None, step, info)
    
    # 7. Reconstruction Loss
    if not is_nerf_sample.any():
        if cfg.use_l1_for_real_samples:
            real_recon_loss = F.l1_loss(colors, gt_images)
        else:
            real_recon_loss = F.mse_loss(colors, gt_images)
        ssimloss = compute_ssim_loss(colors, gt_images)
        loss = real_recon_loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
    else:
        loss = torch.tensor(0.0, device=colors.device)
        
    # 8. Depth Loss
    if cfg.depth_loss and not is_nerf_sample.any():
        points_norm = normalize_to_ndc(splats.means)
        sampled_depth_gt = F.grid_sample(gt_depths, points_norm)
        disp = 1.0 / depths
        depthloss = F.l1_loss(disp, 1.0 / sampled_depth_gt) * scene_scale
        loss = loss + depthloss * cfg.depth_lambda
        
    # 9. Bilateral Grid TV
    if cfg.use_bilateral_grid:
        tvloss = 10 * compute_total_variation(bil_grids.grids)
        loss = loss + tvloss
        
    # 10. Opacity Reg
    if cfg.opacity_reg > 0.0:
        loss = loss + cfg.opacity_reg * torch.sigmoid(splats["opacities"]).mean()
        
    # 11. Scale Reg
    if cfg.scale_reg > 0.0:
        loss = loss + cfg.scale_reg * torch.exp(splats["scales"]).mean()
        
    # 12. Backward
    loss.backward()
    
    # 13. Visibility Mask
    visibility_mask = None
    if cfg.visible_adam:
        if cfg.packed:
            visibility_mask = torch.zeros(splats["opacities"].shape, device=colors.device)
            visibility_mask.scatter_(0, info["gaussian_ids"], 1.0)
        else:
            visibility_mask = (info["radii"] > 0).all(-1).any(0)
            
    # 14. Optimizer Step
    if cfg.visible_adam:
        optimizer.step(visibility_mask)
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    
    if pose_optimizer is not None:
        pose_optimizer.step()
        pose_optimizer.zero_grad(set_to_none=True)
        
    if bil_grid_optimizer is not None:
        bil_grid_optimizer.step()
        bil_grid_optimizer.zero_grad(set_to_none=True)
        
    # 15. Scheduler
    scheduler.step()
    
    # 16. Post-Backward
    if isinstance(strategy, DefaultStrategy):
        strategy.step_post_backward(packed=cfg.packed)
    elif isinstance(strategy, MCMCStrategy):
        strategy.step_post_backward(lr=scheduler.get_last_lr()[0])
        
    # 17. PLY Export
    if cfg.save_ply and (step in cfg.ply_steps or step == max_steps - 1):
        if cfg.app_opt:
            dirs = torch.zeros_like(cameras.directions)
            baked_colors = app_module(dirs) + splats["colors"]
            sh0 = torch.sigmoid(baked_colors)
            shN = torch.zeros_like(sh0)
        else:
            sh0 = splats["sh0"]
            shN = splats["shN"]
        export_ply(splats["means"], splats["scales"], splats["quats"], splats["opacities"], sh0, shN)

# Helper definitions to ensure self-containment
def rasterize(splats, cameras, mode): ...  # Not given in the sources.
def compute_camera_grid_coordinates(cameras): ...  # Not given in the sources.
def apply_bilateral_grid_slice(grids, grid_xy, colors, image_ids): ...  # Not given in the sources.
def compute_ssim_loss(pred, gt): ...  # Not given in the sources.
def normalize_to_ndc(points): ...  # Not given in the sources.
def compute_total_variation(grids): ...  # Not given in the sources.
class DefaultStrategy:
    def step_post_backward(self, packed): ...  # Not given in the sources.
class MCMCStrategy:
    def step_post_backward(self, lr): ...  # Not given in the sources.
def app_module(dirs): ...  # Not given in the sources.
def export_ply(means, scales, quats, opacities, sh0, shN): ...  # Not given in the sources.
```

## Operating characteristics
Not given in the sources.

## Background
This training loop is derived from the implementation details of AugSplat, an unofficial extension of 3D Gaussian Splatting that introduces bilateral grids for appearance refinement and mixed loss strategies [S1, unofficial]. It builds upon the core 3D Gaussian Splatting optimization framework [G].

## Sources
[S1] AugSplat, https://github.com/llazzaroni/AugSplat, fetched 2026-10-27 (unofficial)
