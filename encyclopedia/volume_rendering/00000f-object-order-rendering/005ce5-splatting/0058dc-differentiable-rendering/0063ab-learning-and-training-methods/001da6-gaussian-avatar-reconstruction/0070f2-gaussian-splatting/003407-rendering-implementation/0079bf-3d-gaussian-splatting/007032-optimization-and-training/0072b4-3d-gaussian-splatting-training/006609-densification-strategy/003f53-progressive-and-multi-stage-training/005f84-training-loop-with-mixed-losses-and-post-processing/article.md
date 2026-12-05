# Training Loop with Mixed Losses and Post-Processing

Also called: Mixed Loss Training Loop, Post-Processing Training Step

## Overview
This method defines the iterative optimization step for 3D Gaussian Splatting, integrating photometric, geometric, and regularization losses within a unified backward pass. It distinguishes itself from simpler training loops by dynamically managing spherical harmonic (SH) degree progression, optional bilateral grid appearance refinement, and visibility-aware optimizer stepping [S1, unofficial]. It serves as the core execution engine for the densification and multi-stage training strategies described in its parent articles.

## How it works
### Inputs and Outputs
**Inputs:**
- Current training `step` (integer).
- `cfg`: Configuration object containing flags (`sh_degree_interval`, `sh_degree`, `depth_loss`, `use_bilateral_grid`, `random_bkgd`, `use_l1_for_real_samples`, `ssim_lambda`, `depth_lambda`, `opacity_reg`, `scale_reg`, `visible_adam`, `packed`, `save_ply`, `ply_steps`, `max_steps`, `app_opt`) and loss weights.
- `splats`: Data structure containing Gaussian parameters: `means` (3D positions), `scales` (log-scale dimensions), `quats` (quaternions for rotation), `opacities` (scalar opacity), `sh0` (SH coefficients degree 0), `shN` (SH coefficients degree >0).
- `optimizers`: Optimizer instances for `splats`, `poses` (camera poses), and `bil_grids` (bilateral grid parameters).
- `schedulers`: Learning rate schedulers.
- `strategy`: An object implementing `step_pre_backward` and `step_post_backward` hooks (e.g., `DefaultStrategy`, `MCMCStrategy`).
- `render_data`: Input images, camera poses, and optionally ground-truth depths.

**Outputs:**
- Updated `splats` parameters.
- Updated `optimizers` and `schedulers` states.
- Optional PLY file export at specified steps.

### Data Structures
- **Splats**:
  - `means`: Tensor of shape $(N, 3)$.
  - `scales`: Tensor of shape $(N, 3)$, representing log-scale.
  - `quats`: Tensor of shape $(N, 4)$, normalized quaternions.
  - `opacities`: Tensor of shape $(N, 1)$ or $(N)$.
  - `sh0`: Tensor of shape $(N, 3)$, RGB colors for SH degree 0.
  - `shN`: Tensor of shape $(N, C_{shN})$, higher-degree SH coefficients.
- **Bilateral Grids**:
  - `grids`: Tensor representing the bilateral grid weights, optimized separately.

### Algorithm Steps
1.  **Spherical Harmonic Degree Selection**:
    Calculate the active SH degree for the current step:
    $$
    \text{sh\_degree\_to\_use} = \min\left(\left\lfloor \frac{\text{step}}{\text{cfg.sh\_degree\_interval}} \right\rfloor, \text{cfg.sh\_degree}\right)
    $$
    This ensures a gradual increase in angular resolution during training [S1, unofficial].

2.  **Rasterization**:
    Rasterize the current Gaussian splats using the provided camera poses to generate rendered images.
    - If `cfg.depth_loss` is true, render mode is `'RGB+ED'` (RGB + Estimated Depth), producing a 4-channel output.
    - Otherwise, render mode is `'RGB'`, producing a 3-channel output.
    - Let `renders` be the output tensor.
    - If `renders` has 4 channels:
      $$ \text{colors} = \text{renders}[:, 0:3] $$
      $$ \text{depths} = \text{renders}[:, 3:4] $$
    - Else:
      $$ \text{colors} = \text{renders} $$
      $$ \text{depths} = \text{None} $$
    - Let `alphas` be the accumulated alpha channel from rasterization.
    - Let `info` be metadata from rasterization (e.g., `gaussian_ids`, `radii`) [S1, unofficial].

3.  **Bilateral Grid Slicing (Optional)**:
    If `cfg.use_bilateral_grid` is true:
    - Compute grid coordinates `grid_xy` from the camera view.
    - Apply bilateral grid slicing to refine colors:
      $$ \text{colors} = \text{slice}(\text{self.bil\_grids}, \text{grid\_xy}, \text{colors}, \text{image\_ids})["\text{rgb}"] $$
    - This step refines appearance based on spatial and color proximity [S1, unofficial].

4.  **Background Compositing (Optional)**:
    If `cfg.random_bkgd` is true:
    - Generate a random background color:
      $$ \text{bkgd} \sim \mathcal{U}(0, 1)^3 $$
    - Composite the rendered colors against this background:
      $$ \text{colors} = \text{colors} + \text{bkgd} \cdot (1.0 - \text{alphas}) $$
    - This simulates transparent objects against varying backgrounds [S1, unofficial].

5.  **Pre-Backward Hook**:
    Call `strategy.step_pre_backward(params, optimizers, state, step, info)`.
    - This allows strategies (e.g., MCMC) to modify parameters or learning rates before loss computation [S1, unofficial].

6.  **Loss Computation**:
    Initialize `loss = 0`.
    - **Photometric Loss**:
      If the current sample is not a NeRF sample (`not is_nerf_sample.any()`):
      - Compute reconstruction loss (`real_recon_loss`) using L1 or L2 norm based on `cfg.use_l1_for_real_samples`.
      - Compute Structural Similarity Index Measure (`ssimloss`).
      - Combine:
        $$ \text{loss} = \text{real\_recon\_loss} \cdot (1.0 - \text{cfg.ssim\_lambda}) + \text{ssimloss} \cdot \text{cfg.ssim\_lambda} $$
    - **Depth Loss (Optional)**:
      If `cfg.depth_loss` and `not is_nerf_sample.any()`:
      - Normalize 3D points to $[-1, 1]$.
      - Sample depths from the rendered depth map using bilinear interpolation (`F.grid_sample`).
      - Compute disparity:
        $$ \text{disp} = \frac{1.0}{\text{depths}} \quad \text{where} \quad \text{depths} > 0 $$
      - Compute L1 loss between predicted disparity and ground-truth disparity (`depths_gt`):
        $$ \text{depthloss} = \text{L1Loss}(\text{disp}, \frac{1.0}{\text{depths\_gt}}) \cdot \text{self.scene\_scale} $$
      - Add to total loss:
        $$ \text{loss} += \text{depthloss} \cdot \text{cfg.depth\_lambda} $$
    - **Bilateral Grid Total Variation (Optional)**:
      If `cfg.use_bilateral_grid` is true:
      $$ \text{tvloss} = 10 \cdot \text{TotalVariationLoss}(\text{self.bil\_grids.grids}) $$
      $$ \text{loss} += \text{tvloss} $$
    - **Opacity Regularization (Optional)**:
      If `cfg.opacity_reg > 0.0`:
      $$ \text{loss} += \text{cfg.opacity\_reg} \cdot \text{Mean}(\sigma(\text{self.splats["opacities"]})) $$
      where $\sigma$ is the sigmoid function [S1, unofficial].
    - **Scale Regularization (Optional)**:
      If `cfg.scale_reg > 0.0`:
      $$ \text{loss} += \text{cfg.scale\_reg} \cdot \text{Mean}(\exp(\text{self.splats["scales"]})) $$
      This penalizes excessively large scales [S1, unofficial].

7.  **Backward Pass**:
    Call `loss.backward()` to compute gradients [S1, unofficial].

8.  **Visibility Masking (Optional)**:
    If `cfg.visible_adam` is true:
    - Compute a `visibility_mask` tensor of shape $(N,)$ (number of Gaussians).
    - If `cfg.packed` is true:
      - Initialize a zero tensor of shape $(N,)$ (or appropriate packed size).
      - Scatter 1s at indices specified by `info["gaussian_ids"]`.
    - Else:
      $$ \text{visibility\_mask} = (\text{info["radii"] > 0}).\text{all}(-1).\text{any}(0) $$
      This identifies Gaussians that contributed to the final image [S1, unofficial].

9.  **Optimizer Step**:
    - If `cfg.visible_adam` is true:
      $$ \text{optimizer.step}(\text{visibility\_mask}) $$
    - Else:
      $$ \text{optimizer.step}() $$
    - Zero gradients with `set_to_none=True` [S1, unofficial].

10. **Pose and Bilateral Grid Optimization**:
    - Step `pose_optimizers` and `bil_grid_optimizers`.
    - Zero their gradients [S1, unofficial].

11. **Scheduler Step**:
    - Step all learning rate schedulers [S1, unofficial].

12. **Post-Backward Hook**:
    Call `strategy.step_post_backward(...)`.
    - For `DefaultStrategy`, pass `packed=cfg.packed`.
    - For `MCMCStrategy`, pass the current learning rate `lr=schedulers[0].get_last_lr()[0]` [S1, unofficial].

13. **PLY Export (Optional)**:
    If `step` is in `cfg.ply_steps` or `step == max_steps - 1` and `cfg.save_ply` is true:
    - If `cfg.app_opt` (appearance optimization) is true:
      - Bake appearance by evaluating the appearance module at the origin (directions = zeros).
      - Add `self.splats["colors"]`, apply sigmoid, convert to SH0 format.
      - Create empty `shN` tensor.
    - Else:
      - Use `self.splats["sh0"]` and `self.splats["shN"]` directly.
    - Export splats with fields: `means`, `scales`, `quats`, `opacities`, `sh0`, `shN` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def training_step(step, cfg, splats, optimizers, schedulers, strategy, render_data):
    # 1. SH Degree Selection
    sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

    # 2. Rasterization
    if cfg.depth_loss:
        render_mode = 'RGB+ED'
    else:
        render_mode = 'RGB'
    
    renders, alphas, info = rasterize(splats, render_data, render_mode)
    
    if renders.shape[1] == 4:
        colors = renders[:, 0:3]
        depths = renders[:, 3:4]
    else:
        colors = renders
        depths = None

    # 3. Bilateral Grid Slicing
    if cfg.use_bilateral_grid:
        grid_xy = compute_grid_coordinates(render_data)
        colors = slice_bilateral_grid(
            self.bil_grids, 
            grid_xy.expand(colors.shape[0], -1, -1, -1), 
            colors, 
            render_data.image_ids.unsqueeze(-1)
        )["rgb"]

    # 4. Random Background
    if cfg.random_bkgd:
        bkgd = torch.rand(1, 3, device=colors.device)
        colors = colors + bkgd * (1.0 - alphas)

    # 5. Pre-Backward Hook
    strategy.step_pre_backward(splats, optimizers, None, step, info)

    # 6. Loss Computation
    loss = torch.tensor(0.0, device=colors.device, requires_grad=True)
    
    # Check if not NeRF sample (placeholder for specific logic)
    is_nerf_sample = False # Placeholder: determine based on render_data type
    
    if not is_nerf_sample:
        # Photometric Loss
        real_recon_loss = compute_reconstruction_loss(colors, render_data.gt_colors, cfg.use_l1_for_real_samples)
        ssimloss = compute_ssim_loss(colors, render_data.gt_colors)
        loss = loss + real_recon_loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
        
        # Depth Loss
        if cfg.depth_loss:
            # Normalize points and sample depths (simplified)
            # disp = 1.0 / depths (where depths > 0)
            # depth_gt_disp = 1.0 / render_data.gt_depths (where gt_depths > 0)
            # depthloss = F.l1_loss(disp, depth_gt_disp) * self.scene_scale
            # Note: Exact implementation of normalization and sampling depends on rasterizer
            depthloss = compute_depth_loss(depths, render_data.gt_depths, self.scene_scale)
            loss = loss + depthloss * cfg.depth_lambda
            
    # Bilateral Grid TV Loss
    if cfg.use_bilateral_grid:
        tvloss = 10 * total_variation_loss(self.bil_grids.grids)
        loss = loss + tvloss
        
    # Opacity Regularization
    if cfg.opacity_reg > 0.0:
        loss = loss + cfg.opacity_reg * torch.sigmoid(splats["opacities"]).mean()
        
    # Scale Regularization
    if cfg.scale_reg > 0.0:
        loss = loss + cfg.scale_reg * torch.exp(splats["scales"]).mean()

    # 7. Backward Pass
    loss.backward()

    # 8. Visibility Masking
    visibility_mask = None
    if cfg.visible_adam:
        if cfg.packed:
            visibility_mask = torch.zeros(splats["opacities"].shape[0], device=colors.device)
            visibility_mask.scatter_(0, info["gaussian_ids"], 1.0)
        else:
            visibility_mask = (info["radii"] > 0).all(-1).any(0)

    # 9. Optimizer Step
    optimizers.splats.step(visibility_mask)
    optimizers.splats.zero_grad(set_to_none=True)
    
    # 10. Pose and Bilateral Grid Optimization
    optimizers.poses.step()
    optimizers.poses.zero_grad(set_to_none=True)
    
    if cfg.use_bilateral_grid:
        optimizers.bil_grids.step()
        optimizers.bil_grids.zero_grad(set_to_none=True)

    # 11. Scheduler Step
    for scheduler in schedulers:
        scheduler.step()

    # 12. Post-Backward Hook
    if isinstance(strategy, MCMCStrategy):
        lr = schedulers[0].get_last_lr()[0]
        strategy.step_post_backward(lr=lr)
    else:
        strategy.step_post_backward(packed=cfg.packed)

    # 13. PLY Export
    if cfg.save_ply and (step in cfg.ply_steps or step == cfg.max_steps - 1):
        if cfg.app_opt:
            # Bake appearance
            dirs = torch.zeros_like(splats["means"]) # Placeholder for direction computation
            baked_colors = sigmoid(app_module(dirs) + splats["colors"])
            sh0 = convert_to_sh0(baked_colors)
            shN = torch.empty_like(splats["shN"]) # Empty higher order SH
        else:
            sh0 = splats["sh0"]
            shN = splats["shN"]
            
        export_ply(
            splats["means"], 
            splats["scales"], 
            splats["quats"], 
            splats["opacities"], 
            sh0, 
            shN
        )
```

### Parameters and Typical Values
- `sh_degree_interval`: Steps between increasing SH degree. Not given in the sources.
- `sh_degree`: Maximum SH degree (typically 3 for 10 coefficients per channel). Not given in the sources.
- `ssim_lambda`: Weight for SSIM loss (typically small, e.g., 0.2). Not given in the sources.
- `depth_lambda`: Weight for depth loss. Not given in the sources.
- `opacity_reg`: Opacity regularization weight. Not given in the sources.
- `scale_reg`: Scale regularization weight. Not given in the sources.

### Edge Cases and Pitfalls
- **Depth Division by Zero**: When computing disparity $1/\text{depths}$, depths must be checked for zero or near-zero values to avoid NaNs [S1, unofficial].
- **Visibility Masking**: If `cfg.packed` is true, the mask must be correctly scattered to match the packed Gaussian IDs. Incorrect scattering leads to incorrect gradient updates [S1, unofficial].
- **Bilateral Grid Slicing**: Requires consistent coordinate systems between `grid_xy` and the bilateral grid structure. Mismatches cause artifacts [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Dominated by rasterization and backward pass. Rasterization is $O(N)$ where $N$ is the number of Gaussians. Backward pass is proportional to the number of active Gaussians.
- **Memory Complexity**: $O(N)$ for storing Gaussian parameters and gradients. Bilateral grids add $O(M)$ where $M$ is the grid size.
- **Strengths**: Integrates multiple loss types (photometric, depth, regularization) seamlessly. Visibility masking improves efficiency by ignoring non-contributing Gaussians.
- **Limitations**: Complexity of configuration. Requires careful tuning of regularization weights.
- **When to Use**: Standard training for 3D Gaussian Splatting, especially when depth supervision or appearance refinement is needed.

## Background
This training loop is part of the AugSplat framework, an unofficial implementation/extension of 3D Gaussian Splatting [S1, unofficial]. It builds upon the core differentiable rendering principles of 3D Gaussian Splatting [S1, unofficial].

## Sources
[S1] llazzaroni/AugSplat, https://github.com/llazzaroni/AugSplat, fetched 2026-10-27 (unofficial)
