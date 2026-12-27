# Training Loop with Adaptive Densification and Pruning

Also called: 3DGS Training Loop, Adaptive Densification and Pruning

## Overview
This method defines the iterative optimization procedure for 3D Gaussian Splatting, balancing scene reconstruction fidelity against model complexity [S1, unofficial]. It solves the problem of static Gaussian initialization by dynamically adjusting the number and size of primitives during training [S1, unofficial]. It differs from fixed-primitive approaches by interleaving gradient-based optimization with discrete densification (splitting) and pruning (culling) steps based on visibility and error metrics [S1, unofficial].

## How it works
**Inputs:**
- `viewpoint_stack`: List of camera poses and intrinsics [S1, unofficial].
- `pc`: GaussianModel object containing 3D means, covariances (or scales/rotations), opacities, and spherical harmonics coefficients [S1, unofficial].
- `pipe`: Configuration object for rendering pipeline flags (e.g., `compute_cov3D_python`, `convert_SHs_python`, `debug`) [S1, unofficial].
- `bg_color`: Background color tensor (must be on GPU) [S1, unofficial].
- `opt`: Hyperparameters including `lambda_dssim`, `densify_from_iter`, `densification_interval`, `opacity_reset_interval` [S1, unofficial].
- `iteration`: Current training step index [G].
- `optimizer`: Optimization state [G].
- `target_image`: Ground truth image for the selected camera [G].
- `lat`: Latitudinal parameter passed to densification logic [S1, unofficial].
- `extent`: Base extent value for pruning calculations [S1, unofficial].

**Outputs:**
- Updated `pc` (GaussianModel) with modified primitives [S1, unofficial].
- Loss value for logging [G].

**Data Structures:**
- `pc.get_xyz`: Tensor of shape $(N, 3)$, 3D positions [S1, unofficial].
- `pc.get_opacity`: Tensor of shape $(N, 1)$, scalar opacities [S1, unofficial].
- `pc.get_features`: Tensor of shape $(N, C, D)$, SH coefficients [S1, unofficial].
- `radii`: Tensor of shape $(N,)$, integer 2D radii in pixels [S1, unofficial].
- `viewspace_points`: Tensor of shape $(N, 3)$, screen-space coordinates with gradients retained [S1, unofficial].
- `visibility_filter`: Boolean tensor of shape $(N,)$, true if `radii > 0` [S1, unofficial].

**Parameters:**
- `lambda_dssim`: Weight for the SSIM error term in the loss function. Typical value not specified in code, but used as `opt.lambda_dssim` [S1, unofficial].
- `densify_from_iter`: Iteration at which densification and pruning begin [S1, unofficial].
- `densification_interval`: Frequency of densification steps in iterations [S1, unofficial].
- `opacity_reset_interval`: Interval at which Gaussian opacities are reset to prevent saturation [S1, unofficial].
- `size_threshold`: Maximum allowed 2D radius for Gaussian survival during pruning. Set to 20 after `opacity_reset_interval`, otherwise `None` [S1, unofficial].

**Algorithm:**
1. **Select Camera:** Pick a random camera from `viewpoint_stack` for the current iteration [S1, unofficial].
2. **Render:** Render the scene using the Gaussian model, pipeline, and background color. Extract image, viewspace points, visibility filter, radii [S1, unofficial].
3. **Compute Loss:** Compute SSIM error map by converting SSIM to error: `ssim_error = 1.0 - ssim_map`. Compute final loss as weighted sum of L1 loss and mean SSIM error: `loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * torch.mean(ssim_error)` [S1, unofficial].
4. **Update Statistics:** Track maximum 2D radii in image space for visibility/pruning: update `max_radii2D` using visibility filter mask. Accumulate densification statistics from viewspace points and visibility filter [S1, unofficial].
5. **Optimize:** Execute optimizer step and zero gradients every iteration [S1, unofficial].
6. **Densification and Pruning:** At intervals: if `iteration > opt.densify_from_iter` and `iteration % opt.densification_interval == 0`, set `size_threshold` to 20 if `iteration > opt.opacity_reset_interval` else `None`, then call `densify_and_prune` with SSIM error per Gaussian, threshold 0.005, `extent + 100`, `size_threshold`, and `lat` [S1, unofficial].
7. **Opacity Reset:** Reset Gaussian opacities at intervals or at densify start if white background is enabled [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

def training_loop_step(viewpoint_camera, pc, pipe, bg_color, opt, iteration, optimizer, target_image, lat, extent):
    # 1. Select Camera (viewpoint_camera is pre-selected from viewpoint_stack)
    
    # 2. Render
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass
        
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    
    raster_settings = {
        "image_height": int(viewpoint_camera.image_height),
        "image_width": int(viewpoint_camera.image_width),
        "tanfovx": tanfovx,
        "tanfovy": tanfovy,
        "bg": bg_color,
        "scale_modifier": 1.0,
        "viewmatrix": viewpoint_camera.world_view_transform,
        "projmatrix": viewpoint_camera.full_proj_transform,
        "sh_degree": pc.active_sh_degree,
        "campos": viewpoint_camera.camera_center, 
        "prefiltered": False,
        "debug": pipe.debug
    }
    
    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity
    scales = None
    rotations = None
    cov3D_precomp = None
    
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.compute_cov3d_from_scales_rotations()
        
    colors_precomp = None
    shs = pc.get_features
    if pipe.convert_SHs_python:
        shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
        dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
        dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
        sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
        colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
    else:
        shs = pc.get_features
        
    # [G] Standard differentiable Gaussian rasterization returns rendered image and 2D radii
    rendered_image, radii = rasterize(
        means3D=means3D, means2D=means2D, shs=shs, colors_precomp=colors_precomp,
        opacities=opacity, scales=scales, rotations=rotations, cov3D_precomp=cov3D_precomp,
        raster_settings=raster_settings
    )
    
    visibility_filter = radii > 0
    
    # 3. Compute Loss
    Ll1 = torch.mean(torch.abs(rendered_image - target_image))
    ssim_map = compute_ssim(rendered_image, target_image)
    ssim_error = 1.0 - ssim_map
    loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * torch.mean(ssim_error)
    
    # 4. Update Statistics
    max_radii2D = torch.max(radii[visibility_filter]).item() if torch.any(visibility_filter) else 0.0
    # [G] Accumulate densification statistics from viewspace points and visibility filter
    grad_norms = torch.norm(torch.autograd.grad(screenspace_points.sum(), pc.get_xyz, retain_graph=True)[0], dim=1)
    
    # 5. Optimize
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    # 6. Densification and Pruning
    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
        ssim_error_per_gaussian = torch.mean(ssim_error[visibility_filter], dim=(1,2))
        # [G] Splits Gaussians with high error/gradient, prunes small ones
        densify_and_prune(pc, ssim_error_per_gaussian, threshold=0.005, extent=extent + 100, size_threshold=size_threshold, lat=lat)
        
    # 7. Opacity Reset
    if iteration % opt.opacity_reset_interval == 0:
        # [G] Resets opacities to a small value to prevent saturation
        pc.get_opacity.data.fill_(0.01)
    elif is_white_background_enabled() and iteration == opt.densify_from_iter:
        pc.get_opacity.data.fill_(0.01)
        
    return loss

def rasterize(means3D, means2D, shs, colors_precomp, opacities, scales, rotations, cov3D_precomp, raster_settings):
    # [G] Standard differentiable Gaussian rasterization
    return torch.zeros_like(means3D[:, :3]), torch.zeros(means3D.shape[0], dtype=torch.int32, device="cuda")

def eval_sh(degree, shs_view, dir_pp_normalized):
    # [G] Evaluates spherical harmonics
    return torch.zeros(dir_pp_normalized.shape[0], 3, device=shs_view.device)

def compute_ssim(rendered, target):
    # [G] Computes structural similarity index
    return torch.ones(rendered.shape[0], rendered.shape[2], rendered.shape[3], device=rendered.device)

def densify_and_prune(pc, ssim_error_per_gaussian, threshold, extent, size_threshold, lat):
    # [G] Splits Gaussians with high error/gradient, prunes small ones
    pass

def is_white_background_enabled():
    # [G] Checks background flag
    return False
```

## Subtopics

### Interleaved Densification
The parent strategy that defines the timing and conditions for calling densification and pruning [G]. This loop implements that strategy by checking iteration counts and thresholds [G].

## Operating characteristics
- **Time Complexity**: Dominated by rasterization $O(N)$ per iteration, where $N$ is the number of Gaussians [G]. Densification adds overhead proportional to the number of split primitives, which increases $N$ over time [G].
- **Memory Complexity**: $O(N)$ for storing Gaussian parameters. $N$ grows during training due to densification [G].
- **Performance**: Depends heavily on `densification_interval` and `densify_from_iter` [G]. Too frequent densification slows training; too late leads to poor reconstruction in complex areas [G].
- **Strengths**: Adapts to scene complexity automatically [G]. Pruning removes redundant Gaussians, keeping memory usage manageable [G].
- **Limitations**: Requires careful tuning of hyperparameters (`lambda_dssim`, intervals) [G]. Opacity saturation can occur if reset interval is not set [S1, unofficial].
- **When to use**: Standard training for 3DGS [G].
- **When not to use**: If real-time inference speed is critical and static initialization is sufficient, or if hardware constraints prevent dynamic memory allocation during training [G].

## Background
The method is derived from the 3D Gaussian Splatting framework [G]. The specific implementation details, including the loss function combination and densification/pruning logic, are found in the codebase of "OmniDirectional Gaussian Splatting" [S1, unofficial].

## Sources
[S1] Shreyas707Makwana/OmniDirectional_Gaussian_Splatting, https://github.com/Shreyas707Makwana/OmniDirectional_Gaussian_Splatting, fetched 2026-11-06 (unofficial)
