# SpacetimeGaussians Training Pipeline
## Overview
The SpacetimeGaussians Training Pipeline is the optimization procedure for the Spacetime Gaussian Feature Splatting method, which renders dynamic scenes by learning time-dependent Gaussian primitives [S1, unofficial]. It differs from static 3D Gaussian Splatting by explicitly modeling temporal dynamics through motion parameters [S1, unofficial]. The pipeline supports multiple rasterization backends (full vs. lite) and implements a structured densification, pruning, and parameter-freezing schedule to manage Gaussian density over time [S1, unofficial]. A joint training regime optimizes geometry and appearance simultaneously, preserving details better than fixing pre-trained Gaussians [S2].
## How it works
### Inputs and Outputs
**Inputs:**
*   Dataset containing multi-view video frames and camera poses [S1, unofficial].
*   Initial Gaussian model parameters (position, rotation, scale, opacity, SH coefficients) [S1, unofficial].
*   Training options: `densify` mode (0-3), `reg` type (1, 4, 6, 7, 8, 9, 10), `lambda_dssim`, `regl`, `opt.densify_from_iter`, `opt.densify_until_iter`, `opt.densification_interval`, `opt.opacity_reset_interval`, `opt.desicnt`, `opt.densify_grad_threshold`, `opt.opthr` [S1, unofficial].
*   Rasterization option: `train_ours_full`, `train_ours_lite`, `train_ours_fullss`, or `train_ours_litess` [S1, unofficial].

**Outputs:**
*   Optimized Gaussian primitives (positions, rotations, scales, opacities, SH coefficients, and motion parameters) [S1, unofficial].
*   Trained background color tensor and RGB decoder (if used) [S1, unofficial].

### Data Structures
*   **Gaussian Model (`gaussians`):** Contains learnable parameters including `_xyz` (positions), `_rotation` (quaternions), `_scaling` (scales), `_opacity`, `_sh` (SH coefficients), and `_omega` (motion parameters) [S1, unofficial].
*   **Time Tensor (`gaussians.ts`):** Shape `(1, 1, H, W)`, dtype `torch.float32`, device `cuda`. Initialized to ones if `None` [S1, unofficial].
*   **Background Tensor (`background`):** Shape `(numchannels,)`, dtype `torch.float32`, device `cuda`. Initialized to zeros. Default `numchannels` is 9 [S1, unofficial].
*   **Omega Mask (`gaussians.omegamask`):** Boolean tensor indicating which Gaussians retain motion parameters and which are frozen [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def update_max_radii2D(gaussians):
    # [G] Standard 3DGS bookkeeping: updates projected radii for densification
    pass

def add_densification_stats(gaussians):
    # [G] Standard 3DGS bookkeeping: accumulates gradient stats for densification
    pass

def train_spacetime_gaussians(dataset, opt, iteration=0):
    # 1. Initialize Model and Scene
    gaussians = initialize_gaussians(dataset.model)  # [G] Standard initialization of Gaussian attributes
    scene = load_scene(dataset, gaussians, iteration, shuffle=False, multiview=True, duration=1.0, loader='default')  # [G] Standard scene loader
    
    # Initialize background color tensor
    numchannels = 9
    background = torch.zeros(numchannels, dtype=torch.float32, device='cuda')
    
    # Initialize time tensor if not present
    if gaussians.ts is None:
        H, W = scene.cameras[0].image_height, scene.cameras[0].image_width
        gaussians.ts = torch.ones((1, 1, H, W), dtype=torch.float32, device='cuda')
        
    # Setup RGB decoder if used
    if gaussians.rgbdecoder is not None:
        gaussians.rgbdecoder = gaussians.rgbdecoder.to('cuda').eval()
        
    # Get rendering pipeline
    render_func, GRsetting, GRzer = get_render_pipeline(opt.render_option)
    
    flag = 0  # [G] Densification counter initialization
    
    for iteration in range(opt.max_iterations):
        # 2. Densification and Pruning Logic
        if opt.densify == 1:  # n3d mode
            if iteration == 8001:
                omegamask = gaussians.zero_omegabymotion()  # [G] Computes mask based on motion parameters
                gaussians.omegamask = omegamask
            else:
                # Freeze weights based on mask
                gaussians._omega.grad *= omegamask.float()  # [G] Masks gradients for _omega
                gaussians._rotation.grad *= (~omegamask).float()  # [G] Masks gradients for _rotation
                
            if (iteration > opt.densify_from_iter and 
                iteration % opt.densification_interval == 0 and 
                flag < opt.desicnt):
                size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                gaussians.densify_pruneclone(opt.densify_grad_threshold, opt.opthr, scene.cameras_extent, size_threshold)
                flag += 1  # [G] Increment densification counter
                
            if flag >= opt.desicnt and iteration < 7000:
                gaussians.prune_opacity(opt.opthr)
                
            if iteration % 3000 == 0:
                gaussians.reset_opacity()
                
            if iteration >= opt.densify_until_iter:
                gaussians._omega.grad *= omegamask.float()
                gaussians._rotation.grad *= (~omegamask).float()
                if iteration % 1000 == 500:
                    gaussians.prune_z_coordinate(4.5)
                    
        elif opt.densify == 3:
            update_max_radii2D(gaussians)
            add_densification_stats(gaussians)
            if iteration % opt.densification_interval == 0:
                gaussians.densify_pruneclone(opt.densify_grad_threshold, opt.opthr, scene.cameras_extent, None)
            if iteration < 7000:
                gaussians.prune_opacity(opt.opthr)
            if iteration % opt.opacity_reset_interval == 0:
                gaussians.reset_opacity()
            if iteration == 10000:
                gaussians.removeminmax()
                
        # 3. Render and Compute Loss
        rendering = render_func(gaussians, scene.get_camera(iteration), background, 1.0, 'trbfunction', GRsetting, GRzer)
        I = rendering.image
        I_gt = scene.get_gt_image(iteration)
        L = compute_loss(I, I_gt, opt, gaussians)
        L.backward()
        gaussians.step(opt)

def compute_loss(I, I_gt, opt, gaussians):
    lambda_dssim = opt.lambda_dssim
    regl = opt.regl
    L_L1 = torch.abs(I - I_gt).mean()
    L_DSSIM = 1.0 - ssim(I, I_gt)  # [G] Standard SSIM implementation
    
    if opt.reg == 1:
        g_motion = gaussians.get_motion_gradients()
        N = gaussians.count
        L_reg = regl * (torch.sum(g_motion) / N)
        return (1 - lambda_dssim) * L_L1 + lambda_dssim * L_DSSIM + L_reg
    elif opt.reg == 9:
        g_omega = gaussians.get_omega_gradients()
        L_reg = regl * torch.sum(g_omega[g_omega > 0] ** 2)
        return (1 - lambda_dssim) * L_L1 + lambda_dssim * L_DSSIM + L_reg
    elif opt.reg == 10:
        g_motion = gaussians.get_motion_gradients()
        L_reg = regl * torch.sum(g_motion[g_motion > 0] ** 2)
        return (1 - lambda_dssim) * L_L1 + lambda_dssim * L_DSSIM + L_reg
    elif opt.reg == 4:
        g_scaling = gaussians.get_scaling_gradients()
        N = gaussians.count
        L_reg = regl * (torch.sum(g_scaling) / N)
        return (1 - lambda_dssim) * L_L1 + lambda_dssim * L_DSSIM + L_reg
    elif opt.reg == 6:
        r = torch.clamp(torch.mean(I_gt) - 0.5 + lambda_dssim, 0, 1)
        return (1 - r) * L_L1 + r * L_DSSIM
    elif opt.reg == 7:
        L_L1_norm = L_L1 / (2 * torch.mean(I_gt))
        return (1 - lambda_dssim) * L_L1_norm + lambda_dssim * L_DSSIM
    elif opt.reg == 8:
        x = gaussians.get_features()
        x_bar = torch.mean(x, dim=0, keepdim=True)
        N = x.shape[0]
        L_var = torch.sum((x - x_bar) ** 2) / N
        return (1 - lambda_dssim) * L_L1 + 0.0002 * lambda_dssim * L_var
    else:
        return (1 - lambda_dssim) * L_L1 + lambda_dssim * L_DSSIM
```

### Parameters
*   **`numchannels`**: Number of channels for background color. Default: 9 [S1, unofficial].
*   **`scaling_modifier`**: Passed to render function. Default: 1.0 [S1, unofficial].
*   **`basicfunction`**: Passed to render function. Default: `trbfunction` [S1, unofficial].
*   **`densify`**: Mode selector (0, 1, 2, 3). Mode 1 enables n3d mode with specific pruning and freezing [S1, unofficial].
*   **`reg`**: Loss regularization type (1, 4, 6, 7, 8, 9, 10) [S1, unofficial].
*   **`opt.densify_from_iter`**: Iteration to start densification [S1, unofficial].
*   **`opt.densify_until_iter`**: Iteration to stop densification and freeze parameters [S1, unofficial].
*   **`opt.densification_interval`**: Interval between densification steps [S1, unofficial].
*   **`opt.opacity_reset_interval`**: Interval for opacity reset [S1, unofficial].
*   **`opt.desicnt`**: Counter for densification steps [S1, unofficial].
*   **`opt.densify_grad_threshold`**: Gradient threshold for densification [S1, unofficial].
*   **`opt.opthr`**: Opacity threshold for pruning [S1, unofficial].

### Edge Cases and Pitfalls
*   **RGB Decoder:** If `gaussians.rgbdecoder` is not None, it must be moved to CUDA and set to eval mode before rendering [S1, unofficial].
*   **Pruning Logic:** Pruning behavior changes based on the densification phase [S1, unofficial]. Before `opt.desicnt` is reached, densification is prioritized [S1, unofficial]. After `opt.desicnt` and before iteration 7000, pruning is based on opacity [S1, unofficial]. After `opt.densify_until_iter`, pruning is based on Z-coordinate < 4.5 at iterations where `iteration % 1000 == 500` [S1, unofficial].
*   **Time Tensor:** If `gaussians.ts` is None, it must be initialized to ones with shape `(1, 1, H, W)` using dimensions from the first test camera [S1, unofficial].

## Subtopics

### SpacetimeGaussians Densification & Pruning Schedule
A training iteration schedule that controls Gaussian densification, pruning, and parameter freezing based on iteration count, mode selection, and visibility metrics [S1, unofficial]. Mode 1 (n3d) prunes points where `gaussians._xyz[:,2] < 4.5` at iteration 1000 and resets opacity every 3000 iterations [S1, unofficial]. Mode 3 updates `max_radii2D` and `add_densification_stats` every iteration, densifies/prunes clones at intervals, prunes low-opacity points if iteration < 7000, resets opacity every `opt.opacity_reset_interval`, and calls `removeminmax` at iteration 10000 [S1, unofficial]. The `size_threshold` parameter is set to 20 if `iteration > opt.opacity_reset_interval`, otherwise `None` [S1, unofficial].

### Joint Training Regime
A training regime where the 3D Gaussians of a scene are trained concurrently with a 3D color module, as opposed to fixing pre-trained Gaussians [S2]. It trains the 3D Gaussians and the 3D Color module together in an end-to-end fashion [S2]. This contrasts with fixing pre-trained 3D Gaussians (trained on unstylized images) while training the 3D Color module from scratch, as joint training preserves key details and geometry, while fixed Gaussians yield blurry results and lack coherence in imparted style due to fixed geometric parameters like opacity [S2].

### Dynamic 3D Gaussian Tracking
A technique to obtain dense 3D and 2D correspondence (tracking) for points in a scene represented by Dynamic 3D Gaussians across multiple timesteps [S3]. For a 3D point p, it determines the Gaussian with the most influence f(p) over it, and if f(p) < 0.5 for all Gaussians, it uses the static background coordinate system [S3]. It maps the point p to the coordinate system of that dominant Gaussian to establish a well-defined, invertible one-to-one mapping across all timesteps [S3]. To track a 2D pixel, it first determines its corresponding 3D point by rendering a depth map using the Max rendering equation for Gaussians, replacing the color component with the depth of the Gaussian's center [S3]. It then unprojects the 2D pixel to find its 3D location, determines the highest influence Gaussian, tracks it across timesteps, and projects it into the new camera frame [S3]. The influence threshold is 0.5 [S3].

### GIFStream
An offline optimization method coupling reconstruction with compression-aware optimization to minimize transmitted temporal representation cost [S4]. It uses a canonical Gaussian space with a deformation field conditioned by time-dependent feature streams, applies temporal and spatial compression, and optimizes offline over a two-frame GOP [S4]. The total loss is $L = L_{\text{photo}} + \lambda_e L_{\text{entropy}} + \lambda_r L_{\text{reg}}$, where $L_{\text{photo}}$ is photometric loss, $L_{\text{entropy}}$ is entropy loss, $L_{\text{reg}}$ is regularization, and $\lambda_e$, $\lambda_r$ are weights [S4]. The entropy loss approximates $L_{\text{entropy}} \approx -\sum_t \log p_\theta(\bar{V}_t | \bar{V}_{<t})$, where $\bar{V}_t$ is the Gaussian representation at time t, and $\bar{V}_{<t}$ are previous representations [S4]. On N3DV flame_steak, offline optimization of a two-frame GOP takes 2023.62 s, resulting in 89.75 rFPS [S4].

### IGS
An anchor-driven motion network for streaming that lifts multi-view motion evidence into 3D to predict Gaussian motion, refining key frames to limit temporal error [S4]. It lifts multi-view motion evidence into 3D, predicts motion of existing Gaussians, and refines selected key frames to limit temporal error accumulation [S4]. On N3DV flame_steak, it achieves 126.74 rFPS after update, with a transition rate of 0.116 s$^{-1}$ (including 100 refinement iterations) [S4].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Not given in the sources for the base SpacetimeGaussians training pipeline [S1, unofficial].
*   **Strengths:** Supports multiple rasterization backends (full/lite) for flexibility [S1, unofficial]. Joint training regime preserves geometry and details better than fixing pre-trained Gaussians [S2].
*   **Limitations:** Pruning logic is complex and phase-dependent, requiring careful tuning of thresholds [S1, unofficial].

## Background
The SpacetimeGaussians method was introduced by Li et al. in CVPR 2024 [S1, unofficial]. It builds on 3D Gaussian Splatting to handle dynamic scenes by learning time-dependent Gaussian primitives [S1, unofficial]. The training pipeline includes specific mechanisms for densification, pruning, and regularization to manage the increased complexity of dynamic scenes [S1, unofficial].

## Sources
[S1] oppo-us-research/SpacetimeGaussians, https://github.com/oppo-us-research/SpacetimeGaussians, fetched 2026-10-27 (unofficial)
[S2] Gaussian Splatting in Style, https://doi.org/10.1007/978-3-031-85187-2_15, fetched 2026-10-26
[S3] Dynamic 3D Gaussians: Tracking by Persistent Dynamic View Synthesis, https://doi.org/10.1109/3dv62453.2024.00044, fetched 2026-10-26
[S4] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
