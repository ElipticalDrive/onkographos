# Reference-guided Controllable Inpainting of Neural Radiance Fields

Also called: Ours, Ours-SD

## Overview
This method performs 3D inpainting of Neural Radiance Fields (NeRFs) by substituting a single reference view with a diffusion-generated target view, then optimizing the NeRF to match the new view while maintaining consistency with the remaining input views [S1]. It solves the problem of inserting or modifying objects in a 3D scene without requiring multi-view supervision for the target content [S1].

## How it works
**Inputs:**
- $N$ input images $\{I_{r,i}\}_{i=1}^N$ with known camera poses $\{P_i\}_{i=1}^N$ [S1].
- Binary masks $\{M_i\}_{i=1}^N$ indicating regions to be inpainted in each input view [S1].
- A single reference view $I_{r,ref}$ (typically the 30th image of the 60 training views in SPIn-NeRF) with mask $M_{ref}$ [S1].
- A text prompt describing the desired content for the reference view (for Ours-SD variant) [S1].
- Target camera poses $\{P_{t,j}\}$ for novel view synthesis [S1].

**Outputs:**
- Optimized NeRF parameters [S1].
- Novel view renderings $\{I_{t,j}\}$ corresponding to target camera poses $\{P_{t,j}\}$ [S1].

**Data Structures:**
- **NeRF:** Standard MLP mapping 3D position and viewing direction to density and color [G].
- **Masks:** Binary images, dilated to ensure full coverage of the occluded region [S1].
- **Residuals:** Float32 images representing the difference between the original input view and the inpainted view [S1].

**Parameters:**
- Downscale factor: 4 (all input images downsized by 4×) [S1].
- Distortion loss weight: $\gamma_{dist} = 0.01$ [S1].
- Bilateral solver brightness/color bandwidths: $\sigma_c = 4$ [S1].
- Bilateral solver spatial bandwidth: $\sigma_s = 128$ [S1].
- Bilateral solver smoothness strength: $\lambda = 128$ [S1].
- Bilateral solver PCG iterations: $K_{pcg} = 25$ [S1].
- Disocclusion handling interval: $N_{do} = 3000$ iterations [S1].
- Depth supervision steps: $N_{depth} = 2000$ [S1].
- Bilateral solver steps: $N_{bilateral} = 2000$ [S1].
- Total training iterations: 10,000 [S1].
- Loss weights: $\gamma_{depth} = 4$, $\gamma_{rec} = 2$, $\gamma_{do} = 1$, $\eta_{do} = 0.25$, $\gamma_{smooth} = 1000$, $\gamma_{ei} = 2$ [S1].
- Mask dilation: 5 iterations with a 5×5 kernel for input masks; 4 iterations with a 3×3 kernel for disocclusion masks [S1].

**Steps:**
1. **Preprocessing:** Downscale all input images and masks by 4× [S1]. Dilate input masks $M_i$ by 5 iterations using a 5×5 kernel to ensure the inpainted region fully covers the occluded area [S1]. Dilate disocclusion masks by 4 iterations using a 3×3 kernel to remove noise [S1].
2. **Reference View Inpainting:** Generate the inpainted reference view $I_{t,ref}$ using Stable Diffusion Inpainting v2 conditioned on $I_{r,ref}$, $M_{ref}$, and the text prompt [S1]. If the generated image contains unwanted objects, regenerate until clean [S1].
3. **Residual Smoothing:** For each input view, compute the absolute difference between the input view and the inpainted view [S1]. Apply the bilateral solver to inpaint the residuals [S1]. The bilateral solver minimizes a weighted least-squares objective using Preconditioned Conjugate Gradient (PCG) for 25 iterations [S1].
4. **Disocclusion Handling (Periodic):** Every $N_{do} = 3000$ iterations, identify disoccluded regions [S1]. Use LaMa as the 2D inpainter for these regions [S1]. Use three target images (cameras furthest left, right, and upward) as context for LaMa [S1].
5. **NeRF Optimization:** Initialize NeRF with input views [G]. For iteration $k = 1$ to 10,000: sample rays from target camera poses [G], render color and depth [G]. Compute losses: Depth Loss (weight 4), Reconstruction Loss (weight 2), Disocclusion Loss (weight 1, scaling 0.25), Smoothness Loss (weight 1000), Distortion Loss (weight 0.01), Edge Inpainting Loss (weight 2) [S1]. Total Loss: $\mathcal{L} = \gamma_{depth}\mathcal{L}_{depth} + \gamma_{rec}\mathcal{L}_{rec} + \gamma_{do}\mathcal{L}_{do} + \gamma_{smooth}\mathcal{L}_{smooth} + \gamma_{dist}\mathcal{L}_{dist} + \gamma_{ei}\mathcal{L}_{ei}$ [S1]. Backpropagate and update NeRF parameters [G]. Depth and reconstruction losses are active for the first 2000 iterations [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reference_guided_inpainting(input_views, input_masks, reference_view, reference_mask, text_prompt, target_cameras):
    # 1. Preprocessing
    def downscale_4x(img):
        return torch.nn.functional.interpolate(img, scale_factor=0.25, mode='bilinear', align_corners=False)
    
    def dilate_mask(mask, kernel_size, iterations):
        kernel = torch.ones((1, 1, kernel_size, kernel_size), dtype=torch.float32)
        return (torch.nn.functional.conv2d(mask.float(), kernel, padding=kernel_size//2) > 0.5).float()
    
    input_views_down = [downscale_4x(v) for v in input_views]
    input_masks_down = [dilate_mask(m, 5, 5) for m in input_masks]
    
    # 2. Reference Inpainting
    # Stable Diffusion Inpainting v2 call with text prompt [S1]
    ref_inpainted = stable_diffusion_v2_inpaint(reference_view, reference_mask, text_prompt)
    
    # 3. Residual Smoothing
    def bilateral_solver_solve(residual, sigma_c, sigma_s, lambda_smooth, pcg_iters):
        # Solve min_u sum_p (lambda*(u_p - r_p)^2 + sigma_s^2 * sum_{q in N(p)} w_pq * (u_p - u_q)^2)
        # using PCG for pcg_iters iterations [S1]
        return pcg_solve_bilateral(residual, sigma_c, sigma_s, lambda_smooth, pcg_iters)
    
    view_substituted_views = []
    residuals = []
    
    for i in range(len(input_views_down)):
        # Warp reference to input view coordinates
        ref_warped = warp_image(ref_inpainted, reference_pose, input_poses[i])
        # Blend
        substituted = input_views_down[i] * (1 - input_masks_down[i]) + ref_warped * input_masks_down[i]
        view_substituted_views.append(substituted)
        # Compute absolute residual
        res = torch.abs(substituted - input_views_down[i])
        # Smooth residual
        smooth_res = bilateral_solver_solve(res, sigma_c=4, sigma_s=128, lambda_smooth=128, pcg_iters=25)
        residuals.append(smooth_res)
        
    # 4. Optimization Loop
    nerf = initialize_nerf(input_views_down)
    optimizer = torch.optim.Adam(nerf.parameters(), lr=0.001)
    
    for k in range(10000):
        rays = sample_rays(target_cameras)
        colors, depths = render_nerf(nerf, rays)
        
        loss_depth = torch.tensor(0.0)
        loss_rec = torch.tensor(0.0)
        loss_do = torch.tensor(0.0)
        loss_smooth = torch.tensor(0.0)
        loss_dist = torch.tensor(0.0)
        loss_ei = torch.tensor(0.0)
        
        if k < 2000:
            loss_depth = compute_depth_loss(depths, warped_ref_depth, masks)
            loss_rec = compute_reconstruction_loss(colors, view_substituted_views, masks)
            
        if k % 3000 == 0:
            do_masks = compute_disocclusion_masks(rays, nerf)
            loss_do = compute_disocclusion_loss(colors, do_masks, residuals)
            
        loss_smooth = compute_smoothness_loss(colors)
        loss_dist = compute_distortion_loss(colors, depths)
        loss_ei = compute_edge_inpainting_loss(colors, masks)
        
        total_loss = (4 * loss_depth + 
                      2 * loss_rec + 
                      1 * loss_do + 
                      1000 * loss_smooth + 
                      0.01 * loss_dist + 
                      2 * loss_ei)
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
    return nerf
```

## Operating characteristics
- **Time Complexity:** Dominated by the 10,000 iterations of NeRF optimization and the periodic 2D inpainting (LaMa/SD) [S1].
- **Memory Complexity:** Reduced by downsizing inputs by 4× [S1]. The NeRF memory footprint is standard for the resolution [G].
- **Performance:** Produces sharp, consistent inpaintings [S1]. The bilateral solver ensures smooth residuals, reducing artifacts [S1].
- **Strengths:** Controllable via text prompt; handles complex occlusions; sharp results compared to SDS-only methods [S1].
- **Limitations:** Requires a single high-quality reference view; dependent on the quality of Stable Diffusion and LaMa; may introduce semantic inconsistencies if the prompt is ambiguous [S1].
- **Evaluation Setup:** Full-reference metrics (LPIPS, FID) are computed inside bounding boxes expanded by 10% [S1]. No-reference metrics (Laplacian variance, MUSIQ) are computed across 120 renders from a spiralling camera pattern to assess 3D generalization [S1].

## Background
Originated in the paper "Reference-guided Controllable Inpainting of Neural Radiance Fields" (ICCV 2023) [S1]. It builds on the SPInNeRF framework and leverages the diversity of diffusion models for view synthesis [S1].

## Sources
[S1] Reference-guided Controllable Inpainting of Neural Radiance Fields, https://doi.org/10.1109/ICCV51070.2023.01633, fetched 2026-10-29
