# Mip-Splatting Training Loop & Evaluation Pipeline

Also called: 3D Gaussian Splatting Training Schedule, Mip-3DGS Training Loop

## Overview
This article describes the complete training iteration and evaluation procedure for Mip-Splatting, a method that extends 3D Gaussian Splatting by incorporating subpixel-aware rendering and hybrid loss computation to mitigate aliasing artifacts [S1, unofficial]. The pipeline handles camera sampling, adaptive densification and pruning, and quantitative metric reporting [S1, unofficial]. It differs from the standard [3D Gaussian Splatting Training Loop](15139-3d-gaussian-splatting-training-loop.md) by introducing explicit subpixel jittering for both the rendered image and the ground truth, and by managing a specific schedule for spherical harmonics degree increments and 3D filter updates [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   `gaussians`: The set of 3D Gaussians with attributes (means, covariances, opacities, SH coefficients, scales, rotations) [S1, unofficial].
*   `viewpoint_stack`: A list of training camera poses [S1, unofficial].
*   `trainCameras`: Full list of training cameras, including high-resolution variants [S1, unofficial].
*   `pipe`: Pipeline parameters (e.g., `convert_SHs_python`, `compute_cov3D_python`) [S1, unofficial].
*   `background`: Background color tensor [S1, unofficial].
*   `opt`: Optimization hyperparameters (learning rates, thresholds, intervals) [S1, unofficial].
*   `dataset`: Dataset configuration flags (`ray_jitter`, `resample_gt_image`, `sample_more_highres`, `white_background`, `kernel_size`) [S1, unofficial].
*   `scene`: Scene configuration containing `cameras_extent` [S1, unofficial].

**Outputs:**
*   Updated `gaussians` state [S1, unofficial].
*   Quantitative metrics (SSIM, PSNR, LPIPS) logged to TensorBoard and saved to JSON files [S1, unofficial].

### Data Structures
*   `gaussians.max_radii2D`: Tensor of shape `(N,)` storing the maximum image-space radius for each Gaussian, used for pruning [S1, unofficial].
*   `gaussians.optimizer`: Standard optimizer (e.g., Adam) managing gradients for Gaussian parameters [S1, unofficial].
*   `subpixel_offset`: Tensor of shape `(H, W, 2)` with values in `[-0.5, 0.5]`, representing the subpixel shift for each pixel [S1, unofficial].

### Parameters
*   `opt.iterations`: Total training iterations. Default: 30,000 [S1, unofficial].
*   `opt.densify_from_iter`: Iteration at which densification begins. Default: 500 [S1, unofficial].
*   `opt.densify_until_iter`: Iteration at which densification stops. Default: 15,000 [S1, unofficial].
*   `opt.densification_interval`: Frequency of densification steps. Default: 100 [S1, unofficial].
*   `opt.opacity_reset_interval`: Frequency of opacity resets. Default: 3,000 [S1, unofficial].
*   `opt.densify_grad_threshold`: Gradient threshold for densification. Default: 0.0002 [S1, unofficial].
*   `opt.lambda_dssim`: Weight for the DSSIM term in the loss. Default: 0.2 [S1, unofficial].
*   `dataset.kernel_size`: Kernel size for rendering. Default: 0.1 [S1, unofficial].
*   `dataset.ray_jitter`: Boolean flag to enable subpixel jittering. Default: False [S1, unofficial].
*   `dataset.resample_gt_image`: Boolean flag to resample ground truth images. Default: False [S1, unofficial].
*   `dataset.sample_more_highres`: Boolean flag to increase high-res camera sampling. Default: False [S1, unofficial].
*   `dataset.white_background`: Boolean flag for white background assumption. Default: False [S1, unofficial].
*   `--test_iterations`: List of iterations for validation. Default: `[7000, 30000]` [S1, unofficial].
*   `--save_iterations`: List of iterations for model saving. Default: `[7000, 30000]` [S1, unofficial].
*   `--checkpoint_iterations`: List of iterations for optimizer checkpoints. Default: `[]` [S1, unofficial].

### Steps
1.  **Learning Rate Update:** Update the learning rates for all Gaussian parameters based on the current iteration using `gaussians.update_learning_rate(iteration)` [S1, unofficial].
2.  **SH Degree Increment:** Every 1,000 iterations, increase the spherical harmonics degree using `gaussians.oneupSHdegree()` [S1, unofficial].
3.  **Camera Sampling:** Pop a random camera from `viewpoint_stack` [S1, unofficial]. If `dataset.sample_more_highres` is true and a random number is less than 0.3, override with a high-resolution camera from `trainCameras[highresolution_index]` [S1, unofficial].
4.  **Subpixel Offset Generation:** If `dataset.ray_jitter` is enabled, generate a `subpixel_offset` tensor of shape `(H, W, 2)` with values in `[-0.5, 0.5]` on CUDA [S1, unofficial]. Otherwise, set `subpixel_offset = None` [S1, unofficial].
5.  **Rendering:** Render the scene by calling `render(viewpoint_cam, gaussians, pipe, background, kernel_size=dataset.kernel_size, subpixel_offset=subpixel_offset)` [S1, unofficial]. Extract `image`, `viewspace_point_tensor`, `visibility_filter`, and `radii` from the returned dictionary [S1, unofficial].
6.  **Ground Truth Resampling:** If `dataset.resample_gt_image` is true, resample the ground truth image using the `subpixel_offset` via `create_offset_gt(gt_image, subpixel_offset)` to align it with the jittered rendering [S1, unofficial].
7.  **Statistics Tracking:** Update max image-space radii by computing `gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])` [S1, unofficial]. Add densification stats by calling `gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)` [S1, unofficial].
8.  **Densification and Pruning:** If `iteration > opt.densify_from_iter` and `iteration % opt.densification_interval == 0`, compute `size_threshold = 20` if `iteration > opt.opacity_reset_interval`, else `None` [S1, unofficial]. Call `gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)` [S1, unofficial]. Call `gaussians.compute_3D_filter(cameras=trainCameras)` to update 3D filters [S1, unofficial].
9.  **Opacity Reset:** If `iteration % opt.opacity_reset_interval == 0` or if `dataset.white_background` is true and `iteration == opt.densify_from_iter`, reset opacities [S1, unofficial].
10. **3D Filter Update (Post-Densification):** After densification stops (`iteration > opt.densify_until_iter`), if `iteration % 100 == 0` and `iteration < opt.iterations - 100`, update the 3D filter via `gaussians.compute_3D_filter(cameras=trainCameras)` [S1, unofficial].
11. **Optimization Step:** Perform `gaussians.optimizer.step()` followed by `gaussians.optimizer.zero_grad(set_to_none=True)` [S1, unofficial].
12. **Evaluation:** At iterations specified in `--test_iterations`, load rendered and ground truth images from `test_preds_{scale}` and `gt_{scale}` directories [S1, unofficial]. Compute per-image SSIM, PSNR, and LPIPS (using VGG network) [S1, unofficial]. Average metrics across all images in the view set [S1, unofficial]. Log to TensorBoard and save to `results.json` and `per_view.json` [S1, unofficial].

### Loss Function
The total loss $L$ is a weighted combination of L1 loss and DSSIM:
$$L = (1 - \lambda_{\text{dssim}}) L_{\text{L1}} + \lambda_{\text{dssim}} (1 - \text{SSIM}(I_{\text{render}}, I_{\text{gt}}))$$
where $L_{\text{L1}}$ is the L1 loss between the rendered image $I_{\text{render}}$ and the ground truth image $I_{\text{gt}}$, and $\lambda_{\text{dssim}}$ is the DSSIM weight (default 0.2) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import torch
import torch.nn.functional as F

def train_mip_splatting_iteration(iteration, gaussians, viewpoint_stack, trainCameras, pipe, background, opt, dataset, scene):
    # 1. Update Learning Rates
    gaussians.update_learning_rate(iteration)

    # 2. Increment SH Degree every 1000 iterations
    if iteration % 1000 == 0:
        gaussians.oneupSHdegree()

    # 3. Sample Camera
    if len(viewpoint_stack) > 0:
        idx = random.randint(0, len(viewpoint_stack) - 1)
        viewpoint_cam = viewpoint_stack.pop(idx)
    else:
        viewpoint_cam = trainCameras[0]

    if dataset.sample_more_highres and random.random() < 0.3:
        viewpoint_cam = trainCameras[highresolution_index]

    # 4. Generate Subpixel Offset
    if dataset.ray_jitter:
        H, W = viewpoint_cam.image_height, viewpoint_cam.image_width
        subpixel_offset = torch.rand((H, W, 2), device='cuda') - 0.5
    else:
        subpixel_offset = None

    # 5. Render Scene
    render_pkg = render(
        viewpoint_cam, gaussians, pipe, background,
        kernel_size=dataset.kernel_size, subpixel_offset=subpixel_offset
    )
    image = render_pkg['image']
    viewspace_point_tensor = render_pkg['viewspace_point_tensor']
    visibility_filter = render_pkg['visibility_filter']
    radii = render_pkg['radii']

    # 6. Resample Ground Truth if needed
    gt_image = dataset.get_image(viewpoint_cam)
    if dataset.resample_gt_image and subpixel_offset is not None:
        gt_image = create_offset_gt(gt_image, subpixel_offset)

    # 7. Track Statistics
    gaussians.max_radii2D[visibility_filter] = torch.max(
        gaussians.max_radii2D[visibility_filter],
        radii[visibility_filter]
    )
    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

    # 8. Densification and Pruning
    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
        gaussians.densify_and_prune(
            opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold
        )
        gaussians.compute_3D_filter(cameras=trainCameras)

    # 9. Opacity Reset
    if iteration % opt.opacity_reset_interval == 0:
        gaussians.reset_opacities()
    elif dataset.white_background and iteration == opt.densify_from_iter:
        gaussians.reset_opacities()

    # 10. Post-Densification 3D Filter Update
    if iteration > opt.densify_until_iter and iteration % 100 == 0 and iteration < opt.iterations - 100:
        gaussians.compute_3D_filter(cameras=trainCameras)

    # 11. Compute Loss and Optimize
    l1_loss = F.l1_loss(image, gt_image)
    # SSIM computation not provided in sources [G]
    ssim_val = 0.0
    loss = (1 - opt.lambda_dssim) * l1_loss + opt.lambda_dssim * (1 - ssim_val)

    loss.backward()
    gaussians.optimizer.step()
    gaussians.optimizer.zero_grad(set_to_none=True)

    # 12. Evaluation
    if iteration in opt.test_iterations:
        # Load rendered and ground truth images from test_preds_{scale} and gt_{scale} directories [S1, unofficial]
        # Compute per-image SSIM, PSNR, and LPIPS (using VGG network) [S1, unofficial]
        # Average metrics across all images in the view set [S1, unofficial]
        # Log to TensorBoard and save to results.json and per_view.json [S1, unofficial]
        pass

    return image, loss
```

### Edge Cases and Pitfalls
*   **Precision:** Subpixel jittering requires floating-point precision for the offset tensor [S1, unofficial]. Ensure the offset is generated on the same device (CUDA) as the rendering pipeline to avoid synchronization errors [S1, unofficial].
*   **Degenerate Input:** If `viewpoint_stack` is empty, a fallback camera must be selected to prevent crashes [S1, unofficial].
*   **Timing:** The 3D filter update after densification stops is conditional on `iteration < opt.iterations - 100` to avoid unnecessary computation in the final iterations [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Mip-Splatting was introduced by the autonomous vision group, building upon the original 3D Gaussian Splatting framework [S1, unofficial]. It addresses the issue of aliasing in differentiable rendering by treating the Gaussian splats as mipmaps, effectively blurring them based on their screen-space size [S1, unofficial]. The training loop described here corresponds to the implementation in the Mip-Splatting repository [S1, unofficial].

## Sources
[S1] autonomousvision/mip-splatting, https://github.com/autonomousvision/mip-splatting, fetched 2026-10-26 (unofficial)
