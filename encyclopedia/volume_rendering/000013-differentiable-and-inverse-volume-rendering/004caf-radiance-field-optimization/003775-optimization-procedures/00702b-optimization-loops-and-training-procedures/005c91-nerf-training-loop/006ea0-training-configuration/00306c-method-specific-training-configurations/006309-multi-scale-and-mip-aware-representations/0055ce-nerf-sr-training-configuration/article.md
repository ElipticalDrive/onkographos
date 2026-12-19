# NeRF-SR Training Configuration


## Overview
NeRF-SR is a training configuration for high-resolution novel view synthesis using low-resolution inputs by exploiting 3D consistency through a supersampling strategy [S1]. It builds on [Multi-scale and Mip-aware Representations](18780-multi-scale-and-mip-aware-representations.md) by optimizing a radiance field with explicit high-resolution ray supersampling [G].

## How it works
**Inputs:** Low-resolution training images (typically 100 views), camera poses (extrinsics $T$ and intrinsics $K$), and target upscaling factors (e.g., $\times 2, \times 4$) [S1].
**Outputs:** Optimized MLP parameters mapping $(x, y, z, \theta, \phi)$ to density $\sigma$ and color $\mathbf{c}$ [S1].

**Data Structures:**
*   **MLP:** Standard NeRF architecture with coarse and fine networks [S1].
*   **Ray Buffer:** Stores ray origins, directions, and resolution parameters [G].

**Algorithm Steps:**
1.  **Ray Generation:** Generate rays from camera centers through pixels at the target HR resolution [S1].
2.  **Hierarchical Sampling:** Sample $N_c = 64$ points uniformly along each ray for the coarse network [S1]. Compute weights from coarse density and opacity [G]. Sample $N_f = 64$ points from the weighted distribution for the fine network [S1].
3.  **Volume Rendering:** Render predicted pixel color $\hat{C}$ using differentiable volume rendering [G]:
    $$ \hat{C} = \sum_{i=1}^{N_f} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
    where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the accumulated transmittance, $\delta_i$ is the distance between samples, and $\sigma_i, \mathbf{c}_i$ are the density and color predicted by the fine MLP [G].
4.  **Loss Computation:** Compute photometric loss between the rendered image $\hat{C}$ and the ground truth image from the same pose [S1].
5.  **Optimization:** Update MLP parameters using the Adam optimizer [S1].

**Parameters:**
*   **Optimizer:** Adam with $\beta_1 = 0.9, \beta_2 = 0.999$ [S1].
*   **Batch Size:** 2048 rays per batch [S1].
*   **Learning Rate:** Exponential decay from $5 \cdot 10^{-4}$ to $5 \cdot 10^{-6}$ [S1].
*   **Samples:** 64 coarse, 64 fine [S1].
*   **Epochs:** 20 for Blender dataset, 30 for LLFF dataset [S1].
*   **Dataset Split:** 100 views for training, 200 images held out for testing [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# NeRF-SR Training Loop
def train_nerf_sr(model, dataloader, epochs=20, lr_init=5e-4, lr_final=5e-6):
    optimizer = Adam(model.parameters(), lr=lr_init, betas=(0.9, 0.999))
    scheduler = ExponentialLR(optimizer, gamma=(lr_final / lr_init) ** (1 / epochs))
    for epoch in range(epochs):
        for batch in dataloader:
            lr_images, poses, intrinsics, scale = batch['images'], batch['poses'], batch['intrinsics'], batch['scale_factor']
            rays = generate_hr_rays(lr_images, poses, intrinsics, scale)
            coarse_points = sample_uniform(rays, N=64)
            coarse_sigma, _ = model.query(coarse_points)
            fine_points = sample_weighted(coarse_sigma, rays, N=64)
            fine_sigma, fine_color = model.query(fine_points)
            rendered_colors = volume_render(fine_points, fine_sigma)
            gt_colors = bicubic_upsample(lr_images, scale)
            loss = l1_loss(rendered_colors, gt_colors)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

def generate_hr_rays(images, poses, intrinsics, scale):
    # Scale pixel coordinates to HR grid and generate rays
    return [ray for _ in range(len(images)) for ray in standard_ray_gen(images, poses, intrinsics, scale)]

def sample_uniform(rays, N):
    # Sample N points uniformly along ray near/far bounds
    return [uniform_sample_ray(ray, N) for ray in rays]

def sample_weighted(coarse_sigma, rays, N):
    # Sample N points per ray using coarse density weights
    return [weighted_sample_ray(ray, coarse_sigma, N) for ray in rays]

def volume_render(points, sigma):
    # Compute transmittance and weighted color sum
    delta = compute_segment_lengths(points)
    transmittance = compute_transmittance(sigma, delta)
    weights = transmittance * (1 - exp(-sigma * delta))
    return sum(w * color for w, color in zip(weights, points.color))

def bicubic_upsample(images, scale):
    # Upscale LR images to HR using bicubic interpolation
    return [bicubic_interp(img, scale) for img in images]

def l1_loss(rendered, ground_truth):
    return mean(abs(rendered - ground_truth))

def Adam(params, lr, betas):
    # Standard Adam optimizer implementation
    ...

def ExponentialLR(optimizer, gamma):
    # Standard exponential learning rate scheduler
    ...

def standard_ray_gen(images, poses, intrinsics, scale):
    # Standard ray generation logic
    ...

def uniform_sample_ray(ray, N):
    # Uniform sampling along ray
    ...

def weighted_sample_ray(ray, coarse_sigma, N):
    # Importance sampling based on coarse density
    ...

def compute_segment_lengths(points):
    # Compute distances between consecutive samples
    ...

def compute_transmittance(sigma, delta):
    # Compute accumulated transmittance
    ...
```

**Edge Cases and Pitfalls:**
*   The method does not support arbitrary-scale super-resolution; it is limited to integer upscaling factors [S1].
*   Supersampling alone may be insufficient for real-world scenes with complex structures, requiring the refinement network [S1].

## Subtopics

### Refinement Network (Ours-Refine)
A post-processing module that boosts NeRF-SR outputs with texture details and edge sharpness, particularly for real-world LLFF dataset where supersampling alone is insufficient [S1]. It uses a fixed number of reference patches ($K=8$) with dimensions $64 \times 64$ [S1]. During inference, input images are divided into non-overlapping patches and stitched together after refinement [S1]. Reference patches are extracted by backprojecting 3D coordinates from the estimated depth and camera parameters to a reference view [S1]. This method is necessary for scale $\times 4$ where supersampling derives fewer details, improving LPIPS significantly, though PSNR increases only slightly for scale $\times 2$ [S1]. Inference time is negligible (~1.3 seconds on a single 1080Ti for a $1008 \times 756$ image) compared to the ~48 seconds for NeRF's MLP rendering [S1].

## Operating characteristics
*   **Time Complexity:** Training time is comparable to training a standard HR NeRF, as it consumes no more time than training a HR NeRF directly [S1]. Inference time is dominated by the MLP rendering (~48 seconds for $1008 \times 756$ on a 1080Ti), with refinement adding ~1.3 seconds [S1].
*   **Memory Complexity:** Standard NeRF memory footprint plus overhead for storing HR ray buffers [G].
*   **Performance:** On the LLFF dataset at $\times 4$ scale, NeRF-SR with refinement achieves PSNR 25.59, SSIM 0.759, and LPIPS 0.165 [S1]. On Blender dataset, it outperforms vanilla NeRF and bicubic upsampling baselines [S1].
*   **Strengths:** Generates 3D-consistent HR details without requiring HR ground truth or external data [S1].
*   **Limitations:** Does not support arbitrary-scale super-resolution; limited to integer upscaling factors [S1]. Performance on real-world data (LLFF) benefits significantly from the refinement network, whereas synthetic data (Blender) is well-handled by supersampling alone [S1].

## Background
NeRF-SR was introduced by Wang et al. in 2021 as the first pipeline for high-resolution novel view synthesis using mostly low-resolution inputs [S1]. The method builds on [NeRF Training Loop](10000-nerf-training-loop.md) by modifying the sampling strategy to explicitly target HR frequencies [S1].

## Sources
[S1] NeRF-SR: High-Quality Neural Radiance Fields using Supersampling, https://arxiv.org/abs/2112.01759v3, fetched 2026-10-26
