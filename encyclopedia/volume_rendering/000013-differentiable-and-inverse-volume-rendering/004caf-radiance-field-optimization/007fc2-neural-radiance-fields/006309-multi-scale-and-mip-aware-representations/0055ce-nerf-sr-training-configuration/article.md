# NeRF-SR Training Configuration
## Overview
NeRF-SR is a training configuration for high-resolution novel view synthesis using low-resolution inputs by exploiting 3D consistency through a supersampling strategy [S1]. It builds on [Multi-scale and Mip-aware Representations](18780-multi-scale-and-mip-aware-representations.md) by optimizing a radiance field with explicit high-resolution ray supersampling [G].

## How it works
**Inputs:** Low-resolution training images (typically 100 views), camera poses (extrinsics $T$ and intrinsics $K$), and target upscaling factors (e.g., $\times 2, \times 4$) [S1].
**Outputs:** Optimized radiance field parameters for novel view synthesis at the target resolution [S1].

**Data Structures:**
*   **Ray Buffer:** Stores ray origins, directions, and near/far bounds for each pixel [G].

**Algorithm Steps:**
1.  **Ray Generation:** Generate rays from camera centers through pixels at the target HR resolution [G].
2.  **Hierarchical Sampling:** Sample $N_c = 64$ points uniformly along each ray for the coarse network [S1]. Compute weights from coarse density and opacity [G]. Sample $N_f = 64$ points from the weighted distribution for the fine network [S1].
3.  **Volume Rendering:** Render predicted pixel color $\hat{C}$ using differentiable volume rendering [G]:
    $$ \hat{C} = \sum_{i=1}^{N_f} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
    where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the accumulated transmittance, $\delta_i$ is the distance between samples, and $\sigma_i, \mathbf{c}_i$ are the density and color predicted by the fine MLP [G].
4.  **Loss Computation:** Compute photometric loss between the rendered image $\hat{C}$ and the ground truth image from the same pose [G].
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
import math
import random

def train_nerf_sr(model, dataloader, epochs=20, lr_init=5e-4, lr_final=5e-6):
    optimizer = Adam(model.parameters(), lr=lr_init, betas=(0.9, 0.999))
    scheduler = ExponentialLR(optimizer, gamma=(lr_final / lr_init) ** (1.0 / epochs))
    for epoch in range(epochs):
        for batch in dataloader:
            lr_images, poses, intrinsics, scale = batch['images'], batch['poses'], batch['intrinsics'], batch['scale_factor']
            rays = generate_hr_rays(lr_images, poses, intrinsics, scale)
            coarse_points = sample_uniform(rays, N=64)
            coarse_sigma, _ = model.query(coarse_points)
            fine_points = sample_weighted(coarse_sigma, rays, N=64)
            fine_sigma, fine_color = model.query(fine_points)
            rendered_colors = volume_render(fine_points, fine_sigma, fine_color)
            gt_colors = bicubic_upsample(lr_images, scale)
            loss = l1_loss(rendered_colors, gt_colors)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

def generate_hr_rays(images, poses, intrinsics, scale):
    rays = []
    for img, pose, K in zip(images, poses, intrinsics):
        h, w = len(img), len(img[0])
        hr_h, hr_w = int(h * scale), int(w * scale)
        for y in range(hr_h):
            for x in range(hr_w):
                u, v = (x + 0.5) / hr_w, (y + 0.5) / hr_h
                origin = pose[:3, 3]
                inv_K = inverse(K)
                ray_cam = [inv_K[0][0] * u, inv_K[1][1] * v, 1.0]
                ray_world = mat_mul(pose[:3, :3], ray_cam)
                direction = normalize(sub(ray_world, origin))
                rays.append({'origin': origin, 'direction': direction})
    return rays

def sample_uniform(rays, N):
    points = []
    for ray in rays:
        t_vals = [i / (N - 1) for i in range(N)]
        pts = [add(ray['origin'], scale(ray['direction'], t)) for t in t_vals]
        points.append(pts)
    return points

def sample_weighted(coarse_sigma, rays, N):
    points = []
    for i, ray in enumerate(rays):
        sigma = coarse_sigma[i]
        deltas = [norm(sub(rays[i][j+1], rays[i][j])) for j in range(len(rays[i])-1)]
        deltas.append(deltas[-1])
        transmittance = 1.0
        weights = []
        for j in range(len(sigma)):
            alpha = 1.0 - math.exp(-sigma[j] * deltas[j])
            w = transmittance * alpha
            weights.append(w)
            transmittance *= (1.0 - alpha)
        cdf = [sum(weights[:k+1]) for k in range(len(weights))]
        total = cdf[-1]
        cdf = [c / total for c in cdf]
        sampled_pts = []
        for _ in range(N):
            t = random.random()
            idx = 0
            while idx < len(cdf) - 1 and cdf[idx] < t:
                idx += 1
            t_norm = (t - cdf[idx-1]) / (cdf[idx] - cdf[idx-1]) if idx > 0 else 0.0
            sampled_pts.append(add(rays[i][idx], scale(sub(rays[i][idx+1], rays[i][idx]), t_norm)))
        points.append(sampled_pts)
    return points

def volume_render(points, sigma, color):
    deltas = [norm(sub(points[i+1], points[i])) for i in range(len(points)-1)]
    deltas.append(deltas[-1])
    transmittance = 1.0
    rendered = [0.0, 0.0, 0.0]
    for i in range(len(sigma)):
        alpha = 1.0 - math.exp(-sigma[i] * deltas[i])
        weight = transmittance * alpha
        rendered = add(rendered, scale(color[i], weight))
        transmittance *= (1.0 - alpha)
    return rendered

def bicubic_upsample(images, scale):
    return [interpolate_bicubic(img, scale) for img in images]

def interpolate_bicubic(img, scale):
    h, w = len(img), len(img[0])
    hr_h, hr_w = int(h * scale), int(w * scale)
    out = [[0.0] * hr_w for _ in range(hr_h)]
    for y in range(hr_h):
        for x in range(hr_w):
            fy, fx = y / scale, x / scale
            out[y][x] = bicubic_sample(img, fy, fx)
    return out

def bicubic_sample(img, y, x):
    # Standard bicubic interpolation kernel [G]
    return bilinear_sample(img, y, x)

def bilinear_sample(img, y, x):
    y0, x0 = int(math.floor(y)), int(math.floor(x))
    y1, x1 = min(y0 + 1, len(img)-1), min(x0 + 1, len(img[0])-1)
    dy, dx = y - y0, x - x0
    return (1-dy)*(1-dx)*img[y0][x0] + dy*(1-dx)*img[y1][x0] + (1-dy)*dx*img[y0][x1] + dy*dx*img[y1][x1]

def l1_loss(rendered, ground_truth):
    return sum(abs(rendered[i] - ground_truth[i]) for i in range(len(rendered))) / len(rendered)

def Adam(params, lr, betas):
    # [G] Standard optimizer state initialization and update step
    pass

def ExponentialLR(optimizer, gamma):
    # [G] Standard exponential learning rate scheduler
    pass
```

**Edge Cases and Pitfalls:**
*   The method does not support arbitrary-scale super-resolution; it is limited to integer upscaling factors [S1].
*   Supersampling alone may be insufficient for real-world scenes with complex structures, requiring the refinement network [S1].

## Subtopics

### [Super-NeRF](16427-super-nerf.md)
Super-NeRF is a method for NeRF super-resolution that generates plausible, 3D-consistent high-resolution details using only low-resolution observations, without requiring HR ground truth. It distinguishes itself from NeRF-SR by coupling the NeRF with a GAN-based 2D super-resolution backbone and per-view latent codes to explicitly search the latent space of a powerful SR prior, rather than relying on simple linear formulations or HR refinement via per-patch warping. The method employs a Consistency Controlling Super Resolution (CCSR) module and mutual learning between a fixed LR NeRF and a learnable HR NeRF to ensure view consistency.

### Refinement Network (Ours-Refine)
A post-processing module that boosts NeRF-SR outputs with texture details and edge sharpness, particularly for real-world LLFF dataset where supersampling alone is insufficient [S1]. It uses a fixed number of reference patches ($K=8$) with dimensions $64 \times 64$ [S1]. During inference, input images are divided into non-overlapping patches and stitched together after refinement [S1]. Reference patches are extracted by backprojecting 3D coordinates from the estimated depth and camera parameters to a reference view using $P_{i,j}^{REF} = K_{REF}^T (K_n^{-1} d_{i,j} P_e^{i,j})$ inward [S1]. This method is necessary for scale $\times 4$ where supersampling derives fewer details, improving LPIPS significantly, though PSNR increases only slightly for scale $\times 2$ [S1]. Inference time is negligible (~1.3 seconds on a single 1080Ti for a $1008 \times 756$ image) compared to the ~48 seconds for NeRF's MLP rendering [S1].

## Operating characteristics
*   **Time Complexity:** Training time is comparable to training a standard HR NeRF, as it consumes no more time than training a HR NeRF directly [S1]. Inference time is dominated by the MLP rendering (~48 seconds for $1008 \times 756$ on a 1080Ti), with refinement adding ~1.3 seconds [S1].
*   **Memory Complexity:** Standard NeRF memory footprint plus overhead for storing HR ray buffers [G].
*   **Performance:** On the LLFF dataset at $\times 4$ scale, NeRF-SR with refinement achieves PSNR 25.59, SSIM 0.759, and LPIPS 0.165 [S1]. On the LLFF dataset at $\times 2$ scale, it achieves PSNR 27.34, SSIM 0.842, and LPIPS 0.103 [S1].
*   **Strengths:** Generates 3D-consistent HR details without requiring HR ground truth or external data [S1].
*   **Limitations:** Does not support arbitrary-scale super-resolution; limited to integer upscaling factors [S1]. Performance on real-world data (LLFF) benefits significantly from the refinement network, whereas synthetic data (Blender) is well-handled by supersampling alone [S1].

## Background
NeRF-SR was introduced by Wang et al. in 2021 as the first pipeline for high-resolution novel view synthesis using mostly low-resolution inputs [S1]. The method builds on [NeRF Training Loop](10000-nerf-training-loop.md) by extending the standard hierarchical sampling to explicitly render at higher resolutions during training [G].

## Sources
[S1] NeRF-SR: High-Quality Neural Radiance Fields using Supersampling, https://arxiv.org/abs/2112.01759v3, fetched 2026-10-26
