# NeRF Training Setup

Also called: Control-NeRF Training Setup, Nerfstudio Training

## Overview
This article defines the training configuration for NeRF-based models using the Nerfstudio library, specifically leveraging NerfAcc and Instant-NGP for fast convergence on static scenes [S2]. It is distinguished from standard NeRF implementations by replacing the positionally encoded 3D position input with a pre-sampled 64-dimensional feature vector, thereby omitting positional encoding on the feature vector itself [S1]. This setup targets static scenes with minimal dynamic elements, such as surgical tools or moving organs [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A dataset of multi-view images (e.g., LLFF or laparoscopic surgical videos), estimated camera poses, and a pre-computed feature volume $V_s$ [S1, S2].
*   **Outputs:** Optimized network weights for the coarse ($\hat{C}_c$) and fine ($\hat{C}_f$) radiance fields, resulting in rendered images and density maps [S1, S2].

**Data Structures:**
*   **Feature Volume ($V_s$):** A 3D grid storing 64-dimensional feature vectors [S1].
*   **Ray Bundle:** A batch of rays sampled from the input images, each defined by origin and direction [S2].
*   **Sample Points:** Points along the ray used for density and color prediction [G].

**Numbered Steps:**
1.  **Ray Sampling:** Sample 1024 rays per batch from the training images [S1]. For laparoscopic applications, rays are sampled from input images and corresponding camera poses, excluding specific regions (e.g., red lines in visualization) to prevent artifacts [S2].
2.  **Feature Sampling:** For each ray, sample points along the ray length [S1]. Retrieve the 64-dimensional feature vector $\mathbf{v}_s$ for each point $\mathbf{p}$ from the volume $V_s$ using trilinear sampling $S(V_s, \mathbf{p})$ [S1].
3.  **Direction Encoding:** Apply positional encoding $\gamma(\mathbf{d})$ to the direction vector $\mathbf{d} \in \mathbb{R}^3$ of each ray [S1]. The encoding is defined as:
    $$ \gamma(\mathbf{p}) = [\sin(2^0\pi\mathbf{p}), \cos(2^0\pi\mathbf{p}), \dots, \sin(2^{L-1}\pi\mathbf{p}), \cos(2^{L-1}\pi\mathbf{p})] $$
    where $\mathbf{p}$ is each dimension of $\mathbf{d}$ and $L=4$ [S1].
4.  **Coarse Network Forward Pass:** Pass the feature vector $\mathbf{v}_s$ (without positional encoding) and the encoded direction $\gamma(\mathbf{d})$ to the coarse network $\hat{C}_c$ [S1]. The network outputs density $\sigma$ and color $\mathbf{c}$ [S1]. Sample 64 points from evenly spaced bins along the ray length [S1].
5.  **Fine Network Forward Pass:** Use the opacity results from the coarse network to sample 64 additional points from more relevant portions of the scene volume (importance sampling) [S1]. Pass these points to the fine network $\hat{C}_f$ to obtain refined density and color [S1].
6.  **Volume Rendering:** Compute the rendered color $C(\mathbf{r})$ using the discretized volume rendering integral:
    $$ C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i $$
    where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ and $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [S1, S2].
7.  **Loss Computation:** Calculate the Mean Squared Error (MSE) between the rendered color and the ground truth image color [S1][S3, unofficial].
8.  **Optimization:** Update network weights using gradient-based optimization [G].

**Parameters:**
*   **Positional Encoding Depth ($L$):** 4 [S1].
*   **Feature Vector Dimension:** 64 [S1].
*   **Batch Size:** 1024 rays [S1].
*   **Image Resolution:** 504 × 378 (LLFF datasets) [S1]. For laparoscopic videos, original resolution is 3237 × 2160, but processing may involve scaling or cropping [S2].
*   **Library:** Nerfstudio, including NerfAcc and Instant-NGP [S2].
*   **Hardware:** Single RTX A6000 GPU, 128 GB RAM [S2].

**Edge Cases and Pitfalls:**
*   **Artifact Prevention:** In laparoscopic video training, rays intersecting specific regions (visualized as red lines) must be excluded to prevent artifacts at intersections [S2].
*   **Static Scene Assumption:** The method assumes static scenes with minimal dynamic elements [S2].
*   **Numerical Stability:** Clamping $\sigma_i \delta_i$ is required to prevent underflow in transmittance $T_i$ or overflow in opacity $\alpha_i$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def positional_encoding(p, L=4):
    """Applies positional encoding to each dimension of p.
    p: tensor of shape (..., D)
    L: number of frequency bands
    Returns: tensor of shape (..., 2 * D * L)
    """
    freq_bands = 2.0 ** torch.arange(L, device=p.device)
    scaled_p = p.unsqueeze(-1) * freq_bands * torch.pi
    return torch.cat([torch.sin(scaled_p), torch.cos(scaled_p)], dim=-1).flatten(-2, -1)

def trilinear_sample(volume, points):
    """Samples feature vectors from a 3D volume at given 3D points using trilinear interpolation.
    volume: 4D tensor (D, H, W, C)
    points: 3D tensor (N, 3) in normalized coordinates [-1, 1]
    Returns: 2D tensor (N, C)
    """
    # Permute to (C, D, H, W) and add batch dim for grid_sample
    vol_perm = volume.permute(3, 0, 1, 2).unsqueeze(0)
    # grid_sample expects grid of shape (N, 1, 1, 1, 3) for 3D
    points_grid = points.unsqueeze(1).unsqueeze(1).unsqueeze(1)
    points_grid = torch.clamp(points_grid, -1.0, 1.0)
    # mode='trilinear' for 3D volumes
    out = F.grid_sample(vol_perm, points_grid, mode='trilinear', align_corners=False)
    return out.squeeze(0).squeeze(2).squeeze(2)

def sample_evenly_spaced(num_samples, near, far):
    """Returns evenly spaced depths along a ray."""
    t_vals = torch.linspace(0.0, 1.0, num_samples)
    return near + t_vals * (far - near)

def sample_importance(origins, directions, coarse_alpha, num_samples, near, far):
    """Samples depths using inverse CDF sampling based on coarse opacity."""
    # coarse_alpha: (N, num_coarse)
    pdf = coarse_alpha / (coarse_alpha.sum(dim=1, keepdim=True) + 1e-8)
    cdf = torch.cumsum(pdf, dim=1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=1)
    u = torch.rand(origins.size(0), num_samples, device=origins.device)
    indices = torch.searchsorted(cdf, u, right=True)
    indices = torch.clamp(indices, 1, cdf.size(1) - 1)
    coarse_depths = torch.linspace(near, far, coarse_alpha.size(1) + 1, device=origins.device)
    coarse_depths = coarse_depths.unsqueeze(0).expand(origins.size(0), -1)
    bin_indices = indices - 1
    t0 = coarse_depths[torch.arange(origins.size(0)), bin_indices]
    t1 = coarse_depths[torch.arange(origins.size(0)), bin_indices + 1]
    cdf_diff = cdf[torch.arange(origins.size(0)), bin_indices + 1] - cdf[torch.arange(origins.size(0)), bin_indices]
    cdf_diff = torch.clamp(cdf_diff, min=1e-8)
    t = t0 + (u - cdf[torch.arange(origins.size(0)), bin_indices]) / cdf_diff * (t1 - t0)
    return t

def nerf_training_step(batch, coarse_net, fine_net, volume, L=4, near=0.0, far=1.0):
    """Performs one training step for NeRF using feature volumes."""
    rays = batch['rays'] # (N, 2, 3)
    origins = rays[:, 0]
    directions = rays[:, 1]
    gt_colors = batch['gt_colors'] # (N, 3)
    N = origins.size(0)

    # 1. Coarse sampling
    coarse_depths = sample_evenly_spaced(64, near, far).unsqueeze(0).expand(N, -1)
    coarse_points = origins.unsqueeze(1) + coarse_depths.unsqueeze(2) * directions.unsqueeze(1)

    # 2. Feature sampling & coarse forward
    coarse_features = trilinear_sample(volume, coarse_points.reshape(-1, 3))
    coarse_features = coarse_features.reshape(N, 64, 64)
    coarse_dir_enc = positional_encoding(directions, L)
    coarse_out = coarse_net(coarse_features, coarse_dir_enc)
    coarse_sigma = coarse_out[:, :, 0]
    coarse_color = coarse_out[:, :, 1:]

    # 3. Coarse alpha & importance sampling
    coarse_deltas = torch.cat([coarse_depths[:, 1:] - coarse_depths[:, :-1],
                               torch.tensor([1e10], device=origins.device).expand(N, 1)], dim=1)
    coarse_alpha = 1.0 - torch.exp(-coarse_sigma * coarse_deltas)
    fine_depths = sample_importance(origins, directions, coarse_alpha, 64, near, far)
    fine_points = origins.unsqueeze(1) + fine_depths.unsqueeze(2) * directions.unsqueeze(1)

    # 4. Fine forward
    fine_features = trilinear_sample(volume, fine_points.reshape(-1, 3))
    fine_features = fine_features.reshape(N, 64, 64)
    fine_out = fine_net(fine_features, coarse_dir_enc)
    fine_sigma = fine_out[:, :, 0]
    fine_color = fine_out[:, :, 1:]

    # 5. Volume rendering
    fine_deltas = torch.cat([fine_depths[:, 1:] - fine_depths[:, :-1],
                             torch.tensor([1e10], device=origins.device).expand(N, 1)], dim=1)
    fine_alpha = 1.0 - torch.exp(-fine_sigma * fine_deltas)
    fine_T = torch.cumprod(torch.exp(-fine_sigma * fine_deltas), dim=1)
    fine_T = torch.cat([torch.ones_like(fine_T[:, :1]), fine_T[:, :-1]], dim=1)
    rendered_color = torch.sum(fine_alpha.unsqueeze(2) * fine_T.unsqueeze(2) * fine_color, dim=1)

    # 6. Loss
    loss = torch.mean((rendered_color - gt_colors) ** 2)
    return loss
```

## Subtopics

### Image-Based NeRF Training
Training a NeRF using RGB images as ground truth, optimizing both geometry (via Eikonal loss) and appearance (via color loss) [S3, unofficial]. It involves loading datasets, sampling random pixels, constructing ray bundles, and computing MSE color loss [S3, unofficial]. Geometry regularization is added via Eikonal loss, similar to SDF training [S3, unofficial]. Learning rate is updated using a scheduler after each epoch [S3, unofficial]. Typically runs for 250 epochs on 128x128 images for datasets like Lego [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of samples per ray (64 coarse + 64 fine) and the number of rays per batch (1024) [S1]. NerfAcc and Instant-NGP are used for fast convergence [S2].
*   **Memory Complexity:** Requires storing the 64-dimensional feature volume $V_s$ [S1]. Hardware used: Single RTX A6000 GPU, 128 GB RAM [S2].
*   **Performance:** Fast convergence on static scenes [S2].
*   **Strengths:** Efficient training on static scenes; leverages pre-computed feature volumes to avoid positional encoding of 3D positions [S1].
*   **Limitations:** Assumes static scenes; dynamic elements must be minimal or inpainted [S2].
*   **When to Use:** Static scene reconstruction, especially in medical imaging (laparoscopic surgery) where fast convergence is needed [S2].
*   **When Not to Use:** Highly dynamic scenes, scenes with significant occlusions or moving objects not handled by inpainting [S2].

## Background
Adapts the Control-NeRF feature volume approach [S1] for use with the Nerfstudio library, specifically leveraging NerfAcc and Instant-NGP for efficiency [S2]. It was applied to laparoscopic surgical videos to render entire abdominal environments, focusing on static scenes with minimal surgical tools and moving organs [S2].

## Sources
[S1] Control-NeRF: Editable Feature Volumes for Scene Rendering and Manipulation, https://arxiv.org/abs/2204.10850, fetched 2026-10-26
[S2] Towards Abdominal 3-D Scene Rendering from Laparoscopy Surgical Videos Using NeRFs, https://doi.org/10.1007/978-3-031-45673-2_9, fetched 2026-10-26
[S3] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
