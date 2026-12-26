# Neural RGB-D Surface Reconstruction

Also called: Hybrid Scene Representation Network, Neural RGB-D

## Overview
Neural RGB-D Surface Reconstruction is a method for high-quality 3D reconstruction of room-scale scenes from an RGB-D input sequence by training a multi-layer perceptron (MLP) to represent a hybrid scene consisting of a truncated signed distance field (TSDF) for geometry and a volumetric radiance field for appearance [S1]. It solves the problem of reconstructing metric, clean meshes from noisy depth data by leveraging color information to fill gaps where depth is lacking and jointly optimizing camera poses [S1]. Unlike NeRF which uses a density-based volumetric representation, this method uses an implicit surface representation (TSDF) leading to high-quality geometry estimates and hard boundaries between occupied and free space, avoiding the semitransparent artifacts common in density-based models [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $N$ color frames $I_i$, corresponding aligned depth frames $D_i$, and initial camera poses $T_i$ [S1].
*   **Outputs:** A triangle mesh extracted via Marching Cubes from the optimized implicit scene representation [S1].

**Data Structures:**
*   **Shape MLP:** Takes encoded 3D point $\gamma(p)$ as input; outputs truncated signed distance $D_i$ [S1].
*   **Radiance MLP:** Takes encoded view direction $\gamma(d)$, intermediate feature from shape MLP, and per-frame latent corrective code vector as input; outputs surface radiance $c_i$ [S1].
*   **Camera Poses $T_i$:** Represented with Euler angles and a translation vector for every frame [S1].
*   **Image-plane Deformation Field:** A 6-layer ReLU MLP acting as a residual to pixel location before unprojecting into a 3D ray [S1]. Same for every frame [S1].
*   **Per-frame Latent Corrective Code:** Vector passed to the radiance MLP to account for exposure or white balance changes [S1].

**Parameters:**
*   **Truncation distance ($tr$):** Controls the width of the region around the surface where weights are non-zero [S1]. Typical value: 5 cm [S1].
*   **Loss weights:** $\lambda_1 = 0.1$ (RGB), $\lambda_2 = 10$ (Free-space), $\lambda_3 = 6 \times 10^3$ (Truncation) [S1].
*   **Scene scaling:** Truncation region maps to $[-1, 1]$ (positive in front of surface, negative behind) [S1].
*   **Number of fine samples ($S'_f$):** 16 [S1].
*   **Coarse sampling rate ($S'_c$):** One sample for every 1.5 cm of ray length on average [S1].
*   **Ray length:** Must be greater than the largest distance in the scene to be reconstructed [S1]. Typical range: 4 to 8 meters [S1].
*   **Optimizer:** ADAM with learning rate $5 \times 10^{-4}$ [S1].
*   **Training iterations:** $2 \times 10^5$ iterations, computing gradient w.r.t. $|P_b| = 1024$ randomly chosen rays per iteration [S1].

**Steps:**
1.  **Initialization:** Initialize camera poses $T_i$ using BundleFusion [S1].
2.  **Ray Generation and Refinement:** For a pixel $p$ in batch $b$, retrieve its 2D location [S1]. Shift the ray origin/direction using the 2D vector from the deformation field [S1]. Transform to world space using camera pose $T_i$ [S1].
3.  **Coarse Sampling:** Generate $S'_c$ sample points on the ray using stratified sampling [S1].
4.  **Zero-Crossing Search:** Evaluate the Shape MLP on the $S'_c$ samples to find the zero-crossing of the predicted signed distance values, providing a coarse estimate for ray depth [S1].
5.  **Fine Sampling:** Generate $S'_f$ sample points around the identified zero-crossing [S1].
6.  **Network Forward Pass:** Perform a forward pass of the Shape MLP and Radiance MLP for all $S'_c + S'_f$ samples [S1]. Concatenate the MLP outputs from both steps [S1].
7.  **Weight Calculation:** For each sample $i$, calculate weight $w_i$ using the signed distance $D_i$ and truncation distance $tr$:
    $$w_i = \sigma \left( \frac{D_i}{tr} \right) \cdot \sigma \left( -\frac{D_i}{tr} \right)$$
    where $\sigma$ is the sigmoid function [S1]. Weights fall to zero as distance from the surface increases [S1]. To account for multiple intersections, weights of samples beyond the first truncation region are set to zero [S1].
8.  **Color Integration:** Compute the integrated color $\mathbf{C}$ for the ray:
    $$\mathbf{C} = \frac{1}{\sum_{i=0}^{K-1} w_i} \sum_{i=0}^{K-1} w_i \cdot \mathbf{c}_i$$
    where $K$ is the total number of samples ($S'_c + S'_f$), $w_i$ are weights, and $\mathbf{c}_i$ are radiance values [S1].
9.  **Loss Computation:** Compute the global objective function $\mathcal{L}(\mathcal{P})$ where $\mathcal{P}$ includes network parameters $\Theta$ and camera poses $T_i$:
    $$\mathcal{L}(\mathcal{P}) = \sum_{b=0}^{B-1} \lambda_1 \mathcal{L}_{rgb}^b(\mathcal{P}) + \lambda_2 \mathcal{L}_{fs}^b(\mathcal{P}) + \lambda_3 \mathcal{L}_{tr}^b(\mathcal{P})$$
    *   **RGB Loss:** $\mathcal{L}_{rgb}^r(\mathcal{P}) = \frac{1}{|P_b|} \sum_{p \in P_b} (C_p - \hat{C}_p)^2$, where $C_p$ is predicted color, $\hat{C}_p$ is observed color, and $P_b$ is the set of pixels in batch $b$ [S1].
    *   **Free-space Loss:** $\mathcal{L}_{fs}^{\text{b}}(\mathcal{P}) = \frac{1}{|P_b|} \sum_{p \in P_b} \frac{1}{|\mathcal{S}_p^{fs}|} \sum_{s \in \mathcal{S}_p^{fs}} (D_s - tr)^2$, where $\mathcal{S}_p^{fs}$ are samples between camera origin and truncation region, and $D_s$ is predicted signed distance [S1].
    *   **Truncation Loss:** $\mathcal{L}_{tr}^{\alpha}(\mathcal{P}) = \frac{1}{|P_b|} \sum_{p \in P_b} \frac{1}{|S_p^{tr}|} \sum_{s \in S_p^{tr}} (D_s - \hat{D}_s)^2$, where $S_p^{tr}$ are samples within truncation region, $D_s$ is predicted signed distance, and $\hat{D}_s$ is observed signed distance from depth sensor [S1].
10. **Optimization:** Optimize the scene representation's MLPs, per-frame corrective codes, input camera poses, and an image-plane deformation field by computing losses for the signed distance $D_i$ of the samples and the final integrated color $C$ with respect to the input depth and color views [S1].
11. **Mesh Extraction:** At evaluation time, use Marching Cubes with spatial resolution of 1 cm to extract a triangle mesh from the optimized implicit scene representation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def sinusoidal_encoding(x, num_freq_bands=10):
    """Standard NeRF positional encoding."""
    freq_bands = 2.0 ** torch.linspace(0, num_freq_bands - 1, num_freq_bands)
    x = x.unsqueeze(-1) * freq_bands
    return torch.sin(torch.cat([x, x + torch.pi/2], dim=-1))

def compute_weights(D, tr):
    """Compute rendering weights from signed distance values."""
    return torch.sigmoid(D / tr) * torch.sigmoid(-D / tr)

def unproject_pixel(uv, intrinsics, camera_pose):
    """Unproject 2D pixel coordinates to 3D ray origin and direction."""
    uv_h = torch.cat([uv, torch.ones_like(uv[..., :1])], dim=-1)
    ray_dir_cam = torch.inverse(intrinsics) @ uv_h.t()
    ray_dir_cam = ray_dir_cam / torch.norm(ray_dir_cam, dim=0, keepdim=True)
    ray_origin_cam = torch.zeros_like(ray_dir_cam)
    ray_origin_world = (camera_pose[:3, :3] @ ray_origin_cam.t()).t() + camera_pose[:3, 3]
    ray_dir_world = (camera_pose[:3, :3] @ ray_dir_cam.t()).t()
    return ray_origin_world, ray_dir_world

def render_ray(ray_origin, ray_direction, shape_mlp, radiance_mlp, tr, S_c, S_f, latent_code):
    # 1. Coarse Stratified Sampling
    t_coarse = torch.linspace(0, 1.0, S_c + 1)[:-1] + torch.rand(S_c) * (1.0 / S_c)
    points_coarse = ray_origin.unsqueeze(0) + t_coarse.unsqueeze(1) * ray_direction.unsqueeze(0)
    points_coarse_enc = sinusoidal_encoding(points_coarse)
    D_coarse, feat_coarse = shape_mlp(points_coarse_enc)

    # 2. Zero-Crossing Search
    signs = torch.sign(D_coarse)
    zero_cross_indices = torch.where(signs[:-1] != signs[1:])[0]
    if len(zero_cross_indices) == 0:
        closest_idx = torch.argmin(torch.abs(D_coarse))
        t_zero = t_coarse[closest_idx]
    else:
        idx = zero_cross_indices[0]
        t1, t2 = t_coarse[idx], t_coarse[idx+1]
        d1, d2 = D_coarse[idx], D_coarse[idx+1]
        t_zero = t1 - d1 * (t2 - t1) / (d2 - d1)

    # 3. Fine Sampling around zero-crossing
    window = 0.1
    t_fine = torch.linspace(max(0, t_zero - window/2), min(1.0, t_zero + window/2), S_f)
    points_fine = ray_origin.unsqueeze(0) + t_fine.unsqueeze(1) * ray_direction.unsqueeze(0)
    points_fine_enc = sinusoidal_encoding(points_fine)
    D_fine, feat_fine = shape_mlp(points_fine_enc)

    # 4. Concatenate and Sort
    t_all = torch.cat([t_coarse, t_fine])
    D_all = torch.cat([D_coarse, D_fine])
    feat_all = torch.cat([feat_coarse, feat_fine])
    sorted_indices = torch.argsort(t_all)
    t_all = t_all[sorted_indices]
    D_all = D_all[sorted_indices]
    feat_all = feat_all[sorted_indices]

    # 5. Handle Multiple Intersections
    weights = compute_weights(D_all, tr)
    if len(zero_cross_indices) > 0:
        idx = zero_cross_indices[0]
        t1_s, t2_s = t_all[idx], t_all[idx+1]
        d1_s, d2_s = D_all[idx], D_all[idx+1]
        t_cross_s = t1_s - d1_s * (t2_s - t1_s) / (d2_s - d1_s)
        mask = t_all > t_cross_s
        weights[mask] = 0.0

    # 6. Radiance
    dir_enc = sinusoidal_encoding(ray_direction.unsqueeze(0).expand(len(t_all), -1))
    latent_expanded = latent_code.unsqueeze(0).expand(len(t_all), -1)
    radiance_input = torch.cat([dir_enc, feat_all, latent_expanded], dim=-1)
    radiance = radiance_mlp(radiance_input)

    # 7. Integration
    total_weight = torch.sum(weights)
    if total_weight == 0:
        return torch.zeros(3), t_all, D_all, feat_all
    color = torch.sum(weights.unsqueeze(1) * radiance, dim=0) / total_weight
    return color, t_all, D_all, feat_all

def train_step(batch, shape_mlp, radiance_mlp, deform_field, poses, latent_codes,
               tr, lambda1, lambda2, lambda3, S_c, S_f, intrinsics, depth_maps):
    optimizer = torch.optim.Adam(list(shape_mlp.parameters()) + list(radiance_mlp.parameters()) + 
                                 list(deform_field.parameters()) + list(poses) + list(latent_codes), lr=5e-4)
    optimizer.zero_grad()

    total_rgb_loss = 0.0
    total_fs_loss = 0.0
    total_tr_loss = 0.0
    pixel_count = 0

    for frame_idx, (image, depth, pixels) in enumerate(batch):
        pose = poses[frame_idx]
        latent = latent_codes[frame_idx]
        depth_map = depth_maps[frame_idx]

        for p in pixels:
            uv = p.float()
            shift = deform_field(uv)
            uv_shifted = uv + shift
            ray_origin, ray_direction = unproject_pixel(uv_shifted, intrinsics, pose)

            color_pred, t_all, D_all, _ = render_ray(ray_origin, ray_direction, shape_mlp, radiance_mlp, tr, S_c, S_f, latent)

            color_gt = image[p]
            rgb_loss = torch.mean((color_pred - color_gt)**2)
            total_rgb_loss += rgb_loss

            # Free-space loss: samples between camera and truncation region (D > tr)
            fs_mask = D_all > tr
            if torch.any(fs_mask):
                fs_loss = torch.mean((D_all[fs_mask] - tr)**2)
                total_fs_loss += fs_loss

            # Truncation loss: samples within truncation region (|D| < tr)
            tr_mask = torch.abs(D_all) < tr
            if torch.any(tr_mask):
                points_tr = ray_origin.unsqueeze(0) + t_all[tr_mask].unsqueeze(1) * ray_direction.unsqueeze(0)
                cam_coords = torch.inverse(intrinsics) @ ((points_tr - pose[:3, 3]).t())
                uv_pt = cam_coords[:2] / cam_coords[2]
                d_val = torch.nn.functional.grid_sample(depth_map.unsqueeze(0).unsqueeze(0), uv_pt.unsqueeze(0).unsqueeze(0), mode='bilinear', padding_mode='border').squeeze()
                tr_loss = torch.mean((D_all[tr_mask] - d_val)**2)
                total_tr_loss += tr_loss

            pixel_count += 1

    total_loss = lambda1 * (total_rgb_loss / pixel_count) + lambda2 * (total_fs_loss / pixel_count) + lambda3 * (total_tr_loss / pixel_count)
    total_loss.backward()
    optimizer.step()
    return total_loss.item()
```

## Subtopics

### [InFusionSurf](12834-infusionsurf.md)
InFusionSurf is a NeRF-style RGB-D 3D surface reconstruction framework that refines depth information to enhance reconstruction quality with minimal impact on optimization time, using per-frame intrinsic refinement and TSDF Fusion prior learning. It addresses camera motion-induced blurs in depth frames by correcting the camera intrinsic matrix per frame and accelerates training by pre-training the geometric prior using classical TSDF Fusion. It builds on Neural RGB-D Surface Reconstruction by adding specific intrinsic refinement and a two-stage initialization process.

## Operating characteristics
*   **Time and Memory Complexity:** The method uses coordinate-based MLPs, so memory usage is low (only MLP weights and latent codes), scaling with network size rather than scene resolution [G]. Time complexity depends on the number of samples per ray and iterations [G]. Training takes $2 \times 10^5$ iterations [S1].
*   **Measured Performance:** On 10 synthetic scenes, the method achieved a Chamfer $\ell_1$ distance of 0.044, IoU of 0.747, Normal Consistency of 0.918, and F-score of 0.924 [S1].
*   **Strengths:** Produces high-quality, metric 3D reconstructions with hard boundaries, avoiding noisy artifacts in free space common in density-based models like NeRF [S1]. It leverages color to fill gaps in noisy depth data [S2].
*   **Limitations:** Requires RGB-D input [S1]. If the coarse sampling rate is too low, the zero-crossing may be missed, leading to reconstruction failures [S1]. Performance depends on the quality of initial camera poses (initialized via BundleFusion) [S1].
*   **When to use:** When high-quality metric mesh reconstruction is required from RGB-D data, especially when depth is noisy or incomplete [G].
*   **When not to use:** When only color images are available (use NeRF or variants) or when novel view synthesis without metric geometry is the primary goal [G].

## Background
Neural RGB-D Surface Reconstruction was proposed by Dejan Azinović, Ricardo Martin-Brualla, Dan B Goldman, Matthias Nießner, and Justus Thies [S1]. It was published in CVPR 2022 [S1]. The method reformulates the neural radiance field definition in NeRF, replacing it with a differentiable rendering formulation based on signed distance fields specifically tailored to geometry reconstruction [S1]. It builds on the shared principles of specific model architectures [8585-specific-model-architectures.md] [G].

## Sources
[S1] Neural RGB-D Surface Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00619, fetched 2026-10-26
[S2] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
