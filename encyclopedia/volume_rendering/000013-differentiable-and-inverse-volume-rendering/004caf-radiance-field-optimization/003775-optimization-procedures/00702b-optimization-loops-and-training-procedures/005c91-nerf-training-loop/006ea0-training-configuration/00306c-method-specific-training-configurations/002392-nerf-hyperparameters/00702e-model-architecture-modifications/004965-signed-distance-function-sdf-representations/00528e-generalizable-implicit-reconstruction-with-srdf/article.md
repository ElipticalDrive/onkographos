# Generalizable Implicit Reconstruction with SRDF

Also called: VolRecon, Volume Rendering of Signed Ray Distance Functions for Generalizable Multi-View Reconstruction

## Overview
VolRecon is a generalizable implicit reconstruction method that uses Signed Ray Distance Functions (SRDF) to reconstruct scenes with fine details and little noise by combining projection features aggregated from multi-view features and volume features interpolated from a coarse global feature volume [S1]. Unlike standard SDF representations which define distance along any direction, SRDF defines the distance to the nearest surface along a given ray direction, enabling specific optimization for volume rendering [S1]. It sets itself apart from siblings like [SparseNeuS](15321-rs-recon.md) by incorporating local projection features and a ray transformer to aggregate features along the ray, whereas SparseNeuS relies solely on global feature volumes and an MLP, often leading to over-smoothed surfaces [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of source images $I = \{I_1, \dots, I_N\}$ where $I_i \in \mathbb{R}^{H \times W \times 3}$, representing $N$ views of a scene [S1].
*   **Scene Bounds:** The scene is bounded by a known bounding volume used for voxel grid construction [S1].
*   **Output:** A reconstructed 3D surface (via SRDF zero-level set), rendered color images, and depth maps for novel viewpoints [S1].

**Data Structures:**
1.  **Feature Maps:** Extracted from source images using a Feature Pyramid Network (FPN). Layout: $\{F_i\}_{i=1}^N \in \mathbb{R}^{\frac{H}{4} \times \frac{W}{4} \times C}$, where $C$ is the channel dimension [S1].
2.  **Global Feature Volume ($F_v$):** A 3D grid of $K^3$ voxels. Each voxel stores features aggregated from multi-view projections. Layout: $\mathbb{R}^{K \times K \times K \times C}$ [S1].
3.  **Learnable Aggregation Token ($f_0$):** A vector used in the view transformer [S1].

**Parameters:**
*   $N$: Number of source views. Reconstruction quality improves with more images [S1].
*   $M$: Number of sampled points on a ray [S1].
*   $K$: Dimension of the global feature volume grid ($K^3$ voxels) [S1].
*   $C$: Channel dimension of FPN features [S1].

**Formulas:**
The Signed Ray Distance Function (SRDF) $\tilde{d}_\Omega(p, v)$ defines the distance to the nearest surface $M$ along a ray direction $v$ ($\|v\|_2 = 1$) [S1]:
$$
\tilde{d}_\Omega(p, v) = (-1)^{1_\Omega(p)} \min_{p^* \in M, \|p^* - p\|_2 = 1} \|p - p^*\|_2
$$
where $1_\Omega(p) = 1$ if $p \in \Omega$ (inside) and $0$ if $p \notin \Omega$ (outside) [S1].

The standard Signed Distance Function (SDF) $d_\Omega(p)$ is derived from the SRDF by taking the minimum absolute value over all directions $v$ [S1]:
$$
d_\Omega(p) = (-1)^{1_\Omega(p)} \min_v (|\tilde{d}_\Omega(p, v)|) = (-1)^{1_\Omega(p)} \min_{p^* \in M} \|p - p^*\|_2
$$
The surface is defined as the zero-level set $\{p \mid d_\Omega(p) = 0\}$ [G].

**Steps:**

1.  **Feature Extraction:**
    For each source image $I_i$, extract feature maps $F_i$ using a Feature Pyramid Network [S1].

2.  **Global Feature Volume Construction:**
    a. Divide the scene bounding volume into $K^3$ voxels.
    b. For each voxel center, project it onto the feature map $F_i$ of each source view $i=1 \dots N$.
    c. Extract features using bilinear interpolation.
    d. Compute the mean and variance of the $N$ projected features and concatenate them to form initial voxel features [S1].
    e. Pass the voxel features through a 3D U-Net to regularize and aggregate information, resulting in the global feature volume $F_v$ [S1].

3.  **Ray Sampling:**
    For a pixel in the reference view, define a ray $p(t) = o + tv$ for $t \ge 0$. Sample $M$ points $\{p_m\}_{m=1}^M$ along this ray [S1].

4.  **Projection Feature Extraction:**
    For each sampled point $p_m$:
    a. Project $p_m$ onto the feature map $F_i$ of each source view $i=1 \dots N$.
    b. Extract colors $\{c_{m,i}\}_{i=1}^N$ and features $\{f_{m,i}\}_{i=1}^N$ using bilinear interpolation [S1].

5.  **View Transformer:**
    Aggregate multi-view features for point $p_m$ into a single projection feature $f_{p,m}$:
    a. Initialize input with a learnable aggregation token $f_0$ and the multi-view features $\{f_{m,i}\}_{i=1}^N$.
    b. Apply a self-attention transformer with linear attention. Do not use positional encoding as no order of source views is assumed [S1].
    c. Compute:
       $$
       f_{p,m}, \{f'_{m,i}\}_{i=1}^N = \text{ViewTrans}(f_0, \{f_{m,i}\}_{i=1}^N)
       $$
    d. The output $f_{p,m}$ is the projection feature for point $p_m$ [S1].

6.  **Ray Transformer:**
    a. For each point $p_m$ on the ray, obtain its volume feature $f_{v,m}$ by trilinear interpolation from the global feature volume $F_v$ at position $p_m$ [S1].
    b. Concatenate the projection feature $f_{p,m}$ and volume feature $f_{v,m}$ for all $M$ points.
    c. Apply a ray transformer to the sequence of concatenated features. This allows each point to attend to features of other points on the ray [S1].
    d. The ray transformer outputs the SRDF values $\tilde{d}_m$ for each sampled point $p_m$ [S1].

7.  **Volume Rendering:**
    Model the density function $\sigma(p_m)$ using the SRDF values $\tilde{d}_m$ and the distance between adjacent samples, following the NeuS formulation [S1, G]. Render the final color $C$ and depth $D$ for the pixel using standard volume rendering integrals [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VolRecon:
    def __init__(self, N, K, C, M):
        self.N = N
        self.K = K
        self.C = C
        self.M = M
        
        # FPN: downsamples input by 4x
        self.fpn = nn.Sequential(
            nn.Conv2d(3, C, 3, padding=1), nn.ReLU(),
            nn.Conv2d(C, C, 3, padding=1, stride=2), nn.ReLU(),
            nn.Conv2d(C, C, 3, padding=1, stride=2)
        )
        
        # 3D U-Net: simple 3D conv block for regularization
        self.global_volume_net = nn.Sequential(
            nn.Conv3d(2*C, C, 3, padding=1), nn.ReLU(),
            nn.Conv3d(C, C, 3, padding=1)
        )
        
        # Learnable aggregation token
        self.f0 = nn.Parameter(torch.randn(1, 1, C))
        
        # View Transformer: Linear Attention
        self.view_transformer = nn.Linear(C, C)
        
        # Ray Transformer: Standard Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=2*C, nhead=4, batch_first=True)
        self.ray_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # MLP for SRDF prediction
        self.srdf_mlp = nn.Sequential(
            nn.Linear(2*C, 2*C), nn.ReLU(),
            nn.Linear(2*C, 1)
        )

    def extract_features(self, images):
        # images: (N, 3, H, W)
        return [self.fpn(img.unsqueeze(0)).squeeze(0) for img in images]

    def build_global_volume(self, feature_maps, voxel_centers, cam_intrinsics, cam_extrinsics):
        # voxel_centers: (K^3, 3)
        all_voxel_feats = []
        for i in range(self.N):
            # Project 3D centers to 2D image coordinates
            pts_hom = torch.cat([voxel_centers, torch.ones_like(voxel_centers[:, :1])], dim=1)
            pts_cam = (cam_extrinsics[i] @ pts_hom.T).T[:, :3]
            pts_2d = (cam_intrinsics[i] @ pts_cam.T).T
            u, v = pts_2d[:, 0] / pts_2d[:, 2], pts_2d[:, 1] / pts_2d[:, 2]
            u_norm = 2 * u / (feature_maps[i].shape[2] - 1) - 1
            v_norm = 2 * v / (feature_maps[i].shape[1] - 1) - 1
            grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0).unsqueeze(0)
            feats = F.grid_sample(feature_maps[i].unsqueeze(0), grid, mode='bilinear', align_corners=True).squeeze()
            all_voxel_feats.append(feats.T)
        all_voxel_feats = torch.stack(all_voxel_feats, dim=1)
        mean_feats = torch.mean(all_voxel_feats, dim=1)
        var_feats = torch.var(all_voxel_feats, dim=1, unbiased=False)
        voxel_feats_concat = torch.cat([mean_feats, var_feats], dim=1)
        voxel_feats_3d = voxel_feats_concat.view(self.K, self.K, self.K, 2*C).permute(0, 3, 1, 2)
        F_v = self.global_volume_net(voxel_feats_3d).permute(0, 2, 3, 1)
        return F_v

    def get_projection_features(self, points, feature_maps, cam_intrinsics, cam_extrinsics):
        M = points.shape[0]
        multi_view_features = []
        for i in range(self.N):
            pts_hom = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
            pts_cam = (cam_extrinsics[i] @ pts_hom.T).T[:, :3]
            pts_2d = (cam_intrinsics[i] @ pts_cam.T).T
            u, v = pts_2d[:, 0] / pts_2d[:, 2], pts_2d[:, 1] / pts_2d[:, 2]
            u_norm = 2 * u / (feature_maps[i].shape[2] - 1) - 1
            v_norm = 2 * v / (feature_maps[i].shape[1] - 1) - 1
            grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0).unsqueeze(0)
            feats = F.grid_sample(feature_maps[i].unsqueeze(0), grid, mode='bilinear', align_corners=True).squeeze()
            multi_view_features.append(feats.T)
        multi_view_features = torch.stack(multi_view_features, dim=1)

        # View Transformer
        f0_batch = self.f0.expand(M, 1, -1)
        f0_batch[:, 0, :] = self.f0.squeeze(0)
        f0_batch[:, 1:, :] = multi_view_features
        view_out = self.view_transformer(f0_batch)
        f_p = view_out[:, 0, :]

        # Volume features
        pts_norm = points.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        f_v = F.grid_sample(F_v.permute(0, 3, 1, 2).unsqueeze(0), pts_norm, mode='trilinear', align_corners=True).squeeze()
        f_v = f_v.T
        return f_p, f_v

    def predict_srdf(self, points, feature_maps, cam_intrinsics, cam_extrinsics, F_v):
        f_p, f_v = self.get_projection_features(points, feature_maps, cam_intrinsics, cam_extrinsics)
        concat_features = torch.cat([f_p, f_v], dim=1)
        ray_in = concat_features.unsqueeze(0)
        ray_out = self.ray_transformer(ray_in)
        srdf_values = self.srdf_mlp(ray_out.squeeze(0)).squeeze(-1)
        return srdf_values

    def volume_render(self, points, srdf_values, step_size, colors):
        # SRDF to density mapping [G]
        densities = torch.clamp(-srdf_values / step_size, min=0.0)
        alpha = 1.0 - torch.exp(-densities * step_size)
        T = torch.cat([torch.ones_like(alpha[:1]), torch.cumprod(1.0 - alpha[:-1], dim=0)])
        weights = alpha * T
        rendered_color = torch.sum(weights.unsqueeze(-1) * colors, dim=0)
        rendered_depth = torch.sum(weights * points[:, 0], dim=0)
        return rendered_color, rendered_depth
```

## Operating characteristics
*   **Time Complexity:** Rendering is slow. It takes approximately 30 seconds to render an image and depth map with resolution $800 \times 600$ [S1]. This is attributed to the transformer operations and volume rendering integration [S1].
*   **Memory Complexity:** Memory usage is dominated by the global feature volume ($K^3$ voxels) and the feature maps [S1]. Increasing $K$ improves resolution but increases memory consumption linearly with $K^3$ [S1].
*   **Performance:** On the DTU dataset, VolRecon outperforms SparseNeuS by about 30% in sparse view reconstruction (Chamfer distance 1.38 vs 1.79 for N=3) and 22% in full view reconstruction (Chamfer distance 0.60 vs 0.66) [S1]. It achieves comparable accuracy to MVSNet in full view reconstruction and performs better in depth evaluation [S1]. Novel View Synthesis on DTU yields PSNR 15.37, MSE 0.04, SSIM 0.56 using 4 source views [S1].
*   **Strengths:** Combines local projection features and global volume features to reconstruct fine details with less noise than methods using only global volumes (like SparseNeuS) [S1]. Good generalization to large-scale scenes (ETH3D) without fine-tuning [S1].
*   **Limitations:** Rendering efficiency is limited, taking ~30s per 800×600 image [S1]. The method is not suitable for very large-scale scenes due to the fixed resolution of the global feature volume, which leads to decreased representation performance as scene scale increases [S1].

## Background
VolRecon was introduced in 2023 by researchers from IVRL [S1]. It addresses the lack of generalizability in existing neural implicit reconstruction methods that optimize per-scene parameters [S1]. It builds on [SparseNeuS](15321-rs-recon.md), extending it with SRDF and transformer-based feature aggregation [S1]. The method is designed for generalizable multi-view reconstruction, producing detailed surfaces and depth maps from input images [S1].

## Sources
[S1] VolRecon: Volume Rendering of Signed Ray Distance Functions for Generalizable Multi-View Reconstruction, https://doi.org/10.1109/cvpr52729.2023.01601, fetched 2026-10-26
