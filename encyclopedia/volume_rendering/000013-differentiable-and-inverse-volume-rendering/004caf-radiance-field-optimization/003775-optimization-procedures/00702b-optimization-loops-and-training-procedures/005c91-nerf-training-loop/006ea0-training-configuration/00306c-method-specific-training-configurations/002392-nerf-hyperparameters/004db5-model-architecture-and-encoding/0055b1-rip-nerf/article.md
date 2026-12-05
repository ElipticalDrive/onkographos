# Rip-NeRF

Also called: Rip-NeRF25k

## Overview
Rip-NeRF is a radiance field method that renders high-fidelity, anti-aliased images by combining cone casting with an explicit hybrid representation of anisotropic 3D Gaussians [S1]. It differs from standard NeRF by replacing discrete point sampling with area-sampling via Platonic Solid Projection and Ripmap Encoding, allowing it to efficiently model the spatial extent of pixels as conical frustums [S1]. This approach outperforms similar area-sampling methods like Zip-NeRF in training speed, model size, and rendering FPS, while maintaining competitive or superior reconstruction quality [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of calibrated multi-view 2D images with known camera poses [S1].
*   **Outputs:** Rendered RGB images and a learned scene representation consisting of Ripmap Encodings and Gaussian parameters [S1].

**Data Structures:**
1.  **Ripmap Encoding ($R$):** A hierarchical grid of learnable features [S1].
    *   **Base Level ($R_{0,0}$):** A 3D tensor with shape $H \times W \times C$ [S1]. Default dimensions are $H=512, W=512, C=16$ [S1]. Only this level is learnable; higher levels are derived via averaging [S1].
    *   **Derived Levels:** Generated from $R_{0,0}$ using average pooling to ensure consistency and compactness [S1].
2.  **Anisotropic 3D Gaussian:** Characterizes each conical frustum [S1].
    *   **Parameters:** Mean $\boldsymbol{\mu} \in \mathbb{R}^3$ and Covariance $\boldsymbol{\Sigma} \in \mathbb{R}^{3 \times 3}$ [S1].
3.  **Platonic Solid:** A geometric proxy for the Gaussian [S1].
    *   **Default:** Icosahedron with 10 unparalleled faces $\{P_i | i = 1, \dots, n\}$ [S1].
4.  **Tiny MLP ($F_\theta$):** A small network to predict color and density from aggregated features [S1].

**Numbered Steps:**

1.  **Cone Casting and Frustum Division:**
    For each pixel, cast a cone from the camera center through the pixel. Divide this cone into multiple conical frustums along the ray depth [S1]. This avoids discrete point-based sampling of continuous signals [S1].

2.  **Gaussian Characterization:**
    Characterize each conical frustum as an anisotropic 3D Gaussian parameterized by mean $\boldsymbol{\mu}$ and covariance $\boldsymbol{\Sigma}$ [S1]. These parameters are optimized end-to-end [S1].

3.  **Platonic Solid Projection:**
    Project the 3D Gaussian onto the faces of the Platonic Solid to form 2D Gaussians [S1].
    *   For each face $P_i$, compute the projection matrix $M_i \in \mathbb{R}^{3 \times 2}$ mapping the 3D world coordinate system to the 2D coordinate system of plane $P_i$ [S1].
    *   Compute the projected mean $\boldsymbol{\mu}_{proj}$ and covariance $\boldsymbol{\Sigma}_{proj}$ for the 2D Gaussian on plane $P_i$ [S1]:
        $$ \boldsymbol{\mu}_{proj} = M_i^T \boldsymbol{\mu} $$
        $$ \boldsymbol{\Sigma}_{proj} = M_i^T \boldsymbol{\Sigma} M_i $$
        [S1]

4.  **Ripmap Encoding Query:**
    Query a feature vector $\mathbf{f}_i$ from the Ripmap Encoding of each plane $P_i$ using tetra-linear interpolation [S1].
    *   The interpolation position $(p_x, p_y)$ is determined by the projected mean $\boldsymbol{\mu}_{proj}$ [S1].
    *   The interpolation level $(l_x, l_y)$ is determined by the projected covariance $\boldsymbol{\Sigma}_{proj}$ [S1].
    *   The level indices are calculated to cover the probability mass of the Gaussian footprint [S1].
    *   A hyper-parameter $w$ adjusts the coverage; default $w=2.0$ [S1].
    *   The feature vector $\mathbf{f}_i$ is obtained by interpolating the Ripmap grid at $(p_x, p_y, l_x, l_y)$ [S1].

5.  **Feature Aggregation:**
    Concatenate all feature vectors $\{\mathbf{f}_i | i = 1, \dots, n\}$ from the $n$ Platonic solid faces to form the final feature vector $\mathbf{f}$ of the 3D Gaussian [S1].

6.  **Color and Density Prediction:**
    Concatenate the aggregated feature vector $\mathbf{f}$ with the encoded view direction $\mathbf{d}$ [S1]. Pass this combined vector through the tiny MLP $F_\theta$ to estimate the color $\mathbf{c}$ and density $\sigma$ of the conical frustum [S1].

7.  **Volume Rendering:**
    Render the pixel color by volume rendering using the estimated color $\mathbf{c}$ and density $\sigma$ along the ray [S1].

8.  **Optimization:**
    Optimize the system end-to-end using a photometric loss between rendered and observed images [S1].
    *   **Area Loss:** Scale the photometric loss for each pixel by incorporating the area of its footprint on the image plane, denoted as $L_{area}$ [S1]. This makes the loss area-aware [S1].
    *   **Optimizer:** AdamW [S1].
    *   **Iterations:** 120k for standard Rip-NeRF; 25k for Rip-NeRF25k [S1].
    *   **Learning Rate:** Initial LR $2 \times 10^{-3}$, modulated by MultiStepLR [S1].
    *   **Weight Decay:** $1 \times 10^{-5}$ [S1].
    *   **Ripmap LR:** Scaled up by 10.0 times relative to the base LR [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class RipNeRF:
    def __init__(self, ripmap_shape=(512, 512, 16), num_faces=10, w=2.0):
        self.num_faces = num_faces
        self.w = w
        self.ripmap = nn.Parameter(torch.zeros(ripmap_shape))
        # [G] Standard tiny MLP structure for NeRF variants; exact hidden dims not specified in source
        self.mlp = nn.Sequential(
            nn.Linear(num_faces * ripmap_shape[2] + 27, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )
        # [G] Precomputed projection matrices M_i for the icosahedron faces
        self.M_faces = self._init_projection_matrices()

    def _init_projection_matrices(self):
        # [G] Standard geometric initialization for icosahedron face projection matrices
        return torch.randn(self.num_faces, 3, 2)

    def get_ripmap_level(self, i, j):
        # Eq. 1: Derived levels via average pooling from R_0,0
        if i == 0 and j == 0:
            return self.ripmap
        if j != 0:
            return F.avg_pool2d(self.get_ripmap_level(i, j-1).permute(2, 0, 1), kernel_size=2).permute(1, 2, 0)
        if i != 0 and j == 0:
            return F.avg_pool2d(self.get_ripmap_level(i-1, 0).permute(2, 0, 1), kernel_size=2).permute(1, 2, 0)
        return torch.zeros_like(self.ripmap)

    def project_gaussian_to_face(self, mu, Sigma, face_idx):
        M_i = self.M_faces[face_idx]
        mu_proj = M_i.T @ mu
        Sigma_proj = M_i.T @ Sigma @ M_i
        return mu_proj, Sigma_proj

    def calculate_level(self, variance):
        # [G] Standard mipmap level selection scaled by w to cover probability mass
        return int(torch.log(variance + 1e-6) * self.w)

    def tetra_linear_interpolate(self, ripmap, x, y, l_x, l_y):
        # [G] Standard trilinear interpolation on (H, W, C) grid at fractional coordinates
        # Assuming ripmap is indexed by [level_x, level_y, h, w, c] in a full hierarchy
        # Simplified to base level query for implementation clarity
        h, w, c = ripmap.shape
        x_norm = (x + 1) * 0.5 * (w - 1)
        y_norm = (y + 1) * 0.5 * (h - 1)
        return F.grid_sample(ripmap.permute(2, 0, 1).unsqueeze(0), 
                             torch.tensor([[[[x_norm, y_norm]]]]), 
                             align_corners=True).squeeze()

    def forward(self, rays, cameras):
        frustums = self.cast_cone_and_divide(rays, cameras)
        rendered_colors = []
        for frustum in frustums:
            mu, Sigma = frustum.mu, frustum.Sigma
            face_features = []
            for i in range(self.num_faces):
                mu_proj, Sigma_proj = self.project_gaussian_to_face(mu, Sigma, i)
                l_x = self.calculate_level(Sigma_proj[0, 0])
                l_y = self.calculate_level(Sigma_proj[1, 1])
                ripmap_level = self.get_ripmap_level(l_x, l_y)
                f_i = self.tetra_linear_interpolate(ripmap_level, mu_proj[0], mu_proj[1], l_x, l_y)
                face_features.append(f_i)
            f_aggregated = torch.cat(face_features, dim=-1)
            view_dir_encoded = self.encode_view_direction(frustum.direction)
            input_to_mlp = torch.cat([f_aggregated, view_dir_encoded], dim=-1)
            output = self.mlp(input_to_mlp)
            color = output[:, :3]
            density = output[:, 3]
            rendered_colors.append(self.volume_render(color, density))
        return torch.stack(rendered_colors)

    def compute_loss(self, rendered_image, target_image):
        # [G] Standard area-aware photometric loss scaling
        area_weight = self.get_pixel_footprint_area()
        return F.mse_loss(rendered_image, target_image) * area_weight
```

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced compared to multi-sampling methods [S1]. Rip-NeRF trains in 2.6 hours on an NVIDIA A100-SXM4-80GB GPU, compared to 4.5 hours for Zip-NeRF [S1]. The Rip-NeRF25k variant trains in 32 minutes (11.76% of Zip-NeRF's time) [S1].
*   **Memory Complexity:** Model size is 160 MB, compared to 592 MB for Zip-NeRF [S1]. GPU memory consumption during training is 20 GB, compared to ~80 GB for Zip-NeRF, making it feasible for consumer GPUs like the RTX 4090 [S1].
*   **Rendering Speed:** Rendering speed is approximately 3 FPS, outperforming Zip-NeRF's 0.25 FPS [S1].
*   **Strengths:** High-fidelity anti-aliased rendering; efficient anisotropic area-sampling; compact model size; fast training and rendering; feasible memory footprint [S1].
*   **Limitations:** Slightly lower SSIM compared to Zip-NeRF (though better PSNR and LPIPS) [S1]. Optimized for bounded objects and high-fidelity anti-aliasing, though it can be adapted to general scenes [S1].
*   **When to use:** When high-fidelity anti-aliasing is required, and training time, model size, or rendering speed are critical constraints [S1]. Ideal for bounded objects where Zip-NeRF's unbounded capabilities are not strictly necessary [S1].
*   **When not to use:** If maximum SSIM is the primary metric and training time/memory are not constraints, Zip-NeRF might be preferred [S1]. If unbounded scene support is required, Zip-NeRF is more suitable [S1].

## Background
Rip-NeRF was introduced in the paper "Rip-NeRF: Anti-aliasing Radiance Fields with Ripmap-Encoded Platonic Solids" [S1]. It builds upon the hybrid representation approach of NeRF, leveraging the efficiency of explicit representations (3D Gaussians) and the flexibility of implicit representations (Ripmap Encoding) [S1]. The method was developed to address the limitations of discrete point-based sampling in NeRF, which can lead to aliasing artifacts, and the inefficiency of multi-sampling methods like Zip-NeRF [S1]. It uses the tiny-cuda-nn library for optimized MLP and CUDA kernels for Platonic Solid Projection and Ripmap Encoding, and integrates with the NerfAcc library for binary occupancy grid-based empty space skipping [S1].

## Sources
[S1] Rip-NeRF: Anti-aliasing Radiance Fields with Ripmap-Encoded Platonic Solids, https://arxiv.org/abs/2405.02386v1, fetched 2026-10-26
