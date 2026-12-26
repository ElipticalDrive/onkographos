# Rip-NeRF

Also called: Rip-NeRF25k

## Overview
Rip-NeRF is a radiance field method that renders high-fidelity anti-aliased images by combining cone casting with an anisotropic 3D Gaussian representation encoded via Platonic Solids and Ripmaps [S1]. It differs from standard NeRF by replacing discrete point sampling with area-sampling of conical frustums, and from Zip-NeRF by using a compact Ripmap-Encoded Platonic Solid projection instead of a multi-sampling mechanism, resulting in significantly faster training and smaller model size [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of calibrated multi-view 2D images with known camera poses [S1].
*   **Outputs:** Rendered pixel colors and densities for anti-aliased image synthesis [S1].

**Data Structures:**
1.  **Ripmap Encoding ($R$):** A hierarchical feature grid [S1].
    *   **Base Level ($R_{0,0}$):** Learnable tensor of shape $H \times W \times C$ [S1].
    *   **Derived Levels:** Generated from $R_{0,0}$ using average pooling to ensure consistency and compactness [S1].
2.  **Platonic Solid:** A set of projection planes (default: icosahedron with 10 faces) used to project the 3D Gaussian onto 2D planes for Ripmap querying [S1].
3.  **Anisotropic 3D Gaussian:** Characterizes a conical frustum, defined by mean $\boldsymbol{\mu}$ and covariance $\boldsymbol{\Sigma}$ [S1].
4.  **Tiny MLP ($F_\theta$):** A small network estimating color $\mathbf{c}$ and density $\sigma$ from aggregated features [S1].

**Numbered Steps:**

1.  **Cone Casting and Frustum Division:**
    For each pixel, cast a cone into the scene and divide it into multiple conical frustums [S1]. This avoids discrete point-based sampling of continuous signals [S1].

2.  **Gaussian Characterization:**
    Characterize each conical frustum as an anisotropic 3D Gaussian parameterized by mean $\boldsymbol{\mu}$ and covariance $\boldsymbol{\Sigma}$ [S1].

3.  **Platonic Solid Projection:**
    Project the 3D Gaussian onto the faces of a Platonic Solid $\{P_i \mid i = 1, \dots, n\}$ to form 2D Gaussians [S1].
    *   For each face $P_i$, compute the projection matrix $M_i \in \mathbb{R}^{3 \times 2}$ mapping the 3D world coordinate system to the 2D coordinate system of plane $P_i$ [S1].
    *   Compute the projected mean $\boldsymbol{\mu}_{proj}$ and covariance $\boldsymbol{\Sigma}_{proj}$ of the 2D Gaussian on plane $P_i$ [S1].

4.  **Ripmap Encoding Query:**
    Query a feature vector $\mathbf{f}_i$ from the Ripmap Encoding of each plane $P_i$ [S1].
    *   Determine the position $(p_x, p_y)$ and level $(l_x, l_y)$ for interpolation based on $\boldsymbol{\mu}_{proj}$ and $\boldsymbol{\Sigma}_{proj}$ [S1].
    *   Perform tetra-linear interpolation on the Ripmap Encoding to retrieve $\mathbf{f}_i$ [S1].
    *   The level derivation uses average pooling. For indices $i, j$ in $x$ and $y$ directions:
        $$
        R_{i,j} = \begin{cases} 
        \text{Avg}_{2\times1} R_{i, j-1} & \text{if } j \neq 0 \\
        \text{Avg}_{1\times2} R_{i-1, j} & \text{if } i \neq 0 \text{ and } j = 0 \\
        R_{0,0} & \text{otherwise}
        \end{cases}
        $$
        Only $R_{0,0}$ is learnable [S1].

5.  **Feature Aggregation:**
    Concatenate all feature vectors $\{\mathbf{f}_i \mid i = 1, \dots, n\}$ from the Platonic Solid faces and the encoded view direction $\mathbf{d}$ to form the final feature vector $\mathbf{f}$ [S1].

6.  **Density and Color Estimation:**
    Pass the aggregated feature vector $\mathbf{f}$ through the tiny MLP $F_\theta$ to estimate density $\sigma$ and color $\mathbf{c}$ for the conical frustum [S1].

7.  **Volume Rendering:**
    Render the pixel color by volume rendering using the estimated $\sigma$ and $\mathbf{c}$ [G].

8.  **Optimization:**
    Optimize the system end-to-end using a photometric loss between rendered and observed images [S1].
    *   **Area Loss:** Scale the photometric loss for each pixel by the area of its footprint on the image plane ($L_{area}$) [S1].

**Parameters and Typical Values:**
*   **Ripmap Base Shape:** $H=512, W=512, C=16$ [S1].
*   **Platonic Solid:** Icosahedron (10 faces) [S1].
*   **Hyper-parameter $w$:** Set to 2.0 to adjust the probability mass coverage of the Gaussian footprint [S1].
*   **Optimizer:** AdamW [S1].
*   **Iterations:** 120k (standard) or 25k (Rip-NeRF25k variant) [S1].
*   **Weight Decay:** $1 \times 10^{-5}$ [S1].
*   **Initial Learning Rate:** $2 \times 10^{-3}$, modulated by MultiStepLR [S1].
*   **Ripmap LR Scale:** Scaled up by 10.0 times relative to the base learning rate [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class RipNeRF:
    def __init__(self, ripmap_h=512, ripmap_w=512, ripmap_c=16, num_faces=10):
        self.R_0_0 = nn.Parameter(torch.randn(1, ripmap_c, ripmap_h, ripmap_w))
        self.num_faces = num_faces
        # Tiny MLP architecture not specified in sources [S1]
        self.mlp = nn.Linear(num_faces * ripmap_c + 3, 4)
        # Projection matrices for icosahedron faces mapping 3D world to 2D plane coordinates [S1]
        self.projection_matrices = self._init_icosahedron_projections()

    def _init_icosahedron_projections(self):
        # Returns list of 10 tensors of shape (3, 2) for the icosahedron faces.
        # Exact geometry depends on the icosahedron orientation [S1].
        return [torch.eye(3, 2) for _ in range(self.num_faces)]

    def _get_ripmap_level(self, lx, ly):
        # Computes derived level R_{lx, ly} from base level R_{0,0} using average pooling.
        # Only R_{0,0} is learnable [S1].
        R = self.R_0_0
        for i in range(lx):
            R = F.avg_pool2d(R, kernel_size=(1, 2), stride=(1, 2))
        for j in range(ly):
            R = F.avg_pool2d(R, kernel_size=(2, 1), stride=(2, 1))
        return R

    def _covariance_to_level(self, cov_proj, w=2.0):
        # Maps projected covariance to discrete level indices (lx, ly).
        # The exact mapping formula is not provided in the sources [S1].
        # Standard approach uses log-scale of covariance trace scaled by w.
        trace_cov = torch.trace(cov_proj)
        level = max(0, int(torch.log2(w * trace_cov).item()))
        return level, level

    def _tetra_linear_interpolation(self, R_level, px, py):
        # Performs tetra-linear interpolation on the Ripmap Encoding.
        # Samples the feature grid at fractional coordinates (px, py) [S1].
        coords = torch.stack([px, py], dim=-1).unsqueeze(0).unsqueeze(0)
        feat = F.grid_sample(R_level, coords, align_corners=False).squeeze()
        return feat

    def forward(self, rays, frustums, camera_poses, images):
        rendered_images = []
        gt_images = []

        for ray, frustum_list, pose, gt_img in zip(rays, frustums, camera_poses, images):
            pixel_color = torch.zeros(3)
            transmittance = 1.0

            for frustum in frustum_list:
                # 1. Characterize frustum as 3D Gaussian (mu, Sigma)
                mu_3d, Sigma_3d = frustum

                # 2. Project to Platonic Solid faces
                features = []
                for i in range(self.num_faces):
                    M_i = self.projection_matrices[i]
                    # Project mean and covariance to 2D plane P_i
                    mu_proj = M_i.T @ mu_3d[:2]
                    Sigma_proj = M_i.T @ Sigma_3d @ M_i

                    # 3. Query Ripmap Encoding
                    lx, ly = self._covariance_to_level(Sigma_proj, w=2.0)
                    R_level = self._get_ripmap_level(lx, ly)
                    f_i = self._tetra_linear_interpolation(R_level, mu_proj[0], mu_proj[1])
                    features.append(f_i)

                # 4. Aggregate features and view direction
                view_dir = ray.direction
                f_agg = torch.cat(features + [view_dir], dim=-1)

                # 5. Estimate density and color
                out = self.mlp(f_agg)
                sigma = torch.sigmoid(out[0])
                color = torch.sigmoid(out[1:])

                # 6. Volume rendering integration along frustum [G]
                delta_t = frustum.t_far - frustum.t_near
                alpha = 1.0 - torch.exp(-sigma * delta_t)
                pixel_color += transmittance * alpha * color
                transmittance *= (1.0 - alpha)

            rendered_images.append(pixel_color)
            gt_images.append(gt_img)

        rendered_batch = torch.stack(rendered_images)
        gt_batch = torch.stack(gt_images)
        loss = F.mse_loss(rendered_batch, gt_batch)
        return loss
```

## Operating characteristics
*   **Training Time:** 2.6 hours on NVIDIA A100-SXM4-80GB GPU for 120k iterations [S1]. The Rip-NeRF25k variant (25k iterations) takes 32 minutes, which is 11.76% of Zip-NeRF's 4.5 hours [S1].
*   **Model Size:** 160 MB [S1]. This is significantly smaller than Zip-NeRF's 592 MB [S1].
*   **GPU Memory:** 20 GB during training [S1]. This is feasible for consumer GPUs like the RTX 4090, whereas Zip-NeRF requires ~80 GB [S1].
*   **Rendering Speed:** 3 FPS in the experimental setting [S1]. This outperforms Zip-NeRF's 0.25 FPS [S1].
*   **Performance:** Outperforms Zip-NeRF in PSNR and LPIPS metrics on the multi-scale Blender dataset [S1]. Zip-NeRF has slightly better SSIM [S1].
*   **Strengths:** High-fidelity anti-aliasing, efficient anisotropic area-sampling, compact representation, fast training, low memory footprint [S1].
*   **Limitations:** Designed for bounded objects; Zip-NeRF is noted as more general for unbounded scenes, though Rip-NeRF's performance on bounded objects is superior [S1].
*   **When to Use:** When high-fidelity anti-aliased rendering is required with limited computational resources on bounded scenes [S1].
*   **When Not to Use:** For unbounded scenes where Zip-NeRF's generalization might be preferred, or if SSIM is the sole metric of interest and training time/memory are not constraints [S1].

## Background
Rip-NeRF was introduced in the paper "Rip-NeRF: Anti-aliasing Radiance Fields with Ripmap-Encoded Platonic Solids" [S1]. It builds upon the hybrid representation approach of NeRF [Mildenhall et al. 2020] and area-sampling techniques from Mip-NeRF [Barron et al. 2021] and Tri-MipRF [Hu et al. 2023] [S1]. The method was developed to address the inefficiency of multi-sampling mechanisms in existing methods like Zip-NeRF [S1].

## Sources
[S1] Rip-NeRF: Anti-aliasing Radiance Fields with Ripmap-Encoded Platonic Solids, https://arxiv.org/abs/2405.02386v1, fetched 2026-10-26
