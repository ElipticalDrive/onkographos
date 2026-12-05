# TriDF

Also called: Triplane-Accelerated Density Fields

## Overview
TriDF is a hybrid explicit–implicit 3D representation designed for few-shot novel view synthesis (NVS) in remote sensing, enabling high-fidelity reconstruction from as few as three input views [S1]. It decouples color and volume density to reduce the computational burden on implicit radiance fields, accelerating convergence by mapping high-frequency color features onto explicit triplanes while modeling geometry via continuous density fields [S1]. Unlike sibling methods that jointly model appearance and geometry or rely on dense pretraining priors, TriDF’s separation of concerns allows for faster training (30× faster than standard NeRF) and superior performance in sparse-view regimes where standard triplanes fail to reconstruct fine geometry [S1].

## How it works
**Inputs:** $V$ input images (typically $V=3$) with known camera poses [S1].
**Outputs:** A rendered image $\hat{C}(\mathbf{r})$ for a novel view ray $\mathbf{r}$ [S1].

**Data Structures:**
1.  **Triplane ($P$):** A set of three mutually orthogonal feature planes $P = \{P_{XY}, P_{YZ}, P_{ZX}\}$ [S1]. Each plane $P_{ij}$ is a tensor of shape $H \times W \times C$ [S1].
    *   $H, W$: Height and width of the feature maps.
    *   $C$: Channel dimension (typically 64) [S1].
    *   Initialized randomly and optimized directly [S1].
2.  **Density MLP:** A Multi-Layer Perceptron (MLP) with CUTLASS architecture, width 512, depth 8 [S1].
3.  **Color MLP:** A compact MLP for color prediction [S1].
4.  **Reference Features:** Extracted from input images using a pretrained CNN encoder [S1].

**Numbered Steps:**

1.  **Initialization:** Estimate initial 3D point clouds from training views and poses using Structure-from-Motion (SfM) and PatchMatch Stereo (PMS) [S1].
2.  **Triplane Feature Retrieval:** For a 3D spatial point $\mathbf{x}$:
    *   Project $\mathbf{x}$ orthogonally onto the three planes $P_{XY}, P_{YZ}, P_{ZX}$ [S1].
    *   Identify the four nearest grid points on each plane [S1].
    *   Apply bilinear interpolation to compute feature vectors $\mathbf{f}_{XY}, \mathbf{f}_{YZ}, \mathbf{f}_{ZX}$ [S1].
    *   Concatenate to form the triplane feature vector:
        $$ \mathbf{f}_{tri} = \text{concat}(\mathbf{f}_{XY}, \mathbf{f}_{YZ}, \mathbf{f}_{ZX}) $$
3.  **Density Field Prediction:**
    *   Extract reference features $\mathbf{f}_{ref}$ from input images using a pretrained CNN [S1].
    *   Project reference features to obtain corresponding feature vectors for each sampling point [S1].
    *   Concatenate projected feature vectors with positionally encoded coordinates $\mathbf{x}$ (positional encoding frequency = 6) [S1].
    *   Process the concatenated vector through the Density MLP to predict volume density $\sigma$ and intermediate features $\mathbf{f}_m$:
        $$ [\sigma, \mathbf{f}_m] = \text{DensityMLP}(\text{PE}(\mathbf{x}), \mathbf{f}_{ref}) $$
4.  **Color Prediction:**
    *   Combine triplane features $\mathbf{f}_{tri}$ and density features $\mathbf{f}_m$ using a compact MLP to generate intermediate features $\mathbf{f}_{base}$:
        $$ \mathbf{f}_{base} = \Phi_{base}(\mathbf{f}_{tri}, \mathbf{f}_m) $$
    *   Encode viewing direction $\mathbf{d} \in \mathbb{R}^3$ on the spherical harmonics basis $\text{SH}(\cdot)$ [S1].
    *   Map $\mathbf{f}_{base}$ and $\text{SH}(\mathbf{d})$ through the Color MLP to determine the point's color $\mathbf{c} \in \mathbb{R}^3$:
        $$ \mathbf{c} = \Phi_{color}(\mathbf{f}_{base}, \text{SH}(\mathbf{d})) $$
5.  **Volume Rendering:**
    *   Sample $N$ points along a ray $\mathbf{r}$ [S1].
    *   Compute accumulated transmittance $T_i$ and pixel color $\hat{C}(\mathbf{r})$ using differentiable volume rendering:
        $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
        $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
        where $\sigma_i$ and $\mathbf{c}_i$ are the density and color at sample $i$, and $\delta_i$ is the distance between adjacent samples [S1].
6.  **Optimization:**
    *   Optimize the model using backpropagation [S1].
    *   **Loss Functions:** Photometric loss (predicted vs. ground truth colors), depth loss (from sparse point clouds), and edge-aware smoothness loss [S1].
    *   **Training Schedule:** 30k total iterations [S1]. First 10k iterations use depth guidance optimization [S1]. The subsequent 20k iterations use edge-aware smoothness loss [S1].
    *   **Edge-aware Smoothness:** Process 64 key points and randomly render a $16 \times 16$ patch with stride 4 [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TriDF:
    def __init__(self, H=256, W=256, C=64, density_mlp_width=512, density_mlp_depth=8):
        # Triplane: 3 planes of size H x W x C
        self.P = nn.Parameter(torch.randn(3, C, H, W))
        # Density MLP: CUTLASS architecture (width 512, depth 8)
        layers = [nn.Linear(density_mlp_width, density_mlp_width), nn.ReLU()]
        for _ in range(density_mlp_depth - 1):
            layers.extend([nn.Linear(density_mlp_width, density_mlp_width), nn.ReLU()])
        self.density_mlp = nn.Sequential(*layers)
        # Color MLP: Compact MLP
        self.color_mlp = nn.Sequential(
            nn.Linear(C * 3 + density_mlp_width, C * 3),
            nn.ReLU(),
            nn.Linear(C * 3, 3)
        )
        # Frozen pretrained CNN for reference feature extraction [G]
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad = False

    def positional_encoding(self, x, freq=6):
        # x shape: (N, 3)
        scales = torch.tensor([2**i for i in range(freq)], device=x.device)
        return torch.cat([torch.sin(x * scales), torch.cos(x * scales)], dim=-1)

    def spherical_harmonics(self, d, degree=3):
        # Standard SH encoding for viewing direction d [G]
        sh = []
        for i in range(1, degree + 1):
            sh.append(torch.sin(d * i))
            sh.append(torch.cos(d * i))
        return torch.cat(sh, dim=-1)

    def get_triplane_features(self, x):
        # x shape: (N, 3)
        xy_coords = x[:, [0, 1]]
        yz_coords = x[:, [1, 2]]
        zx_coords = x[:, [2, 0]]
        # Normalize to [-1, 1] for grid_sample
        xy_coords = xy_coords * 2 - 1
        yz_coords = yz_coords * 2 - 1
        zx_coords = zx_coords * 2 - 1
        # Reshape for grid_sample: (1, N, 1, 2)
        xy_coords = xy_coords.unsqueeze(0).unsqueeze(0)
        yz_coords = yz_coords.unsqueeze(0).unsqueeze(0)
        zx_coords = zx_coords.unsqueeze(0).unsqueeze(0)
        # Bilinear interpolation
        f_xy = F.grid_sample(self.P[0].unsqueeze(0), xy_coords, align_corners=True).squeeze()
        f_yz = F.grid_sample(self.P[1].unsqueeze(0), yz_coords, align_corners=True).squeeze()
        f_zx = F.grid_sample(self.P[2].unsqueeze(0), zx_coords, align_corners=True).squeeze()
        return torch.cat([f_xy, f_yz, f_zx], dim=-1)

    def project_ref_features(self, ref_images, ref_poses, x):
        # Project 3D points to 2D image planes and sample CNN features [G]
        # ref_images: (V, B, 3, H_img, W_img)
        # ref_poses: (V, B, 4, 4) world-to-camera matrices
        # x: (B, N, 3)
        V, B, _, H_img, W_img = ref_images.shape
        x_homo = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1) # (B, N, 4)
        features = []
        for v in range(V):
            img = ref_images[v] # (B, 3, H_img, W_img)
            feat = self.encoder(img) # (B, 64, 1, 1)
            feat = feat.squeeze(-1).squeeze(-1) # (B, 64)
            # Project x to camera space
            cam_x = torch.bmm(ref_poses[v], x_homo.permute(0, 2, 1)) # (B, 4, N)
            cam_x = cam_x[:, :3, :] # (B, 3, N)
            # Perspective divide
            uv = cam_x[:, :2, :] / (cam_x[:, 2:3, :] + 1e-6) # (B, 2, N)
            # Normalize to [-1, 1]
            uv = uv * torch.tensor([[1.0 / (W_img/2), 1.0 / (H_img/2)]], device=uv.device)
            uv = uv.permute(0, 2, 1).unsqueeze(1) # (B, 1, N, 2)
            # Sample features (simplified aggregation)
            sampled = F.grid_sample(feat.unsqueeze(2), uv, align_corners=True).squeeze(-1).squeeze(1) # (B, 64, N)
            features.append(sampled)
        return torch.mean(torch.stack(features, dim=-1), dim=-1) # (B, N, 64)

    def forward(self, x, d, ref_images, ref_poses):
        f_tri = self.get_triplane_features(x)
        f_ref = self.project_ref_features(ref_images, ref_poses, x)
        x_pe = self.positional_encoding(x)
        density_input = torch.cat([x_pe, f_ref], dim=-1)
        density_out = self.density_mlp(density_input)
        sigma = density_out[:, 0]
        f_m = density_out[:, 1:]
        f_base = self.color_mlp[0](torch.cat([f_tri, f_m], dim=-1))
        f_base = self.color_mlp[1](f_base)
        d_sh = self.spherical_harmonics(d)
        color_input = torch.cat([f_base, d_sh], dim=-1)
        c = self.color_mlp[2](color_input)
        return sigma, c

    def render(self, origins, directions, sigma, c, delta):
        # Differentiable volume rendering matching the formula [S1]
        T = torch.exp(-torch.cumsum(sigma * delta, dim=0))
        weights = T * (1 - torch.exp(-sigma * delta))
        color = torch.sum(weights.unsqueeze(-1) * c, dim=0)
        return color
```

**Parameters:**
*   **Input Views:** 3 (sparse views with limited viewpoints and low overlap) [S1].
*   **Triplane Resolution:** $H, W$ (Not given in the sources) [S1].
*   **Channel Dimension:** $C = 64$ [S1].
*   **Density MLP:** Width 512, Depth 8 [S1].
*   **Positional Encoding Frequency:** 6 [S1].
*   **Optimizer:** AdamW, initial learning rate 0.0001 [S1].
*   **Batch Size:** 1024 pixel rays [S1].
*   **Samples per Ray:** 128 coarse samples [S1].
*   **Total Iterations:** 30,000 (10k with depth guidance, 20k with smoothness loss) [S1].

**Edge Cases and Pitfalls:**
*   **Overfitting with Sparse Views:** Standard triplane representations rely on dense input views and suffer from redundancy or inaccurate geometry modeling with sparse inputs [S1].
*   **IBR Integration Pitfall:** Integrating IBR features directly into the triplane branch causes overfitting because frozen encoder features are constant, and triplane features maintain a one-to-one correspondence with reference image features via projection, preventing updates [S1].
*   **Empty Regions:** Unlike 3DGS methods, TriDF’s implicit representation can leverage scene continuity to infer reasonable structures in adjacent regions not covered by input viewpoints, avoiding boundary distortions [S1].

## Subtopics

### Voxel-based Radiance Fields
Uses a dense or sparse 3D grid to store features. TriDF differs by using explicit 2D planes (triplanes) for color, which are more memory-efficient and faster to optimize than 3D voxels for high-frequency appearance. [Voxel-based Radiance Fields](11470-voxel-based-radiance-fields.md)

### Neural Multi-View Image Reconstruction with Hash Encoding
Uses hash tables for sparse feature storage. TriDF uses structured triplanes, which are easier to optimize with bilinear interpolation and less prone to hash collisions, but may be less flexible for highly irregular geometries. [Neural Multi-View Image Reconstruction with Hash Encoding](13013-neural-multi-view-image-reconstruction-with-hash-encoding.md)

### G-NeLF
Combines Gaussian splatting with NeRF. TriDF is fully implicit for density and explicit for color, avoiding the complexity of optimizing Gaussian primitives. [G-NeLF](13480-g-nelf.md)

### SCALAR-NeRF
Uses scalar fields for acceleration. TriDF decouples color and density, whereas SCALAR-NeRF focuses on scalar field representations for general radiance fields. [SCALAR-NeRF](14267-scalar-nerf.md)

### Tile and Slide Framework
Uses tiled representations for large scenes. TriDF is designed for few-shot remote sensing, which often involves smaller, localized scenes, making triplanes more suitable than large tiled grids. [Tile and Slide Framework](15219-tile-and-slide-framework.md)

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than standard NeRF. TriDF achieves a 30× speed increase compared to NeRF-based methods [S1].
*   **Memory Complexity:** The triplane representation is compact. Memory usage is dominated by the triplane tensors ($3 \times H \times W \times C$) and the density MLP. For $H=W=256, C=64$, the triplane memory is minimal compared to dense 3D grids [S1].
*   **Measured Performance:** On the LEVIRNVS dataset, TriDF achieves a 7.4% increase in PSNR and 3.4% increase in SSIM compared to advanced few-shot methods [S1].
*   **Training Time:** ~5 minutes for 10k iterations (TriDF-10k) and 14 minutes for full training on a single Nvidia GeForce RTX 4090 GPU [S1].
*   **Strengths:** Fast convergence, high rendering quality in few-shot scenarios, no need for extensive pretraining on large multi-view datasets, robust to sparse viewpoints [S1].
*   **Limitations:** Rendering speed lags behind 3DGS-based methods designed for real-time rendering. Performance may degrade if the scene geometry is extremely complex and the triplane resolution is insufficient [S1].
*   **When to Use:** Few-shot novel view synthesis in remote sensing or similar domains with sparse input views (3-5 images) where training time is a constraint [S1].
*   **When Not to Use:** Real-time rendering applications requiring high frame rates, or scenes with extremely dense input views where standard NeRF or 3DGS might be more appropriate [S1].

## Background
TriDF was proposed by researchers focusing on remote sensing novel view synthesis [S1]. It addresses the limitations of existing NeRF-based methods, which require hundreds of input images and suffer from overfitting and slow training when applied to sparse remote sensing data [S1]. The method builds on the triplane representation, originally used for dense view synthesis, and adapts it for few-shot scenarios by decoupling color and density modeling [S1]. It incorporates image-based rendering (IBR) to aggregate reference features and depth-guided optimization using sparse point clouds to mitigate overfitting [S1]. The code is publicly available at https://github.com/kanehub/TriDF [S1].

## Sources
[S1] TriDF: Triplane-Accelerated Density Fields for Few-Shot Remote Sensing Novel View Synthesis, https://doi.org/10.1109/tgrs.2025.3643432, fetched 2026-10-30
