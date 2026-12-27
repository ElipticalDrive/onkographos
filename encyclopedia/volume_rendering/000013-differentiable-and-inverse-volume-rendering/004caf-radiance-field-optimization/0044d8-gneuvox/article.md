# GNeuVox

Also called: General Neural Voxels, Generalizable Neural Voxels

## Overview
GNeuVox is a differentiable volume rendering framework for fast human radiance field optimization that replaces implicit MLPs with explicit neural voxel grids to accelerate training from hours to minutes [S1, unofficial]. It distinguishes itself by maintaining two separate voxel grids: general voxels ($V_g$) pretrained across multiple subjects to provide geometric priors, and individual voxels ($V_i$) optimized per subject to capture unique differential textures [S1, unofficial]. This separation allows the model to converge rapidly during fine-tuning while maintaining rendering quality comparable to methods requiring significantly longer training times [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Monocular video frames of a human subject, initial pose estimates $P$ (joint positions $J$ and rotation angles $\Omega$), camera intrinsics, ray origins $\mathbf{o}$, ray directions $\mathbf{d}$, and timestamp $t$ [S1, unofficial].
- **Outputs:** Rendered pixel colors $\hat{C}(\mathbf{r})$ and densities $\sigma$ for novel views [S1, unofficial].

**Data Structures:**
1. **General Voxel Grid ($V_g$):** A 3D tensor of shape $C_v \times N_x \times N_y \times N_z$ [S1, unofficial].
   - $C_v = 6$ (feature channels) [S1, unofficial].
   - $N_x = N_y = N_z = 160$ (resolution) [S1, unofficial].
   - Initialized via pretraining on multiple subjects [S1, unofficial].
2. **Individual Voxel Grid ($V_i$):** A 3D tensor of shape $C_v \times N_x \times N_y \times N_z$ [S1, unofficial].
   - Initialized to zero for each new subject [S1, unofficial].
3. **Deformation Embedding ($Z$):** A learnable tensor used to compute blend weights for the deformation network [S1, unofficial]. Initialized to zero for each new subject [S1, unofficial].
4. **Radiance Field ($\Phi_r$):** A small MLP mapping concatenated voxel features, encoded coordinates, direction, and timestamp to color $\mathbf{c}$ and density $\sigma$ [S1, unofficial].

**Numbered Steps:**

1. **Pose Refinement:** Correct the initial pose $P = (J, \Omega)$ to $P_c = (J_c, \Omega_c)$ using a pose refinement network $\Phi_p$ [S1, unofficial].
   $$ P_c = (J, \Omega \otimes \Delta\Omega) $$
   where $\Delta\Omega = \Phi_p(\Omega)$, and $\otimes$ denotes the composition of rotation matrices and translation vectors: $(R_i \cdot \Delta R_i, T_i + \Delta T_i)$ [S1, unofficial].

2. **Coordinate Deformation:** Map observation space coordinates $\mathbf{x}_o = (x_o, y_o, z_o)$ to canonical T-pose coordinates $\mathbf{x}_c = (x_c, y_c, z_c)$ using the pose deformation network $\mathbf{F}_d$ [S1, unofficial].
   $$ \mathbf{x}_c = \mathbf{F}_d(\mathbf{x}_o, P_c) $$
   The deformation is defined as a weighted sum of rigid transformations:
   $$ T_{skel}(\mathbf{x}, P_c) = \sum_{i=1}^K w^i(\mathbf{x})(R_c^i \mathbf{x} + T_c^i) $$
   where $w^i(\mathbf{x})$ are blend weights obtained by mapping the embedding $Z$ through 3D convolutional layers and trilinear interpolation [S1, unofficial].

3. **Voxel Interpolation:** Perform trilinear interpolation on the canonical coordinates $\mathbf{x}_c$ to extract feature vectors from both voxel grids [S1, unofficial].
   $$ \mathbf{v}_g = \text{interp}(\mathbf{x}_c, V_g) $$
   $$ \mathbf{v}_i = \text{interp}(\mathbf{x}_c, V_i) $$
   where $\text{interp}$ denotes multi-distance interpolation (MDI) [S1, unofficial].

4. **Feature Concatenation and Encoding:** Concatenate the features: $\mathbf{v}_{cat} = [\mathbf{v}_g; \mathbf{v}_i]$ [S1, unofficial]. Apply positional encoding $\gamma(\cdot)$ to the voxel features, coordinates, and direction [S1, unofficial].
   - Voxel features $\mathbf{v}$: Frequency $L=2$ [S1, unofficial].
   - Coordinates $(x, y, z)$: Frequency $L=10$ [S1, unofficial].
   - Direction $\mathbf{d}$: Frequency $L=4$ [S1, unofficial].
   $$ \gamma(\mathbf{x}) = (\sin(2^0 \mathbf{x}), \cos(2^0 \mathbf{x}), \dots, \sin(2^{L-1} \mathbf{x}), \cos(2^{L-1} \mathbf{x})) $$ [S1, unofficial].

5. **Radiance Field Prediction:** Feed the encoded voxel features, encoded coordinates, direction $\mathbf{d}$, and timestamp $t$ into the radiance field $\Phi_r$ [S1, unofficial].
   $$ \mathbf{c}, \sigma = \Phi_r(\gamma(\mathbf{v}_g), \gamma(\mathbf{v}_i), \gamma(t), \gamma(\mathbf{x}_o), \gamma(\mathbf{d})) $$ [S1, unofficial].

6. **Volume Rendering:** Sample $N=128$ points along each ray [S1, unofficial]. Compute transmittance $T_i$ and accumulate color [S1, unofficial].
   $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
   $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i(1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
   where $\delta_i = t_{i+1} - t_i$ [S1, unofficial].

7. **Loss Computation:**
   $$ \mathcal{L} = \lambda_M \|\hat{C}(\mathbf{r}) - C(\mathbf{r})\|_2^2 + \lambda_L \mathcal{L}_{LPIPS} $$
   where $\mathcal{L}_{LPIPS}$ is computed on $G=6$ patches of size $32 \times 32$ [S1, unofficial].

**Parameters:**
- **Optimizer:** Adam with $\beta=(0.9, 0.99)$ [S1, unofficial].
- **Learning Rates:**
  - Voxel grids ($V_g, V_i$): $2 \times 10^{-2}$ [S1, unofficial].
  - Radiance field $\Phi_r$: $5 \times 10^{-4}$ [S1, unofficial].
  - Other parameters: $5 \times 10^{-5}$ [S1, unofficial].
- **LR Decay:** Factor of 0.1 every 500k iterations [S1, unofficial].
- **Loss Weights:**
  - Pretraining/Scratch: $\lambda_M=0.2, \lambda_L=1$ [S1, unofficial].
  - Fine-tuning (first 300 iters): $\lambda_M=10, \lambda_L=0$ [S1, unofficial].
  - Fine-tuning (remaining): $\lambda_M=0.2, \lambda_L=1$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GNeuVox:
    def __init__(self, voxel_res=160, feature_dim=6, num_bones=24):
        self.voxel_res = voxel_res
        self.feature_dim = feature_dim
        self.num_bones = num_bones
        
        # General Voxel Grid (Pretrained)
        self.V_g = nn.Parameter(torch.randn(feature_dim, voxel_res, voxel_res, voxel_res))
        # Individual Voxel Grid (Per-subject, zero-init)
        self.V_i = nn.Parameter(torch.zeros(feature_dim, voxel_res, voxel_res, voxel_res))
        # Deformation Embedding (Per-subject, zero-init)
        self.Z = nn.Parameter(torch.zeros(1, 1, 1, 1))
        
        # Pose Refinement Network: predicts ΔΩ from Ω
        self.pose_refine = nn.Sequential(
            nn.Conv3d(1, 64, 3, padding=1), nn.ReLU(),
            nn.Conv3d(64, 1, 3, padding=1)
        )
        
        # Deformation Network: maps Z to blend weights volume
        self.deform_conv = nn.Sequential(
            nn.Conv3d(1, 64, 3, padding=1), nn.ReLU(),
            nn.Conv3d(64, num_bones, 3, padding=1)
        )
        
        # Radiance Field MLPs
        self.density_mlp = nn.Sequential(
            nn.Linear(feature_dim * 2 * 20 + 20 + 20 + 20, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )
        self.color_mlp = nn.Sequential(
            nn.Linear(feature_dim * 2 * 20 + 20 + 20 + 20, 256), nn.ReLU(),
            nn.Linear(256, 3), nn.Sigmoid()
        )

    def positional_encoding(self, x, L):
        freq_bands = 2.0 ** torch.linspace(0, L - 1, L).to(x.device)
        x = x.unsqueeze(-1) * freq_bands
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1).flatten(1)

    def refine_pose(self, Omega, delta_omega):
        # P_c = (J, Ω ⊗ ΔΩ) where ⊗ denotes (R_i · ΔR_i, T_i + ΔT_i)
        return Omega + delta_omega

    def get_blend_weights(self, Z, query_points):
        # Map Z to volume via 3D conv layers
        w_volume = self.deform_conv(Z)
        # Trilinear interpolation at query_points
        w_volume = w_volume.unsqueeze(0)
        query_points = query_points.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        w = F.grid_sample(w_volume, query_points, mode='trilinear', align_corners=True)
        return w.squeeze()

    def deform_coordinates(self, x_o, P_c, Z):
        # T_skel(x, P_c) = Σ_{i=1}^K w^i(x)(R_c^i x + T_c^i)
        K = self.num_bones
        N = x_o.shape[0]
        x_c = torch.zeros_like(x_o)
        w = self.get_blend_weights(Z, x_o)
        for i in range(K):
            # R_c^i, T_c^i derived from P_c (exact extraction not specified in sources)
            R_c_i = torch.eye(3).to(x_o.device)
            T_c_i = torch.zeros(3).to(x_o.device)
            x_c += w[i].unsqueeze(0) * (R_c_i @ x_o.T + T_c_i).T
        return x_c

    def interpolate_voxels(self, x_c, V):
        # Normalize coordinates to [-1, 1] for grid_sample [G]
        x_norm = 2.0 * x_c - 1.0
        V = V.unsqueeze(0)
        x_norm = x_norm.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        v = F.grid_sample(V, x_norm, mode='trilinear', align_corners=True)
        return v.squeeze()

    def forward(self, rays_o, rays_d, P, Z, t, step=0.5):
        # 1. Pose Refinement
        delta_omega = self.pose_refine(Z)
        P_c = self.refine_pose(P, delta_omega)
        
        # 2. Deformation
        # Use explicit step size to match evidence δ_i = t_{i+1} - t_i
        N = 128
        t_vals = torch.arange(N).to(rays_o.device) * step
        points_o = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.unsqueeze(2)
        points_o_flat = points_o.view(-1, 3)
        points_c_flat = self.deform_coordinates(points_o_flat, P_c, Z)
        points_c = points_c_flat.view(points_o.shape)
        
        # 3. Interpolation
        v_g = self.interpolate_voxels(points_c, self.V_g)
        v_i = self.interpolate_voxels(points_c, self.V_i)
        
        # 4. Encoding
        v_cat = torch.cat([v_g, v_i], dim=-1)
        enc_v = self.positional_encoding(v_cat, L=2)
        enc_x = self.positional_encoding(points_o_flat, L=10)
        enc_d = self.positional_encoding(rays_d.unsqueeze(1).repeat(1, 128, 1).view(-1, 3), L=4)
        enc_t = self.positional_encoding(t.unsqueeze(1).repeat(1, 128).view(-1, 1), L=2)
        
        input_feat = torch.cat([enc_v, enc_x, enc_d, enc_t], dim=-1)
        
        # 5. Radiance Field
        sigma = self.density_mlp(input_feat)
        color = self.color_mlp(input_feat)
        
        # 6. Volume Rendering (exact evidence formula)
        delta = t_vals[1:] - t_vals[:-1]
        # T_i = exp(-sum_{j=1}^{i-1} σ_j δ_j)
        sigma_delta = sigma * delta.unsqueeze(-1)
        cum_sigma_delta = torch.cumsum(sigma_delta, dim=1)
        T = torch.exp(-torch.cat([torch.zeros_like(cum_sigma_delta[:, :1]), cum_sigma_delta[:, :-1]], dim=1))
        render_color = torch.sum(T * (1.0 - torch.exp(-sigma_delta)) * color, dim=1)
        
        return render_color, sigma
```

**Edge Cases and Pitfalls:**
- **Training Collapse:** Training from scratch can lead to collapse or big variance in quantitative results. Pretrained general voxels alleviate this by providing prior knowledge for stable fitting [S1, unofficial].
- **Face Rendering Vagueness and Distortion:** Due to few fine-tuning iterations ($\le 3k$) and reliance on SMPL pose/skeleton priors, complex non-rigid deformations of the face are hard to learn accurately [S1, unofficial].
- **Boundary Conditions:** Trilinear interpolation requires coordinates to be within the voxel grid bounds; out-of-bounds coordinates should be handled (e.g., clamped or padded) [G].

## Subtopics

### Neural Voxel Grids
Explicit 3D feature grids that replace implicit MLPs for faster optimization [S1, unofficial]. They store learnable features at discrete grid points and use interpolation for continuous queries [S1, unofficial]. [Link](9326-sparse-and-efficient-representations.md)

### Pose Deformation Networks
Networks that map observation-space coordinates to a canonical space using skeletal priors [S1, unofficial]. They enable the representation of dynamic humans in a static canonical frame [S1, unofficial]. [Link](11366-dynamic-and-deformable-fields.md)

### Generalizable Radiance Fields
Methods that learn a shared representation across multiple instances (e.g., different humans) to enable fast adaptation to new instances [S1, unofficial]. [Link](9273-neural-light-field-representations.md)

## Operating characteristics
- **Time Complexity:** Pretraining takes 15-50 minutes on multiple subjects [S1, unofficial]. Fine-tuning for a new subject takes 1-5 minutes (1k-3k iterations) [S1, unofficial]. This is significantly faster than implicit NeRF methods which take hours to days (e.g., HumanNeRF takes 288 hours) [S1, unofficial].
- **Memory Complexity:** Requires storing two $160^3$ voxel grids with 6 channels each [S1, unofficial]. This is more memory-intensive than compact MLPs but allows for faster gradient updates due to explicit structure [S1, unofficial].
- **Performance:** On ZJU-MoCap, GNeuVox-ZJU achieves PSNR 29.93 in 5 minutes, comparable to HumanNeRF (30.41 PSNR, 288 hours) [S1, unofficial].
- **Strengths:** Extremely fast training time; explicit representation allows for easier debugging and modification; generalization across subjects [S1, unofficial].
- **Limitations:** Face rendering shows vagueness and distortion to some degree due to limited fine-tuning iterations and reliance on SMPL priors [S1, unofficial].

## Background
GNeuVox was introduced in the paper "Generalizable Neural Voxels for Fast Human Radiance Fields" [S1, unofficial]. It builds upon concepts from Anim-NeRF, Neural Body, and HumanNeRF, which established the use of pose deformation and canonical space for human rendering [S1, unofficial]. The key innovation is the introduction of generalizable neural voxels, which leverage the commonalities among human bodies (e.g., basic skeleton) to accelerate optimization [S1, unofficial]. The method addresses the high computational cost of previous NeRF-based human rendering methods, which often require hours or days of training [S1, unofficial].

## Sources
[S1] Generalizable Neural Voxels for Fast Human Radiance Fields, https://doi.org/10.48550/arxiv.2303.15387, fetched 2026-10-26 (unofficial)
