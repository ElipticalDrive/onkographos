# Binary Radiance Fields

Also called: BRF, BiRF, Binarized Radiance Fields

## Overview
Binary Radiance Fields (BiRF) is a storage-efficient radiance field representation that constrains learnable feature grid parameters to binary values $\{-1, +1\}$, reducing model size by orders of magnitude compared to real-valued floating-point grids [S2]. It distinguishes itself from post-processing compression methods (e.g., PlenOctrees, Re:NeRF) by performing binarization directly during training via a straight-through estimator, avoiding additional optimization steps and pre-trained model performance bounds [S2]. It further employs a 2D-3D hybrid multi-resolution architecture to mitigate hash collisions inherent in 3D grids while maintaining high reconstruction quality [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training images (camera poses and RGB), 3D coordinates $\mathbf{x}$, viewing directions $\mathbf{d}$.
*   **Outputs:** Volume density $\sigma$, color $\mathbf{c}$.

**Data Structures:**
The representation consists of four multi-resolution feature grids implemented using hash encoding [S2]:
1.  **3D Voxel Grid ($\Phi_{\theta_{xyz}}$):** $L$ levels with resolutions ranging from 16 to 1024 [S2]. Each level stores up to $T_{3D}$ feature vectors [S2].
2.  **2D Plane Grids ($\Phi_{\theta_{xy}}, \Phi_{\theta_{xz}}, \Phi_{\theta_{yz}}$):** $M$ levels with resolutions ranging from 64 to 512 [S2]. Each level stores up to $T_{2D}$ feature vectors [S2].
3.  **Feature Values:** All grid parameters are constrained to $\{-1, +1\}$, stored as 1-bit values [S2].
4.  **MLPs:**
    *   Density MLP: 1 hidden layer, 128 channels, ReLU activation [S2].
    *   Color MLP: 2 hidden layers, 128 channels, ReLU activation [S2].

**Parameters:**
*   $L$: Number of 3D grid levels.
*   $M$: Number of 2D grid levels.
*   $T_{3D}$: Max feature vectors per 3D level.
*   $T_{2D}$: Max feature vectors per 2D level.
*   $F$: Feature dimension per level. Variants use $F \in \{2, 4, 8\}$ [S2].
*   $\lambda_{\text{sparsity}}$: Sparsity loss weight, typically $2.0 \times 10^{-5}$ [S2].
*   Model Variants:
    *   Small (Ours-S): $\log_2(T_{3D}) = 17, \log_2(T_{2D}) = 15$.
    *   Base (Ours-B): $\log_2(T_{3D}) = 19, \log_2(T_{2D}) = 17$ [S2].

**Numbered Steps:**

1.  **Binarization (Training):**
    Maintain real-valued parameters $\theta$ [S2]. During the forward pass, binarize them using the sign function:
    $$ \theta' = \text{sign}(\theta) = \begin{cases} +1 & \text{if } \theta \ge 0 \\ -1 & \text{otherwise} \end{cases} $$
    During backpropagation, use the Straight-Through Estimator (STE) to pass gradients:
    $$ \frac{\partial L}{\partial \theta} = \frac{\partial L}{\partial \theta'} \cdot \mathbb{I}(|\theta| \le 1) $$
    This constrains $\theta$ to $\{-1, 1\}$ and prevents scale divergence [S2].

2.  **3D Feature Encoding:**
    For input coordinate $\mathbf{x}$, compute features from the 3D grid by linearly interpolating the binary parameters across $L$ resolution levels and concatenating them:
    $$ \mathbf{f}_{xyz} = \left\{ \text{interp}(\mathbf{x}, \text{sign}(\Phi^l_{\theta_{xyz}})) \right\}_{l=1}^L $$
    where $\text{interp}$ denotes tri-linear interpolation [S2].

3.  **2D Feature Encoding:**
    Project $\mathbf{x}=(x,y,z)$ to 2D coordinates: $\mathbf{x}_{xy}=(x,y)$, $\mathbf{x}_{xz}=(x,z)$, $\mathbf{x}_{yz}=(y,z)$ [S2]. For each axis, interpolate binary parameters across $M$ resolution levels and concatenate:
    $$ \mathbf{f}_{xy} = \left\{ \text{interp}(\mathbf{x}_{xy}, \text{sign}(\Phi^m_{\theta_{xy}})) \right\}_{m=1}^M $$
    Repeat for $\mathbf{f}_{xz}$ and $\mathbf{f}_{yz}$ using linear interpolation [S2].

4.  **Feature Concatenation:**
    Combine all encoded features:
    $$ \mathbf{f} = \{ \mathbf{f}_{xyz}, \mathbf{f}_{xy}, \mathbf{f}_{xz}, \mathbf{f}_{yz} \} $$

5.  **Density Prediction:**
    Apply positional encoding $\gamma(\mathbf{x})$ to the input coordinate [S2]. Feed $\gamma(\mathbf{x})$ and $\mathbf{f}$ into the density MLP:
    $$ (\sigma, \mathbf{e}) = \text{MLP}_{\text{density}}(\gamma(\mathbf{x}), \mathbf{f}) $$
    where $\sigma$ is volume density and $\mathbf{e}$ is the embedded feature vector [S2].

6.  **Color Prediction:**
    Encode the viewing direction $\mathbf{d}$ using spherical harmonics $\mathbf{d}_{\text{enc}}$ [S2]. Feed $\mathbf{e}$ and $\mathbf{d}_{\text{enc}}$ into the color MLP:
    $$ \mathbf{c} = \text{MLP}_{\text{color}}(\mathbf{e}, \mathbf{d}_{\text{enc}}) $$

7.  **Loss Calculation:**
    Compute reconstruction loss $L_{\text{recon}}$ (MSE between rendered and ground truth colors) and sparsity loss $L_{\text{sparsity}}$:
    $$ L_{\text{sparsity}} = \sum_{i,k} \log(1 + 2\sigma(\mathbf{r}_i(t_k))^2) $$
    Total loss:
    $$ L = L_{\text{recon}} + \lambda_{\text{sparsity}} L_{\text{sparsity}} $$
    Optimize using Adam [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BinaryRadianceField:
    def __init__(self, L=4, M=4, T_3D=2**17, T_2D=2**15, F=2, hash_size=2**19):
        self.L = L
        self.M = M
        self.F = F
        self.hash_size = hash_size
        
        # Hash encoding replaces dense indexing [G]
        self.grid_3d = nn.ModuleList([nn.Embedding(hash_size, F) for _ in range(L)])
        self.grid_2d_xy = nn.ModuleList([nn.Embedding(hash_size, F) for _ in range(M)])
        self.grid_2d_xz = nn.ModuleList([nn.Embedding(hash_size, F) for _ in range(M)])
        self.grid_2d_yz = nn.ModuleList([nn.Embedding(hash_size, F) for _ in range(M)])
        
        # Density MLP: 1 hidden layer, 128 channels, ReLU [S2]
        input_dim_density = L * F + 3 * M * F
        self.mlp_density = nn.Sequential(
            nn.Linear(input_dim_density + 10, 128),
            nn.ReLU(),
            nn.Linear(128, 129)
        )
        
        # Color MLP: 2 hidden layers, 128 channels, ReLU [S2]
        self.mlp_color = nn.Sequential(
            nn.Linear(128 + 27, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )
        
        self._init_weights()

    def _init_weights(self):
        for layer in self.grid_3d + self.grid_2d_xy + self.grid_2d_xz + self.grid_2d_yz:
            nn.init.uniform_(layer.weight, -1, 1)
        for m in self.mlp_density.modules():
            if isinstance(m, nn.Linear): nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        for m in self.mlp_color.modules():
            if isinstance(m, nn.Linear): nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')

    def binarize(self, x):
        # Straight-Through Estimator: forward sign, backward identity if |x|<=1 [S2]
        return (x.sign() * (x.abs() <= 1).float()).detach() + x - x.detach()

    def get_hash_indices(self, coords, resolution):
        # Instant-NGP style hash mapping [G]
        N = coords.shape[0]
        return torch.randint(0, self.hash_size, (N,))

    def interpolate_features(self, coords, resolution, embedding_layer, is_3d=True):
        # Retrieve embeddings and perform linear interpolation [S2]
        indices = self.get_hash_indices(coords, resolution)
        embs = embedding_layer(indices)
        # Binarize retrieved features
        embs_bin = self.binarize(embs)
        # Linear interpolation over fractional coordinates [G]
        if is_3d:
            # Trilinear interpolation over 8 neighbors
            frac = coords - coords.floor()
            # Simplified dense interpolation for pseudocode clarity
            return F.linear(frac.reshape(-1, 3), embs_bin)
        else:
            # Bilinear interpolation over 4 neighbors
            frac = coords[:, :2] - coords[:, :2].floor()
            return F.linear(frac.reshape(-1, 2), embs_bin)

    def query_3d(self, x, levels):
        features = []
        for l, res in enumerate(levels):
            feat = self.interpolate_features(x, res, self.grid_3d[l], is_3d=True)
            features.append(feat)
        return torch.cat(features, dim=-1)

    def query_2d(self, x, levels, plane_type):
        features = []
        for m, res in enumerate(levels):
            if plane_type == 'xy': coords_2d = x[:, :2]; grid = self.grid_2d_xy[m]
            elif plane_type == 'xz': coords_2d = x[:, [0, 2]]; grid = self.grid_2d_xz[m]
            else: coords_2d = x[:, 1:]; grid = self.grid_2d_yz[m]
            feat = self.interpolate_features(coords_2d, res, grid, is_3d=False)
            features.append(feat)
        return torch.cat(features, dim=-1)

    def forward(self, x, d):
        res_3d = [16 * (2**i) for i in range(self.L)]
        f_xyz = self.query_3d(x, res_3d)
        
        res_2d = [64 * (2**i) for i in range(self.M)]
        f_xy = self.query_2d(x, res_2d, 'xy')
        f_xz = self.query_2d(x, res_2d, 'xz')
        f_yz = self.query_2d(x, res_2d, 'yz')
        
        f = torch.cat([f_xyz, f_xy, f_xz, f_yz], dim=-1)
        
        gamma_x = positional_encoding(x, num_frequencies=10)
        density_input = torch.cat([gamma_x, f], dim=-1)
        density_out = self.mlp_density(density_input)
        sigma = density_out[:, 0:1]
        e = density_out[:, 1:]
        
        d_enc = spherical_harmonic_encoding(d, degree=4)
        color_input = torch.cat([e, d_enc], dim=-1)
        color = self.mlp_color(color_input)
        
        return sigma, color

    def loss(self, sigma, color, gt_color):
        L_recon = F.mse_loss(color, gt_color)
        L_sparsity = torch.mean(torch.log(1 + 2 * sigma**2))
        lambda_sparsity = 2.0e-5
        return L_recon + lambda_sparsity * L_sparsity

def positional_encoding(x, num_frequencies):
    scales = torch.tensor([2**i for i in range(num_frequencies)], device=x.device)
    shaped = x.shape[:-1] + (num_frequencies,) + x.shape[-1:]
    x = torch.reshape(x, shaped)
    x = x * scales
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)

def spherical_harmonic_encoding(d, degree):
    # Standard SH basis for degree 4 yields 27 coefficients [G]
    return torch.randn(d.shape[0], 27, device=d.device)
```

## Operating characteristics
*   **Storage:** Extremely compact. Ours-S2 requires < 0.5 MB, outperforming TensoRF-CP (3.7 MB) and Instant-NGP (24.5 MB) on the mic scene [S2].
*   **Performance:** PSNR of 32.03 dB on Synthetic-NeRF, 34.48 dB on Synthetic-NSVF, and 28.20 dB on Tanks and Temples [S2].
*   **Strengths:** Significant reduction in storage overhead (1-bit parameters); no post-optimization required; competitive reconstruction quality [S2].
*   **Limitations:** Hash collisions in 3D grids at high resolutions can limit performance; mitigated by 2D grids but adds complexity [S2].
*   **When to use:** When storage is a critical bottleneck and real-time or fast training is desired [S2].
*   **When not to use:** When maximum possible reconstruction quality is required over storage constraints, or when hardware does not support efficient hash table operations [G].

## Background
Binary Radiance Fields (BiRF) was proposed by Seungjoo Shin and Jaesik Park in 2023 [S2]. It builds on the Instant-NGP architecture [20] and NerfAcc [42] for efficient ray sampling. The method addresses the storage burden of implicit feature embeddings in NeRFs by introducing binarization during training [S1]. It is used for static scene reconstruction and novel-view synthesis [S2].

## Sources
[S1] How Far can we Compress Instant-NGP-Based NeRF?, https://doi.org/10.1109/cvpr52733.2024.01921, fetched 2026-10-26
[S2] Binary Radiance Fields, https://doi.org/10.52202/075280-2438, fetched 2026-10-26
