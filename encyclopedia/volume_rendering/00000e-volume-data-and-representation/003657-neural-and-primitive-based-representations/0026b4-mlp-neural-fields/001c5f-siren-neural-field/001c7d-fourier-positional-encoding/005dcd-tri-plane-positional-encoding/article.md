# Tri-Plane Positional Encoding

Also called: PET-NeuS, PET-NeuS derivation, Positional Encoding Tri-Planes, Positional Encoding Tri-Planes (PET) Derivation, Tri-plane positional encoding expansion

## Overview
Tri-Plane Positional Encoding (PET) is a neural surface reconstruction method that integrates frequency inductive biases into tri-plane representations to suppress high-frequency noise caused by the discrete nature of grid-based features [S1]. Unlike standard tri-planes which lack positional constraints, PET expands the 3D implicit function into a sum of trigonometric terms multiplied by 2D plane features, allowing an MLP to learn the coefficients directly [S1]. It sets itself apart from siblings like [Fourier Feature Networks](2765-fourier-feature-networks.md) by operating on 2D planar projections rather than 3D coordinates, and from [Off-Axis Positional Encoding](3503-off-axis-positional-encoding.md) by using orthogonal projections with specific windowed convolutions to avoid depth bleeding [S1].

## How it works
**Inputs and Outputs:**
- **Input:** 3D coordinates $(x, y, z)$ normalized to a bounding box of size $L=3.0$ [S1].
- **Output:** A scalar value representing the Signed Distance Function (SDF) or color, computed by an MLP [S1].

**Data Structures:**
The representation consists of three tri-planes $T_{xy}, T_{yz}, T_{xz}$ [S1].
- Each plane has spatial resolution $R \times R$ (default $512 \times 512$) [S1].
- Each plane has $n_f$ feature channels (default $n_f = 24$) [S1].
- The final input to the MLP is a flattened vector formed by concatenating modulated features from 4 frequency bands (original + 3 window sizes) [S1].

**Mathematical Derivation:**
The method derives from the Fourier series expansion of a 3D function $f(x, y, z)$ [S1]:
$$
f(x, y, z) = \sum_{m=-M}^{M} \sum_{n=-N}^{N} \sum_{k=-K}^{K} a_{mnk} \Theta_{xm} \Theta_{yn} \Theta_{zk}
$$
where $\Theta_{vt}$ is an auxiliary variable defined as [S1]:
$$
\Theta_{vt} = \begin{cases} \cos(tv) & t > 0 \\ 1 & t=0 \\ \sin(tv) & t < 0 \end{cases}
$$
The expansion is grouped into terms involving $\cos(mx)$, $\sin(mx)$, and residual terms [S1]. By defining 2D plane features as coefficients of these trigonometric functions, the 3D function is rewritten as [S1]:
$$
f(x, y, z) = \text{MLP}(\text{flatten}([g_m(y,z)\cos(mx), g'_m(y,z)\sin(mx), h_n(x,z)\cos(ny), h'_n(x,z)\sin(ny), w_k(x,y)\cos(kz), w'_k(x,y)\sin(kz)]))
$$
where $g, h, w$ are the tri-plane features [S1].

**Algorithm Steps:**
1. **Initialize Tri-Planes:** Create three planes $T_{xy}, T_{yz}, T_{xz}$ of size $R \times R \times n_f$ [S1].
2. **Generate Multi-Frequency Features:** Apply Self-Attention Convolution (SAC) with non-overlapping patches of window sizes $W \in \{4, 8, 16\}$ to each tri-plane to generate features for different frequency bands [S1]. Let $T^i$ be the output of the $i$-th SAC convolution ($i=0$ for original, $i=1,2,3$ for windows) [S1].
3. **Concatenate Bands:** Form the final tri-plane representation $T$ by concatenating the features from all bands along the channel dimension [S1]:
   $$ T = \text{concat}[T^0, T^1, T^2, T^3] $$
   where $T^i = [T^i_{xy}, T^i_{yz}, T^i_{xz}]$ [S1].
4. **Modulate with Positional Encoding:** For a query point $(x, y, z)$, compute the positional encoding terms $\cos(mx), \sin(mx)$, etc., for $m \in \{1, \dots, M\}$, $n \in \{1, \dots, N\}$, $k \in \{1, \dots, K\}$ [S1].
5. **Sample and Multiply:** Sample the tri-plane features at $(x,y), (y,z), (x,z)$ and multiply them element-wise with the corresponding trigonometric terms [S1].
6. **MLP Prediction:** Flatten the resulting vector and pass it through a 3-layer MLP to predict the SDF and color [S1].

**Parameters:**
- Number of positional encoding scales: $M=N=K=8$ [S1].
- Feature channels per tri-plane: $n_f = 24$ [S1].
- Window sizes for SAC: 4, 8, 16 [S1].
- Scene normalization: Bounding box size $L=3.0$ [S1].
- Optimizer: Adam with learning rate $5 \times 10^{-4}$ [S1].
- Eikonal loss weight: $\lambda = 0.1$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class WindowSelfAttention(nn.Module):
    """Windowed self-attention convolution applied to non-overlapping patches [G]."""
    def __init__(self, channels, window_size):
        super().__init__()
        self.window_size = window_size
        self.dim = channels
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
        
    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        # Split into non-overlapping patches
        x = x.unfold(2, self.window_size, self.window_size).unfold(3, self.window_size, self.window_size)
        x = x.reshape(B, C, -1, self.window_size * self.window_size)
        x = x.permute(0, 2, 3, 1).reshape(-1, self.window_size * self.window_size, C)
        
        # Self-attention
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        attn = (q @ k.transpose(-2, -1)) / (self.dim ** 0.5)
        attn = attn.softmax(dim=-1)
        out = self.proj(attn @ v)
        
        # Reshape back
        out = out.reshape(B, -1, self.window_size, self.window_size, C)
        out = out.permute(0, 4, 1, 2, 3).reshape(B, C, H, W)
        return self.proj(out)

class TriPlanePositionalEncoding(nn.Module):
    def __init__(self, R=512, n_f=24, M=8, N=8, K=8, window_sizes=[4, 8, 16]):
        super().__init__()
        self.R = R
        self.n_f = n_f
        self.M = M
        self.N = N
        self.K = K
        self.window_sizes = window_sizes
        
        # Initialize three tri-planes
        self.T_xy = nn.Parameter(torch.randn(1, n_f, R, R))
        self.T_yz = nn.Parameter(torch.randn(1, n_f, R, R))
        self.T_xz = nn.Parameter(torch.randn(1, n_f, R, R))
        
        # Self-Attention Convolution layers for different window sizes
        self.sac_layers = nn.ModuleList([
            WindowSelfAttention(n_f, ws) for ws in window_sizes
        ])
        
        # MLP for SDF and Color (3 layers as per source [S1])
        num_input_features = 6 * (M + N + K) * (len(window_sizes) + 1) * n_f
        self.mlp = nn.Sequential(
            nn.Linear(num_input_features, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 2) # SDF and Color
        )

    def forward(self, xyz):
        """
        xyz: Tensor of shape (N, 3) containing normalized coordinates (x, y, z)
        """
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        
        # 1. Generate multi-frequency features using SAC
        T_all_xy = [self.T_xy]
        T_all_yz = [self.T_yz]
        T_all_xz = [self.T_xz]
        
        for sac_layer in self.sac_layers:
            T_all_xy.append(sac_layer(self.T_xy))
            T_all_yz.append(sac_layer(self.T_yz))
            T_all_xz.append(sac_layer(self.T_xz))
            
        # Concatenate along channel dimension
        T_xy_final = torch.cat(T_all_xy, dim=1)
        T_yz_final = torch.cat(T_all_yz, dim=1)
        T_xz_final = torch.cat(T_all_xz, dim=1)
        
        # 2. Sample features at query points using bilinear interpolation
        # Normalize coordinates to [-1, 1] for grid_sample
        xy_grid = torch.stack([x, y], dim=-1).unsqueeze(0).unsqueeze(0)
        features_xy = F.grid_sample(T_xy_final, xy_grid, align_corners=True).squeeze(-1).squeeze(-1).permute(1, 0)
        
        yz_grid = torch.stack([y, z], dim=-1).unsqueeze(0).unsqueeze(0)
        features_yz = F.grid_sample(T_yz_final, yz_grid, align_corners=True).squeeze(-1).squeeze(-1).permute(1, 0)
        
        xz_grid = torch.stack([x, z], dim=-1).unsqueeze(0).unsqueeze(0)
        features_xz = F.grid_sample(T_xz_final, xz_grid, align_corners=True).squeeze(-1).squeeze(-1).permute(1, 0)
        
        # 3. Modulate with positional encoding and flatten
        input_vector = []
        num_windows = len(self.window_sizes) + 1
        n_f_per_window = self.n_f
        
        for w_idx in range(num_windows):
            feat_xy_w = features_xy[:, w_idx*n_f_per_window : (w_idx+1)*n_f_per_window]
            feat_yz_w = features_yz[:, w_idx*n_f_per_window : (w_idx+1)*n_f_per_window]
            feat_xz_w = features_xz[:, w_idx*n_f_per_window : (w_idx+1)*n_f_per_window]
            
            for m in range(1, self.M + 1):
                cos_mx = torch.cos(m * x).unsqueeze(1)
                sin_mx = torch.sin(m * x).unsqueeze(1)
                input_vector.append((feat_yz_w * cos_mx).flatten(1))
                input_vector.append((feat_yz_w * sin_mx).flatten(1))
                
            for n in range(1, self.N + 1):
                cos_ny = torch.cos(n * y).unsqueeze(1)
                sin_ny = torch.sin(n * y).unsqueeze(1)
                input_vector.append((feat_xz_w * cos_ny).flatten(1))
                input_vector.append((feat_xz_w * sin_ny).flatten(1))
                
            for k in range(1, self.K + 1):
                cos_kz = torch.cos(k * z).unsqueeze(1)
                sin_kz = torch.sin(k * z).unsqueeze(1)
                input_vector.append((feat_xy_w * cos_kz).flatten(1))
                input_vector.append((feat_xy_w * sin_kz).flatten(1))
                
        final_input = torch.cat(input_vector, dim=1)
        
        # 4. MLP Prediction
        output = self.mlp(final_input)
        return output
```

**Edge Cases and Pitfalls:**
- **Depth Bleeding:** Standard Gaussian kernel smoothing on tri-planes causes features to bleed across depth discontinuities (e.g., foreground/background) because planes are orthogonal projections [S1]. This method avoids that by using Self-Attention Convolution with non-overlapping patches [S1].
- **Precision:** The method relies on normalized coordinates $L=3.0$ [S1].

## Operating characteristics
- **Time Complexity:** Training time on DTU dataset is 9 hours on a single NVIDIA TITAN V100 [S1]. This is faster than VolSDF (12h), NeuS (16h), and HF-NeuS (20h) [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Measured Performance:** Mesh extraction time is 20 seconds for 512 grid resolution [S1]. Rendering time is ~100 seconds for a 1600x1200 resolution image [S1].
- **Strengths:** Faster training than competitors; suppresses high-frequency noise in grid-based features; avoids depth bleeding associated with Gaussian smoothing [S1].
- **Limitations:** Requires careful tuning of window sizes for SAC; relies on MLP capacity to approximate the error caused by finite truncation of Fourier series [S1].
- **When to use:** When high-frequency details are needed in neural surface reconstruction and standard tri-planes exhibit noise or depth bleeding [S1].
- **When not to use:** When computational resources are extremely limited and training time is critical, though it is faster than some alternatives [S1].

## Background
Tri-Plane Positional Encoding was introduced in the paper "PET-NeuS: Positional Encoding Tri-Planes for Neural Surfaces" [S1]. It builds on the concept of tri-plane representations and integrates positional encoding to provide frequency inductive biases [S1]. The method was developed to address the issue of high-frequency noise in discrete grid-based features and the depth bleeding caused by simple smoothing techniques [S1].

## Sources
[S1] PET-NeuS: Positional Encoding Tri-Planes for Neural Surfaces, http://arxiv.org/abs/2305.05594v1, fetched 2026-10-27
