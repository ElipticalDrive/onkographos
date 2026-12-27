# SLS4D

Also called: Sparse Latent Space for 4D Novel View Synthesis

## Overview
SLS4D is a method for 4D novel view synthesis that represents dynamic scenes using a sparse, compact, and informative latent feature space, replacing dense voxel grids with learnable latent codes to significantly reduce network parameters while capturing global dynamics [S1]. It distinguishes itself from sibling methods like [Gear-NeRF](13848-gear-nerf.md) and [KFD-NeRF](15551-kfd-nerf.md) by abandoning direct coordinate-based feature determination in favor of relative relationships within a latent space, utilizing an attention mechanism to weight global latent codes and a dedicated deformation field to decouple temporal and spatial dimensions [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Input images with known camera poses and timestamps $t$ [S1]. The method processes 4D coordinates $(x, y, z, t)$ [S1].
*   **Outputs:** Volume density $\sigma$ and view-dependent color $\mathbf{c}$ for any 3D point at a specific time [G].

**Data Structures:**
1.  **Time Slot Features ($T$):** A dense learnable tensor of size $T \times D_t$, where $T$ is the number of time slots and $D_t$ is the feature dimension [S1].
2.  **Spatial Latent Codes ($B$):** A sparse set of globally learnable latent codes of size $B \times D_s$, where $B$ is the number of latent features and $D_s$ is the feature dimension [S1].
3.  **Deformation Field:** A 7-layer Multi-Layer Perceptron (MLP) [S1].
4.  **Interpolator Decoder:** A network using GeGLU (bilinear GLU) activation [S1].

**Parameters:**
*   $B = 512$: Number of latent features [S1].
*   $T = 512$: Number of time slots [S1].
*   These values are chosen because the total time duration of scenes in datasets like HyperNeRF is significantly larger than in D-NeRF [S1].
*   Typical training hardware: Nvidia RTX 4090 [S1].

**Algorithm Steps:**

1.  **Deformation Field Prediction:**
    The deformation field predicts the displacement of a 3D position at any time $t$ [S1]. It takes a 4D coordinate $(x, y, z, t)$ as input and outputs a 3D displacement vector $(\Delta x, \Delta y, \Delta z)$ [S1]. Time slots are used to ensure smoothness of dense temporal information and separate deformation fields for each timestamp [S1]. The transformed coordinate is computed as $(x', y', z') = (x + \Delta x, y + \Delta y, z + \Delta z)$ [S1].

2.  **Spatial Feature Aggregation via Attention:**
    The spatial features of a 3D position are learned using the sparse latent space [S1]. A query feature $q$ is derived from the 3D position [S1]. Key features $K$ are derived from the spatial latent codes [S1]. The attention weights $w$ for each latent code are determined by the inner product of the query feature and the key value:
    $$ w_i = \text{softmax}(q \cdot K_i) $$
    The aggregated spatial feature $F_{\text{spatial}}$ is the weighted sum of the latent codes:
    $$ F_{\text{spatial}} = \sum_{i=1}^{B} w_i V_i $$
    where $V_i$ are the value features associated with the latent codes [S1]. This approach abandons direct coordinate relationships, relying instead on relative relationships in the latent feature space, which is more compact and informative [S1].

3.  **Radiance Field Prediction:**
    The aggregated spatial features and temporal information are passed to the Interpolator Decoder [S1]. The decoder uses GeGLU activation, which offers higher fitting capacity than GeLU or standard MLPs for modeling complex nonlinear relationships [S1]. The decoder outputs the volume density $\sigma$ and color $\mathbf{c}$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GeGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)

class SLS4D(nn.Module):
    def __init__(self, B=512, T=512, dim=256):
        super().__init__()
        self.B = B
        self.T = T
        self.dim = dim

        # Dense learnable time slot features
        self.time_slots = nn.Parameter(torch.randn(T, dim))

        # Sparse spatial latent codes
        self.latent_codes = nn.Parameter(torch.randn(B, dim))

        # Deformation Field: 7-layer MLP
        # Input: 4D coordinate (x, y, z, t) -> Output: displacement (3)
        # Time is normalized to [0, 1] and concatenated with spatial coords.
        # Time slots are used internally for smoothness [G].
        self.deformation_mlp = nn.Sequential(
            nn.Linear(3 + 1, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, 3)
        )

        # Interpolator Decoder with GeGLU
        self.decoder = nn.Sequential(
            GeGLU(dim * 2, dim),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, 4) # sigma (1) + color (3)
        )

    def get_time_slot(self, t_normalized):
        idx = (t_normalized * (self.T - 1)).long().clamp(0, self.T - 1)
        return self.time_slots[idx]

    def forward(self, xyz, t_normalized):
        # 1. Deformation Field
        time_feat = self.get_time_slot(t_normalized)
        deform_input = torch.cat([xyz, t_normalized.unsqueeze(-1)], dim=-1)
        displacement = self.deformation_mlp(deform_input)
        xyz_deformed = xyz + displacement

        # 2. Spatial Feature Aggregation via Attention
        query = xyz_deformed
        keys = self.latent_codes
        values = self.latent_codes

        scores = torch.matmul(query, keys.T)
        weights = F.softmax(scores, dim=-1)
        spatial_feat = torch.matmul(weights, values)

        # 3. Radiance Field Prediction
        decoder_input = torch.cat([spatial_feat, time_feat], dim=-1)
        output = self.decoder(decoder_input)

        sigma = output[..., 0]
        color = output[..., 1:]
        return sigma, color
```

**Edge Cases and Pitfalls:**
*   **Long-duration inputs:** Excessively long-duration inputs may struggle to fit data adequately with a small number of parameters [S1]. A growing NeRF strategy (adaptively splitting spatial dimensions) can solve this [S1].
*   **No Deformation Field (SLS4Dnd):** Absence of decoupling between time and space poses challenges in extracting information for reconstruction, resulting in degraded quality [S1].
*   **No Time Slots (SLS4Dnf):** Removing time slots results in degradation of rendering quality because they ensure smoothness of dense temporal information [S1].
*   **No TV Loss (SLS4Dnr):** Lack of Total Variance (TV) loss supervision for temporal smoothness in deformation fields results in poorer performance [S1].
*   **Decoder Choice:** Using only GeLU (SLS4Dge) or a standard MLP (SLS4Dml) as the interpolator decoder results in inferior performance compared to GeGLU, which offers higher fitting capacity [S1].
*   **Learning Rate:** Using only cosine decay (SLS4Dco) is unstable; using only exponential decay (SLS4Doe) may get stuck in local optima. The method uses a combined cosine*exp decay function [S1].

## Operating characteristics
*   **Parameter Count:** SLS4D uses ~0.25M parameters on the D-NeRF dataset [S1]. The source claims this is approximately 6% of V4D's parameters, though the accompanying table lists V4D at ~0.1M and SLS4D at ~0.25M [S1].
*   **Performance (D-NeRF):** PSNR 34.84, SSIM 0.981, LPIPS 0.025 [S1].
*   **Training Time:** 3 hours to achieve results similar to V4D (which takes 7 hours) on Nvidia RTX 4090; total 6 hours to reach final results [S1].
*   **Strengths:** Significant reduction in network parameters; state-of-the-art performance on D-NeRF; faster training than V4D; effective handling of global dynamics via sparse latent space [S1].
*   **Limitations:** Struggles with excessively long-duration scenes due to limited parameters; requires careful tuning of learning rate decay (cosine*exp) to avoid instability or local optima [S1].

## Background
SLS4D was introduced as a novel approach for 4D novel-view synthesis, representing the first method to use a sparse latent space representation for dynamic neural radiance fields [S1]. It builds upon the D-NeRF framework by introducing deformation fields to separate time and space, but replaces the dense feature grids with a sparse set of globally learnable latent codes [S1]. The method was developed to address the high parameter count and computational cost of previous state-of-the-art methods like V4D and TiNeuVox [S1]. It is used for dynamic 3D representation and novel view synthesis, with applications in AR/VR and cultural heritage protection [S1].

## Sources
[S1] SLS4D: Sparse Latent Space for 4D Novel View Synthesis, https://doi.org/10.1109/tvcg.2024.3429421, fetched 2026-10-29
