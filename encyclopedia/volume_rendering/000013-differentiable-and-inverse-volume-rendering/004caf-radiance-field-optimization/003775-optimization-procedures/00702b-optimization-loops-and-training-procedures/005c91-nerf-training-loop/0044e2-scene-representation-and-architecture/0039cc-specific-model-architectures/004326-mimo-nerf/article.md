# MIMO-NeRF

Also called: MIMO-NeRF-distill, MIMO-NeRF-naive

## Overview
MIMO-NeRF is a neural rendering method that accelerates volume rendering by replacing the standard Single-Input Single-Output (SISO) Multi-Layer Perceptron (MLP) with a Multi-Input Multi-Output (MIMO) MLP [S1, S2]. It solves the computational bottleneck of evaluating the radiance field for every sample point individually by grouping neighboring samples on a ray and processing them simultaneously [S1]. Unlike [SinNeRF](6199-sinnerf.md) which uses positional encoding variations, or [CLIP-NeRF](8661-clip-nerf.md) which uses semantic priors, MIMO-NeRF modifies the network I/O dimensions to reduce the number of MLP forward passes (# Run) per pixel [S1]. It employs self-supervised learning with a 3D consistency loss to resolve the ambiguity in color and density that arises when multiple points are processed in a single forward pass [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N_p$ spatial positions $\mathbf{x}_i, \dots, \mathbf{x}_j$ on a ray and a single view direction $\mathbf{d}$ [S1].
*   **Output:** $N_p$ colors $\mathbf{c}_i, \dots, \mathbf{c}_j$ and $N_p$ volume densities $\sigma_i, \dots, \sigma_j$ [S1].

**Data Structures:**
The network architecture is identical to the baseline NeRF [11368-scene-representation-and-architecture.md] except for input/output dimensions [S1].
*   **Positional Encoding:** Input position $\mathbf{x} \in \mathbb{R}^3$ and view direction $\mathbf{d} \in \mathbb{S}^2$ are encoded using standard positional encoding [41, 65] to $\gamma(\mathbf{x}) \in \mathbb{R}^{63}$ and $\gamma(\mathbf{d}) \in \mathbb{R}^{27}$ [S1]. The total dimension of the encoded position increases by $N_p$ times according to the increase in inputs [S1].
*   **MIMO MLP:**
    *   **Input Layer:** Accepts the concatenated positional encodings for $N_p$ points and the view direction [S1].
    *   **Hidden Layers:** 8-layer MLP with ReLU activation, 256 hidden units per layer [S1].
    *   **Skip Connection:** A skip connection incorporates the positional encoding into the 5th layer, identical to the baseline architecture [S1].
    *   **Density Branch:** A linear layer maps the 5th layer output to $\sigma \in \mathbb{R}^{N_p}$ [S1].
    *   **Color Branch:** The 8th layer output (256 units) is passed through a linear layer to a 128-unit vector, concatenated with $\gamma(\mathbf{d})$, passed through a 1-layer MLP (ReLU) to a 128-unit vector, and finally through a linear layer to $\mathbf{c} \in \mathbb{R}^{3 N_p}$ [S1].
*   **Reformulated MLPs:** To handle ambiguity, $M$ reformulated MLPs are used [S1]. For $N_p=2$, $M=2$ with scaling factors $R_1=R_2=1$ [S1]. For $N_p=4$, $M=2$ with $R_1=1, R_2=2$ [S1]. For $N_p=8$, $M=3$ with $R_1=1, R_2=2, R_3=4$ [S1].

**Numbered Steps:**
1.  **Grouping:** Given $N$ samples on a ray, group $N_p$ neighboring samples starting from the sample nearest to the camera, creating $N/N_p$ groups total [S1].
2.  **Encoding:** For each group $i$, compute positional encodings $\gamma(\mathbf{x}_k)$ for $k \in \{i, \dots, i+N_p-1\}$ and $\gamma(\mathbf{d})$ [S1].
3.  **Forward Pass:** Apply the MIMO function $f_{\text{MIMO}}$ to the group:
    $$f_{\text{MIMO}} : (\mathbb{R}^3)^{N_p} \times \mathbb{S}^2 \rightarrow (\mathbb{R}^3 \times \mathbb{R}^+)^{N_p}$$
    $$(\mathbf{x}_i, \dots, \mathbf{x}_j, \mathbf{d}) \mapsto (\mathbf{c}_i, \dots, \mathbf{c}_j, \sigma_i, \dots, \sigma_j)$$
    where $j = i + N_p - 1$ [S1].
4.  **Rendering:** Use standard volume rendering integration and sampling schemes (stratified and hierarchical) with the outputs [S1].
5.  **Training (Self-Supervised):**
    *   Compute pixel-wise loss $\mathcal{L}_{\text{pixel}}^{\text{MIMO}}$ between rendered and target images [S1].
    *   Compute 3D consistency loss $\mathcal{L}_{\text{3D}}$ between outputs of different reformulated MLPs [S1].
    *   Total loss: $\mathcal{L}_{\text{MIMO}} = \mathcal{L}_{\text{pixel}}^{\text{MIMO}} + \lambda \mathcal{L}_{\text{3D}}$ [S1].

**Formulas:**
*   **MLP Runs per Pixel:**
    $$\# \text{Run} = \frac{N_c}{N_p} + \frac{N_c + N_f}{N_p}$$
    where $N_c$ is coarse samples, $N_f$ is fine samples, and $N_p$ is grouped samples [S1].
*   **3D Consistency Loss:**
    $$\mathcal{L}_{\text{3D}} = \mathcal{L}_{\text{color 3D}} + \mathcal{L}_{\text{alpha 3D}}$$
    $$\mathcal{L}_{\text{color 3D}} = \sum_{m_1=1}^{M-1} \sum_{m_2=m_1+1}^M \frac{1}{N} \sum_{i=1}^N \left[ \mu_{m_1}^{m_2} \|\mathbf{c}_i^{m_1} - \text{sg}(\mathbf{c}_i^{m_2})\|_2^2 + \mu_{m_2}^{m_1} \|\text{sg}(\mathbf{c}_i^{m_1}) - \mathbf{c}_i^{m_2}\|_2^2 \right]$$
    $$\mathcal{L}_{\text{alpha 3D}} = \sum_{m_1=1}^{M-1} \sum_{m_2=m_1+1}^M \frac{1}{N} \sum_{i=1}^N \left[ \mu_{m_1}^{m_2} \|\alpha_i^{m_1} - \text{sg}(\alpha_i^{m_2})\|_2^2 + \mu_{m_2}^{m_1} \|\text{sg}(\alpha_i^{m_1}) - \alpha_i^{m_2}\|_2^2 \right]$$
    where $\text{sg}$ is the stop-gradient operation [S1].
*   **Asymmetric Weight:**
    $$\mu_{m_j}^{m_i} = \frac{\sqrt{m_j} \sqrt{R_{\max}}}{\sqrt{R_{m_i}}}$$
    where $R_{\max} = \max_{m \in \{1, \dots, M\}} R_m$ [S1].

**Parameters:**
*   $N_p$: Number of grouped samples. Typical values: 2, 4, 8 [S1].
*   $N_c, N_f$: Coarse and fine samples. Blender: $N_c=64, N_f=128$. LLFF: $N_c=64, N_f=64$ [S1].
*   $\lambda$: Weight for 3D consistency loss. Blender: 1. LLFF: 0.4 [S1].
*   $R_m$: Scaling factors for reformulated MLPs. $N_p=2 \rightarrow R_1=R_2=1$. $N_p=4 \rightarrow R_1=1, R_2=2$. $N_p=8 \rightarrow R_1=1, R_2=2, R_3=4$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def positional_encoding(x, min_deg=0, max_deg=10, base_freq=2.0):
    """Standard positional encoding [G]."""
    scales = torch.tensor([base_freq ** i for i in range(min_deg, max_deg)], dtype=x.dtype, device=x.device)
    xb = torch.stack([x * freq for freq in scales], dim=-1)
    return torch.cat([torch.sin(xb), torch.cos(xb)], dim=-1)

class MIMOMLP(nn.Module):
    def __init__(self, Np):
        super().__init__()
        self.Np = Np
        # Input dim: 63 * Np (positions) + 27 (direction)
        input_dim = 63 * Np + 27
        # Hidden layers
        self.layers = nn.ModuleList([
            nn.Linear(input_dim if i == 0 else 256, 256)
            for i in range(8)
        ])
        # Skip connection layer (5th layer, index 4)
        self.skip_layer = nn.Linear(input_dim, 256)
        # Density head
        self.density_head = nn.Linear(256, Np)
        # Color head
        self.color_head1 = nn.Linear(256, 128)
        self.color_head2 = nn.Linear(128 + 27, 128) # Concat with direction
        self.color_head3 = nn.Linear(128, 3 * Np)

    def forward(self, positions, direction):
        # positions: (batch, Np, 3)
        # direction: (batch, 3)
        
        # Positional Encoding
        gamma_x = positional_encoding(positions) # (batch, Np, 63)
        gamma_d = positional_encoding(direction.unsqueeze(1)).squeeze(1) # (batch, 27)
        
        # Concatenate positions
        x_in = gamma_x.view(gamma_x.size(0), -1) # (batch, Np * 63)
        
        # Concatenate direction
        full_in = torch.cat([x_in, gamma_d], dim=1) # (batch, Np * 63 + 27)
        
        # Forward through layers
        h = full_in
        for i, layer in enumerate(self.layers):
            h = F.relu(layer(h))
            if i == 4: # Skip connection to 5th layer
                h = h + self.skip_layer(full_in)
        
        # Density
        sigma = self.density_head(h) # (batch, Np)
        
        # Color
        c = F.relu(self.color_head1(h))
        c = torch.cat([c, gamma_d], dim=1)
        c = F.relu(self.color_head2(c))
        c = self.color_head3(c) # (batch, 3 * Np)
        c = c.view(c.size(0), self.Np, 3)
        
        return c, sigma

def volume_rendering(positions, sigma, colors, ray_origins, ray_directions):
    # Standard volume rendering integration [G].
    # Computes transmittance, alpha, and accumulated color along rays.
    # Returns rendered colors matching target dimensions.
    pass

def train_step(model, positions, directions, target_colors, lambda_3d):
    # positions: (batch, Np, 3)
    # directions: (batch, 3)
    # target_colors: (batch, 3)
    
    # Forward pass
    colors, sigma = model(positions, directions)
    
    # Render
    rendered_colors = volume_rendering(positions, sigma, colors, ...)
    
    # Pixel loss
    loss_pixel = F.mse_loss(rendered_colors, target_colors)
    
    # 3D Consistency Loss (simplified for single reformulation)
    # In practice, multiple reformulations are used [S1].
    loss_3d = torch.tensor(0.0) 
    
    total_loss = loss_pixel + lambda_3d * loss_3d
    return total_loss
```

## Subtopics

### MIMO-TensoRF
Application of MIMO-NeRF to the TensoRF architecture [S1]. It improves inference and training speed without deteriorating image quality by selecting appropriate $N_p$ [S1]. For Blender dataset, $N_p \le 2$ retains image quality [S1]. For LLFF dataset, $N_p \le 4$ achieves comparable quality [S1]. Tensor rank parameters $R_\sigma, R_c$ are used (e.g., $R_\sigma=16, R_c=48$) [S1].

## Operating characteristics
*   **Time Complexity:** Reduces the number of MLP runs (# Run) by a factor of $N_p$. # Run = $N_c/N_p + (N_c+N_f)/N_p$ [S1].
*   **Memory Complexity:** Parameter count increases by $1.06\times$ ($N_p=2$), $1.17\times$ ($N_p=4$), and $1.39\times$ ($N_p=8$) compared to baseline NeRF due to increased positional encoding dimensions [S1].
*   **Performance:** On Blender dataset with $N_p=2$, MIMO-NeRF-self achieves PSNR 31.26, SSIM 0.953, LPIPS 0.054, Inference Time 5.15s, Training Time 5.36h [S1]. On LLFF dataset with $N_p=2$, PSNR 27.70, SSIM 0.870, LPIPS 0.155, Inference Time 4.55s, Training Time 3.97h [S1].
*   **Strengths:** High compatibility with existing NeRFs; superior speed-quality trade-off compared to NeRF-few and NeRF-small [S1].
*   **Limitations:** Ambiguity in color and density for individual points if not regularized; requires self-supervised learning or distillation [S1].

## Background
MIMO-NeRF was introduced in 2023 [S1]. It addresses the need for high-capacity models and extra modules in fast NeRFs by replacing SISO MLPs with MIMO MLPs [S1]. It builds on [Scene Representation and Architecture](11368-scene-representation-and-architecture.md) [G].

## Sources
[S1] MIMO-NeRF: Fast Neural Rendering with Multi-input Multi-output Neural Radiance Fields, https://arxiv.org/abs/2310.01821v1, fetched 2026-10-26
[S2] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
