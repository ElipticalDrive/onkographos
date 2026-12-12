# Gaussian Deformation Field (GauFRe)
Also called: Dynamic Gaussian Splatting with static component, Forward-warping deformation field

## Overview
Gaussian Deformation Field (GauFRe) is a dynamic scene representation that augments 3D Gaussian Splatting with a time-conditioned forward-warping deformation field [S1]. Unlike Neural Radiance Fields (NeRFs) which typically use backward warps to query canonical space from spatio-temporal coordinates, GauFRe stores Gaussians in a canonical space and uses a neural field to output deformed attributes for each time step $t$ [S1]. It distinguishes itself by explicitly modeling non-rigid deformations (including scaling) and separating the scene into static and deformable Gaussian sets to prevent capacity waste and noise in static regions [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- A set of camera poses and images for a dynamic scene [S1].
- A sparse Structure-from-Motion (SfM) point cloud (optional but recommended for initialization) [S1].
- Time values $t$ for each frame [S1].

**Outputs:**
- A rendered image $I$ at a specific time $t$ and camera pose [S1].
- A scene representation consisting of:
  - A set of $k$ static Gaussians $\{G_j\}$ in world space [S1].
  - A set of deformable Gaussians $\{G_i\}$ in canonical space [S1].
  - A deformation field MLP $\Phi$ [S1].

### Data Structures
1.  **Static Gaussians $\{G_j\}$:**
    -   Stored in world space [S1].
    -   Attributes: Position $x_j \in \mathbb{R}^3$, Rotation $q_j \in \mathbb{R}^4$ (unit quaternion), Scale $s_j \in \mathbb{R}^3$, Opacity $\sigma_j \in \mathbb{R}$, Color $c_j \in \mathbb{R}^3$ [S1].
    -   These attributes are constant over time and are not processed by the deformation field [S1].

2.  **Deformable Gaussians $\{G_i\}$:**
    -   Stored in canonical space [S1].
    -   Attributes: Base Position $x_i \in \mathbb{R}^3$, Base Rotation $q_i \in \mathbb{R}^4$, Base Scale $s_i \in \mathbb{R}^3$, Opacity $\sigma_i \in \mathbb{R}$, Color $c_i \in \mathbb{R}^3$ [S1].
    -   Position, rotation, and scale are deformed over time [S1]. Opacity and color are optimized in canonical space only and are **not** deformed over time [S1].

3.  **Deformation Field $\Phi$:**
    -   An MLP with 6 hidden layers and 256 width [S1].
    -   Inputs: Positional encoding of position $\gamma(x)$ and time $\gamma(t)$ [S1].
    -   Outputs: Delta changes $\delta x_{ti}, \delta q_{ti}, \delta s_{ti}$ [S1].
    -   Mapping: $\Phi: \mathbb{R}^{D_x} \times \mathbb{R}^{D_t} \rightarrow \mathbb{R}^3 \times \mathbb{R}^4 \times \mathbb{R}^3$, where $D_x$ and $D_t$ are the dimensions of the positional encodings [S1].

4.  **Positional Encoding $\gamma$:**
    -   Applied to both position $x$ and time $t$ [S1].
    -   Formula:
        $$ \gamma(v) = (\sin(2^0 v), \cos(2^0 v), \sin(2^1 v), \cos(2^1 v), \dots, \sin(2^{L-1} v), \cos(2^{L-1} v)) $$
    -   $L_x = 10$ for position, $L_t = 10$ for time [S1].

### Numbered Steps

1.  **Initialization:**
    -   Initialize static Gaussians $\{G_j\}$ using the SfM point cloud. This allows them to quickly converge to static regions [S1].
    -   Initialize deformable Gaussians $\{G_i\}$ with uniform random samples within the scene bounding box. This prevents the two sets from "fighting" over scene occupancy [S1].

2.  **Deformation Field Evaluation (Forward Warp):**
    -   For each deformable Gaussian $i$ and time $t$:
        -   Compute positional encodings $\gamma(x_i)$ and $\gamma(t)$ [S1].
        -   Pass through MLP $\Phi$ to get deltas:
            $$ (\delta x_{ti}, \delta q_{ti}, \delta s_{ti}) = \Phi(\gamma(x_i), \gamma(t)) $$
        -   Update attributes:
            -   Position: $x_{ti} = x_i + \delta x_{ti}$ [S1]
            -   Scale (pre-exponentiation): $\text{Exp}(s_{ti}) = \text{Exp}(s_i + \delta s_{ti})$. This log-linear estimation allows handling negative changes and is simpler than post-exponentiation [S1].
            -   Rotation: $q_{ti} = q_i \cdot \delta q_{ti}$ (quaternion multiplication). Normalize $q_{ti}$ after multiplication to maintain geometric bounds [S1].
        -   Opacity $\sigma_{ti}$ and Color $c_{ti}$ remain $\sigma_i$ and $c_i$ [S1].

3.  **Rendering:**
    -   Concatenate the deformed set $\{G_{ti}\}$ and the static set $\{G_j\}$ into a single list [S1].
    -   Render the combined set using standard 3D Gaussian Splatting rasterization for the current camera pose [S1].

4.  **Optimization:**
    -   Compute loss $\mathcal{L}$ between rendered image $I$ and ground truth $I_{gt}$ [S1].
    -   Update parameters using Adam optimizer [S1].
    -   Densify and prune static and deformable sets separately [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.L = L
    def forward(self, x):
        freq_bands = 2.0 ** torch.arange(self.L, device=x.device).float()
        return torch.cat([torch.sin(x * freq_bands), torch.cos(freq_bands * x)], dim=-1)

class DeformationField(nn.Module):
    def __init__(self, L_x=10, L_t=10, hidden_dim=256, num_layers=6):
        super().__init__()
        self.enc_x = PositionalEncoding(L_x)
        self.enc_t = PositionalEncoding(L_t)
        in_dim = 2 * L_x + 2 * L_t
        layers = []
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 10))  # 3 pos + 4 rot + 3 scale
        self.mlp = nn.Sequential(*layers)
    def forward(self, x, t):
        enc_x = self.enc_x(x)
        enc_t = self.enc_t(t)
        combined = torch.cat([enc_x, enc_t], dim=-1)
        deltas = self.mlp(combined)
        return deltas[:, :3], deltas[:, 3:7], deltas[:, 7:10]

def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return torch.stack([w, x, y, z], dim=-1)

def normalize_quaternion(q):
    return q / (torch.norm(q, dim=-1, keepdim=True) + 1e-8)

def ssim(x, y):
    # Standard structural similarity index function [G]
    mu_x = torch.nn.functional.avg_pool2d(x.permute(0, 3, 1, 2), 3)
    mu_y = torch.nn.functional.avg_pool2d(y.permute(0, 3, 1, 2), 3)
    sigma_x = torch.nn.functional.avg_pool2d(x.permute(0, 3, 1, 2)**2, 3) - mu_x**2
    sigma_y = torch.nn.functional.avg_pool2d(y.permute(0, 3, 1, 2)**2, 3) - mu_y**2
    sigma_xy = torch.nn.functional.avg_pool2d(x.permute(0, 3, 1, 2)*y.permute(0, 3, 1, 2), 3) - mu_x*mu_y
    C1, C2 = 0.01**2, 0.03**2
    ssim_map = ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1)*(sigma_x + sigma_y + C2))
    return torch.mean(ssim_map.permute(0, 2, 3, 1))

def render_gaussians(gaussians, camera_params):
    # Standard 3D Gaussian Splatting rasterization [G]
    # Returns rendered image tensor matching gt_image shape
    pass

def train_step(gaussians_static, gaussians_deformable, deformation_field, t, camera_params, gt_image, optimizer, itr, lambda_ssim):
    # Compute deformations
    delta_pos, delta_rot, delta_scale = deformation_field(gaussians_deformable['pos'], t)
    pos_deformed = gaussians_deformable['pos'] + delta_pos
    scale_log_deformed = gaussians_deformable['scale'] + delta_scale
    rot_deformed = normalize_quaternion(quaternion_multiply(gaussians_deformable['rot'], delta_rot))
    
    # Combine static and deformed
    gaussians_render = {
        'pos': torch.cat([gaussians_static['pos'], pos_deformed], dim=0),
        'rot': torch.cat([gaussians_static['rot'], rot_deformed], dim=0),
        'scale': torch.cat([gaussians_static['scale'], scale_log_deformed], dim=0),
        'opacity': torch.cat([gaussians_static['opacity'], gaussians_deformable['opacity']], dim=0),
        'color': torch.cat([gaussians_static['color'], gaussians_deformable['color']], dim=0)
    }
    
    pred_image = render_gaussians(gaussians_render, camera_params)
    
    if itr <= 20000:
        loss_l = torch.nn.functional.mse_loss(pred_image, gt_image)
    else:
        loss_l = torch.nn.functional.l1_loss(pred_image, gt_image)
        
    loss = (1.0 - lambda_ssim) * loss_l + lambda_ssim * (1.0 - ssim(pred_image, gt_image))
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss
```

### Parameters
-   **Positional Encoding Base ($L_x, L_t$):** 10 for both position and time [S1].
-   **Network Architecture:** MLP with 6 hidden layers, width 256 [S1].
-   **Optimizer:** Adam with $\beta = (0.9, 0.999)$ and $\epsilon = 10^{-15}$ [S1].
-   **Deformation Field Learning Rate:** 0.001 for all datasets, with exponential scheduling shrinking to $0.001 \times$ the original rate until 30,000 iterations [S1].
-   **Densification/Pruning:** Both static and deformable sets are densified and pruned separately until 20,000 iterations [S1].
-   **Total Optimization:** Gaussians and network are optimized until 40,000 iterations [S1].
-   **Loss Switch:** L2 loss for iterations $\le 20,000$; L1 loss for iterations $> 20,000$ [S1].
-   **SSIM Weight ($\lambda_{ssim}$):** Not given in the sources [S1].

### Edge Cases and Pitfalls
-   **Quaternion Addition:** Using quaternion addition for rotation deformation causes artifacts at novel viewpoints and timesteps because the resulting quaternion is not geometrically bound. Normalization after deformation is required [S1].
-   **Deforming Opacity/Color:** Deforming opacity ($\sigma$) and color ($c$) causes severe overfitting on training sets and introduces artifacts in novel views. These attributes are optimized in canonical space only and are not deformed over time [S1].
-   **Initialization Conflict:** Initializing both static and deformable Gaussians with the same method (e.g., both SfM or both random) causes them to "fight" over scene occupancy, leading to worse reconstruction. Static should be SfM, Deformable should be Random [S1].

## Operating characteristics
-   **Training Time:** 10–20 minutes on D-NeRF and NeRF-DS datasets [S1].
-   **Rendering Speed:** 0.01s (100 FPS) on NVIDIA 3090 GPU for D-NeRF; 0.06s for HyperNeRF [S1].
-   **Quality (PSNR):**
    -   D-NeRF: 34.5 (GauFRe) vs 33.4 (TiNeuVox) vs 32.9 (NDVG) [S1].
    -   NeRF-DS: 23.9 (GauFRe) vs 23.7 (HyperNeRF) vs 23.5 (V4D) [S1].
    -   HyperNeRF: 24.1 (GauFRe) vs 24.8 (V4D) vs 24.3 (TiNeuVox) [S1].
-   **Strengths:** Real-time rendering speeds, fast training compared to MLP-based NeRFs, handles non-rigid deformations (scaling), separates static/dynamic regions to improve quality in static areas [S1].
-   **Limitations:** Requires careful initialization to avoid static/deformable conflict. Deforming opacity/color is detrimental [S1].

## Background
GauFRe was introduced in the paper "GauFRe: Gaussian Deformation Fields for Real-Time Dynamic Novel View Synthesis" [S1]. It builds on the principles of 3D Gaussian Splatting and addresses the limitations of backward-warping NeRFs and rigid-only dynamic Gaussian methods [S1]. It is used for real-time dynamic novel view synthesis from monocular or multi-view video captures [S1].

## Sources
[S1] GauFRe: Gaussian Deformation Fields for Real-Time Dynamic Novel View Synthesis, https://doi.org/10.1109/wacv61041.2025.00262, fetched 2026-10-26
