# Gaussian Deformation Field (GauFRe)
Also called: Dynamic Gaussian Splatting with static component, Forward-warping deformation field

## Overview
GauFRe is a dynamic scene representation that augments 3D Gaussian Splatting with a time-conditioned forward-warping deformation field [S1]. Unlike NeRF-based methods that use backward warps to query a canonical space, GauFRe stores Gaussians in a canonical space and uses a neural network to output deformed attributes (position, rotation, scale) for each time step $t$ [S1]. It distinguishes itself by explicitly separating the scene into static and deformable components and modeling non-rigid deformations (including scaling) rather than just rigid motion [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of canonical Gaussians $\{G_i\}$ (position $x_i$, rotation $q_i$, scale $s_i$, opacity $\sigma_i$, color $c_i$), a set of static Gaussians $\{G_j\}$, and a query time $t$ [S1].
*   **Outputs:** A rendered image $I$ at time $t$ [S1].

**Data Structures:**
1.  **Deformable Gaussians $\{G_i\}$:** Stored in canonical space [S1]. Each Gaussian $i$ has attributes:
    *   Position: $x_i \in \mathbb{R}^3$
    *   Rotation: $q_i \in \mathbb{R}^4$ (unit quaternion)
    *   Scale: $s_i \in \mathbb{R}^3$ (log-scale parameters)
    *   Opacity: $\sigma_i \in \mathbb{R}$
    *   Color: $c_i \in \mathbb{R}^3$ (SH coefficients or RGB)
2.  **Static Gaussians $\{G_j\}$:** Stored in world space [S1]. Attributes are fixed and not deformed.
3.  **Deformation Field Network (MLP):**
    *   Architecture: 6 hidden layers, 256 width [S1].
    *   Inputs: Positional encoding of position $\gamma(x)$ and time $\gamma(t)$ [S1].
    *   Outputs: Deformation deltas $\delta x_{ti}, \delta q_{ti}, \delta s_{ti}$ [S1].

**Positional Encoding:**
Inputs $x$ and $t$ are encoded using $\gamma(\cdot)$ [S1]:
$$
\gamma(v) = (\sin(2^0 v), \cos(2^0 v), \sin(2^1 v), \cos(2^1 v), \dots, \sin(2^{L-1} v), \cos(2^{L-1} v))
$$
where $L_x = 10$ for position and $L_t = 10$ for time [S1].

**Algorithm Steps:**

1.  **Initialization:**
    *   Initialize static Gaussians $\{G_j\}$ using a Structure-from-Motion (SfM) point cloud [S1].
    *   Initialize deformable Gaussians $\{G_i\}$ with uniform random samples within the scene bounding box [S1].
    *   Initialize the Deformation Field network weights [G].

2.  **Deformation Field Evaluation (for each Gaussian $i$ and time $t$):**
    *   Compute encoded inputs: $e_x = \gamma(x_i)$, $e_t = \gamma(t)$ [S1].
    *   Pass through MLP: $\Phi(e_x, e_t) \rightarrow (\delta x_{ti}, \delta q_{ti}, \delta s_{ti})$ [S1].

3.  **Attribute Update:**
    *   **Position:** $x_{ti} = x_i + \delta x_{ti}$ [S1].
    *   **Scale:** Compute exponential scale: $\text{Exp}(s_{ti}) = \text{Exp}(s_i + \delta s_{ti})$ [S1]. Note: Optimization operates on $s_i$, and the exponential is applied after adding the delta to allow negative changes and simplify the estimation problem [S1].
    *   **Rotation:** $q_{ti} = q_i \cdot \delta q_{ti}$ (quaternion multiplication) [S1].
    *   **Normalization:** Normalize $q_{ti}$ to unit length to stabilize training [S1].
    *   **Opacity/Color:** $\sigma_{ti} = \sigma_i$, $c_{ti} = c_i$ (not deformed) [S1].

4.  **Rendering:**
    *   Concatenate deformed Gaussians $\{G_{ti}\}$ and static Gaussians $\{G_j\}$ into a single set [S1].
    *   Render the combined set using standard 3D Gaussian Splatting rasterization [S1].

5.  **Optimization:**
    *   **Loss Function:**
        $$
        \mathcal{L}(I, I_{gt}) = 
        \begin{cases} 
        (1 - \lambda_{ssim})\mathcal{L}_2(I, I_{gt}) + \lambda_{ssim}(1 - \text{SSIM}(I, I_{gt})) & \text{if } itr \le 20,000 \\
        (1 - \lambda_{ssim})\mathcal{L}_1(I, I_{gt}) + \lambda_{ssim}(1 - \text{SSIM}(I, I_{gt})) & \text{if } itr > 20,000
        \end{cases}
        $$
        where $\mathcal{L}_1$ and $\mathcal{L}_2$ are pixel-wise L1 and L2 losses [S1].
    *   **Optimizer:** Adam with $\beta = (0.9, 0.999)$, $\epsilon = 10^{-15}$ [S1].
    *   **Learning Rate:** Deformation field LR is 0.001, decaying exponentially to $0.001 \times$ original rate until 30,000 iterations [S1].
    *   **Densification/Pruning:** Applied to both static and deformable sets separately until 20,000 iterations [S1].
    *   **Total Iterations:** Optimization continues until 40,000 iterations [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, L=10):
        super().__init__()
        self.L = L

    def forward(self, x):
        # x shape: (..., 1)
        freq_bands = 2.0 ** torch.arange(self.L, device=x.device).float()
        # sin(2^0 x), cos(2^0 x), ...
        x_sin = torch.sin(freq_bands * x)
        x_cos = torch.cos(freq_bands * x)
        return torch.cat([x_sin, x_cos], dim=-1)

class DeformationField(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe_x = PositionalEncoding(L=10)
        self.pe_t = PositionalEncoding(L=10)
        # Input dim: 2*10 (pos) + 2*10 (time) = 40
        # Output dim: 3 (pos delta) + 4 (rot delta) + 3 (scale delta) = 10
        layers = []
        in_dim = 40
        for _ in range(6):
            layers.append(nn.Linear(in_dim, 256))
            layers.append(nn.ReLU())
            in_dim = 256
        layers.append(nn.Linear(256, 10))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x, t):
        # x: (N, 3), t: (N, 1) or scalar
        if t.dim() == 0:
            t = t.expand(x.size(0), 1)
        
        enc_x = self.pe_x(x) # (N, 20)
        enc_t = self.pe_t(t) # (N, 20)
        concat = torch.cat([enc_x, enc_t], dim=-1) # (N, 40)
        delta = self.mlp(concat) # (N, 10)
        
        delta_x = delta[:, :3]
        delta_q = delta[:, 3:7]
        delta_s = delta[:, 7:10]
        return delta_x, delta_q, delta_s

def quaternion_multiply(q1, q2):
    # q1, q2: (..., 4)
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    
    return torch.stack([w, x, y, z], dim=-1)

def deform_gaussians(gaussians, delta_x, delta_q, delta_s):
    """
    gaussians: dict with keys 'x', 'q', 's', 'sigma', 'color'
    Returns deformed gaussians dict
    """
    x_new = gaussians['x'] + delta_x
    q_new = quaternion_multiply(gaussians['q'], delta_q)
    q_new = q_new / (torch.norm(q_new, dim=-1, keepdim=True) + 1e-8) # Normalize
    
    # Pre-exponentiation scale update
    s_new = gaussians['s'] + delta_s
    # Note: Rendering uses exp(s), so we store log-scale s_new
    # sigma and color are not deformed
    return {
        'x': x_new,
        'q': q_new,
        's': s_new,
        'sigma': gaussians['sigma'],
        'color': gaussians['color']
    }

def ssim(pred, gt, window_size=11):
    # Standard SSIM computation using sliding window covariance
    # Replaces library call to remain self-contained
    def gaussian_window(window_size, sigma):
        kernel = torch.exp(-(torch.arange(window_size) - window_size // 2)**2 / (2 * sigma**2))
        return kernel / kernel.sum()
    
    window = gaussian_window(window_size, 1.5).view(1, 1, window_size, window_size).float()
    pred = pred.view(1, 1, -1) if pred.dim() == 2 else pred
    gt = gt.view(1, 1, -1) if gt.dim() == 2 else gt
    
    mu1 = torch.nn.functional.conv2d(pred, window, padding=window_size//2)
    mu2 = torch.nn.functional.conv2d(gt, window, padding=window_size//2)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu12 = mu1 * mu2
    sigma1_sq = torch.nn.functional.conv2d(pred.pow(2), window, padding=window_size//2) - mu1_sq
    sigma2_sq = torch.nn.functional.conv2d(gt.pow(2), window, padding=window_size//2) - mu2_sq
    sigma12 = torch.nn.functional.conv2d(pred * gt, window, padding=window_size//2) - mu12
    
    C1, C2 = 1e-4, 1e-4
    ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def compute_loss(pred_img, gt_img, iteration, lambda_ssim=0.2):
    l1 = torch.mean(torch.abs(pred_img - gt_img))
    l2 = torch.mean((pred_img - gt_img) ** 2)
    ssim_val = ssim(pred_img, gt_img)
    
    if iteration <= 20000:
        return (1 - lambda_ssim) * l2 + lambda_ssim * (1 - ssim_val)
    else:
        return (1 - lambda_ssim) * l1 + lambda_ssim * (1 - ssim_val)
```

**Edge Cases and Pitfalls:**
*   **Rotation Artifacts:** Using quaternion addition instead of multiplication causes artifacts at novel viewpoints and timesteps because the result is not geometrically bound [S1].
*   **Opacity/Color Deformation:** Deforming opacity ($\sigma$) and color ($c$) causes severe overfitting on training sets and introduces artifacts in novel views [S1].
*   **Initialization Conflict:** Initializing both static and deformable sets with SfM points or both with uniform samples causes them to "fight" for occupancy, leading to worse reconstruction [S1].

## Operating characteristics
*   **Training Time:** 10–20 minutes on D-NeRF and NeRF-DS datasets [S1]. Significantly faster than MLP-based NeRF representations [S1].
*   **Rendering Speed:** 0.01s (100 FPS) on NVIDIA 3090 for D-NeRF; 0.06s for HyperNeRF [S1].
*   **Quality (PSNR):**
    *   D-NeRF: 34.5 (GauFRe) vs 33.4 (TiNeuVox) vs 32.9 (NDVG) [S1].
    *   NeRF-DS: 23.9 (GauFRe) vs 23.7 (HyperNeRF) vs 23.5 (V4D) [S1].
    *   HyperNeRF: 24.1 (GauFRe) vs 24.8 (V4D) vs 24.3 (TiNeuVox) [S1].
*   **Strengths:** Real-time rendering speeds; handles non-rigid deformations (scaling); separate static component improves efficiency in static regions; fast training [S1].
*   **Limitations:** Requires careful initialization to avoid static/deformable conflict; deforming opacity/color is detrimental [S1].

## Background
GauFRe was introduced in the paper "GauFRe: Gaussian Deformation Fields for Real-Time Dynamic Novel View Synthesis" [S1]. It builds on 3D Gaussian Splatting [G] and addresses the limitations of previous dynamic Gaussian methods that only modeled rigid motion (Luiten et al.) or froze scaling (Katsuma et al.) [S1]. It also differs from 4DGS (Wu et al.) by using separate static and deformable Gaussians [S1].

## Sources
[S1] GauFRe: Gaussian Deformation Fields for Real-Time Dynamic Novel View Synthesis, https://doi.org/10.1109/wacv61041.2025.00262, fetched 2026-10-26
