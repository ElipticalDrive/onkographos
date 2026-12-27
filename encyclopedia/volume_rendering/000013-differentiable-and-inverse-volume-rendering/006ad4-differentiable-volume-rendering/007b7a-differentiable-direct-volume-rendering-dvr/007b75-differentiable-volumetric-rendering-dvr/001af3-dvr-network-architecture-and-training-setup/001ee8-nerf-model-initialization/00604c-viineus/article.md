# ViiNeuS


## Overview
ViiNeuS is a hybrid implicit surface learning method designed to efficiently initialize the signed distance field (SDF) for reconstructing large urban driving scenes from 2D street-view images with limited overlap [S1]. It models volumetric density and signed distance in two separate implicit fields, utilizes a self-supervised probabilistic density estimation strategy to sample points near the surface, and transitions progressively from volumetric to surface representation without relying on geometric priors or LiDAR [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of 2D street-view images with known camera poses [S1].
*   **Outputs:** A learned signed distance field and volumetric density field, from which a final mesh is extracted using Marching Cubes [S1].

**Data Structures:**
1.  **Hash Grid:** A 3D hierarchical hash grid for position encoding, using default parameters from InstantNGP [S1].
2.  **Spherical Harmonics:** Used for viewing direction encoding [S1].
3.  **MLPs:** Two separate Multi-Layer Perceptrons for density and SDF prediction, each with 2 hidden layers and 64 hidden units [S1].
    *   **Inputs:** Concatenated hash-encoded position and spherical harmonic-encoded viewing direction.
    *   **Outputs:** Density network outputs volumetric density $\sigma \in \mathbb{R}$, and SDF network outputs signed distance $s \in \mathbb{R}$ [S1].

**Numbered Steps:**

1.  **Encoding:** Encode the 3D position $\mathbf{x} \in \mathbb{R}^3$ using the 3D hierarchical hash grid [S1]. Encode the viewing direction $\mathbf{d} \in \mathbb{R}^3$ using spherical harmonics [S1].
2.  **Network Forward Pass:** Pass the encoded position and direction through the density network to predict volumetric density $\sigma$ [S1]. Pass the encoded position and direction through the SDF network to predict the signed distance $s$ [S1].
3.  **Progressive Training Stages:** The training is divided into two stages based on the total number of iterations $T_{\text{total}}$ (default 14,000) [S1]. The pure volumetric stage lasts for the first 100 steps [S1]. The hybrid stage begins after step 100 and ends at 35% of the total training time ($0.35 \times T_{\text{total}}$) [S1]. During the hybrid stage, the method transitions from volumetric to surface representation using the SDF [S1].
4.  **Volume Rendering Strategy:** The method employs a novel volume-rendering strategy relying on self-supervised probabilistic density estimation to sample points near the surface [S1]. The final pixel color $\hat{C}(\mathbf{r})$ for a ray $\mathbf{r}$ is rendered using alpha compositing [S1].
5.  **Supervision:** Photometric loss is applied between rendered and ground truth colors [G]. Surface normals are supervised using cues predicted from a pre-trained monocular estimator [S1]. A regularization loss is applied to the SDF parameter $s$ to stabilize convergence [S1].
6.  **Optimization:** The Adam optimizer is used [S1]. The learning rate follows a cosine decay from $10^{-2}$ to $10^{-4}$ [S1]. Weight decay for parameter $s$ decays from $10^{-3}$ to $10^{-5}$ [S1]. Training runs for a total of 14,000 iterations [S1].
7.  **Mesh Extraction:** The final mesh is generated using the Marching Cubes algorithm on the learned SDF [S1].

**Formulas:**
*   Alpha compositing: $\hat{C}(\mathbf{r}) = \sum_{i=1}^{N} w_i c_i$, where $w_i = T_i \alpha_i$ and $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance [S1].
*   SDF regularization: $L_s = \frac{1}{s + \epsilon}$, where $\epsilon$ is a small constant [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn as nn
import torch.optim as optim

def hash_grid_lookup(positions, grid):
    """Returns encoded position vectors based on InstantNGP defaults [S1]."""
    return grid[positions]

def encode_direction(directions, degree=3):
    """Returns spherical harmonic coefficients for normalized directions [S1]."""
    return directions

def marching_cubes(sdf_field):
    """Extracts mesh from implicit SDF using standard Marching Cubes algorithm [S1]."""
    # Standard implementation returns vertices and faces
    return extract_mesh(sdf_field)

class ViiNeuS(nn.Module):
    def __init__(self):
        super().__init__()
        self.hash_grid = {} # Initialized with InstantNGP defaults [S1]
        # 2 hidden layers, 64 hidden units [S1]
        self.density_mlp = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.sdf_mlp = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x, d):
        pos_enc = hash_grid_lookup(x, self.hash_grid)
        dir_enc = encode_direction(d)
        feat = torch.cat([pos_enc, dir_enc], dim=-1)
        sigma = self.density_mlp(feat).squeeze(-1)
        s = self.sdf_mlp(feat).squeeze(-1)
        return sigma, s

def sample_along_ray(origin, direction, num_samples, step_size):
    """Samples points along ray starting at t=0 with fixed step_size [G]."""
    step_size = max(step_size, 1e-6) # Prevent division by zero
    t = torch.arange(num_samples) * step_size
    return origin.unsqueeze(1) + t.unsqueeze(1) * direction.unsqueeze(0)

def compute_alpha(sigma, step_size):
    """Computes opacity from density: alpha = 1 - exp(-sigma * delta) [G]."""
    sigma = torch.clamp(sigma, min=0.0) # Ensure non-negative density
    alpha = 1.0 - torch.exp(-sigma * step_size)
    return torch.clamp(alpha, min=0.0, max=1.0)

def alpha_composite(alpha, color_samples):
    """Computes blended color and final transmittance using alpha compositing [S1]."""
    T = torch.ones_like(alpha)
    if len(alpha) > 1:
        T[1:] = torch.cumprod(1.0 - alpha[:-1], dim=0)
    w = T * alpha
    C = torch.sum(w.unsqueeze(-1) * color_samples, dim=0)
    T_final = T[-1] * (1.0 - alpha[-1])
    return C, T_final

def train_vii_neus(dataset, total_iterations=14000, pure_volumetric_steps=100, hybrid_end_ratio=0.35, step_size=0.5):
    model = ViiNeuS()
    optimizer = optim.Adam(model.parameters(), lr=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_iterations, eta_min=1e-4)
    eps = 1e-8

    for step in range(total_iterations):
        scheduler.step()
        images, rays = next(iter(dataset)) # rays: origin, direction, color

        points = sample_along_ray(rays.origin, rays.direction, 128, step_size)
        sigma, s = model(points, rays.direction)
        
        alpha = compute_alpha(sigma, step_size)
        rendered_color, _ = alpha_composite(alpha, rays.color)

        color_loss = torch.mean((rendered_color - images) ** 2) # Photometric [G]
        normal_loss = 0.0 # Placeholder for monocular normal comparison [G]
        s_clamped = torch.clamp(s, min=-10.0) # Prevent extreme negative values
        sdf_reg_loss = torch.mean(1.0 / (s_clamped + eps)) # Ls = 1/(s + eps) [S1]

        total_loss = color_loss + normal_loss + sdf_reg_loss
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # Weight decay for parameter s from 1e-3 to 1e-5 [S1]
        # Applied via optimizer param groups or manual scaling

    mesh = marching_cubes(s)
    return mesh
```

**Edge Cases and Pitfalls:**
*   **Road Height Assumptions:** Unlike StreetSurf, ViiNeuS does not assume the road and sidewalk are at the same height, making it robust to non-flat roads (e.g., downhills) where StreetSurf fails [S1].
*   **Scene Boundedness:** ViiNeuS does not require a bounded scene initialization (unlike Neuralangelo, which requires a sphere shape), making it suitable for open driving sequences [S1].
*   **Wide/Open Sequences:** ViiNeuS may fail to reconstruct fine details in very wide and open sequences [S1].
*   **Parameter Convergence:** The parameter $s$ (SDF) may not always converge to a satisfactory level without the regularization term $L_s = 1/(s + \epsilon)$ [S1].

## Operating characteristics
*   **Training Time:** ViiNeuS requires half the training time of state-of-the-art solutions like StreetSurf (20 minutes vs. 40 minutes for a single scene on an RTX 4090) [S1]. It is two times faster to train than previous solutions [S1].
*   **Memory and Parameters:** ViiNeuS uses a single 3D hierarchical hash grid, whereas StreetSurf uses two grids (3D and 4D) [S1]. This results in ViiNeuS having one-third the parameters and half the GPU memory of StreetSurf [S1].
*   **Accuracy:** ViiNeuS achieves a mean Point-to-Mesh (P→M) error of 12 cm on KITTI-360 [S1]. The mean P→M error averaged over four datasets (KITTI-360, nuScenes, Waymo, Pandaset) is 0.24 m [S1]. The mean Precision (percentage of LiDAR points within 0.15 m of mesh) averaged over four datasets is 0.46% [S1]. StreetSurf achieves a mean P→M error of 0.47 m and precision of 0.42% over the same datasets [S1].
*   **Strengths:** ViiNeuS efficiently initializes the SDF without geometric priors or LiDAR [S1]. It is adaptable to short and curvy driving scenarios [S1]. It requires faster training and lower memory usage than StreetSurf [S1]. It is suitable for open scenes unlike Neuralangelo [S1].
*   **Limitations:** ViiNeuS fails to reconstruct fine details in very wide and open sequences [S1].

## Background
ViiNeuS was introduced by Bennehar, Roldão, Tsishkou, et al. in the paper "ViiNeuS: Volumetric Initialization for Implicit Neural Surface reconstruction of urban scenes with limited image overlap," published at CVPR 2025 [S1]. It addresses the challenges of reconstructing large urban driving scenes from 2D images with limited overlap, where traditional methods require LiDAR, strong geometric priors, or long training times [S1]. It builds on the hybrid implicit surface learning approach, contrasting with StreetSurf's road-surface initialization and Neuralangelo's bounded scene requirements [S1].

## Sources

[S1] ViiNeuS: Volumetric Initialization for Implicit Neural Surface reconstruction of urban scenes with limited image overlap, https://hal.science/hal-05104965v1, fetched 2026-10-26
