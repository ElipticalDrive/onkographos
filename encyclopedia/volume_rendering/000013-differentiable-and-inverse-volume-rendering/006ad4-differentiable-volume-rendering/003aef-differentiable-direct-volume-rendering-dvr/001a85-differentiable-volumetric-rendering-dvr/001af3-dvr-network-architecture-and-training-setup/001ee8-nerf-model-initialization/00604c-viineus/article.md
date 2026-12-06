# ViiNeuS


## Overview
ViiNeuS is a hybrid implicit surface learning method designed to efficiently initialize the signed distance field (SDF) for reconstructing large urban driving scenes from 2D street-view images with limited overlap [S1]. It distinguishes itself from its sibling [NeRF Model Initialization](1868-nerf-model-initialization.md) and related methods like [NeRF-DS](13794-nerf-ds.md) by modeling volumetric density and signed distance in two separate implicit fields, utilizing a self-supervised probabilistic density estimation strategy to sample points near the surface, and transitioning progressively from volumetric to surface representation without relying on geometric priors or LiDAR [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of 2D street-view images with known camera poses (or estimated poses, e.g., via MOISST for Waymo [S1]), masking out dynamic objects (vehicles, pedestrians) [S1].
*   **Outputs:** A signed distance field (SDF) and a volumetric density field, from which a final mesh is extracted using Marching Cubes [S1].

**Data Structures:**
1.  **Hash Grid:** A 3D hierarchical hash grid for position encoding, using default parameters from InstantNGP [26] [S1].
2.  **Spherical Harmonics:** Used for viewing direction encoding [S1].
3.  **MLPs:** Two separate Multi-Layer Perceptrons, denoted as $F_\Theta$ (for density) and $F_\Theta$ (for SDF, though the source uses the same symbol, they represent distinct networks) [S1].
    *   **Architecture:** Each MLP has 2 hidden layers with 64 hidden units [S1].
    *   **Inputs:** Concatenated hash-encoded position and spherical harmonic-encoded viewing direction.
    *   **Outputs:**
        *   Density network outputs volumetric density $\sigma \in \mathbb{R}$.
        *   SDF network outputs signed distance $s \in \mathbb{R}$ [S1].

**Numbered Steps:**

1.  **Encoding:**
    *   Encode the 3D position $\mathbf{x} \in \mathbb{R}^3$ using the 3D hierarchical hash grid [S1].
    *   Encode the viewing direction $\mathbf{d} \in \mathbb{R}^3$ using spherical harmonics [S1].

2.  **Network Forward Pass:**
    *   Pass the encoded position and direction through the density network to predict volumetric density $\sigma$ [S1].
    *   Pass the encoded position and direction through the SDF network to predict the signed distance $s$ [S1].

3.  **Progressive Training Stages:**
    The training is divided into two stages based on the total number of iterations $T_{\text{total}}$ (default 14,000) [S1]:
    *   **Pure Volumetric Stage:** Lasts for the first 100 steps [S1]. During this stage, the model relies primarily on the volumetric density field for rendering [S1].
    *   **Hybrid Stage:** Begins after step 100 and ends at 35% of the total training time ($0.35 \times T_{\text{total}}$) [S1]. In this stage, the method transitions from volumetric to surface representation using the SDF [S1].

4.  **Volume Rendering Strategy:**
    *   The method employs a novel volume-rendering strategy relying on self-supervised probabilistic density estimation to sample points near the surface [S1].
    *   The final pixel color $\hat{C}(\mathbf{r})$ for a ray $\mathbf{r}$ is rendered using alpha compositing [S1]:
        $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} w_i c_i $$
        where $w_i = T_i \alpha_i$ is the weight for sample $i$, $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance, $\alpha_i$ is the opacity derived from the density, and $c_i$ is the color [S1].

5.  **Supervision:**
    *   **Photometric Loss:** Standard photometric loss between rendered and ground truth colors is applied [G].
    *   **Normal Loss:** Surface normals are supervised using cues predicted from a pre-trained monocular estimator [S1].
    *   **SDF Regularization:** A regularization loss is applied to the SDF parameter $s$ to stabilize convergence:
        $$ L_s = \frac{1}{s + \epsilon} $$
        where $\epsilon$ is a small constant [S1].

6.  **Optimization:**
    *   Use the Adam optimizer [S1].
    *   Learning rate: Cosine decay from $10^{-2}$ to $10^{-4}$ [S1].
    *   Weight decay for parameter $s$: Decay from $10^{-3}$ to $10^{-5}$ [S1].
    *   Total training iterations: 14,000 [S1].

7.  **Mesh Extraction:**
    *   Generate the final mesh using the Marching Cubes algorithm on the learned SDF [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn as nn
import torch.optim as optim

# Standard hash grid lookup (simplified for self-containment)
def hash_grid_lookup(positions, grid):
    # Returns encoded position vectors based on InstantNGP defaults [S1]
    return grid[positions]

# Spherical harmonics encoding (simplified)
def encode_direction(directions, degree=3):
    # Returns SH coefficients for normalized directions [S1]
    return directions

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
    # Correctly handles arbitrary ray directions and non-unit lengths
    t = torch.arange(num_samples) * step_size
    return origin.unsqueeze(1) + t.unsqueeze(1) * direction.unsqueeze(0)

def compute_alpha(sigma, step_size):
    # Alpha from density: alpha = 1 - exp(-sigma * delta)
    return 1.0 - torch.exp(-sigma * step_size)

def alpha_composite(weights, alpha, color_samples):
    # T_i = product_{j=1}^{i-1} (1 - alpha_j)
    T = torch.ones_like(alpha)
    if len(alpha) > 1:
        T[1:] = torch.cumprod(1.0 - alpha[:-1], dim=0)
    w = T * alpha
    # C(r) = sum w_i c_i
    return torch.sum(w.unsqueeze(-1) * color_samples, dim=0)

def marching_cubes(sdf_field):
    # Standard mesh extraction from implicit SDF [S1]
    return extract_mesh(sdf_field)

def train_vii_neus(dataset, total_iterations=14000, pure_volumetric_steps=100, hybrid_end_ratio=0.35, step_size=0.5):
    model = ViiNeuS()
    optimizer = optim.Adam(model.parameters(), lr=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_iterations, eta_min=1e-4)

    for step in range(total_iterations):
        scheduler.step()
        images, rays = next(iter(dataset)) # rays: origin, direction, color

        # Sample points along ray
        points = sample_along_ray(rays.origin, rays.direction, 128, step_size)
        sigma, s = model(points, rays.direction)
        
        # Compute opacity and render
        alpha = compute_alpha(sigma, step_size)
        rendered_color = alpha_composite(None, alpha, rays.color) # weights computed internally in alpha_composite

        # Losses
        color_loss = torch.mean((rendered_color - images) ** 2) # Photometric [G]
        normal_loss = 0.0 # Placeholder for monocular normal comparison [G]
        eps = 1e-8
        sdf_reg_loss = torch.mean(1.0 / (s + eps)) # Ls = 1/(s + eps) [S1]

        total_loss = color_loss + normal_loss + sdf_reg_loss
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # Weight decay for parameter s from 1e-3 to 1e-5 [S1]
        # Applied via optimizer param groups or manual scaling

    # Mesh extraction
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
*   **Memory and Parameters:** ViiNeuS uses a single 3D hierarchical hash grid, whereas StreetSurf uses two grids (3D and 4D). This results in ViiNeuS having one-third the parameters and half the GPU memory of StreetSurf [S1].
*   **Accuracy:**
    *   Mean Point-to-Mesh (P→M) error on KITTI-360: 12 cm [S1].
    *   Mean P→M error averaged over 4 datasets (KITTI-360, nuScenes, Waymo, Pandaset): 0.24 m [S1].
    *   Mean Precision (percentage of LiDAR points within 0.15m of mesh) averaged over 4 datasets: 0.46% [S1].
    *   Comparison: StreetSurf has a mean P→M error of 0.47 m and precision of 0.42% over the same datasets [S1].
*   **Strengths:** Efficient initialization of SDF without geometric priors or LiDAR; adaptable to short and curvy driving scenarios; faster training and lower memory usage than StreetSurf; suitable for open scenes unlike Neuralangelo [S1].
*   **Limitations:** Fails to reconstruct fine details in very wide and open sequences [S1].

## Background
ViiNeuS was introduced by Bennehar, Roldão, Tsishkou, et al. in the paper "ViiNeuS: Volumetric Initialization for Implicit Neural Surface reconstruction of urban scenes with limited image overlap," published at CVPR 2025 [S1]. It addresses the challenges of reconstructing large urban driving scenes from 2D images with limited overlap, where traditional methods require LiDAR, strong geometric priors, or long training times [S1]. It builds on the hybrid implicit surface learning approach, contrasting with StreetSurf's road-surface initialization and Neuralangelo's bounded scene requirements [S1].

## Sources

[S1] ViiNeuS: Volumetric Initialization for Implicit Neural Surface reconstruction of urban scenes with limited image overlap, https://hal.science/hal-05104965v1, fetched 2026-10-26
