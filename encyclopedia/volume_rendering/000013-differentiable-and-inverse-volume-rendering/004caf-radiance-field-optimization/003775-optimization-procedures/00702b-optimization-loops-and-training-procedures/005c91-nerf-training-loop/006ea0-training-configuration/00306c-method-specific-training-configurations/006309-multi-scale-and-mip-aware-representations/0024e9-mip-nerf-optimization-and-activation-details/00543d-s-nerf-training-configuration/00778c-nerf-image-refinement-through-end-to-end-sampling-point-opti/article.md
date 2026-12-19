# NeRF Image Refinement through End-to-End Sampling Point Optimization

Also called: End-to-End Sampling Point Optimization, MLP-Mixer based Sampling Optimization, Neural Radiance Field Image Refinement through End-to-End Sampling Point Optimization

## Overview
This method optimizes the positions of sampling points along camera rays to reduce rendering artifacts and produce more detailed images in Neural Radiance Fields (NeRF) [S1]. Unlike canonical NeRF, which places sampling points at fixed regular intervals regardless of scene content, this approach dynamically concentrates sampling points in critical areas, particularly around object surfaces, by using an MLP-Mixer-based architecture for end-to-end optimization [S1].

## How it works
The method employs a cascaded design consisting of a sampling module $G$ and a NeRF module, trained simultaneously in an end-to-end manner [S1].

**Inputs and Outputs**
*   **Inputs to Sampling Module $G$**: Camera center $o$ and direction vectors $d_j$ for $N_r$ rays, where $j \in \{1, \dots, N_r\}$ [S1].
*   **Outputs of Sampling Module $G$**: Distances $t_{j,i}$ from the origin to the sampling points $i$ on rays $j$, where $i \in \{1, \dots, N_s\}$ [S1].
*   **Inputs to NeRF Module**: 3D sampling points $x_{j,i}$ and direction vectors $d_j$ [S1].
*   **Outputs of NeRF Module**: Color and density estimates at $x_{j,i}$, used for volume rendering to determine pixel colors [S1].

**Data Structures and Parameters**
*   $N_r$: Number of rays. Set to 1,008 in experiments, chosen randomly from a total of $1,008 \times 756$ rays [S1].
*   $N_s$: Number of sampling points per ray. Set to 128 [S1].
*   Sampling Module $G$: Consists of 3 layers of sampling blocks [S1].
*   Ray-wise MLP $G^{(ray)}$: Hidden layer size of 1,024 units [S1].
*   Scene-wise MLP $G^{(scene)}$: Hidden layer size of 4,032 units [S1].
*   Output Activation of $G$: Sigmoid function [S1].

**Algorithm**
The sampling module $G$ processes ray information through multiple layers of sampling blocks [S1]. Each block contains two integrated streams: a ray-wise MLP $G^{(ray)}$ and a scene-wise MLP $G^{(scene)}$ [S1].

1.  **Ray-wise Processing**: The ray-wise MLP $G^{(ray)}$ processes features inherent to individual rays using MLP1, which comprises two fully connected layers with GELU activation on the first layer's output [S1].
2.  **Scene-wise Processing**: The scene-wise MLP $G^{(scene)}$ computes features based on relationships among all rays within the scene using MLP2, which mirrors the structure of MLP1 [S1].
3.  **Feature Fusion**: The outputs of $G^{(ray)}$ and $G^{(scene)}$ are concatenated and refined by a linear layer to reduce them to the same dimension as the input [S1].
4.  **Distance Output**: The sampling module yields the distances $\{t_{j,i}\}$ for all sampling points on all rays, passing them through a Sigmoid function [S1].
5.  **Point Conversion**: The distances $t_{j,i}$ are converted into 3D points $x_{j,i}$ using the formula $x_{j,i} = o + t_{j,i} \cdot d_j$ [S1].
6.  **NeRF Rendering**: The NeRF module takes $x_{j,i}$ and $d_j$ as input to estimate color and density, which are then used for volume rendering to determine pixel colors [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class SamplingBlock(nn.Module):
    def __init__(self, dim, hidden_ray, hidden_scene):
        super().__init__()
        # MLP1: Ray-wise (two FC layers, GELU on first output)
        self.mlp1 = nn.Sequential(
            nn.Linear(dim, hidden_ray),
            nn.GELU(),
            nn.Linear(hidden_ray, dim)
        )
        # MLP2: Scene-wise (mirrors MLP1)
        self.mlp2 = nn.Sequential(
            nn.Linear(dim, hidden_scene),
            nn.GELU(),
            nn.Linear(hidden_scene, dim)
        )
        # Refine: Concatenate and project back to input dimension
        self.refine = nn.Linear(dim * 2, dim)

    def forward(self, x):
        # x shape: (N_r, N_s, dim)
        ray_feat = self.mlp1(x)
        scene_feat = self.mlp2(x)
        combined = torch.cat((ray_feat, scene_feat), dim=-1)
        return self.refine(combined)

class SamplingModule(nn.Module):
    def __init__(self, dim, hidden_ray, hidden_scene, num_layers):
        super().__init__()
        self.blocks = nn.ModuleList([
            SamplingBlock(dim, hidden_ray, hidden_scene)
            for _ in range(num_layers)
        ])
        # Final projection to 1 distance per point, followed by Sigmoid
        self.output_proj = nn.Linear(dim, 1)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return torch.sigmoid(self.output_proj(x))

class NeRFImageRefinement:
    def __init__(self, nerf_module, sampling_module):
        self.nerf = nerf_module
        self.sampler = sampling_module

    def render(self, camera_center, ray_directions, num_rays, num_samples):
        # camera_center: (3,)
        # ray_directions: (num_rays, 3)
        # Initialize N_s slots per ray with ray features [G]
        o_expanded = camera_center.unsqueeze(0).expand(num_rays, -1)
        ray_input = torch.cat((o_expanded, ray_directions), dim=-1) # (N_r, 6)
        # Expand to N_s points per ray
        x = ray_input.unsqueeze(1).expand(-1, num_samples, -1) # (N_r, N_s, 6)

        # Sampling module outputs distances t_{j,i}
        distances = self.sampler(x).squeeze(-1) # (N_r, N_s)

        # Convert to 3D points: x_{j,i} = o + t_{j,i} * d_j
        o_3d = camera_center.unsqueeze(0).unsqueeze(1) # (1, 1, 3)
        d_3d = ray_directions.unsqueeze(1) # (N_r, 1, 3)
        points_3d = o_3d + distances.unsqueeze(-1) * d_3d # (N_r, N_s, 3)

        # NeRF module estimates color and density
        d_repeated = d_3d.expand(-1, num_samples, -1)
        nerf_out = self.nerf(points_3d, d_repeated) # (N_r, N_s, 4)
        color = nerf_out[..., :3]
        density = nerf_out[..., 3]

        # Volume rendering (standard NeRF methodology [G])
        # Compute deltas from sorted distances
        t_sorted, _ = torch.sort(distances, dim=-1)
        deltas = torch.diff(t_sorted, dim=-1, prepend=torch.zeros_like(t_sorted[:, :1]))
        # Alpha and transmittance
        alpha = 1.0 - torch.exp(-density * deltas)
        transmittance = torch.cat([torch.ones_like(alpha[:, :1]),
                                   torch.cumprod(1.0 - alpha[:, :-1], dim=-1)], dim=-1)
        weights = alpha * transmittance
        pixel_colors = torch.sum(weights.unsqueeze(-1) * color, dim=-1)
        return pixel_colors
```

**Edge Cases and Pitfalls**
*   **Precision**: The Sigmoid output activation constrains distances to $[0, 1]$, requiring scene depth normalization to fit this range [S1].
*   **Boundaries**: Concentrating points on surfaces requires careful optimization to resolve thin objects without aliasing [S1].
*   **Degenerate Input**: The scene-wise MLP computes features based on relationships among all rays; insufficient rays may limit inter-ray context [S1].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1].
*   **Memory Complexity**: Not given in the sources [S1].
*   **Measured Performance**: On real image datasets, the method achieved higher PSNR, SSIM, and LPIPS scores compared to canonical NeRF [S1].
    *   PSNR: Improved from 19.98 to 27.44 (Scene 1), 26.95 to 27.08 (Scene 2), etc.
    *   SSIM: Improved from 0.938 to 0.943 (Scene 1), 0.693 to 0.707 (Scene 2), etc.
    *   LPIPS: Improved from 0.124 to 0.111 (Scene 1), 0.293 to 0.278 (Scene 2), etc. [S1].
*   **Strengths**: Reduces artifacts near thin or light objects by concentrating sampling points in critical areas [S1].
*   **Limitations**: Requires end-to-end training of the sampling module alongside NeRF, increasing training complexity [S1].
*   **When to use**: When high-quality novel view synthesis is required, particularly for scenes with thin structures where canonical NeRF artifacts are prominent [S1].

## Background
*   **Origin**: Proposed by Ohta and Ono in a paper titled "Neural Radiance Field Image Refinement through End‐to‐End Sampling Point Optimization" [S1].
*   **History**: The method addresses the limitation of canonical NeRF, which uses fixed regular intervals for sampling points, leading to artifacts [S1]. It leverages an MLP-Mixer architecture, inspired by the MLP-Mixer model [2], to dynamically configure sampling points [S1].
*   **Usage**: Used for novel view synthesis in Neural Radiance Fields [S1].

## Sources
[S1] Neural Radiance Field Image Refinement through End‐to‐End Sampling Point Optimization, https://doi.org/10.1002/tee.24222, fetched 2026-10-26
