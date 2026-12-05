# IDR (Implicit Differentiable Renderer)
Also called: Implicit Differentiable Renderer

## Overview
IDR is a method for reconstructing 3D geometry and appearance from multi-view images by learning a neural Signed Distance Function (SDF) and a view-dependent neural renderer [S3]. It distinguishes itself from pure volume-based approaches by explicitly modeling the surface light field using surface normals, which allows for more effective disentanglement of geometry and appearance [S1, unofficial]. Unlike methods that assume fixed camera poses, IDR can jointly optimize camera parameters to recover from small miscalibration errors [S1, unofficial][S3].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of $M$ images $\{I_m\}_{m=1}^M$ with associated camera poses $\{P_m\}_{m=1}^M$, which may be known or optimized [S3].
*   **Outputs:** A trained neural SDF network $f_{\theta}(\mathbf{x})$, a neural appearance network $g_{\phi}(\mathbf{x}, \mathbf{v}, \mathbf{n})$, and optimized camera parameters $\{P_m\}$ [S3].

**Data Structures**
1.  **SDF Network ($f_{\theta}$):** An MLP mapping 3D coordinates $\mathbf{x} \in \mathbb{R}^3$ to a scalar SDF value $s \in \mathbb{R}$ [S3].
2.  **Appearance Network ($g_{\phi}$):** An MLP taking 3D position $\mathbf{x}$, viewing direction $\mathbf{v}$, and implicit surface normal $\mathbf{n}$ as inputs to predict view-dependent output color $\mathbf{c} \in \mathbb{R}^3$ [S1, unofficial].
3.  **Camera Poses:** Learnable $4 \times 4$ transformation matrices [S3].

**SDF to Density Mapping**
Following the parent article's principles, the SDF $s(\mathbf{x})$ is mapped to volume density $\sigma(\mathbf{x})$ to enable volume rendering [G]. The mapping uses a softplus or exponential form controlled by a temperature parameter $\beta$:
$$ \sigma(\mathbf{x}) = \text{softplus}(-s(\mathbf{x}) / \beta) $$
where $\beta$ controls the sharpness of the surface transition [G].

**Rendering**
For each pixel, a ray $\mathbf{r}$ is cast from the camera pose [G]. Points $\mathbf{x}_i$ are sampled along the ray [G].
1.  **SDF Evaluation:** Compute $s_i = f_{\theta}(\mathbf{x}_i)$ [G].
2.  **Density:** Compute $\sigma_i = \sigma(\mathbf{x}_i)$ [G].
3.  **Normal:** Compute the surface normal $\mathbf{n}_i = \nabla f_{\theta}(\mathbf{x}_i)$ via automatic differentiation [G].
4.  **Color:** Compute view-dependent color $\mathbf{c}_i = g_{\phi}(\mathbf{x}_i, \mathbf{v}, \mathbf{n}_i)$ [G].
5.  **Composite:** Apply standard volume rendering to compute the pixel color $\hat{C}(\mathbf{r})$:
    $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i \alpha_i \mathbf{c}_i $$
    where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ and $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [G].

**Optimization**
The model is trained by minimizing a photometric loss between rendered images $\hat{C}$ and ground truth images $C$ [G]. Camera poses are updated jointly with network weights to recover from small miscalibration errors [S1, unofficial][S3].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, x):
        return self.layers(x)

def cast_rays(pose, img_shape):
    H, W = img_shape
    u, v = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy')
    dirs = torch.stack([u, v, torch.ones_like(u)], dim=-1).float()
    dirs = dirs / torch.norm(dirs, dim=-1, keepdim=True)
    dirs = (dirs @ pose[:3,:3].T)
    origin = pose[:3,3].expand(H, W, 3)
    return origin, dirs

def sample_along_rays(origin, dirs, num_samples):
    t = torch.linspace(0.0, 5.0, num_samples)
    points = origin.unsqueeze(1) + t.unsqueeze(0).unsqueeze(0) * dirs.unsqueeze(1)
    points.requires_grad_(True)
    return points

def compute_deltas(origin, dirs, points):
    diffs = points[:, 1:] - points[:, :-1]
    deltas = torch.norm(diffs, dim=3)
    return torch.cat([deltas, deltas[:, :, -1:]], dim=2)

def train_idr(images, initial_poses, num_epochs, num_samples, beta, lr, lr_pose):
    sdf_net = MLP(3, 1)
    color_net = MLP(9, 3) # x(3) + v(3) + n(3)
    poses = [p.clone().requires_grad_(True) for p in initial_poses]
    sdf_opt = torch.optim.Adam(sdf_net.parameters(), lr=lr)
    color_opt = torch.optim.Adam(color_net.parameters(), lr=lr)
    pose_opt = torch.optim.Adam(poses, lr=lr_pose)

    for epoch in range(num_epochs):
        for m, (image, pose) in enumerate(zip(images, poses)):
            origin, dirs = cast_rays(pose, image.shape)
            points = sample_along_rays(origin, dirs, num_samples)
            view_dirs = dirs.unsqueeze(1).expand_as(points)

            s_vals = sdf_net(points).squeeze(-1)
            sigma_vals = F.softplus(-s_vals / beta)

            # Compute normals via automatic differentiation
            normals = torch.autograd.grad(s_vals.sum(), points, create_graph=False)[0]
            normals = F.normalize(normals, dim=3)

            colors = color_net(torch.cat([points, view_dirs, normals], dim=3))

            deltas = compute_deltas(origin, dirs, points)
            alphas = 1.0 - torch.exp(-sigma_vals * deltas)
            transmittance = torch.cumprod(1.0 - alphas, dim=2)
            transmittance = torch.cat([torch.ones_like(transmittance[:, :, :1]), transmittance[:, :, :-1]], dim=2)
            rendered = torch.sum(transmittance.unsqueeze(3) * alphas.unsqueeze(3) * colors, dim=2)

            loss = F.mse_loss(rendered, image)
            loss.backward()
            sdf_opt.step()
            color_opt.step()
            sdf_opt.zero_grad()
            color_opt.zero_grad()

            # The exact pose optimization loss formulation is not specified in the sources
            # pose_opt.step()
```

**Subtopics**
*   **Joint Pose Optimization:** IDR extends standard reconstruction by treating camera extrinsics as learnable parameters, recovering from initial calibration errors [S1, unofficial][S3].
*   **Normal-Guided Appearance:** By feeding the computed surface normal into the color network, IDR disentangles shading effects from albedo more effectively than position-only color networks [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.

## Background
IDR was introduced by Lior Yariv et al. in 2020 [S2, unofficial]. It was one of the first geometric Implicit Neural Representations (INR) approaches to learn a neural SDF directly from images, preceding the widespread adoption of NeRF-style volume rendering for surface reconstruction [S3]. It builds upon the concept of implicit surfaces but integrates a sophisticated surface light field representation [S2, unofficial]. The method demonstrated that joint optimization of geometry, appearance, and camera pose could significantly improve reconstruction quality in the presence of calibration errors [S1, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S3] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
