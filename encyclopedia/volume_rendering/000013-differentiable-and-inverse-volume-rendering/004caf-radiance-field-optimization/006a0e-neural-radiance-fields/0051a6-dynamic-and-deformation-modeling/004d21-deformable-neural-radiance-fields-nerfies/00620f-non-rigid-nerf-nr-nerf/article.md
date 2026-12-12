# Non-rigid NeRF (NR-NeRF)

Also called: NR-NeRF

## Overview
Non-rigid NeRF (NR-NeRF) is a method for modeling time-varying scene appearance by decomposing a dynamic scene into a static canonical volume and a learned deformation field [S1, S2, unofficial]. It implements scene deformation as a per-frame ray bending operator, enabling novel view synthesis from monocular input sequences without requiring additional supervisory cues such as depth maps or scene flows [S1, unofficial]. It distinguishes itself from sibling methods by explicitly modeling a per-scene rigidity flag to constrain rigid regions, thereby preventing unwanted deformation in static parts of the scene [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of images $I_t$ captured at times $t$, along with their corresponding camera poses $P_t$ [S1, unofficial].
*   **Outputs:** A rendered image for a target time $t$ and camera pose $P_{\text{target}}$ [S1, unofficial].

**Data Structures:**
1.  **Canonical Neural Radiance Field ($\mathcal{N}_{c}$):** An MLP that maps a 3D position $\mathbf{x} \in \mathbb{R}^3$ to volume density $\sigma \in \mathbb{R}$ and color $\mathbf{c} \in \mathbb{R}^3$ [S1, S2, unofficial].
2.  **Ray Bending Network ($\mathcal{N}_{d}$):** An MLP that maps a canonical position $\mathbf{x}$ and a time embedding $t$ to a displacement vector $\Delta \mathbf{x} \in \mathbb{R}^3$ [S1, S2, unofficial].
3.  **Rigidity Network ($\mathcal{N}_{r}$):** An MLP that maps a canonical position $\mathbf{x}$ to a rigidity score $r \in [0, 1]$ [S2, unofficial].

**Numbered Steps:**
1.  **Ray Sampling:** For a target camera pose and time $t$, sample points $\mathbf{x}'_i$ along the observed ray $\mathbf{o} + t_i \mathbf{d}$ in observation space [S2, unofficial].
2.  **Ray Bending (Canonical Mapping):** Bend each observed point $\mathbf{x}'_i$ to the canonical space using the deformation field. The deformation maps canonical to observed coordinates, so the canonical coordinate is approximated by inverting the displacement: $\mathbf{x}_i \approx \mathbf{x}'_i - \Delta \mathbf{x}(\mathbf{x}'_i, t)$ [S1, S2, unofficial].
3.  **Rigidity Masking:** Compute the rigidity score $r_i = \mathcal{N}_{r}(\mathbf{x}_i)$ for each canonical point [S2, unofficial]. The effective displacement is modulated by the rigidity score to apply transformations only to non-rigid parts: $\Delta \mathbf{x}^{\text{eff}}_i = (1 - r_i) \cdot \Delta \mathbf{x}(\mathbf{x}_i, t)$ [S2, unofficial].
4.  **Regularization:** Regularize the observed deformations by applying a divergence operator to the effective displacement field, imposing a volume-preserving constraint that stabilizes occluded areas with respect to monocular input views [S1, unofficial]. The divergence regularization term is $\mathcal{L}_{\text{div}} = \sum_i \left( \nabla \cdot \Delta \mathbf{x}^{\text{eff}}_i \right)^2$ [S1, unofficial].
5.  **Rendering:** Query the canonical radiance field $\mathcal{N}_{c}$ at the canonical positions $\mathbf{x}_i$ to obtain density $\sigma_i$ and color $\mathbf{c}_i$ [S1, S2, unofficial]. Perform standard volume rendering integration along the ray using alpha compositing [G].
6.  **Joint Training:** Jointly train the rigidity network, ray bending network, and canonical neural radiance field by minimizing the color reconstruction loss and the divergence regularization loss [S1, S2, unofficial].

**Parameters:**
*   Divergence regularization weight $\lambda_{\text{div}}$ (typical value not given in the sources) [G].
*   Number of samples per ray and step size (typical values not given in the sources) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CanonicalNeRF(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 4) # sigma, r, g, b
        )
    def forward(self, x):
        out = self.mlp(x)
        return torch.relu(out[..., :1]), torch.sigmoid(out[..., 1:])

class RayBendingNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3 + 1, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 3)
        )
    def forward(self, x, t):
        return self.mlp(torch.cat([x, t], dim=-1))

class RigidityNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )
    def forward(self, x):
        return torch.sigmoid(self.mlp(x))

def compute_divergence(delta_x, x, eps=1e-5):
    """Compute divergence of the deformation field delta_x w.r.t. x."""
    div = torch.zeros_like(delta_x[..., 0])
    for i in range(3):
        d_dx = torch.autograd.grad(
            delta_x[:, i].sum(), x, create_graph=True, retain_graph=True
        )[0]
        div += d_dx[:, i]
    return div

def render_ray(ray_origin, ray_direction, t, canonical_nerf, bending_net, rigidity_net, num_samples, step_size):
    # 1. Sample points along the observed ray
    t_vals = torch.arange(num_samples, device=ray_origin.device).float() * step_size
    x_obs = ray_origin.unsqueeze(0) + ray_direction.unsqueeze(0) * t_vals.unsqueeze(-1)

    # 2. Bend to canonical space (approximate inversion)
    delta_x = bending_net(x_obs, t)
    x_c = x_obs - delta_x

    # 3. Rigidity masking
    r = rigidity_net(x_c)
    delta_x_eff = (1.0 - r) * delta_x

    # 4. Query canonical radiance field
    sigma_raw, color = canonical_nerf(x_c)
    alpha = 1.0 - torch.exp(-sigma_raw * step_size)

    # 5. Volume rendering (alpha compositing)
    T = torch.ones_like(alpha[..., 0])
    accumulated_color = torch.zeros_like(color)
    for i in range(num_samples):
        weight = alpha[i] * T[i]
        accumulated_color += weight * color[i]
        T[i + 1] = T[i] * (1.0 - alpha[i])

    return accumulated_color, sigma_raw, delta_x_eff, x_c

def train_step(batch, canonical_nerf, bending_net, rigidity_net, optimizer, lambda_div):
    optimizer.zero_grad()
    rendered_colors, sigmas, delta_x_eff, x_c = [], [], [], []
    for ray in batch.rays:
        c, s, d, x = render_ray(ray.origin, ray.direction, batch.time, canonical_nerf, bending_net, rigidity_net, batch.num_samples, batch.step_size)
        rendered_colors.append(c)
        sigmas.append(s)
        delta_x_eff.append(d)
        x_c.append(x)

    rendered_colors = torch.stack(rendered_colors)
    loss_color = F.mse_loss(rendered_colors, batch.gt_colors)

    # Compute divergence regularization over sampled points
    delta_x_eff_stack = torch.stack(delta_x_eff)
    x_c_stack = torch.stack(x_c)
    div = compute_divergence(delta_x_eff_stack, x_c_stack)
    loss_div = torch.mean(div ** 2)

    total_loss = loss_color + lambda_div * loss_div
    total_loss.backward()
    optimizer.step()
    return total_loss.item()
```

**Edge Cases and Pitfalls:**
*   **Occluded Areas:** Monocular input views create ambiguities in occluded regions, which the divergence regularization stabilizes [S1, unofficial].
*   **Rigid vs. Non-Rigid Boundaries:** Incorrect rigidity scores cause artifacts at boundaries between rigid and non-rigid regions, requiring careful joint training [S2, unofficial].
*   **Deformation Scale:** The method is designed for small non-rigid deformations and motions; large topological changes may require alternative approaches [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training is iterative and requires joint optimization of three networks, scaling linearly with the number of rays and samples per ray [G].
*   **Memory Complexity:** Stores the parameters of three MLPs (Canonical NeRF, Ray Bending Network, Rigidity Network) without explicit voxel grids [S2, unofficial].
*   **Strengths:** Does not require additional supervisory cues like depth maps or scene flows [S1, unofficial]. Handles rigid and non-rigid regions separately to improve stability [S2, unofficial]. Allows simple edits of the learned deformation field, such as motion exaggeration or removal of dynamic content [S1, unofficial].
*   **Limitations:** Limited to small non-rigid deformations [S1, unofficial]. Controllability is severely limited compared to methods with explicit latent codes for motion [S1, unofficial]. Performance on scenes with significant topological changes is not guaranteed [S2, unofficial].

## Background
Non-rigid NeRF (NR-NeRF) was introduced by Thies et al. [TTG* 21] to address the limitations of static NeRF in dynamic environments without relying on external supervision [S1, unofficial]. It builds on the original Neural Radiance Fields framework by incorporating a deformation field to handle dynamic scenes [S2, unofficial]. The method shares similarities with Nerfies in its use of regularization to penalize deviations from piece-wise rigid deformations, but introduces the rigidity network as a novel component to explicitly constrain rigid regions [S1, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
