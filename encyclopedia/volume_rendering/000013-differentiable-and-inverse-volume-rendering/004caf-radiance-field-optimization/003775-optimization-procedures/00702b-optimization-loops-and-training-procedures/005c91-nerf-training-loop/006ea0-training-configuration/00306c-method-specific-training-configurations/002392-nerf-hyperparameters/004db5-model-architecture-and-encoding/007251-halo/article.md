# HALO
Also called: HALO (Harnessing Low-frequency Neural Fields), Hi-NeRF, Input-space frequency regularization, LoNeRF, Low-frequency regularized NeRF

## Overview
HALO is a few-shot view synthesis method that prevents high-frequency NeRFs from overfitting by regularizing them with a low-frequency neural field [S2, unofficial]. It solves the problem of poor generalization and floating artifacts when training on sparse views by leveraging the different interpolation and extrapolation properties of low- and high-frequency representations [S2, unofficial]. Unlike semantic-supervision methods like DietNeRF, HALO requires no extra labels and maintains better lighting consistency [S2, unofficial].

## How it works
HALO trains three components in sequence: a low-frequency point-based field (Lo-NeRF), a low-frequency ray-based field (Fray), and a high-frequency point-based field (Hi-NeRF) [S2, unofficial].

**Inputs and Outputs:**
*   **Inputs:** Sparse set of $N$ input images with known camera poses. For dynamic scenes, a time coordinate $t$ is added to the input space [S2, unofficial].
*   **Outputs:** Rendered RGB images $\hat{C}(r)$ for novel views [S2, unofficial].

**Data Structures:**
1.  **Lo-NeRF ($F_{Lo}$):** A standard NeRF MLP using low-frequency positional encoding [S2, unofficial].
2.  **Fray ($F_{ray}$):** A ray-based MLP predicting depth. Input is $(o, d)$ where $o$ is the ray origin on a predefined sphere and $d$ is the unit view direction. Total 6D input, 4 degrees of freedom [S2, unofficial].
3.  **Hi-NeRF ($F_{Hi}$):** A standard NeRF MLP using high-frequency positional encoding (default $L=10$) [S2, unofficial].

**Positional Encoding:**
The positional encoding function $\gamma(p)$ maps a scalar $p$ to $2L$ dimensions:
$$ \gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p)) $$
where $L$ is the maximum frequency [S2, unofficial]. For a 3D position $\mathbf{x} = (x, y, z)$, the encoding is applied component-wise: $\gamma(\mathbf{x}) = (\gamma(x), \gamma(y), \gamma(z))$ [G].

**Rendering Formula:**
For a ray $r$, color is computed by volume rendering:
$$ \hat{C}(r) = \sum_{k=1}^K e^{-\sum_{k_0=1}^{k-1} \sigma_{k_0} \delta_{k_0}} (1 - e^{-\sigma_k \delta_k}) c_k $$
where $\sigma_k = \sigma(r(t_k))$, $c_k = c(r(t_k))$, and $\delta_k = t_{k+1} - t_k$ [S2, unofficial].

**Algorithm Steps:**

1.  **Tune Lo-NeRF Frequency:**
    *   Render $N$ pairs of images with small baseline differences [S2, unofficial].
    *   Compute the average frequency domain difference: $\sigma = \frac{1}{N} \sum \|F(I_{ia}) - F(I_{ib})\|$, where $F$ is the Fourier transform [S2, unofficial].
    *   Reduce the positional encoding frequency $L$ until $\sigma$ reaches a threshold of 25 [S2, unofficial]. This $L$ defines Lo-NeRF [S2, unofficial].
    *   Train Lo-NeRF to minimize reconstruction loss:
        $$ L_{rec} = \sum_r \|\hat{C}(r) - C_{gt}(r)\|_2^2 $$
        where $C_{gt}$ is ground truth RGB [S2, unofficial].

2.  **Train Ray-Based Field (Fray):**
    *   Freeze Lo-NeRF. Randomly initialize $F_{ray}$ [S2, unofficial].
    *   For random rays $r=(o,d)$, compute depth $D(r; F_{point})$ by sampling points along the ray and accumulating density from Lo-NeRF [S2, unofficial].
    *   Optimize $F_{ray}$ to predict this depth:
        $$ L_{ray} = \sum_{r=(o,d)} \|F_{ray}(o, d) - D(r; F_{point})\|_2^2 $$
    *   Note: Blurry edges in $F_{ray}$ are acceptable as they provide rough geometry for regularization [S2, unofficial].

3.  **Train Hi-NeRF:**
    *   Freeze Lo-NeRF and $F_{ray}$. Randomly initialize Hi-NeRF with default frequency $L=10$ [S2, unofficial].
    *   Sample points along rays according to the depth predicted by $F_{ray}$ (following the DONeRF strategy) [S2, unofficial].
    *   Optimize Hi-NeRF with the combined loss:
        $$ L = L_{rec} + \lambda L_{empty} $$
    *   $L_{rec}$ is the standard reconstruction loss [S2, unofficial].
    *   $L_{empty}$ regularizes empty space:
        $$ L_{empty} = \sum_{r: acc_{Lo}(r) < \tau} acc_{Hi}(r) $$
        where $acc(r) = \prod_{k=1}^K e^{-\sum_{k_0=1}^{k-1} \sigma_{k_0} \delta_{k_0}} (1 - e^{-\sigma_k \delta_k})$ is the accumulated occupancy, and $\tau = 0.01$ is the empty space threshold [S2, unofficial].

**Dynamic Scenes Extension:**
For dynamic scenes, add time $t$ to the input space [S2, unofficial]. When tuning frequency, render images with a fixed timestamp to isolate spatial effects [S2, unofficial]. If using an efficient baseline like TiNeuVox, skip training $F_{ray}$ and directly query the low-frequency model for regularization [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import numpy as np

class NeRFMLP(nn.Module):
    """Standard NeRF MLP predicting density and color."""
    def __init__(self, in_dim, hidden_dim=192, out_dim=4):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, out_dim) # [G] out_dim=4 for [sigma, color]
        )
    def forward(self, x):
        return self.layers(x)

class RayMLP(nn.Module):
    """Ray-based MLP predicting depth from (origin, direction)."""
    def __init__(self, in_dim=6, hidden_dim=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x):
        return self.layers(x)

def positional_encoding(p, L):
    """Maps scalar or tensor p to 2L dimensions using sine/cosine bases."""
    freq_bands = 2.0 ** torch.arange(L, device=p.device).float() * np.pi
    p_expanded = p * freq_bands.view(1, -1)
    return torch.cat([torch.sin(p_expanded), torch.cos(p_expanded)], dim=-1)

def volume_rendering(sigma, color, t_vals):
    """Standard volume rendering. Returns color and depth."""
    deltas = t_vals[..., 1:] - t_vals[..., :-1]
    deltas = torch.cat([deltas, torch.tensor([1e10], device=sigma.device)], dim=-1)
    alpha = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=-2)
    T = torch.cat([torch.ones_like(T[..., :1]), T], dim=-2)
    weights = alpha * T[..., :-1]
    rendered_color = torch.sum(weights.unsqueeze(-1) * color, dim=-2)
    rendered_depth = torch.sum(weights * t_vals, dim=-2)
    return rendered_color, rendered_depth

def compute_accumulated_occupancy(sigma, deltas):
    """Computes acc(r) exactly as defined in the source formula."""
    sigma_delta = sigma * deltas
    cum_sum = torch.cumsum(sigma_delta, dim=-2)
    cum_sum_prev = torch.cat([torch.zeros_like(cum_sum[..., :1]), cum_sum[..., :-1]], dim=-2)
    term1 = torch.exp(-cum_sum_prev)
    term2 = 1.0 - torch.exp(-sigma_delta)
    weights = term1 * term2
    return torch.prod(weights, dim=-2)

def compute_mean_depth(sigma, t_vals):
    """Computes expected depth from density samples."""
    deltas = t_vals[..., 1:] - t_vals[..., :-1]
    deltas = torch.cat([deltas, torch.tensor([1e10], device=sigma.device)], dim=-1)
    alpha = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(1.0 - alpha + 1e-10, dim=-2)
    T = torch.cat([torch.ones_like(T[..., :1]), T], dim=-2)
    weights = alpha * T[..., :-1]
    return torch.sum(weights * t_vals, dim=-2)

def compute_freq_diff(images, poses, L, num_pairs=8):
    """Renders N paired images with small baseline, computes Fourier difference."""
    diffs = []
    for _ in range(num_pairs):
        # Render pair I_ia, I_ib with small baseline
        # Compute FFT and L2 norm difference
        # diffs.append(torch.norm(torch.fft.fft2(I_ia) - torch.fft.fft2(I_ib)))
        pass
    return torch.mean(torch.tensor(diffs))

def sample_random_rays(sphere_radius=1.0, num_rays=1024):
    """Samples origins on a predefined sphere and unit view directions."""
    origins = torch.randn(num_rays, 3, device='cpu')
    origins = origins / origins.norm(dim=-1, keepdim=True) * sphere_radius
    directions = torch.randn(num_rays, 3, device='cpu')
    directions = directions / directions.norm(dim=-1, keepdim=True)
    return origins, directions

def sample_around_depth(depth_pred, t_near, t_far, num_samples=64):
    """DONeRF strategy: samples points uniformly around predicted depth."""
    spread = (t_far - t_near) / 4.0
    t_vals = torch.linspace(depth_pred - spread, depth_pred + spread, num_samples)
    return torch.clamp(t_vals, t_near, t_far)

def train_halohalo(input_images, poses, t_near=0.0, t_far=1.0, num_samples=64, threshold_sigma=25, tau=0.01, lambda_empty=1.0):
    # Stage 1: Tune Lo-NeRF Frequency & Train
    L_lo = 10
    while True:
        sigma_freq = compute_freq_diff(input_images, poses, L_lo)
        if sigma_freq < threshold_sigma:
            break
        L_lo -= 1

    lo_nerf = NeRFMLP(in_dim=3 * (2 * L_lo + 1) + 3 * (2 * 4 + 1)) # [G] standard canonical input dim
    # Train lo_nerf to minimize L_rec = sum ||C_hat - C_gt||^2
    # (Standard optimizer loop omitted; initialize optimizer and iterate [G])

    # Stage 2: Train Ray-Based Field (Fray)
    lo_nerf.eval()
    fray = RayMLP()
    for step in range(10000): # [G] typical iteration count
        rays_o, rays_d = sample_random_rays()
        t_vals = torch.linspace(t_near, t_far, num_samples)
        pts = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.unsqueeze(0)
        sigma_lo = lo_nerf(positional_encoding(pts, L_lo))[:, 0] # Extract density
        depth_gt = compute_mean_depth(sigma_lo, t_vals)
        depth_pred = fray(torch.cat([rays_o, rays_d], dim=-1))
        loss_ray = torch.mean((depth_pred - depth_gt)**2)
        # Optimize fray (backward + step [G])

    # Stage 3: Train Hi-NeRF
    lo_nerf.eval()
    fray.eval()
    hi_nerf = NeRFMLP(in_dim=3 * (2 * 10 + 1) + 3 * (2 * 4 + 1)) # Default L=10
    for step in range(100000): # [G] typical iteration count
        rays_o, rays_d = sample_random_rays() # [G] sample training rays from poses
        depth_pred = fray(torch.cat([rays_o, rays_d], dim=-1))
        t_vals = sample_around_depth(depth_pred, t_near, t_far)
        pts = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.unsqueeze(0)

        out_hi = hi_nerf(torch.cat([positional_encoding(pts, 10), positional_encoding(rays_d, 4)], dim=-1))
        sigma_hi = out_hi[:, 0]
        color_hi = out_hi[:, 1:]
        rendered_color, _ = volume_rendering(sigma_hi, color_hi, t_vals)
        loss_rec = torch.mean((rendered_color - gt_color)**2)

        # Empty space loss
        t_vals_acc = torch.linspace(t_near, t_far, num_samples)
        pts_acc = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals_acc.unsqueeze(0)
        sigma_lo_acc = lo_nerf(positional_encoding(pts_acc, L_lo))[:, 0]
        sigma_hi_acc = hi_nerf(torch.cat([positional_encoding(pts_acc, 10), positional_encoding(rays_d, 4)], dim=-1))[:, 0]
        deltas_acc = t_vals_acc[1:] - t_vals_acc[:-1]
        deltas_acc = torch.cat([deltas_acc, torch.tensor([1e10], device=sigma_lo_acc.device)], dim=-1)

        acc_lo = compute_accumulated_occupancy(sigma_lo_acc, deltas_acc)
        acc_hi = compute_accumulated_occupancy(sigma_hi_acc, deltas_acc)

        mask = acc_lo < tau
        loss_empty = torch.mean(acc_hi[mask])
        loss = loss_rec + lambda_empty * loss_empty
        # Optimize hi_nerf (backward + step [G])
```

## Operating characteristics
*   **Time Complexity:** Training is sequential (Lo-NeRF -> Fray -> Hi-NeRF) [S2, unofficial]. On dynamic scenes, HALO takes 0.67 GPU/h compared to 0.17 GPU/h for TiNeuVox-S, due to the multi-stage training [S2, unofficial].
*   **Memory Complexity:** Requires storing three networks (Lo-NeRF, Fray, Hi-NeRF) simultaneously during the final training stage [S2, unofficial].
*   **Performance:** On few-shot static scenes (8 views), HALO achieves PSNR 23.269, SSIM 0.863, LPIPS 0.152 on Realistic Synthetic scenes, comparable to DietNeRF but with better lighting consistency [S2, unofficial]. On dynamic scenes, HALO achieves PSNR 25.687, SSIM 0.914, LPIPS 0.116, outperforming RegNeRF and DietNeRF [S2, unofficial].
*   **Strengths:** No extra semantic supervision required; handles few-shot settings effectively; reduces floating outliers; works on static and dynamic scenes [S2, unofficial].
*   **Limitations:** Higher training time than single-stage methods; relies on the quality of the low-frequency regularization; blurry ray-based predictions may limit geometric precision in Fray [S2, unofficial].
*   **When to use:** Few-shot view synthesis where semantic priors are unavailable or undesirable; dynamic scenes with sparse temporal observations [S2, unofficial].
*   **When not to use:** When training time is strictly constrained and few-shot performance is not critical [S2, unofficial].

## Background
HALO was introduced in the paper "Harnessing Low-Frequency Neural Fields for Few-Shot View Synthesis" (2023) [S2, unofficial]. It addresses the overfitting issue in NeRFs trained on sparse views by using low-frequency fields as regularizers. The method was evaluated on Realistic Synthetic, Stanford Light Field Archive, LLFF, and D-NeRF dynamic scenes [S2, unofficial]. A separate work "HALO" [S1] refers to an implicit hand model based on occupancy fields, which is a different method sharing the acronym.

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
[S2] Harnessing Low-Frequency Neural Fields for Few-Shot View Synthesis, https://doi.org/10.48550/arxiv.2303.08370, fetched 2026-10-29 (unofficial)
