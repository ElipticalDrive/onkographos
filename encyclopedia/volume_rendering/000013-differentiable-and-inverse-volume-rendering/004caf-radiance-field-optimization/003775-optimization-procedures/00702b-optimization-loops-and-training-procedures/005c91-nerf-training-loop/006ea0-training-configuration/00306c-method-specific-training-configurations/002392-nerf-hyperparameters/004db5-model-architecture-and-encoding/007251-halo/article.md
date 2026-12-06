# HALO
Also called: HALO (Harnessing Low-frequency Neural Fields), Hi-NeRF, Input-space frequency regularization, LoNeRF, Low-frequency regularized NeRF

## Overview
HALO is a training configuration for Neural Radiance Fields (NeRF) that prevents overfitting in few-shot view synthesis by regularizing a high-frequency NeRF (Hi-NeRF) using a low-frequency NeRF (Lo-NeRF) [S2, unofficial]. It solves the problem of high-frequency positional encoding leading to poor interpolation and overfitting when training data is sparse [S2, unofficial]. Unlike sibling methods such as [DietNeRF](18409-training-configuration-and-optimization.md) which require semantic supervision (e.g., CLIP), HALO relies solely on input-space frequency regularization, maintaining lighting consistency and avoiding extra priors [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Sparse set of input images (e.g., 8 views), camera poses, intrinsic parameters [S2, unofficial].
*   **Outputs:** Rendered RGB images for novel viewpoints [S2, unofficial].

**Data Structures:**
1.  **Lo-NeRF:** A standard NeRF MLP trained with low-frequency positional encoding [S2, unofficial].
2.  **Fray (Ray-based field):** A lightweight MLP mapping ray origins $o$ and directions $d$ to depth values, with 6D input but 4 degrees of freedom [S2, unofficial].
3.  **Hi-NeRF:** A standard NeRF MLP trained with high-frequency positional encoding (default $L=10$) [S2, unofficial].

**Positional Encoding:**
The positional encoding function $\gamma(p)$ for a scalar $p$ is:
$$ \gamma(p) = (\sin(2^0 \pi p), \cos(2^0 \pi p), \dots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p)) $$
where $L$ is a frequency hyperparameter [S2, unofficial].

**Algorithm Steps:**

1.  **Frequency Tuning for Lo-NeRF:**
    *   Render $N$ pairs of images $(I_{ia}, I_{ib})$ with small baseline differences using a random initial NeRF [S2, unofficial].
    *   Compute the frequency domain difference $\sigma$:
        $$ \sigma = \frac{1}{N} \sum_{i=1}^N \| F(I_{ia}) - F(I_{ib}) \| $$
        where $F(\cdot)$ is the Fourier transform [S2, unofficial].
    *   Reduce the frequency parameter $L$ iteratively until $\sigma$ reaches a threshold of 25 [S2, unofficial].
    *   Train Lo-NeRF using this tuned low frequency $L_{Lo}$ with standard reconstruction loss [S2, unofficial].

2.  **Ray-based Field Training (Fray):**
    *   Freeze Lo-NeRF [S2, unofficial].
    *   Randomly initialize Fray [S2, unofficial].
    *   Sample random rays $r=(o,d)$ where $o$ is on a predefined sphere and $d$ is a unit vector [S2, unofficial].
    *   Compute ground-truth depth $D(r; F_{point})$ for these rays by sampling points along the ray and accumulating density from the frozen Lo-NeRF [S2, unofficial].
    *   Optimize Fray to predict this depth using the loss:
        $$ L_{ray} = \sum_{r=(o,d)} \| F_{ray}(o, d) - D(r; F_{point}) \|_2^2 $$
    *   Blurry edges in Fray are acceptable as it only provides rough geometry for regularization [S2, unofficial].

3.  **Hi-NeRF Training:**
    *   Freeze Lo-NeRF and Fray [S2, unofficial].
    *   Randomly initialize Hi-NeRF with default high frequency $L_{Hi}=10$ [S2, unofficial].
    *   Sample points along rays according to the depth predicted by Fray (following the DONeRF strategy) [S2, unofficial].
    *   Optimize Hi-NeRF using the combined loss:
        $$ L = L_{rec} + \lambda L_{empty} $$
    *   $L_{rec}$ is the standard reconstruction loss:
        $$ L_{rec} = \sum_{r} \| \hat{C}(r) - C_{gt}(r) \|_2^2 $$
    *   $L_{empty}$ is the empty space loss, applied to rays where Lo-NeRF indicates empty space (accumulated occupancy $acc_{Lo}(r) < \tau$):
        $$ L_{empty} = \sum_{r: acc_{Lo}(r)<\tau} acc_{Hi}(r) $$
    *   Here, $\tau = 0.01$ is the empty space threshold [S2, unofficial].
    *   The accumulated occupancy for a ray $r$ is defined as:
        $$ acc(r) = \prod_{k=1}^K e^{-\sum_{k_0=1}^{k-1} \sigma_{k_0} \delta_{k_0}} (1 - e^{-\sigma_k \delta_k}) $$
        where $\sigma_k$ is density, $\delta_k$ is sample distance, and $K$ is the number of samples [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.L = L
        self.freq_bands = 2.0 ** torch.arange(L) * torch.pi
    def forward(self, p):
        # p: (..., 1)
        return torch.cat([torch.sin(p * self.freq_bands), torch.cos(p * self.freq_bands)], dim=-1)

class NeRFMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=192):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(in_dim, hidden_dim)] + [nn.Linear(hidden_dim, hidden_dim) for _ in range(3)] + [nn.Linear(hidden_dim, 4)])
    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x

class RayBasedFieldMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 128), nn.ReLU(), nn.Linear(128, 1))
    def forward(self, o, d):
        return self.net(torch.cat([o, d], dim=-1))

def volume_render(sigma, color, t_samples):
    deltas = t_samples[:, 1:] - t_samples[:, :-1]
    deltas = torch.cat([deltas, torch.full_like(deltas[:, :1], 1e10)], dim=-1)
    alpha = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(torch.exp(-sigma * deltas), dim=1)
    T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=1)
    weights = T * alpha
    rendered_color = torch.sum(weights.unsqueeze(-1) * color, dim=1)
    return rendered_color, weights

def compute_accumulated_occupancy(sigma, deltas):
    T = torch.cumprod(torch.exp(-sigma * deltas), dim=0)
    alpha = 1.0 - torch.exp(-sigma * deltas)
    term = T * alpha
    return torch.prod(term)

def compute_depth_from_nerf(nerf_model, pe, ray_origins, ray_directions, num_samples):
    t_vals = torch.linspace(0., 1., num_samples, device=ray_origins.device)
    points = ray_origins.unsqueeze(1) + ray_directions.unsqueeze(1) * t_vals.unsqueeze(2)
    x_enc = pe(points)
    sigma = nerf_model(x_enc)[:, :, 0]
    deltas = t_vals[1:] - t_vals[:-1]
    deltas = torch.cat([deltas, torch.tensor([1e10], device=t_vals.device)])
    alpha = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(torch.exp(-sigma * deltas), dim=1)
    T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=1)
    weights = T * alpha
    return torch.sum(weights * t_vals, dim=1)

def halot_training_loop(dataset, num_fray_steps=1000, num_hi_steps=10000, lambda_empty=0.1):
    # Stage 1: Frequency Tuning
    L = 10
    threshold = 25
    while True:
        pe = PositionalEncoding(L)
        nerf = NeRFMLP(in_dim=pe.freq_bands.shape[0] * 3)
        # Render N pairs with small baseline offset
        sigma_freq = 0.0
        for _ in range(10):
            rays_a, rays_b = dataset.get_small_baseline_pairs()
            pts_a = rays_a.origins.unsqueeze(1) + rays_a.dirs.unsqueeze(1) * torch.linspace(0., 1., 128).unsqueeze(0).unsqueeze(2)
            pts_b = rays_b.origins.unsqueeze(1) + rays_b.dirs.unsqueeze(1) * torch.linspace(0., 1., 128).unsqueeze(0).unsqueeze(2)
            enc_a, enc_b = pe(pts_a), pe(pts_b)
            out_a, out_b = nerf(enc_a), nerf(enc_b)
            sigma_a, color_a = out_a[:, :, 0], out_a[:, :, 1:]
            sigma_b, color_b = out_b[:, :, 0], out_b[:, :, 1:]
            t_a, t_b = torch.linspace(0., 1., 128), torch.linspace(0., 1., 128)
            _, w_a = volume_render(sigma_a, color_a, t_a)
            _, w_b = volume_render(sigma_b, color_b, t_b)
            img_a, img_b = torch.sum(w_a.unsqueeze(-1) * color_a, dim=1), torch.sum(w_b.unsqueeze(-1) * color_b, dim=1)
            sigma_freq += torch.mean(torch.abs(torch.fft.fft(img_a) - torch.fft.fft(img_b)))
        sigma_freq /= 10
        if sigma_freq <= threshold:
            break
        L -= 1
    lo_pe = PositionalEncoding(L)
    lo_nerf = NeRFMLP(in_dim=lo_pe.freq_bands.shape[0] * 3)
    optimizer_lo = torch.optim.Adam(lo_nerf.parameters(), lr=1e-4)
    for _ in range(5000):
        rays = dataset.get_training_rays()
        points = rays.origins.unsqueeze(1) + rays.dirs.unsqueeze(1) * torch.linspace(0., 1., 128).unsqueeze(0).unsqueeze(2)
        x_enc = lo_pe(points)
        out = lo_nerf(x_enc)
        sigma, color = out[:, :, 0], out[:, :, 1:]
        rendered, _ = volume_render(sigma, color, torch.linspace(0., 1., 128))
        loss = F.mse_loss(rendered, rays.gt_color)
        loss.backward()
        optimizer_lo.step()
        optimizer_lo.zero_grad()

    # Stage 2: Ray-based Field Training
    lo_nerf.eval()
    fray = RayBasedFieldMLP()
    optimizer_fray = torch.optim.Adam(fray.parameters(), lr=1e-3)
    for _ in range(num_fray_steps):
        # Sample random rays on sphere
        theta = torch.rand(1024) * 2 * torch.pi
        phi = torch.rand(1024) * torch.pi
        origins = torch.stack([torch.sin(phi)*torch.cos(theta), torch.sin(phi)*torch.sin(theta), torch.cos(phi)], dim=1)
        dirs = torch.stack([torch.rand(1024), torch.rand(1024), torch.rand(1024)], dim=1)
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        pred_depths = fray(origins, dirs)
        gt_depths = compute_depth_from_nerf(lo_nerf, lo_pe, origins, dirs, num_samples=128)
        loss_ray = F.mse_loss(pred_depths, gt_depths)
        loss_ray.backward()
        optimizer_fray.step()
        optimizer_fray.zero_grad()

    # Stage 3: Hi-NeRF Training
    lo_nerf.eval()
    fray.eval()
    hi_pe = PositionalEncoding(10)
    hi_nerf = NeRFMLP(in_dim=hi_pe.freq_bands.shape[0] * 3)
    optimizer_hi = torch.optim.Adam(hi_nerf.parameters(), lr=5e-4)
    for _ in range(num_hi_steps):
        rays = dataset.get_training_rays()
        pred_depths = fray(rays.origins, rays.dirs)
        # Sample points around predicted depth (DONeRF strategy)
        bandwidth = 0.1
        t_center = pred_depths.unsqueeze(1)
        t_samples = t_center + (torch.rand_like(t_center) - 0.5) * bandwidth
        points = rays.origins.unsqueeze(1) + rays.dirs.unsqueeze(1) * t_samples
        x_enc = hi_pe(points)
        out = hi_nerf(x_enc)
        sigma, color = out[:, :, 0], out[:, :, 1:]
        rendered, weights = volume_render(sigma, color, t_samples.squeeze(1))
        loss_rec = F.mse_loss(rendered, rays.gt_color)

        # Empty space loss
        lo_sigma = lo_nerf(lo_pe(points))[:, :, 0]
        deltas = t_samples[:, :, 1] - t_samples[:, :, 0]
        acc_lo = compute_accumulated_occupancy(lo_sigma, deltas)
        acc_hi = compute_accumulated_occupancy(sigma, deltas)
        empty_mask = acc_lo < 0.01
        loss_empty = torch.sum(acc_hi[empty_mask])
        loss = loss_rec + lambda_empty * loss_empty
        loss.backward()
        optimizer_hi.step()
        optimizer_hi.zero_grad()
```

**Parameters:**
*   **Frequency Threshold:** 25 [S2, unofficial].
*   **Empty Space Threshold ($\tau$):** 0.01 [S2, unofficial].
*   **Hi-NeRF Frequency ($L$):** 10 (default) [S2, unofficial].
*   **Lo-NeRF Frequency ($L$):** Tuned dynamically, typically lower than 10 [S2, unofficial].
*   **$\lambda$:** Balancing parameter for $L_{empty}$ (value not specified in the sources) [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **High-frequency encoding:** Leads to poor interpolation and overfitting [S2, unofficial].
*   **Ray-based field blur:** Fray may produce blurry edges, but this is acceptable for rough geometry regularization [S2, unofficial].
*   **Dynamic scenes:** Using high-frequency encoding for the time dimension causes temporal flickering when observations are sparse [S2, unofficial].
*   **Small baselines:** Even if vanilla NeRF does not overfit on 4 corner views, HALO still benefits from low-frequency regularization for realistic novel views [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is higher than baseline few-shot methods like DietNeRF due to the multi-stage process [S2, unofficial]. On dynamic scenes (D-NeRF dataset), HALO took 0.67 GPU/h compared to 0.17 GPU/h for TiNeuVox-S and DietNeRF [S2, unofficial].
*   **Memory Complexity:** Requires storing three models: Lo-NeRF, Fray, and Hi-NeRF [S2, unofficial].
*   **Performance:** On Realistic Synthetic scenes (8 views), HALO achieved PSNR 23.269, SSIM 0.863, LPIPS 0.152, comparable to DietNeRF but with better lighting consistency [S2, unofficial]. On dynamic scenes, HALO achieved PSNR 25.687, SSIM 0.914, LPIPS 0.116, outperforming RegNeRF, DietNeRF, and TiNeuVox-S [S2, unofficial].
*   **Strengths:** No need for semantic supervision (unlike DietNeRF); no need for pre-trained priors; effective for few-shot and dynamic scenes; handles extrapolation better due to low-frequency regularization [S2, unofficial].
*   **Limitations:** Higher training time; requires careful tuning of the low-frequency parameter; sensitive to the choice of $\lambda$ (not specified) [S2, unofficial].

## Background
HALO (Harnessing Low-frequency Neural Fields) was proposed in the paper "Harnessing Low-Frequency Neural Fields for Few-Shot View Synthesis" [S2, unofficial]. It addresses the limitations of standard NeRF in few-shot settings by leveraging the different interpolation and extrapolation properties of low- and high-frequency representations [S2, unofficial]. The method was evaluated on static scenes (Stanford Light Field Archive, LLFF) and dynamic scenes (D-NeRF) [S2, unofficial]. It is distinct from the hand modeling method also named HALO [S1], which is an implicit hand model based on bone input.

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
[S2] Harnessing Low-Frequency Neural Fields for Few-Shot View Synthesis, https://doi.org/10.48550/arxiv.2303.08370, fetched 2026-10-29 (unofficial)
