# ProNeRF

Also called: ProNeRF-12, ProNeRF-32, ProNeRF-8, Projection-Aware Ray Sampling for Fine-Grained Implicit Neural Radiance Fields

## Overview
ProNeRF is a sampler-based neural rendering method that uses a Projection-Aware Sampling (PAS) network and an exploration-exploitation training strategy to perform efficient fine-grained particle sampling, achieving faster inference than vanilla NeRF with higher quality than HyperReel [S1]. It is a few-point volumetric rendering method that uses a projection-aware sampling (PAS) network to predict sparse 3D sampling points and opacity adjustments, allowing high-quality rendering with significantly fewer samples than standard NeRF [S1]. Unlike generalizable radiance fields that store all training input images for epipolar feature projection, ProNeRF uses a fixed subset of reference views, eliminating the need for nearest-neighbor projection among all available training views [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A target ray $\mathbf{r} = (\mathbf{r}_o, \mathbf{r}_d)$ defined by origin $\mathbf{r}_o$ and direction $\mathbf{r}_d$, and a fixed set of $N_n$ neighboring reference views from the training set [S1].
*   **Output:** Rendered color $\hat{\mathbf{c}}(\mathbf{r})$ for the target ray [S1].

**Data Structures:**
1.  **PAS Network Parameters:** $\theta_c, \theta_f$ for MLP heads $F_{\theta_c}$ and $F_{\theta_f}$ [S1].
2.  **Shading Network Parameters:** $\theta_s$ for MLP head $F_{\theta_s}$ [S1].
3.  **Reference Views:** A fixed subset of $N_n$ camera poses and images [S1].
4.  **Pruning Head (Optional):** Parameters $\theta_m$ for error prediction MLP $F_{\theta_m}$ [S1].

**Network Architectures:**
*   $F_{\theta_c}$ (Coarse Sampler): 6 fully connected layers, 256 neurons per layer, ELU activation [S1].
*   $F_{\theta_f}$ (Fine Sampler): 6 fully connected layers, 256 neurons per layer, ELU activation [S1].
*   $F_{\theta_s}$ (Shading Network): 8 fully connected layers, 256 neurons per layer [S1].
*   $F_{\theta_m}$ (Pruning Head, if used): Same complexity as $F_{\theta_c}$ (6 layers, 256 neurons) [S1].

**Plücker Ray-Point Encoding:**
The ray $\mathbf{r}$ is encoded into a Plücker ray-point representation $\mathbf{r}_{pr}$ using $N_{pr}$ points evenly spaced between near $t_n$ and far $t_f$ bounds:
$$ \mathbf{r}_{pr} = [\mathbf{r}_d, \mathbf{r}_o + \mathbf{r}_d \odot \mathbf{t}_{nf}, (\mathbf{r}_o + \mathbf{r}_d \odot \mathbf{t}_{nf}) \odot \mathbf{r}_d] $$
where $\mathbf{t}_{nf}$ is a vector of $N_{pr}$ elements evenly spaced between $t_n$ and $t_f$, and $\odot$ is the Hadamard product. The default $N_{pr}$ is 48 [S1].

**Algorithm Steps:**

1.  **Coarse Sampling:**
    Compute the encoded ray $\mathbf{r}_{pr}$ [S1]. Pass $\mathbf{r}_{pr}$ through $F_{\theta_c}$ to obtain coarse sampling distances $\mathbf{T}' = \{t'_1, ..., t'_{N_s}\}$, opacity shifts $A_t$, opacity scales $B_t$, and a coarse light-field color $\hat{\mathbf{c}}_c$ [S1].
    $$ [\mathbf{T}', A_t, B_t, \hat{\mathbf{c}}_c] = F_{\theta_c}(\mathbf{r}_{pr}) $$
    Here $N_s$ is the number of fine samples (e.g., 8, 12, or 32) [S1].

2.  **Color-to-Ray Projection:**
    For each coarse point $p_i = \mathbf{r}(t'_i)$, trace lines from $p_i$ to the camera centers of the $N_n$ neighboring reference views [S1]. Collect the colors at these intersection points to form projection vectors $\mathbf{f}_{pi} = [c^1_{pi}, c^2_{pi}, ..., c^{N_n}_{pi}]$, where $c^k_{pi}$ is the color from the $k$-th reference view at point $p_i$ [S1].

3.  **Refined Sampling:**
    Concatenate the encoded ray $\mathbf{r}'_{pr}$ with the projected color features for all coarse points: $[\mathbf{r}'_{pr}, \mathbf{f}_{p1}, ..., \mathbf{f}_{pN_s}]$ [S1]. Pass this through $F_{\theta_f}$ to obtain refinement weights $\Delta_T$, weights $W$, and mixing coefficients $M$ [S1].
    $$ [\Delta_T, W, M] = F_{\theta_f}([\mathbf{r}'_{pr}, \mathbf{f}_{p1}, \dots, \mathbf{f}_{pN_s}]) $$
    Compute the refined ray distances $\mathbf{T}$ by linear interpolation between consecutive elements of the expanded set $\dot{\mathbf{T}} = \{t_n, t'_1, ..., t'_{N_s}, t_f\}$ using $\Delta_T$:
    $$ \mathbf{T} = \left\{ \frac{1}{2} \left( (\dot{T}_i + \dot{T}_{i+1}) + \Delta_{T_i}(\dot{T}_{i+2} - \dot{T}_i) \right) \right\}_{i=1}^{N_s} $$
    [S1]

4.  **Approximate Volumetric Rendering (AVR) for Light Field Output:**
    Compute the fine light-field color $\hat{\mathbf{c}}_f$ using the projected colors and weights $W, M$ [S1]. For each reference view $k$, compute an approximate color:
    $$ c_{avr}^k = \sum_{i=1}^{N_s} W_i c_{p_i}^k $$
    Then aggregate:
    $$ \hat{\mathbf{c}}_f = \sum_{k=1}^{N_n} M_k c_{avr}^k $$
    This approximates the VRE by treating $W_i$ as the accumulated transmittance/opacity term and $c_{p_i}^k$ as the color [S1].

5.  **Shading and Final Rendering:**
    Query the shading network $F_{\theta_s}$ at the refined points $\mathbf{T}$ to get densities $\sigma_i$ and colors $\mathbf{c}_i$:
    $$ \{\mathbf{c}_i, \sigma_i\}_{i=1}^{N_s} = F_{\theta_s}(\mathbf{r}_o + \mathbf{r}_d \odot \mathbf{T}) $$
    Compute opacities $\alpha_i$ using the adjusted parameters $A_t, B_t$ and the standard NeRF opacity formula:
    $$ \alpha_i = 1 - \exp\left(-(\sigma_i + A_{t,i}) \cdot (t_{i+1} - t_i) \cdot B_{t,i}\right) $$
    [G] (The source states $A_t, B_t$ are shifts/scales in opacity values predicted by $F_{\theta_c}$ used to compensate for subsampled accumulated transmittance [S1].)
    Render the final color $\hat{\mathbf{c}}(\mathbf{r})$ using alpha compositing:
    $$ \hat{\mathbf{c}}(\mathbf{r}) = \sum_{i=1}^{N_s} \left( \prod_{j=1}^{i-1} (1 - \alpha_j) \right) \alpha_i \mathbf{c}_i $$
    [S1]

**Training Procedure:**
Training alternates between Exploration and Exploitation passes. Total iterations: $7 \times 10^5$. Auxiliary loss is active for the first $4 \times 10^5$ iterations [S1].

*   **Exploration Pass (Every other iteration, or when `it` is even and `it < 4e5`):**
    1.  Sample a random ray $\mathbf{r}$ [S1].
    2.  Get PAS outputs $\mathbf{T}', A_t, B_t, \hat{\mathbf{c}}_c, \hat{\mathbf{c}}_f$ from $F_{\theta_c}, F_{\theta_f}$ [S1].
    3.  Determine number of samples $N_s^+ = \text{RandInt}(N_s, N)$, where $N=64$ is the max exploration samples [S1].
    4.  Sample $N_s^+$ distances $\mathbf{T}^+$ from the coarse distribution $\mathbf{T}'$ (e.g., uniform interpolation) and add Gaussian noise [S1].
    5.  Query $F_{\theta_s}$ at $\mathbf{r}_o + \mathbf{r}_d \odot \mathbf{T}^+$ to get $\mathbf{c}_i, \sigma_i$ [S1].
    6.  Compute standard VRE color $\hat{\mathbf{c}}(\mathbf{r})$ using these samples [S1].
    7.  Compute loss $l = \frac{1}{N_r} \sum \|\hat{\mathbf{c}}(\mathbf{r}) - \mathbf{c}(\mathbf{r})\|_2$ [S1].
    8.  Back-propagate and update only $F_{\theta_s}$ using optimizer `Opts` [S1].

*   **Exploitation Pass (When `it` is odd or `it >= 4e5`):**
    1.  Sample a random ray $\mathbf{r}$ [S1].
    2.  Get PAS outputs $\mathbf{T}', A_t, B_t, \hat{\mathbf{c}}_c, \hat{\mathbf{c}}_f$ [S1].
    3.  Compute refined points $\mathbf{T}$ and projections as in steps 1-4 of inference [S1].
    4.  Query $F_{\theta_s}$ at $\mathbf{r}_o + \mathbf{r}_d \odot \mathbf{T}$ to get $\mathbf{c}_i, \sigma_i$ [S1].
    5.  Compute PAS-guided VRE color $\hat{\mathbf{c}}(\mathbf{r})$ using adjusted opacities $A_t, B_t$ [S1].
    6.  Compute primary loss $l = \frac{1}{N_r} \sum \|\hat{\mathbf{c}}(\mathbf{r}) - \mathbf{c}(\mathbf{r})\|_2$ [S1].
    7.  If `it < 4e5`, compute auxiliary loss $l_a = \frac{1}{N_r} \sum (\|\hat{\mathbf{c}}_c(\mathbf{r}) - \mathbf{c}(\mathbf{r})\|_2 + \|\hat{\mathbf{c}}_f(\mathbf{r}) - \mathbf{c}(\mathbf{r})\|_2)$ [S1]. (Note: The source formula (13) contains identical terms due to a typo, but context implies $\hat{\mathbf{c}}_c$ and $\hat{\mathbf{c}}_f$ are the auxiliary light-field outputs [S1].)
    8.  Total loss $l_T = l + \lambda l_a$, where $\lambda=1$ for first 60% of training, then 0 [S1].
    9.  Back-propagate and update all networks $F_{\theta_c}, F_{\theta_f}, F_{\theta_s}$ using optimizer `Optcfs` [S1].

**Pruning (ProNeRF-8 prune):**
1.  Train a complementary MLP $F_{\theta_m}$ (same structure as $F_{\theta_c}$) to predict the error between $\hat{\mathbf{c}}_f$ and the full shading output $\hat{\mathbf{c}}$ [S1].
2.  During inference, if the predicted error is low, render using $\hat{\mathbf{c}}_f$ (AVR). Otherwise, run the shading network $F_{\theta_s}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch
import torch.nn as nn

class ProNeRF:
    def __init__(self, N_s=8, N_pr=48, N_n=5, N_max_explore=64):
        self.F_c = nn.Sequential(
            nn.Linear(N_pr * 6, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, N_s * 3 + 3)
        )
        self.F_f = nn.Sequential(
            nn.Linear(N_pr * 6 + N_n * 3 * N_s, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, N_s * 2 + N_n)
        )
        self.F_s = nn.Sequential(
            nn.Linear(3, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 4)
        )
        self.F_m = None
        self.N_s = N_s
        self.N_pr = N_pr
        self.N_n = N_n
        self.N_max_explore = N_max_explore
        self.reference_views = None
        self.K = np.eye(3) * 500.0  # Dummy intrinsics for projection

    def encode_ray(self, r_o, r_d, t_n, t_f):
        t_nf = torch.linspace(t_n, t_f, self.N_pr)
        pts = r_o.unsqueeze(0) + r_d.unsqueeze(0) * t_nf.unsqueeze(0).T
        r_d_rep = r_d.unsqueeze(0).expand(self.N_pr, -1)
        pts_r_d = pts * r_d_rep
        r_pr = torch.cat([r_d_rep, pts, pts_r_d], dim=1)
        return r_pr.flatten()

    def project_and_sample(self, p, cam_pose, img):
        p_cam = torch.inverse(cam_pose) @ torch.cat([p, torch.tensor([1.0])])
        if p_cam[2] <= 0.0:
            return torch.zeros(3)
        uv = self.K @ p_cam[:3]
        u, v = uv[0] / uv[2], uv[1] / uv[2]
        h, w, _ = img.shape
        u, v = int(np.clip(u, 0, w-1)), int(np.clip(v, 0, h-1))
        return img[v, u].float()

    def get_projections(self, coarse_points, ref_poses, ref_images):
        projections = torch.zeros(self.N_s, self.N_n, 3)
        for i in range(self.N_s):
            p = coarse_points[i]
            for k in range(self.N_n):
                projections[i, k] = self.project_and_sample(p, ref_poses[k], ref_images[k])
        return projections

    def forward(self, r_o, r_d, t_n, t_f, ref_poses, ref_images):
        r_pr = self.encode_ray(r_o, r_d, t_n, t_f)
        out_c = self.F_c(r_pr)
        T_prime = out_c[:self.N_s]
        A_t = out_c[self.N_s:self.N_s*2]
        B_t = out_c[self.N_s*2:self.N_s*3]
        c_c = out_c[self.N_s*3:]
        
        coarse_points = r_o + r_d * T_prime.unsqueeze(0)
        f_p = self.get_projections(coarse_points, ref_poses, ref_images)
        
        f_p_flat = f_p.view(-1)
        input_f = torch.cat([r_pr, f_p_flat])
        out_f = self.F_f(input_f)
        Delta_T = out_f[:self.N_s]
        W = out_f[self.N_s:self.N_s*2]
        M = out_f[self.N_s*2:]
        
        dot_T = torch.cat([torch.tensor([t_n]), T_prime, torch.tensor([t_f])])
        T = torch.zeros(self.N_s)
        for i in range(self.N_s):
            term1 = (dot_T[i] + dot_T[i+1])
            term2 = Delta_T[i] * (dot_T[i+2] - dot_T[i])
            T[i] = 0.5 * (term1 + term2)
            
        c_avr = torch.sum(W.unsqueeze(1).unsqueeze(2) * f_p, dim=0)
        c_f = torch.sum(M.unsqueeze(1) * c_avr, dim=0)
        
        points = r_o + r_d * T.unsqueeze(0)
        out_s = self.F_s(points)
        c_s = out_s[:, :3]
        sigma = out_s[:, 3:]
        
        t_vals = torch.cat([torch.tensor([t_n]), T, torch.tensor([t_f])])
        deltas = t_vals[1:] - t_vals[:-1]
        deltas = deltas[:self.N_s]
        
        sigma_adj = (sigma + A_t) * B_t
        alpha = 1.0 - torch.exp(-sigma_adj * deltas)
        
        T_trans = torch.cumprod(1.0 - alpha, dim=0)
        T_trans = torch.cat([torch.tensor([1.0]), T_trans[:-1]])
        
        c = torch.sum(T_trans.unsqueeze(1) * alpha.unsqueeze(1) * c_s, dim=0)
        return c, c_c, c_f

    def train_step(self, ray, gt_color, ref_poses, ref_images, it):
        r_o, r_d, t_n, t_f = ray
        if it % 2 == 0 and it < 400000:
            r_pr = self.encode_ray(r_o, r_d, t_n, t_f)
            out_c = self.F_c(r_pr)
            T_prime = out_c[:self.N_s]
            N_s_plus = torch.randint(self.N_s, self.N_max_explore, (1,)).item()
            T_plus = torch.linspace(t_n, t_f, N_s_plus) + torch.randn_like(torch.linspace(t_n, t_f, N_s_plus)) * 0.01
            points = r_o + r_d * T_plus.unsqueeze(0)
            out_s = self.F_s(points)
            c_s = out_s[:, :3]
            sigma = out_s[:, 3:]
            t_vals = torch.cat([torch.tensor([t_n]), T_plus, torch.tensor([t_f])])
            deltas = t_vals[1:] - t_vals[:-1]
            deltas = deltas[:len(T_plus)]
            alpha = 1.0 - torch.exp(-sigma * deltas)
            T_trans = torch.cumprod(1.0 - alpha, dim=0)
            T_trans = torch.cat([torch.tensor([1.0]), T_trans[:-1]])
            c_pred = torch.sum(T_trans.unsqueeze(1) * alpha.unsqueeze(1) * c_s, dim=0)
            loss = torch.mean(torch.norm(c_pred - gt_color, dim=-1))
            loss.backward()
            return loss
        else:
            r_pr = self.encode_ray(r_o, r_d, t_n, t_f)
            out_c = self.F_c(r_pr)
            T_prime = out_c[:self.N_s]
            A_t = out_c[self.N_s:self.N_s*2]
            B_t = out_c[self.N_s*2:self.N_s*3]
            c_c = out_c[self.N_s*3:]
            coarse_points = r_o + r_d * T_prime.unsqueeze(0)
            f_p = self.get_projections(coarse_points, ref_poses, ref_images)
            f_p_flat = f_p.view(-1)
            input_f = torch.cat([r_pr, f_p_flat])
            out_f = self.F_f(input_f)
            Delta_T = out_f[:self.N_s]
            W = out_f[self.N_s:self.N_s*2]
            M = out_f[self.N_s*2:]
            dot_T = torch.cat([torch.tensor([t_n]), T_prime, torch.tensor([t_f])])
            T = torch.zeros(self.N_s)
            for i in range(self.N_s):
                term1 = (dot_T[i] + dot_T[i+1])
                term2 = Delta_T[i] * (dot_T[i+2] - dot_T[i])
                T[i] = 0.5 * (term1 + term2)
            c_avr = torch.sum(W.unsqueeze(1).unsqueeze(2) * f_p, dim=0)
            c_f = torch.sum(M.unsqueeze(1) * c_avr, dim=0)
            points = r_o + r_d * T.unsqueeze(0)
            out_s = self.F_s(points)
            c_s = out_s[:, :3]
            sigma = out_s[:, 3:]
            t_vals = torch.cat([torch.tensor([t_n]), T, torch.tensor([t_f])])
            deltas = t_vals[1:] - t_vals[:-1]
            deltas = deltas[:self.N_s]
            sigma_adj = (sigma + A_t) * B_t
            alpha = 1.0 - torch.exp(-sigma_adj * deltas)
            T_trans = torch.cumprod(1.0 - alpha, dim=0)
            T_trans = torch.cat([torch.tensor([1.0]), T_trans[:-1]])
            c_pred = torch.sum(T_trans.unsqueeze(1) * alpha.unsqueeze(1) * c_s, dim=0)
            loss = torch.mean(torch.norm(c_pred - gt_color, dim=-1))
            if it < 400000:
                loss_c = torch.mean(torch.norm(c_c - gt_color, dim=-1))
                loss_f = torch.mean(torch.norm(c_f - gt_color, dim=-1))
                loss = loss + loss_c + loss_f
            loss.backward()
            return loss
```

## Operating characteristics
*   **Speed:** ProNeRF is 15-23× faster than vanilla NeRF [S1]. ProNeRF-8 achieves 26.78 dB PSNR on LLFF, outperforming vanilla NeRF (26.50 dB) by 0.28 dB while being >20× faster [S1]. ProNeRF-12 achieves 27.15 dB PSNR on LLFF, 0.65 dB higher than vanilla NeRF, while being ~15× faster [S1]. ProNeRF-8 prune is 23% faster than standard ProNeRF-8 with a small PSNR drop (26.54 vs 26.78 dB) [S1].
*   **Quality:** ProNeRF-12 achieves 0.65dB higher PSNR than vanilla NeRF and 0.95dB higher PSNR than HyperReel on LLFF [S1]. Removing the auxiliary loss causes an almost 1 dB drop in PSNR [S1]. Removing Plücker ray-point encoding causes an almost 0.5 dB PSNR drop [S1].
*   **Memory:** Memory footprint is similar to NeRF. Pruning adds 3.3 MB of memory overhead [S1].
*   **Scaling:** Performance scales with the number of samples $N_s$ (8, 12, 32) [S1].
*   **Strengths:** High quality with few samples, efficient inference, fixed memory footprint for reference views [S1].
*   **Limitations:** Requires careful tuning of exploration/exploitation balance. Pruning adds complexity [S1].

## Background
ProNeRF was proposed in 2024 [S1]. It builds on the principles of sparse and efficient representations, decomposing the scene representation into localized components to reduce memory and compute costs [G]. It addresses the quality degradation of previous sampler-based methods like HyperReel [S1].

## Sources
[S1] ProNeRF: Learning Efficient Projection-Aware Ray Sampling for Fine-Grained Implicit Neural Radiance Fields, https://doi.org/10.1109/access.2024.3390753, fetched 2026-10-30
