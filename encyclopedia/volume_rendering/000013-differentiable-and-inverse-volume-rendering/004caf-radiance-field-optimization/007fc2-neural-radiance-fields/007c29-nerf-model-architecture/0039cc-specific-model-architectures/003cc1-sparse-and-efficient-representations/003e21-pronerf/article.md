# ProNeRF

Also called: ProNeRF-12, ProNeRF-32, ProNeRF-8, Projection-Aware Ray Sampling for Fine-Grained Implicit Neural Radiance Fields

## Overview
ProNeRF is a few-point volumetric rendering method that uses a Projection-Aware Sampling (PAS) network to predict sparse 3D sampling points and opacity adjustments, allowing high-quality rendering with significantly fewer samples than standard NeRF [S1]. It achieves an optimal trade-off between memory footprint, speed, and quality, being 15–23× faster than vanilla NeRF while achieving higher PSNR than both NeRF and HyperReel [S1]. Unlike generalizable radiance fields that store all training input images for epipolar feature projection, ProNeRF uses a fixed subset of reference views, eliminating the need for nearest-neighbor projection among all available training views [S1].

## How it works
ProNeRF maps 6D input coordinates (ray origin and direction) to 4D output values (color and density) using a specific architecture of MLP heads and a novel sampling strategy [G]. The method consists of a PAS network for sampling and a shading network for rendering, trained via an alternating exploration-exploitation strategy [S1].

### Inputs and Outputs
*   **Input:** A target ray $\mathbf{r}$ defined by origin $\mathbf{r}_o$ and direction $\mathbf{r}_d$, bounded by near $t_n$ and far $t_f$ distances [S1].
*   **Output:** The rendered color $\hat{c}(\mathbf{r})$ for the ray [S1].

### Data Structures and Layout
The method uses three main MLP components:
1.  **Coarse MLP ($F_{\theta_c}$):** 6 fully connected layers, 256 neurons per layer, ELU nonlinearities [S1].
2.  **Fine MLP ($F_{\theta_f}$):** 6 fully connected layers, 256 neurons per layer, ELU nonlinearities [S1].
3.  **Shading Network ($F_{\theta_s}$):** 8 fully connected layers, 256 neurons per layer [S1].

**Plücker Ray-Point Encoding:**
The ray is encoded using $N_{pr}$ points evenly spaced between $t_n$ and $t_f$ [S1]. Let $\mathbf{t}_{nf}$ be a vector of $N_{pr}$ elements evenly spaced between $t_n$ and $t_f$ [S1]. The Plücker representation $\mathbf{r}_{pr}$ is calculated as [S1]:
$$ \mathbf{r}_{pr} = [\mathbf{r}_d, \mathbf{r}_o + \mathbf{r}_d \odot \mathbf{t}_{nf}, (\mathbf{r}_o + \mathbf{r}_d \odot \mathbf{t}_{nf}) \odot \mathbf{r}_d] $$
where $\odot$ is the Hadamard product [S1]. The number of points $N_{pr}$ is set to 48 [S1].

**Reference Views:**
A fixed subset of $N_n$ neighboring reference views is used for color-to-ray projections [S1]. This subset is significantly smaller than the total training views $N_t$ [S1].

### Numbered Steps

1.  **Ray Encoding:** Compute the Plücker ray-point representation $\mathbf{r}_{pr}$ for the target ray $\mathbf{r}$ using the formula above [S1].
2.  **Coarse Sampling ($F_{\theta_c}$):**
    *   Process the encoded ray $\mathbf{r}_{pr}$ via $F_{\theta_c}$ in the first stage of PAS [S1].
    *   Output coarse sampling distances $\mathbf{T}' = \{t'_1, ..., t'_{N_s}\}$, opacity shifts $\mathbf{A}_t$, opacity scales $\mathbf{B}_t$, and coarse color $\hat{c}_c$ [S1].
3.  **Color-to-Ray Projection:**
    *   For each coarse point $p_i = \mathbf{r}(t'_i)$, trace lines from $p_i$ to the camera centers of the $N_n$ neighboring reference views [S1].
    *   Collect the colors at these intersections to form projection vectors $\mathbf{f}_{pi} = [c^1_{pi}, c^2_{pi}, ..., c^{N_n}_{pi}]$ for each $i \in \{1, ..., N_s\}$ [S1].
4.  **Refined Sampling ($F_{\theta_f}$):**
    *   Construct the expanded set $\dot{\mathbf{T}} = \{t_n, t'_1, ..., t'_{N_s}, t_f\}$ [S1].
    *   Input the encoded ray $\mathbf{r}'_{pr}$ and the sequence of projection vectors $[\mathbf{f}_{p1}, ..., \mathbf{f}_{pN_s}]$ into $F_{\theta_f}$ [S1].
    *   Output refinement weights $\Delta_{\mathbf{T}}$, aggregation weights $\mathbf{W} \in \mathbb{R}^{N_s}$, and mixture weights $\mathbf{M} \in \mathbb{R}^{N_n}$ [S1].
    *   Compute refined ray distances $\mathbf{T}$ by linear interpolation between consecutive elements of $\dot{\mathbf{T}}$ using $\Delta_{\mathbf{T}}$:
        $$ \mathbf{T} = \left\{ \frac{1}{2} \left( (\dot{\mathbf{T}}_i + \dot{\mathbf{T}}_{i+1}) + \Delta_{T_i}(\dot{\mathbf{T}}_{i+2} - \dot{\mathbf{T}}_i) \right) \right\}_{i=1}^{N_s} $$
        [S1].
5.  **Approximate Volumetric Rendering (AVR) for $\hat{c}_f$:**
    *   For each reference view $k \in \{1, ..., N_n\}$, compute the approximate color $c^k_{avr}$ using the projected colors and weights $\mathbf{W}$:
        $$ c^k_{avr} = \sum_{i=1}^{N_s} W_i c^k_{p_i} $$
    *   Aggregate these sub-light-field views using $\mathbf{M}$ to get the fine color output $\hat{c}_f$:
        $$ \hat{c}_f = \sum_{k=1}^{N_n} M_k c^k_{avr} $$
        [S1].
6.  **Shading Network Query:**
    *   Query the shading network $F_{\theta_s}$ at the refined points $\mathbf{T}$ to obtain densities $\sigma_i$ and colors $\mathbf{c}_i$ for $i=1, ..., N_s$ [S1].
7.  **Final Rendering:**
    *   Render the final color $\hat{c}(\mathbf{r})$ using alpha compositing with adjusted opacities [S1]. The opacity $\alpha_i$ is adjusted using $\mathbf{A}_t$ and $\mathbf{B}_t$ from $F_{\theta_c}$ to compensate for subsampling [S1]. The standard VRE is:
        $$ \hat{c}(\mathbf{r}) = \sum_{i=1}^{N_s} \left(\prod_{j=1}^{i-1} (1 - \hat{\alpha}_j)\right) \hat{\alpha}_i \mathbf{c}_i $$
        where $\hat{\alpha}_i$ is the adjusted opacity derived from $\sigma_i$ and the interval lengths [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class ProNeRF:
    def __init__(self, N_s=8, N_pr=48, N_n=10, t_n=0.0, t_f=1.0):
        """
        Initialize ProNeRF networks and parameters.
        N_s: Number of fine samples.
        N_pr: Number of points for Plucker encoding.
        N_n: Number of reference views for projection.
        t_n, t_f: Near and far bounds.
        """
        self.N_s = N_s
        self.N_pr = N_pr
        self.N_n = N_n
        self.t_n = t_n
        self.t_f = t_f
        
        # Define MLPs as per source specs
        self.F_theta_c = self._build_mlp(6, 256, elu=True, in_dim=N_pr*9, out_dim=3*N_s + 3)
        self.F_theta_f = self._build_mlp(6, 256, elu=True, in_dim=N_pr*9 + N_s*N_n*3, out_dim=2*N_s + N_n)
        self.F_theta_s = self._build_mlp(8, 256, elu=False, in_dim=3, out_dim=4)
        
        self.reference_views = None 
        self.ref_view_indices = None

    def _build_mlp(self, num_layers, hidden_dim, elu=True, in_dim=None, out_dim=256):
        layers = []
        current_dim = in_dim if in_dim is not None else hidden_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            if elu:
                layers.append(nn.ELU())
            else:
                layers.append(nn.ReLU())
            current_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, out_dim))
        return nn.Sequential(*layers)

    def encode_ray(self, r_o, r_d):
        """
        Compute Plucker ray-point representation.
        r_o: [B, 3]
        r_d: [B, 3]
        """
        t_nf = torch.linspace(self.t_n, self.t_f, self.N_pr, device=r_o.device)
        pts = r_o.unsqueeze(1) + r_d.unsqueeze(1) * t_nf.unsqueeze(0)
        r_d_exp = r_d.unsqueeze(1).expand(-1, self.N_pr, -1)
        pts_r_d = pts * r_d_exp
        r_pr = torch.cat([r_d_exp, pts, pts_r_d], dim=-1)
        return r_pr

    def get_ref_view_colors(self, point_3d, ref_indices):
        """
        Trace lines from 3D points to camera centers of reference views.
        point_3d: [B, N_s, 3]
        ref_indices: [N_n]
        Returns: [B, N_s, N_n, 3]
        """
        # [G] Standard pinhole projection: compute ray from point_3d to each reference camera center,
        # intersect with the reference image plane, and sample colors from the reference images.
        # Not detailed in sources.
        B, N_s, _ = point_3d.shape
        return torch.zeros(B, N_s, self.N_n, 3, device=point_3d.device)

    def forward(self, r_o, r_d, ref_view_colors_tensor, ref_indices):
        B = r_o.shape[0]
        
        # 1. Encode Ray
        r_pr = self.encode_ray(r_o, r_d)
        r_pr_flat = r_pr.view(B, -1)
        
        # 2. Coarse Sampling (F_theta_c)
        coarse_out = self.F_theta_c(r_pr_flat)
        T_prime = coarse_out[:, :self.N_s]
        A_t = coarse_out[:, self.N_s : 2*self.N_s]
        B_t = coarse_out[:, 2*self.N_s : 3*self.N_s]
        c_hat_c = coarse_out[:, 3*self.N_s : 3*self.N_s + 3]
        
        # 3. Color-to-Ray Projection
        T_prime_exp = T_prime.unsqueeze(2)
        r_d_exp = r_d.unsqueeze(1)
        r_o_exp = r_o.unsqueeze(1)
        coarse_points = r_o_exp + r_d_exp * T_prime_exp
        
        f_pi = self.get_ref_view_colors(coarse_points, ref_indices)
        f_pi_flat = f_pi.view(B, -1)
        
        # 4. Refined Sampling (F_theta_f)
        input_f = torch.cat([r_pr_flat, f_pi_flat], dim=-1)
        fine_out = self.F_theta_f(input_f)
        Delta_T = fine_out[:, :self.N_s]
        W = fine_out[:, self.N_s : 2*self.N_s]
        M = fine_out[:, 2*self.N_s : 2*self.N_s + self.N_n]
        
        # Compute Refined Distances T
        t_n_tensor = torch.full((B, 1), self.t_n, device=r_o.device)
        t_f_tensor = torch.full((B, 1), self.t_f, device=r_o.device)
        # Pad with t_f to satisfy formula index i+2 for i=N_s
        Dot_T = torch.cat([t_n_tensor, T_prime, t_f_tensor, t_f_tensor], dim=1)
        
        idx_i = torch.arange(1, self.N_s + 1, device=r_o.device).unsqueeze(0).expand(B, -1)
        idx_i1 = idx_i + 1
        idx_i2 = idx_i + 2
        
        T_i = torch.gather(Dot_T, 1, idx_i)
        T_i1 = torch.gather(Dot_T, 1, idx_i1)
        T_i2 = torch.gather(Dot_T, 1, idx_i2)
        
        T = 0.5 * ((T_i + T_i1) + Delta_T * (T_i2 - T_i))
        
        # 5. AVR for c_hat_f
        c_avr = torch.sum(W.unsqueeze(2) * f_pi, dim=1)
        c_hat_f = torch.sum(M.unsqueeze(2) * c_avr, dim=1)
        
        # 6. Shading Network Query
        T_exp = T.unsqueeze(2)
        points_fine = r_o_exp + r_d_exp * T_exp
        points_fine_flat = points_fine.view(-1, 3)
        shading_out = self.F_theta_s(points_fine_flat)
        shading_out = shading_out.view(B, self.N_s, -1)
        sigma = shading_out[:, :, 0]
        c_fine = shading_out[:, :, 1:4]
        
        # 7. Final Rendering
        dt = torch.zeros(B, self.N_s, device=r_o.device)
        if self.N_s > 1:
            dt[:, :-1] = T[:, 1:] - T[:, :-1]
        dt[:, -1] = self.t_f - T[:, -1]
        
        alpha = 1.0 - torch.exp(-sigma * dt)
        alpha_adj = torch.clamp(alpha * B_t + A_t, 0.0, 1.0)
        
        T_trans = torch.cumprod(1.0 - alpha_adj, dim=1)
        T_trans = torch.cat([torch.ones(B, 1, device=r_o.device), T_trans[:, :-1]], dim=1)
        
        weights = T_trans * alpha_adj
        c_hat = torch.sum(weights.unsqueeze(2) * c_fine, dim=1)
        
        return c_hat, c_hat_c, c_hat_f, alpha_adj

    def compute_loss(self, c_hat, c_hat_c, c_hat_f, c_gt, iteration, lambda_aux):
        l = torch.mean((c_hat - c_gt)**2)
        l_a = torch.mean((c_hat_c - c_gt)**2) + torch.mean((c_hat_f - c_gt)**2)
        l_T = l + lambda_aux * l_a
        return l_T
```

### Parameters
*   **Reference Views ($N_n$):** A small, fixed subset of reference views [S1].
*   **Total Training Iterations:** $7 \times 10^5$ [S1].
*   **Auxiliary Loss Duration:** Active for the first $4 \times 10^5$ iterations (approx. 57%) [S1].
*   **Lambda ($\lambda$):** Weight for auxiliary loss [S1]. Set to 1 for the first 60% of training iterations, then 0 [S1].
*   **Batch Size ($N_r$):** 4,096 randomly sampled rays [S1].
*   **Learning Rate:** Initial $5 \times 10^{-4}$, exponentially decayed for 700K iterations [S1].
*   **Plücker Points ($N_{pr}$):** 48 [S1].
*   **Max Exploration Samples ($N$):** 64 [S1].
*   **Pruning Memory Overhead:** 3.3 MB [S1].

### Edge Cases and Pitfalls
*   **Pruning:** The pruning mode (ProNeRF-8 prune) adds a complementary MLP head $F_{\theta_m}$ to predict error between $\hat{c}_f$ and $\hat{c}$ [S1].
*   **Training Alternation:** The method requires alternating between exploration (updating only $F_{\theta_s}$ with dense Monte Carlo sampling) and exploitation (updating all heads with sparse PAS-guided sampling), which adds implementation complexity [S1].

## Operating characteristics
*   **Speed:** ProNeRF is 15–23× faster than vanilla NeRF [S1].
*   **Quality:** ProNeRF-12 achieves 0.65 dB higher PSNR than vanilla NeRF [S1]. ProNeRF-8 achieves 0.28 dB higher PSNR than vanilla NeRF [S1]. ProNeRF-12 achieves 0.95 dB higher PSNR than HyperReel [S1].
*   **Memory:** Memory footprint is similar to NeRF [S1]. ProNeRF-32 uses 6.3 MB on Blender [S1]. Pruning adds 3.3 MB [S1].
*   **Scaling:** Performance is evaluated on LLFF (forward-facing) and Blender (360) datasets [S1].
*   **Strengths:** High speed with high quality, fixed memory footprint for reference views, no need for dense sampling or depth GTs [S1].
*   **Limitations:** Requires training with an alternating exploration-exploitation strategy, which may be complex to implement [S1].

## Background
ProNeRF is a sampler-based neural rendering method that uses a Projection-Aware Sampling (PAS) network and an exploration-exploitation training strategy to perform efficient fine-grained particle sampling [S1]. It addresses the quality degradation in few-point sampling methods and the high memory requirements of generalizable radiance fields [S1]. It is evaluated on the LLFF and Blender datasets [S1].

## Sources
[S1] ProNeRF: Learning Efficient Projection-Aware Ray Sampling for Fine-Grained Implicit Neural Radiance Fields, https://doi.org/10.1109/access.2024.3390753, fetched 2026-10-30
