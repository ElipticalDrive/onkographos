# ProNeRF

Also called: ProNeRF-12, ProNeRF-32, ProNeRF-8, Projection-Aware Ray Sampling for Fine-Grained Implicit Neural Radiance Fields

## Overview
ProNeRF is a sparse volumetric rendering method that uses a Projection-Aware Sampling (PAS) network to predict a small number of high-density 3D sampling points and opacity adjustments, enabling high-quality rendering with significantly fewer samples than standard NeRF [S1]. It achieves 15–23× faster inference than vanilla NeRF while maintaining higher PSNR, distinguishing itself from generalizable radiance fields by using a fixed subset of reference views for color-to-ray projection rather than storing all training images [S1].

## How it works
ProNeRF consists of a Projection-Aware Sampling (PAS) network and a shading network ($F_{\theta_s}$) [S1]. The PAS network predicts coarse sampling distances, opacity shifts, and auxiliary light-field outputs [S1]. These are refined using color-to-ray projections from reference views to produce final sampling points and adjusted opacities for the shading network [S1]. Training alternates between an exploration pass (updating only the shading network with dense sampling) and an exploitation pass (updating all networks with sparse, PAS-guided sampling) [S1].

### Inputs and Outputs
*   **Inputs:** Ray origin $\mathbf{r}_o$, ray direction $\mathbf{r}_d$, near/far bounds $t_n, t_f$.
*   **Outputs:** Rendered color $\hat{\mathbf{c}}(\mathbf{r})$.

### Data Structures and Layout
The method uses three MLP heads:
1.  **Coarse Head ($F_{\theta_c}$):** 6 fully connected layers, 256 neurons each, ELU activations [S1].
2.  **Feature Head ($F_{\theta_f}$):** 6 fully connected layers, 256 neurons each, ELU activations [S1].
3.  **Shading Network ($F_{\theta_s}$):** 8 fully connected layers, 256 neurons each [S1].

**Plücker Ray-Point Encoding:**
The ray is encoded using $N_{pr}=48$ points evenly spaced between $t_n$ and $t_f$ [S1]. Let $\mathbf{t}_{nf}$ be a vector of these $N_{pr}$ elements [G]. The encoded ray $\mathbf{r}_{pr}$ is:
$$ \mathbf{r}_{pr} = [\mathbf{r}_d, \mathbf{r}_o + \mathbf{r}_d \odot \mathbf{t}_{nf}, (\mathbf{r}_o + \mathbf{r}_d \odot \mathbf{t}_{nf}) \odot \mathbf{r}_d] $$
where $\odot$ is the Hadamard product and $[\cdot, \cdot]$ is concatenation [S1].

**Reference Views:**
A fixed subset of $N_n$ neighboring views is used for color-to-ray projections [S1]. During training, $N_n$ is drawn from the full set of $N_t$ training views, but inference uses a small, constant $N_n$ [S1].

### Numbered Steps

1.  **Ray Encoding:** Compute $\mathbf{r}_{pr}$ from $\mathbf{r}_o, \mathbf{r}_d, t_n, t_f$ using $N_{pr}=48$ points [S1].
2.  **Coarse Sampling ($F_{\theta_c}$):**
    *   Input $\mathbf{r}_{pr}$ to $F_{\theta_c}$ [S1].
    *   Output coarse distances $\mathbf{T}' = \{t'_1, \dots, t'_{N_s}\}$, opacity shift $A_t$, scale $B_t$, and coarse color $\hat{\mathbf{c}}_c$ [S1].
3.  **Color-to-Ray Projection:**
    *   For each coarse point $p_i = \mathbf{r}(t'_i)$, trace lines to the camera centers of $N_n$ reference views [S1].
    *   Collect the colors $\mathbf{c}^k_{p_i}$ from each reference view $k \in \{1, \dots, N_n\}$ [S1].
    *   Form projection vector $\mathbf{f}_{p_i} = [\mathbf{c}^1_{p_i}, \dots, \mathbf{c}^{N_n}_{p_i}]$ [S1].
4.  **Refinement ($F_{\theta_f}$):**
    *   Input $[\mathbf{r}_{pr}, \mathbf{f}_{p_1}, \dots, \mathbf{f}_{p_{N_s}}]$ to $F_{\theta_f}$ [S1].
    *   Output refinement weights $\Delta_T \in \mathbb{R}^{N_s}$, AVR weights $W \in \mathbb{R}^{N_s}$, and aggregation weights $M \in \mathbb{R}^{N_n}$ [S1].
5.  **Final Distance Calculation:**
    *   Construct expanded set $\dot{\mathbf{T}} = \{t_n, t'_1, \dots, t'_{N_s}, t_f\}$ [S1].
    *   Compute refined distances $\mathbf{T} = \{t_1, \dots, t_{N_s}\}$:
        $$ t_i = \frac{1}{2} \left( (\dot{T}_i + \dot{T}_{i+1}) + \Delta_{T_i}(\dot{T}_{i+2} - \dot{T}_i) \right) $$
        for $i=1, \dots, N_s$, where $\dot{T}_i$ corresponds to $t'_i$ and indices are mapped appropriately from $\dot{\mathbf{T}}$ [S1].
6.  **Auxiliary Light-Field Rendering (AVR):**
    *   Approximate Volume Rendering Equation (VRE) using projected colors $\mathbf{c}^k_{p_i}$ and weights $W, M$ [S1].
    *   Compute sub-light-field view $k$:
        $$ \hat{\mathbf{c}}^k_{avr} = \sum_{i=1}^{N_s} W_i \mathbf{c}^k_{p_i} $$
    *   Aggregate to final auxiliary color $\hat{\mathbf{c}}_f$:
        $$ \hat{\mathbf{c}}_f = \sum_{k=1}^{N_n} M_k \hat{\mathbf{c}}^k_{avr} $$
    *   [S1]
7.  **Shading Network Query:**
    *   Query $F_{\theta_s}$ at points $\mathbf{r}(t_i)$ for $i=1, \dots, N_s$ [S1].
    *   Obtain densities $\sigma_i$ and colors $\mathbf{c}_i$ [S1].
8.  **Opacity Adjustment:**
    *   Adjust opacities $\alpha_i$ using $A_t$ and $B_t$ from $F_{\theta_c}$ to compensate for sparse sampling [S1]. The standard opacity is $\alpha_i = 1 - e^{-\sigma_i(t_{i+1}-t_i)}$, which is scaled and shifted by the predicted parameters [S1].
9.  **Volumetric Rendering:**
    *   Render final color $\hat{\mathbf{c}}(\mathbf{r})$ using alpha compositing with adjusted opacities $\hat{\alpha}_i$:
        $$ \hat{\mathbf{c}}(\mathbf{r}) = \sum_{i=1}^{N_s} \left( \prod_{j=1}^{i-1} (1 - \hat{\alpha}_j) \right) \hat{\alpha}_i \mathbf{c}_i $$
    *   [S1]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class ProNeRF:
    def __init__(self, N_s=8, N_pr=48, N_n=5, t_n=0.2, t_f=6.0):
        self.N_s = N_s
        self.N_pr = N_pr
        self.N_n = N_n
        self.t_n = t_n
        self.t_f = t_f
        self.F_theta_c = CoarseMLP()
        self.F_theta_f = FeatureMLP()
        self.F_theta_s = ShadingMLP()
        self.F_theta_m = PruningMLP()

    def encode_ray(self, r_o, r_d):
        t_nf = torch.linspace(self.t_n, self.t_f, self.N_pr, device=r_o.device).unsqueeze(0).expand(r_o.shape[0], -1)
        term1 = r_d
        term2 = r_o + r_d * t_nf
        term3 = (r_o + r_d * t_nf) * r_d
        r_pr = torch.cat([term1, term2.view(r_o.shape[0], -1), term3.view(r_o.shape[0], -1)], dim=1)
        return r_pr

    def project_to_reference_views(self, coarse_points, ref_cameras, ref_images):
        # Standard perspective projection and bilinear sampling [G]
        projections = []
        for k in range(self.N_n):
            cam = ref_cameras[k]
            img = ref_images[k]
            # Project 3D points to 2D image coordinates
            u, v = self._world_to_image(coarse_points, cam)
            # Clamp to image bounds
            u = torch.clamp(u, 0, img.shape[2] - 1)
            v = torch.clamp(v, 0, img.shape[1] - 1)
            # Bilinear sampling
            colors = self._bilinear_sample(img, u, v)
            projections.append(colors)
        return torch.stack(projections, dim=2)

    def _world_to_image(self, points, cam):
        # Standard projection using camera intrinsics/extrinsics [G]
        pass

    def _bilinear_sample(self, img, u, v):
        # Standard bilinear interpolation [G]
        pass

    def forward(self, r_o, r_d, ref_cameras, ref_images, use_pruning=False):
        r_pr = self.encode_ray(r_o, r_d)
        out_c = self.F_theta_c(r_pr)
        T_prime = out_c[:, :self.N_s]
        A_t = out_c[:, self.N_s:self.N_s+1]
        B_t = out_c[:, self.N_s+1:self.N_s+2]
        c_hat_c = out_c[:, self.N_s+2:self.N_s+5]

        coarse_points = r_o.unsqueeze(1) + r_d.unsqueeze(1) * T_prime.unsqueeze(2)
        projections = self.project_to_reference_views(coarse_points, ref_cameras, ref_images)

        proj_flat = projections.view(projections.shape[0], -1)
        input_f = torch.cat([r_pr, proj_flat], dim=1)
        out_f = self.F_theta_f(input_f)
        Delta_T = out_f[:, :self.N_s]
        W = torch.softmax(out_f[:, self.N_s:self.N_s+self.N_s], dim=1)
        M = torch.sigmoid(out_f[:, self.N_s+self.N_s:self.N_s+self.N_s+self.N_n])

        t_n_vec = torch.full((r_o.shape[0], 1), self.t_n, device=r_o.device)
        t_f_vec = torch.full((r_o.shape[0], 1), self.t_f, device=r_o.device)
        Dot_T = torch.cat([t_n_vec, T_prime, t_f_vec], dim=1)

        T_i = Dot_T[:, :self.N_s]
        T_i_plus_1 = Dot_T[:, 1:self.N_s+1]
        T_i_plus_2 = Dot_T[:, 2:self.N_s+2]
        T_refined = 0.5 * ((T_i + T_i_plus_1) + Delta_T * (T_i_plus_2 - T_i))

        W_exp = W.unsqueeze(2)
        c_avr_k = torch.sum(projections * W_exp, dim=1)
        M_exp = M.unsqueeze(2)
        c_hat_f = torch.sum(c_avr_k * M_exp, dim=1)

        points_refined = r_o.unsqueeze(1) + r_d.unsqueeze(1) * T_refined.unsqueeze(2)
        shading_out = self.F_theta_s(points_refined)
        sigma = shading_out[:, :, 0]
        c_i = shading_out[:, :, 1:4]

        t_next = torch.cat([T_refined[:, 1:], t_f_vec], dim=1)
        dt = t_next - T_refined
        alpha = 1.0 - torch.exp(-sigma * dt)
        # Opacity adjustment using A_t and B_t [S1]
        alpha = alpha * A_t + B_t

        transmittance = torch.ones_like(alpha)
        for i in range(self.N_s):
            if i > 0:
                transmittance[:, i] = transmittance[:, i-1] * (1 - alpha[:, i-1])
            term = transmittance[:, i] * alpha[:, i]
            c_i_i = c_i[:, i, :]
            if i == 0:
                c_hat = term.unsqueeze(1) * c_i_i
            else:
                c_hat = c_hat + term.unsqueeze(1) * c_i_i

        if use_pruning:
            # Pruning logic [S1]
            error = torch.abs(c_hat_f - c_hat)
            use_fast = error < 0.05 # Threshold [G]
            c_final = torch.where(use_fast, c_hat_f, c_hat)
            return c_final, c_hat_c, c_hat_f
        return c_hat, c_hat_c, c_hat_f, T_refined, alpha

    def train_step(self, r_o, r_d, gt_color, ref_cameras, ref_images, iteration):
        c_hat, c_hat_c, c_hat_f = self.forward(r_o, r_d, ref_cameras, ref_images)
        loss = torch.mean((c_hat - gt_color)**2)
        if iteration < 400000:
            loss += torch.mean((c_hat_c - gt_color)**2) + torch.mean((c_hat_f - gt_color)**2)
        if iteration % 2 == 0: # Exploration pass
            # Dense sampling, noise, update F_theta_s only [S1]
            pass
        else: # Exploitation pass
            # Sparse sampling, update all [S1]
            pass
        return loss

class CoarseMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(3 + 6*48, 256) for _ in range(6)])
        self.elu = nn.ELU()
    def forward(self, x):
        for layer in self.layers:
            x = self.elu(layer(x))
        return x

class FeatureMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(3 + 6*48 + 48*5*3, 256) for _ in range(6)])
        self.elu = nn.ELU()
    def forward(self, x):
        for layer in self.layers:
            x = self.elu(layer(x))
        return x

class ShadingMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(3, 256) for _ in range(8)])
        self.elu = nn.ELU()
    def forward(self, x):
        for layer in self.layers:
            x = self.elu(layer(x))
        return x

class PruningMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(3 + 6*48, 256) for _ in range(6)])
        self.elu = nn.ELU()
    def forward(self, x):
        for layer in self.layers:
            x = self.elu(layer(x))
        return x
```

### Parameters
*   **Training Iterations:** $7 \times 10^5$ [S1].
*   **Auxiliary Loss Duration:** Active for first $4 \times 10^5$ iterations ($\lambda=1$), then $\lambda=0$ [S1].
*   **Batch Size:** $N_r = 4,096$ rays [S1].
*   **Learning Rate:** $5 \times 10^{-4}$, exponentially decayed [S1].
*   **Plücker Points:** $N_{pr} = 48$ [S1].
*   **Max Exploration Samples:** $N = 64$ [S1].
*   **Reference Views:** Fixed subset $N_n$ [S1].

### Edge Cases and Pitfalls
*   **Precision:** The method relies on accurate color-to-ray projections [S1].
*   **Pruning:** ProNeRF-8 prune adds 3.3 MB memory overhead [S1].
*   **Auxiliary Loss:** Removing the auxiliary loss $l_a$ causes an almost 1 dB drop in PSNR [S1].
*   **Encoding:** Removing Plücker ray-point encoding causes an almost 0.5 dB PSNR drop [S1].

## Operating characteristics
*   **Speed:** ProNeRF is 15–23× faster than vanilla NeRF [S1]. ProNeRF-8 is >20× faster, ProNeRF-12 is ~15× faster [S1]. ProNeRF-8 prune is 23% faster than standard ProNeRF-8 [S1].
*   **Quality:** ProNeRF-12 achieves 0.65 dB higher PSNR than NeRF [S1]. ProNeRF-8 achieves 0.28 dB higher PSNR than NeRF [S1]. ProNeRF-12 achieves 0.95 dB higher PSNR than HyperReel [S1].
*   **Memory:** Similar to NeRF [S1]. ProNeRF-32 uses 6.3 MB [S1]. Pruning adds 3.3 MB [S1].
*   **Scaling:** Uses a fixed number of reference views for projection, ensuring consistent memory footprint regardless of the total number of training views [S1].
*   **Strengths:** High quality with very few samples; fast inference; consistent memory usage [S1].
*   **Limitations:** Requires careful training with alternating exploration/exploitation; pruning adds complexity [S1].

## Background
ProNeRF was proposed by authors publishing in IEEE Access [S1]. It addresses the quality degradation in sampler-based methods compared to vanilla NeRF and the high memory requirements of generalizable radiance fields like IBRNet and NeuRay [S1]. It is evaluated on LLFF and Blender datasets [S1].

## Sources
[S1] ProNeRF: Learning Efficient Projection-Aware Ray Sampling for Fine-Grained Implicit Neural Radiance Fields, https://doi.org/10.1109/access.2024.3390753, fetched 2026-10-30
