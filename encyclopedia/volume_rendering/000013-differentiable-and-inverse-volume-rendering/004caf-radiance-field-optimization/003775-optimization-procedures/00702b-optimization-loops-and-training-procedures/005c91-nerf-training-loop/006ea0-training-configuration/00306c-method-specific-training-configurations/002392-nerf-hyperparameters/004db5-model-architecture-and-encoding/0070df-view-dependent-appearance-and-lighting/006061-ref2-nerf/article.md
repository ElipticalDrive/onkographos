# REF2-NeRF

Also called: Reflection and Refraction aware Neural Radiance Field

## Overview
REF2-NeRF is a NeRF-based modeling method designed for scenes containing transparent objects, specifically glass cases, where multiple reflection and refraction effects occur [S1]. It solves the problem of accurately synthesizing new viewpoints and estimating refraction surfaces in such environments by modeling refraction and reflection using elements dependent and independent of the viewer's perspective [S1]. Unlike standard NeRF variants that assume straight light rays or handle only reflections, REF2-NeRF simultaneously estimates the position and magnitude of refraction while separating direct (view-independent) and reflected (view-dependent) light components using two independent MLPs: a glass network for refraction offsets and a decomposition NeRF for rendering [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $n$ images $\{I_k\}$ ($k=1, \dots, n$) taken from different viewpoints with predetermined camera poses [S1].
*   **Output:** A rendered image $C(\mathbf{r})$ for a given ray $\mathbf{r}$, and estimated fields for glass density, offsets, and decomposed scene components [S1].

**Data Structures and Network Layout:**
The method employs four main neural networks (MLPs):
1.  **Glass Network ($\Theta_{gl}$):**
    *   **Input:** Concatenated positional encodings of position $\Gamma(\mathbf{x})$ and view direction $\Gamma(\mathbf{d})$ [S1].
    *   **Output:** Glass density $\sigma_{gl} \in \mathbb{R}$ and offset vector $\Delta \mathbf{x} \in \mathbb{R}^3$ [S1].
    *   **Architecture:** Hidden layers $[256, 128]$ per network architecture diagram [S1].
2.  **Decomposition NeRF ($\Theta_{nf}$):**
    *   **Input:** Concatenated positional encodings of adjusted position $\Gamma(\mathbf{x}')$ and view direction $\Gamma(\mathbf{d})$ [S1].
    *   **Output:** View-independent density $\sigma_{vi} \in \mathbb{R}$, view-independent color $\mathbf{c}_{vi} \in \mathbb{R}^3$, view-dependent density $\sigma_{vd} \in \mathbb{R}$, and view-dependent feature vector $\mathbf{f}_{vd} \in \mathbb{R}^\theta$ [S1].
    *   **Architecture:** Hidden layers $[256, 128]$ per network architecture diagram [S1].
3.  **Decoder MLP ($\Theta_{dc}$):**
    *   **Input:** Rendered feature vector $\mathbf{F}_{vd}$ [S1].
    *   **Output:** Reflection color $\mathbf{C}_{vd}$ [S1].
4.  **Gate MLP ($\Theta_{gt}$):**
    *   **Input:** Rendered feature vector $\mathbf{F}_{vd}$ [S1].
    *   **Output:** Blending parameter $\alpha$ [S1].

**Parameters:**
*   Feature vector dimension $\theta = 64$ [S1].
*   Regularization weight $\epsilon = 10^{-5}$ [S1].
*   Sampling points: 128 coarse uniform, 64 fine hierarchical, 32 glass-density based, 32 view-independent-density based. Total fine model points: 192 [S1].

**Numbered Steps:**

1.  **Positional Encoding:** Encode input position $\mathbf{x}$ and view direction $\mathbf{d}$ using hierarchical positional encoding $\Gamma(\cdot)$ [S1].
2.  **Glass Network Forward Pass:** Compute glass density $\sigma_{gl}$ and offset $\Delta \mathbf{x}$ for each sampled point $\mathbf{x}_i$ along ray $\mathbf{r}$:
    $$ F_{\Theta_{gl}} : \Gamma(\mathbf{x}), \Gamma(\mathbf{d}) \rightarrow \sigma_{gl}(\mathbf{x}), \Delta \mathbf{x}(\mathbf{x}, \mathbf{d}) $$
    [S1]
3.  **Refraction Weight Calculation:** Calculate the weight $w_i$ for each sampling point $i$ using glass density $\sigma_{gl,i}$ and distance $\delta_{gl,i}$ between adjacent points. Compute transmittance $T_i$:
    $$ w_i = T_i (1 - \exp(-\sigma_{gl,i} \delta_{gl,i})) $$
    $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_{gl,j} \delta_{gl,j}\right) $$
    [S1]
4.  **Position Adjustment:** Adjust the position $\mathbf{x}'$ of each sample by cumulatively adding the weighted offsets along the ray:
    $$ \mathbf{x}'_i = \mathbf{x}_i + \sum_{j=1}^{i} w_j \Delta \mathbf{x}_j $$
    [S1]
5.  **View-Independent Rendering:** Perform volume rendering on adjusted positions $\mathbf{x}'$ using view-independent density $\sigma_{vi}$ and color $\mathbf{c}_{vi}$ to get view-independent color $\mathbf{C}_{vi}$:
    $$ \mathbf{C}_{vi}(\mathbf{r}) = \sum_{i=1}^{N} T_{vi,i} (1 - \exp(-\sigma_{vi,i} \delta_{vi,i})) \mathbf{c}_{vi,i} $$
    The transmittance $T_{vi,i}$ calculation follows the same cumulative exponential decay as Eq. 4 using $\sigma_{vi}$ [S1].
6.  **View-Dependent Feature Rendering:** Perform volume rendering on adjusted positions $\mathbf{x}'$ and view directions $\mathbf{d}$ using view-dependent density $\sigma_{vd}$ and feature vector $\mathbf{f}_{vd}$ to get feature vector $\mathbf{F}_{vd}$:
    $$ \mathbf{F}_{vd}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_{vd,i} \delta_{vd,i})) \mathbf{f}_i $$
    Here, $T_i$ uses $\sigma_{vd}$ for transmittance calculation [S1].
7.  **View-Dependent Color and Blending:** Decode the rendered feature vector $\mathbf{F}_{vd}$ into reflection color $\mathbf{C}_{vd}$ using decoder MLP $\Theta_{dc}$:
    $$ F_{\Theta_{dc}} : \mathbf{F}_{vd}(\mathbf{r}) \rightarrow \mathbf{C}_{vd}(\mathbf{r}) $$
    Determine blending parameter $\alpha$ using gate MLP $\Theta_{gt}$:
    $$ F_{\Theta_{gt}} : \mathbf{F}_{vd}(\mathbf{r}) \rightarrow \alpha(\mathbf{r}) $$
    [S1]
8.  **Final Image Composition:** The final pixel color $\mathbf{C}(\mathbf{r})$ is the sum of the view-independent color and the blended view-dependent color:
    $$ \mathbf{C}(\mathbf{r}) = \mathbf{C}_{vi}(\mathbf{r}) + \alpha(\mathbf{r}) \mathbf{C}_{vd}(\mathbf{r}) $$
    [S1]

**Loss Function:**
The total loss $\mathcal{L}$ is the sum of the rendering loss $\mathcal{L}_{render}$ (L2 distance between rendered color $\mathbf{C}(\mathbf{r})$ and input image $\bar{\mathbf{C}}(\mathbf{r})$) and a regularization loss $\mathcal{L}_{offset}$:
$$ \mathcal{L}_{render} = \sum_{\mathbf{r} \in R} \|\bar{\mathbf{C}}(\mathbf{r}) - \mathbf{C}(\mathbf{r})\|^2 $$
$$ \mathcal{L}_{offset} = \sum_{\mathbf{x}, \mathbf{d}} (\Delta \mathbf{x})^2 $$
$$ \mathcal{L} = \mathcal{L}_{render} + \epsilon \mathcal{L}_{offset} $$
where $\epsilon = 10^{-5}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class REF2NeRF:
    def __init__(self, num_samples_coarse=128, num_samples_fine=192, feature_dim=64):
        self.num_samples_coarse = num_samples_coarse
        self.num_samples_fine = num_samples_fine
        self.feature_dim = feature_dim
        self.epsilon = 1e-5

        # Initialize MLPs as defined in [S1]
        self.glass_net = GlassNetwork()
        self.decomp_nerf = DecompNeRF(feature_dim=feature_dim)
        self.decoder = DecoderMLP()
        self.gate = GateMLP()

    def forward(self, rays_o, rays_d, near, far):
        B = rays_o.shape[0]
        device = rays_o.device

        # 1. Coarse Sampling: 128 uniform points
        t_coarse = torch.linspace(0, 1, self.num_samples_coarse, device=device)
        t_coarse = t_coarse.unsqueeze(0).expand(B, -1) * (far - near).unsqueeze(1) + near.unsqueeze(1)
        x_coarse = rays_o.unsqueeze(1) + t_coarse.unsqueeze(2) * rays_d.unsqueeze(1)

        # 2. Glass Network Forward Pass (Coarse)
        sigma_gl_coarse, delta_x_coarse = self.glass_net(x_coarse, rays_d)

        # 3. Hierarchical Sampling for Fine Model: 192 points total [S1]
        t_fine = self._sample_fine(t_coarse, sigma_gl_coarse, B, device)
        x_fine = rays_o.unsqueeze(1) + t_fine.unsqueeze(2) * rays_d.unsqueeze(1)

        # 4. Glass Network Forward Pass (Fine)
        sigma_gl_fine, delta_x_fine = self.glass_net(x_fine, rays_d)

        # 5. Refraction Weight & Position Adjustment
        # Calculate interval lengths
        delta_t = torch.diff(t_fine, dim=1)
        delta_t = torch.cat([delta_t, delta_t[:, -1:]], dim=1)

        # Transmittance T_i = exp(-sum_{j=1}^{i-1} sigma_gl_j * delta_t_j)
        sigma_gl_delta = sigma_gl_fine * delta_t
        cum_sigma_gl = torch.cumsum(sigma_gl_delta, dim=1)
        T_gl = torch.exp(-torch.cat([torch.zeros(B, 1, device=device), cum_sigma_gl[:, :-1]], dim=1))

        # Weights w_i = T_i * (1 - exp(-sigma_gl_i * delta_t_i))
        w_fine = T_gl * (1 - torch.exp(-sigma_gl_delta))

        # Cumulative weighted offset: x'_i = x_i + sum_{j=1}^i w_j * delta_x_j [S1]
        weighted_offsets = w_fine.unsqueeze(2) * delta_x_fine
        cumulative_offset = torch.cumsum(weighted_offsets, dim=1)
        x_adjusted = x_fine + cumulative_offset

        # 6. Decomposition NeRF Forward Pass
        sigma_vi, c_vi, sigma_vd, f_vd = self.decomp_nerf(x_adjusted, rays_d)

        # 7. View-Independent Rendering
        sigma_vi_delta = sigma_vi * delta_t
        cum_sigma_vi = torch.cumsum(sigma_vi_delta, dim=1)
        T_vi = torch.exp(-torch.cat([torch.zeros(B, 1, device=device), cum_sigma_vi[:, :-1]], dim=1))
        alpha_vi = 1 - torch.exp(-sigma_vi_delta)
        C_vi = torch.sum(T_vi * alpha_vi * c_vi, dim=1)

        # 8. View-Dependent Feature Rendering
        sigma_vd_delta = sigma_vd * delta_t
        cum_sigma_vd = torch.cumsum(sigma_vd_delta, dim=1)
        T_vd = torch.exp(-torch.cat([torch.zeros(B, 1, device=device), cum_sigma_vd[:, :-1]], dim=1))
        alpha_vd = 1 - torch.exp(-sigma_vd_delta)
        F_vd = torch.sum(T_vd * alpha_vd * f_vd, dim=1)

        # 9. Decode View-Dependent Color and Blending
        C_vd = self.decoder(F_vd)
        alpha_blend = torch.sigmoid(self.gate(F_vd))

        # 10. Final Composition
        C_final = C_vi + alpha_blend * C_vd

        return C_final, sigma_gl_fine, delta_x_fine, sigma_vi, c_vi, sigma_vd, f_vd

    def _sample_fine(self, t_coarse, sigma_gl, B, device):
        """Hierarchical sampling based on cumulative density weights [G]."""
        N = t_coarse.shape[1]
        delta_t = torch.diff(t_coarse, dim=1)
        delta_t = torch.cat([delta_t, delta_t[:, -1:]], dim=1)
        weights = sigma_gl * delta_t
        cum_weights = torch.cumsum(weights, dim=1)
        cum_weights = torch.cat([torch.zeros(B, 1, device=device), cum_weights], dim=1)
        # Normalize to [0, 1]
        cum_weights = cum_weights / (cum_weights[:, -1:] + 1e-8)
        # Sample uniform in [0, 1] and map back to t-space
        u = torch.rand(B, self.num_samples_fine, device=device)
        t_fine = torch.zeros_like(u)
        for i in range(N):
            mask = (u >= cum_weights[:, i:i+1]) & (u < cum_weights[:, i+1:i+2])
            t_fine[mask] = t_coarse[:, i:i+1] + (t_coarse[:, i+1:i+2] - t_coarse[:, i:i+1]) * \
                           (u[mask] - cum_weights[:, i:i+1]) / (cum_weights[:, i+1:i+2] - cum_weights[:, i:i+1] + 1e-8)
        return t_fine

class GlassNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Input: Gamma(x) + Gamma(d). Standard NeRF uses 10 frequencies -> 60 dims [G]
        self.fc1 = nn.Linear(60, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc_sigma = nn.Linear(128, 1)
        self.fc_delta = nn.Linear(128, 3)

    def forward(self, x, d):
        x_enc = self.positional_encoding(x)
        d_enc = self.positional_encoding(d)
        inp = torch.cat([x_enc, d_enc], dim=-1)
        
        h = torch.relu(self.fc1(inp))
        h = torch.relu(self.fc2(h))
        h = torch.relu(self.fc3(h))
        
        sigma = torch.sigmoid(self.fc_sigma(h))
        delta = self.fc_delta(h)
        return sigma, delta

class DecompNeRF(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(60, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc_sigma_vi = nn.Linear(128, 1)
        self.fc_c_vi = nn.Linear(128, 3)
        self.fc_sigma_vd = nn.Linear(128, 1)
        self.fc_f_vd = nn.Linear(128, feature_dim)

    def forward(self, x, d):
        x_enc = self.positional_encoding(x)
        d_enc = self.positional_encoding(d)
        inp = torch.cat([x_enc, d_enc], dim=-1)
        
        h = torch.relu(self.fc1(inp))
        h = torch.relu(self.fc2(h))
        h = torch.relu(self.fc3(h))
        
        sigma_vi = torch.sigmoid(self.fc_sigma_vi(h))
        c_vi = torch.sigmoid(self.fc_c_vi(h))
        sigma_vd = torch.sigmoid(self.fc_sigma_vd(h))
        f_vd = self.fc_f_vd(h)
        
        return sigma_vi, c_vi, sigma_vd, f_vd

class DecoderMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(64, 3)
    def forward(self, f):
        return torch.sigmoid(self.fc(f))

class GateMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(64, 1)
    def forward(self, f):
        return torch.sigmoid(self.fc(f))
```

## Operating characteristics
*   **Time Complexity:** Training requires 200,000 iterations. Each iteration samples rays from 1,024 pixels. Total training time is approximately 10 hours per scene on an Nvidia RTX 4080 GPU [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method accurately models both glass refraction and the overall scene, separating direct and reflected light components. It handles scenes with multiple glass objects (e.g., glass showcases) better than methods assuming straight rays or handling only reflections [S1].
*   **Strengths:** Simultaneous estimation of refraction surfaces and offsets; separation of view-independent and view-dependent components; handles reciprocal reflections from multiple glass plates using a single view-dependent feature field [S1].
*   **Limitations:** Requires predetermined camera poses, which are difficult to acquire in scenes with glass objects (necessitating robotic arms) [S1]. Computationally intensive due to multiple networks and sampling strategies [S1].
*   **When to use:** Scenes with transparent objects like glass cases where both refraction and reflection need to be modeled accurately [S1].
*   **When not to use:** Scenes without transparent objects, or where camera poses are unknown/unstable [S1].

## Background
REF2-NeRF was proposed in 2024 by authors publishing in the IEEE/RSJ IROS conference proceedings [S1]. It builds upon the NeRF framework and addresses limitations of previous methods like LB-NeRF (which simplifies refraction as an offset) and MS-NeRF (which uses multiple explicit spaces for mirrors, becoming complex for reciprocal reflections) [S1]. The method was implemented based on NeRFPytorch [S1].

## Sources
[S1] REF2-NeRF: Reflection and Refraction aware Neural Radiance Field, https://doi.org/10.1109/iros58592.2024.10801830, fetched 2026-11-08
