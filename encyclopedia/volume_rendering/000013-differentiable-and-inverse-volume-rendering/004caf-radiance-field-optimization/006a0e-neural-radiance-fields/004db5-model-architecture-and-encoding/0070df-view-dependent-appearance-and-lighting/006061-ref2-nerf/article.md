# REF2-NeRF

Also called: Reflection and Refraction aware Neural Radiance Field

## Overview
REF2-NeRF is a NeRF-based modeling method for scenes containing transparent objects, specifically glass cases, that models refraction and reflection using elements dependent and independent of the viewer's perspective [S1]. It estimates surfaces where refraction occurs and separates direct and reflected light components, enabling accurate synthesis of new viewpoint images in complex transparent environments [S1]. Unlike methods that assume straight light rays or only handle reflections, REF2-NeRF handles both refraction and reflection in scenes with multiple transparent objects by using two independent MLPs: a glass network for refraction offsets and a decomposition NeRF for rendering [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Multiple images $\{I_k\}$ ($k = 1, 2, ..., n$) taken from different viewpoints, where $n$ is the number of input images [S1]. Camera poses must be predetermined [S1].
*   **Output:** Rendered pixel color $C(\mathbf{r})$ for a ray $\mathbf{r}$, and estimated refraction parameters [S1].

**Data Structures and Network Layout:**
The method uses four main neural network components:
1.  **Glass Network ($\Theta_{gl}$):** An MLP that takes positional encoded position $\Gamma(\mathbf{x})$ and view direction $\Gamma(\mathbf{d})$ as input [S1]. It outputs glass density $\sigma_{gl}(\mathbf{x})$ and an offset vector $\Delta \mathbf{x}(\mathbf{x}, \mathbf{d})$ [S1].
2.  **Decomposition NeRF ($\Theta_{nf}$):** An MLP that takes positional encoded adjusted position $\Gamma(\mathbf{x}')$ and view direction $\Gamma(\mathbf{d})$ as input [S1]. It outputs view-independent density $\sigma_{vi}$, view-independent color $\mathbf{c}_{vi}$, view-dependent density $\sigma_{vd}$, and a view-dependent feature vector $\mathbf{f}_{vd}$ [S1]. The feature vector dimension $\theta$ is 64 [S1].
3.  **Decoder MLP ($\Theta_{dc}$):** Takes the rendered feature vector $\mathbf{F}_{vd}(\mathbf{r})$ as input and outputs the reflection color $\mathbf{C}_{vd}(\mathbf{r})$ [S1].
4.  **Gate MLP ($\Theta_{gt}$):** Takes the rendered feature vector $\mathbf{F}_{vd}(\mathbf{r})$ as input and outputs a blending parameter $\alpha(\mathbf{r})$ [S1].

**Sampling Strategy:**
1.  **Coarse Sampling:** 128 points are sampled at uniform intervals along the ray [S1].
2.  **Fine Sampling:**
    *   64 points are hierarchically sampled based on coarse density [S1].
    *   32 points are sampled using glass density $\sigma_{gl}$ [S1].
    *   32 points are sampled using view-independent density $\sigma_{vi}$ [S1].
    *   Total points for the fine model: 192 [S1].

**Rendering Steps:**
For a ray $\mathbf{r}$ with $N$ sampled points $\mathbf{x}_i$:

1.  **Refraction Offset Calculation:**
    Compute the glass weight $w_i$ for each point $i$ using glass density $\sigma_{gl,i}$ and distance $\delta_{gl,i}$ between adjacent points [S1]:
    $$ w_i = T_i (1 - \exp(-\sigma_{gl,i} \delta_{gl,i})) $$
    $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_{gl,j} \delta_{gl,j}\right) $$
    where $T_i$ is the transmittance from previous points [S1].
    Calculate the adjusted position $\mathbf{x}'_i$ by cumulatively adding the weighted offset along the ray [S1]:
    $$ \mathbf{x}'_i = \mathbf{x}_i + \sum_{j=1}^{i} w_j \Delta \mathbf{x}_j $$

2.  **View-Independent Rendering:**
    Perform volume rendering on the adjusted positions $\mathbf{x}'_i$ using view-independent density $\sigma_{vi}$ and color $\mathbf{c}_{vi}$ to get view-independent color $\mathbf{C}_{vi}(\mathbf{r})$ [S1]:
    $$ \mathbf{C}_{vi}(\mathbf{r}) = \sum_{i=1}^{N} T_{vi,i} (1 - \exp(-\sigma_{vi,i} \delta_{vi,i})) \mathbf{c}_{vi,i} $$
    The transmittance $T_{vi,i}$ calculation follows the same logic as Eq. 4 (using $\sigma_{vi}$) [S1]. Note that the view-independent component does not require the view direction [S1].

3.  **View-Dependent Feature Rendering:**
    Perform volume rendering on adjusted positions $\mathbf{x}'_i$ and view directions $\mathbf{d}$ using view-dependent density $\sigma_{vd}$ and feature vector $\mathbf{f}_{vd}$ to get feature vector $\mathbf{F}_{vd}(\mathbf{r})$ [S1]:
    $$ \mathbf{F}_{vd}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_{vd,i} \delta_{vd,i})) \mathbf{f}_i $$
    [S1]

4.  **View-Dependent Color and Blending:**
    Decode the rendered feature vector $\mathbf{F}_{vd}$ into reflection color $\mathbf{C}_{vd}$ using decoder MLP $\Theta_{dc}$ [S1]:
    $$ \mathbf{C}_{vd}(\mathbf{r}) = F_{\Theta_{dc}}(\mathbf{F}_{vd}(\mathbf{r})) $$
    Determine blending parameter $\alpha$ using gate MLP $\Theta_{gt}$ [S1]:
    $$ \alpha(\mathbf{r}) = F_{\Theta_{gt}}(\mathbf{F}_{vd}(\mathbf{r})) $$
    [S1]

5.  **Final Image Composition:**
    The final pixel color $\mathbf{C}(\mathbf{r})$ is the sum of the view-independent color and the blended view-dependent color [S1]:
    $$ \mathbf{C}(\mathbf{r}) = \mathbf{C}_{vi}(\mathbf{r}) + \alpha(\mathbf{r})\mathbf{C}_{vd}(\mathbf{r}) $$
    [S1]

**Training and Loss:**
The total loss $\mathcal{L}$ is the sum of the rendering loss $\mathcal{L}_{render}$ and a regularization loss $\mathcal{L}_{offset}$ [S1]:
$$ \mathcal{L} = \mathcal{L}_{render} + \epsilon \mathcal{L}_{offset} $$
[ S1]

*   **Rendering Loss:** L2 distance between rendered color $\mathbf{C}(\mathbf{r})$ and input image $\bar{\mathbf{C}}(\mathbf{r})$ over a batch of sampled rays $\mathcal{R}$ [S1]:
    $$ \mathcal{L}_{render} = \sum_{\mathbf{r} \in \mathcal{R}} \|\bar{\mathbf{C}}(\mathbf{r}) - \mathbf{C}(\mathbf{r})\|^2 $$
    [S1]

*   **Regularization Loss:** L2 regularization on the offset $\Delta \mathbf{x}$ to prevent biased learning [S1]:
    $$ \mathcal{L}_{offset} = \sum_{\mathbf{x}, \mathbf{d}} (\Delta \mathbf{x})^2 $$
    [S1]

**Parameters:**
*   Regularization Weight ($\epsilon$): $10^{-5}$ [S1].
*   Feature Vector Dimension ($\theta$): 64 [S1].
*   Training Iterations: 200,000 [S1].
*   Rays per Iteration: 1,024 pixels [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def positional_encoding(x, num_freq_bands=6):
    """Standard NeRF positional encoding. x: (..., 3) -> (..., 3 + 6*2*3)"""
    scales = 2 ** torch.arange(num_freq_bands, device=x.device)
    shaped_x = x[..., None, :] * scales[:, None]
    encoded = torch.sin(shaped_x)
    encoded = torch.cat([encoded, shaped_x[..., 1::2]], dim=-1)
    return torch.cat([x, encoded], dim=-1)

class GlassNetwork(nn.Module):
    def __init__(self, input_dim_pe, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim_pe * 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 4) # 1 for sigma_gl, 3 for delta_x
        )
    def forward(self, x, d):
        pe_x = positional_encoding(x)
        pe_d = positional_encoding(d)
        out = self.net(torch.cat([pe_x, pe_d], dim=-1))
        return out[..., :1], out[..., 1:]

class DecompNeRF(nn.Module):
    def __init__(self, input_dim_pe, feature_dim=64, hidden_dim=256):
        super().__init__()
        self.feature_dim = feature_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim_pe * 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 5 + feature_dim) # sigma_vi, c_vi, sigma_vd, f_vd
        )
    def forward(self, x_prime, d):
        pe_x = positional_encoding(x_prime)
        pe_d = positional_encoding(d)
        out = self.net(torch.cat([pe_x, pe_d], dim=-1))
        return out[..., :1], out[..., 1:4], out[..., 4:5], out[..., 5:]

class DecoderMLP(nn.Module):
    def __init__(self, feature_dim=64, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )
    def forward(self, f_vd): return self.net(f_vd)

class GateMLP(nn.Module):
    def __init__(self, feature_dim=64, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, f_vd): return torch.sigmoid(self.net(f_vd))

def volume_render(sigma, delta, rgb_or_feat):
    """Standard volume rendering. sigma: (N,), delta: (N,), rgb_or_feat: (N, C)"""
    alpha = 1.0 - torch.exp(-sigma * delta)
    T = torch.cumprod(torch.exp(-sigma * delta), dim=0)
    T = torch.cat([torch.ones_like(T[..., :1]), T[..., :-1]], dim=-1)
    return torch.sum(T[..., None] * alpha[..., None] * rgb_or_feat, dim=0), T

def render_ray(x, d, glass_net, decomp_net, decoder, gate):
    """x: (N, 3), d: (N, 3)"""
    # 1. Glass Network
    sigma_gl, delta_x = glass_net(x, d)
    # 2. Refraction weights & adjusted positions
    delta_gl = torch.norm(torch.diff(x, dim=-2), dim=-1)
    delta_gl = torch.cat([delta_gl, delta_gl[-1:]], dim=0)
    exp_term = torch.exp(-sigma_gl * delta_gl)
    T_gl = torch.cat([torch.ones_like(exp_term[..., :1]), torch.cumprod(exp_term, dim=0)[:-1]], dim=-1)
    w = T_gl * (1.0 - exp_term)
    cumulative_offsets = torch.cumsum(w[..., None] * delta_x, dim=0)
    x_prime = x + cumulative_offsets

    # 3. Fine sampling would happen here in practice.
    # For this implementation, we assume x_prime and d are the fine samples.
    # 4. Decomp NeRF
    sigma_vi, c_vi, sigma_vd, f_vd = decomp_net(x_prime, d)
    # 5. View-Independent Rendering
    delta_vi = torch.norm(torch.diff(x_prime, dim=-2), dim=-1)
    delta_vi = torch.cat([delta_vi, delta_vi[-1:]], dim=0)
    c_vi_rendered, _ = volume_render(sigma_vi, delta_vi, c_vi)
    # 6. View-Dependent Feature Rendering
    f_vd_rendered, _ = volume_render(sigma_vd, delta_vi, f_vd)
    # 7. Decode & Gate
    c_vd = decoder(f_vd_rendered)
    alpha = gate(f_vd_rendered)
    # 8. Composition
    c_final = c_vi_rendered + alpha * c_vd
    return c_final, sigma_gl, delta_x, c_vi_rendered, c_vd

def train_step(rays_o, rays_d, gt_rgb, glass_net, decomp_net, decoder, gate, epsilon=1e-5):
    """rays_o: (N_rays, 3), rays_d: (N_rays, 3), gt_rgb: (N_rays, 3)"""
    # Coarse sampling: 128 points
    t_coarse = torch.linspace(0.0, 1.0, 128, device=rays_o.device)
    z_vals_coarse = rays_o[..., None, :] + t_coarse[..., None] * rays_d[..., None, :]
    z_vals_coarse = z_vals_coarse.view(-1, 3)
    d_coarse = rays_d[..., None, :].expand(-1, 128, -1).view(-1, 3)

    pred_rgb, sigma_gl, delta_x, _, _ = render_ray(z_vals_coarse, d_coarse, glass_net, decomp_net, decoder, gate)
    pred_rgb = pred_rgb.view(-1, 3)

    l_render = torch.mean((pred_rgb - gt_rgb) ** 2)
    l_offset = torch.mean(delta_x ** 2)
    loss = l_render + epsilon * l_offset
    return loss
```

## Operating characteristics
*   **Time Complexity:** Training requires 200,000 iterations [S1]. On an Nvidia RTX 4080 GPU, training takes approximately 10 hours per scene [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** The method accurately models both glass refraction and the overall scene, including multiple transparent objects [S1]. It successfully separates direct and reflection components [S1].
*   **Strengths:** Handles scenes with multiple glass objects (e.g., glass showcases) where other methods fail [S1]. Simpler than MS-NeRF for reciprocal reflections from multiple glass plates [S1]. More accurate than LB-NeRF by estimating refraction surfaces and offsets simultaneously [S1].
*   **Limitations:** Requires predetermined camera poses, which are difficult to acquire in scenes with glass objects [S1]. Relies on a robotic arm for data acquisition in experiments [S1].
*   **When to use:** Scenes containing transparent objects like glass cases with multiple reflections and refractions [S1].
*   **When not to use:** Scenes without transparent objects where standard NeRF suffices, or when camera poses are unknown and cannot be acquired via robotic arm [S1].

## Background
REF2-NeRF was proposed in 2024 by authors publishing in the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS) [S1]. It addresses the challenge of modeling scenes with multiple glass objects, such as objects in a glass showcase, where accurate modeling is difficult due to multiple reflection and refraction effects [S1]. It builds upon LB-NeRF, which simplifies refraction as an offset, by introducing view-independent density and view-dependent offset fields [S1]. It also differs from MS-NeRF, which uses multiple explicit spaces for mirrors, by using a single view-dependent feature field to handle complex reciprocal reflections [S1].

## Sources
[S1] REF2-NeRF: Reflection and Refraction aware Neural Radiance Field, https://doi.org/10.1109/iros58592.2024.10801830, fetched 2026-11-08
