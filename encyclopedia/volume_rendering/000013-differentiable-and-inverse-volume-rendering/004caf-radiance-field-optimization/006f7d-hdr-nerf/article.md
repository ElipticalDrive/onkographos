# HDR-NeRF
Also called: High Dynamic Range Neural Radiance Fields, Volumetric HDR Lighting Map

## Overview
HDR-NeRF is a method for high dynamic range (HDR) view synthesis that recovers an HDR radiance field from a set of low dynamic range (LDR) training images captured with variable exposure times [S2]. It solves the problem of limited sensor dynamic range by modeling the physical imaging process as two implicit functions: a radiance field that encodes scene radiance (values from 0 to $+\infty$) and a learned tone mapper that predicts pixel values from radiance and exposure time [S2]. Unlike baseline NeRF, which is limited to low dynamic range outputs, HDR-NeRF enables the generation of novel HDR views and novel LDR views under arbitrary exposures, while avoiding the ghost artifacts common in traditional multi-exposure stack-based HDR synthesis when the camera is hand-held [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of LDR images $\{I_i\}$ captured from various camera poses $P_i$ with known exposure times $\Delta t_i$ [S2]. The exposure is defined as the product of exposure time and radiance [S2].
*   **Outputs:** An HDR radiance field capable of rendering novel views at arbitrary exposure times, producing both HDR radiance values and tone-mapped LDR pixel values [S2].

**Data Structures:**
The method consists of two neural network modules [S2]:
1.  **Radiance Field ($F$):** An eight-layer Multi-Layer Perceptron (MLP) with 256 channels per layer [S2]. It maps a 5D input (ray origin $\mathbf{o}=(x,y,z)$ and ray direction $\mathbf{d}=(\theta,\phi)$) to a 4D output: HDR radiance $\mathbf{e} \in [0, \infty)$ and density $\sigma$ [S2].
2.  **Tone Mapper:** Three separate one-layer MLPs, each with 128 channels [S2]. These process the Red, Green, and Blue channels independently because RGB channels are tone-mapped with different Camera Response Functions (CRFs) [S2]. The tone mapper takes the radiance $\mathbf{e}$ and exposure time $\Delta t$ as inputs to predict the final pixel color $\mathbf{c}$ [S2].

**Positional Encoding:**
To handle high-frequency variations in color and geometry, positional encoding is applied to the ray origins and ray directions, identical to the baseline NeRF strategy [S1, S2].

**Sampling Strategy:**
The method optimizes two models: a coarse model and a fine model, where densities from the coarse model bias the sampling of the fine model [S2]. The coarse model samples 64 points along each ray [S2]. The fine model samples 128 points for synthetic datasets and 64 points for real-world datasets [S2].

**Formulas:**
The expected color $\widehat{C}(\mathbf{r})$ of a ray $\mathbf{r}$ is computed via volume rendering [S2]:

$$
\widehat{C}(\mathbf{r}) = \int_{s_n}^{s_f} T(s) \sigma(\mathbf{r}(s)) \mathbf{c}(\mathbf{r}(s), \mathbf{d}) \, ds \quad (1)
$$

where $s_n$ and $s_f$ are the near and far boundaries of the ray, and $T(s)$ is the accumulated transmittance [S2]:

$$
T(s) = \exp \left( - \int_{s_p}^s \sigma(\mathbf{r}(p)) \, dp \right) \quad (2)
$$

The radiance field $F$ outputs the HDR radiance $\mathbf{e}$ and density $\sigma$ [S2]:

$$
(\mathbf{e}(\mathbf{r}), \sigma(\mathbf{r})) = F(\mathbf{r}) \quad (5)
$$

The tone mapper models the Camera Response Function (CRF) [S2]. The relationship between pixel value $Z$, irradiance $H$ (approximated as radiance $\mathbf{e}$), and exposure time $\Delta t$ is [S2]:

$$
Z = f(H\Delta t) \quad (4)
$$

The optimization operates in the logarithmic radiance domain by assuming the tone mapper is monotonic and invertible [S2]. Assuming the tone mapper $f$ is monotonic and invertible, the color prediction for a specific channel is derived from [S2]:

$$
\ln f^{-1}(\mathbf{c}(\mathbf{r}, \Delta t)) = \ln \mathbf{e}(\mathbf{r}) + \ln \Delta t(\mathbf{r}) \quad (7)
$$

**Loss Function:**
The total loss $\mathcal{L}$ is a combination of Color Reconstruction Loss ($\mathcal{L}_c$) and Unit Exposure Loss ($\mathcal{L}_u$) [S2]:

$$
\mathcal{L} = \mathcal{L}_c + \lambda_u \mathcal{L}_u \quad (13)
$$

1.  **Color Reconstruction Loss ($\mathcal{L}_c$):** Minimizes the Mean Squared Error (MSE) between the rendered LDR views and the ground truth LDR views for both coarse and fine models [S2]:

$$
\mathcal{L}_c = \sum_{\mathbf{r} \in \mathcal{R}(\mathbf{P})} \left( \|\widehat{C}_c(\mathbf{r}, \Delta t) - C(\mathbf{r}, \Delta t)\|_2^2 + \|\widehat{C}_f(\mathbf{r}, \Delta t) - C(\mathbf{r}, \Delta t)\|_2^2 \right)
$$

where $\mathcal{R}(\mathbf{P})$ is the set of camera rays at target position $\mathbf{P}$, and $C(\mathbf{r}, \Delta t)$ is the ground truth pixel value [S2].

2.  **Unit Exposure Loss ($\mathcal{L}_u$):** Constrains the tone mapper output $g(0)$ to a constant $C_0$ to fix the scale factor [S2]. This assumes pixels with value $C_0$ correspond to unit exposure [S2]:

$$
\mathcal{L}_u = \|g(0) - C_0\|_2^2
$$

The weight $\lambda_u$ is fixed at 0.5 [S2]. The constant $C_0$ is set to 0.5 for real scenes (midway of pixel values) and to $C_{GT_0}$ (the pixel value of the ground truth CRF when input logarithm radiance is 0) for synthetic scenes [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def pos_enc(x, min_deg=0, max_deg=10, include_input=True):
    """Standard NeRF positional encoding [G]."""
    scales = torch.tensor([2**i for i in range(min_deg, max_deg)])
    xb = torch.reshape((x.float()[:, None, :] * scales[None, :, None]), (x.shape[0], -1, x.shape[1]))
    freq_bands = 2 * torch.pi * xb
    enc = torch.cat((torch.sin(freq_bands), torch.cos(freq_bands)), dim=-1)
    if include_input: enc = torch.cat((x, enc), dim=-1)
    return enc

class RadianceFieldMLP(nn.Module):
    """Eight-layer MLP with 256 channels [S2]."""
    def __init__(self):
        super().__init__()
        layers = []
        for i in range(8):
            in_ch = 5 if i == 0 else 256
            layers.append(nn.Linear(in_ch, 256))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(256, 4))
        self.net = nn.Sequential(*layers)
    def forward(self, xyz_dir):
        out = self.net(xyz_dir)
        return out[:, :3], out[:, 3] # e, sigma

class ToneMapperMLP(nn.Module):
    """One-layer MLP with 128 channels [S2]."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, log_e, log_dt):
        return self.net(torch.cat([log_e, log_dt], dim=1))

def volume_rendering(rays_o, rays_d, near, far, radiance_field, tone_mapper_r, tone_mapper_g, tone_mapper_b, dt, num_samples, coarse_weights=None):
    """Renders a ray using discrete volume integration [S2]."""
    t_vals = torch.linspace(0., 1., num_samples)
    z_vals = near * (1. - t_vals) + far * t_vals
    if coarse_weights is not None:
        z_vals_mid = (z_vals[:-1] + z_vals[1:]) / 2.0
        z_vals = torch.cat([z_vals[:1], z_vals_mid, z_vals[-1:]], dim=-1)
        z_vals = z_vals * coarse_weights + (1. - coarse_weights) * z_vals

    pts = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals.unsqueeze(2)
    pts_flat = pts.reshape(-1, 3)
    pts_enc = pos_enc(pts_flat)
    rays_d_enc = pos_enc(rays_d)
    input_pts = torch.cat([pts_enc, rays_d_enc.unsqueeze(1).expand(-1, num_samples, -1)], dim=-1)
    input_pts = input_pts.reshape(pts.shape[0], -1, input_pts.shape[1])

    e, sigma = radiance_field(input_pts)

    deltas = z_vals[1:] - z_vals[:-1]
    deltas = torch.cat([deltas, torch.full_like(deltas[:, :1], 1e10)], dim=-1)

    alphas = 1.0 - torch.exp(-sigma * deltas.unsqueeze(-1))
    transmittances = torch.cumprod(1.0 - alphas + 1e-10, dim=1)
    transmittances = torch.cat([torch.ones_like(transmittances[:, :1]), transmittances], dim=1)
    weights = alphas * transmittances[:, :-1]

    log_e = torch.log(e + 1e-8)
    log_dt = torch.log(torch.tensor(dt) + 1e-8).expand(log_e.shape[0], 1)
    log_c_r = tone_mapper_r(torch.cat([log_e[:,:,0:1], log_dt], dim=1))
    log_c_g = tone_mapper_g(torch.cat([log_e[:,:,1:2], log_dt], dim=1))
    log_c_b = tone_mapper_b(torch.cat([log_e[:,:,2:3], log_dt], dim=1))
    c = torch.exp(torch.cat([log_c_r, log_c_g, log_c_b], dim=2))

    C = torch.sum(weights.unsqueeze(-1) * c, dim=1)
    return C, sigma, weights

def train_step(rays_o, rays_d, near, far, gt_colors, dt, radiance_field, tone_mapper_r, tone_mapper_g, tone_mapper_b):
    """Single training step [S2]."""
    C_coarse, sigma_coarse, weights_coarse = volume_rendering(rays_o, rays_d, near, far, radiance_field, tone_mapper_r, tone_mapper_g, tone_mapper_b, dt, 64)
    C_fine, sigma_fine, _ = volume_rendering(rays_o, rays_d, near, far, radiance_field, tone_mapper_r, tone_mapper_g, tone_mapper_b, dt, 128, weights_coarse)

    loss_c = torch.sum((C_coarse - gt_colors)**2) + torch.sum((C_fine - gt_colors)**2)

    g_r = tone_mapper_r(torch.cat([torch.zeros(1, 1), torch.zeros(1, 1)], dim=1))
    g_g = tone_mapper_g(torch.cat([torch.zeros(1, 1), torch.zeros(1, 1)], dim=1))
    g_b = tone_mapper_b(torch.cat([torch.zeros(1, 1), torch.zeros(1, 1)], dim=1))
    C0 = 0.5
    loss_u = (g_r - C0)**2 + (g_g - C0)**2 + (g_b - C0)**2

    return loss_c + 0.5 * loss_u
```

**Edge Cases and Pitfalls:**
*   **High-Frequency Details:** Naively feeding 5D coordinates into the MLP results in renderings that struggle to represent high-frequency variation in color and geometry; positional encoding is required [S2].
*   **Ghost Artifacts:** Traditional multi-exposure HDR methods produce ghost artifacts when the camera is hand-held or the scene is dynamic. HDR-NeRF handles varying camera poses implicitly through the radiance field, avoiding this issue [S2].
*   **Channel-Specific CRFs:** RGB channels are tone-mapped with different CRFs. Using a single MLP for all channels degrades performance; three separate MLPs are necessary [S2].
*   **Scale Ambiguity:** Without the Unit Exposure Loss, the scale of the recovered radiance field is ambiguous. The constraint $g(0)=C_0$ fixes this scale [S2].

## Operating characteristics
*   **Time Complexity:** Training requires 200K iterations on a single NVIDIA V100 GPU, taking approximately one day [S2].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:**
    *   **Synthetic Scenes:** PSNR 39.07, SSIM 0.973, LPIPS 0.026 for LDR-OE (exposures $t_1, t_3, t_5$) [S2].
    *   **Real Scenes:** PSNR 30.37, SSIM 0.944, LPIPS 0.075 for LDR-OE (exposures $t_1, t_3, t_5$) [S2].
*   **Strengths:**
    *   Recovers HDR radiance fields from LDR images without requiring HDR ground truth supervision [S2].
    *   Enables novel view synthesis with arbitrary exposure control [S2].
    *   Handles non-rigid scenes and camera motion better than stack-based methods by learning a continuous 3D representation [S2].
*   **Limitations:**
    *   Requires known exposure times $\Delta t$ for each input image [S2].
    *   Performance on real-world scenes is lower than on synthetic scenes, likely due to unmodeled noise and complex lighting [S2].
    *   Can render novel exposure times, unlike NeRF-W which cannot [S2].

## Background
HDR-NeRF was introduced by Xin Huang, Qi Zhang, Ying Feng, Hongdong Li, Xuan Wang, and Qing Wang, with work conducted during an internship at Tencent AI Lab [S2]. It was published in November 2021 [S1]. The method builds upon the baseline NeRF [S1] and addresses the limitations of NeRF's low dynamic range output and the view-inconsistency of image-based HDR methods [S2]. It differs from "NeRF in the Dark" (RawNeRF), which recovers radiance fields from raw noisy images, by using LDR images with variable exposures [S2]. It also improves upon NeRF-W, which cannot render novel exposure times, by explicitly modeling exposure time $\Delta t$ [S2]. The method was evaluated on a new forward-facing HDR dataset containing synthetic scenes (rendered with Blender) and real-world scenes captured by a digital camera [S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] HDR-NeRF: High Dynamic Range Neural Radiance Fields, https://xhuangcv.github.io/hdr-nerf/, fetched 2026-10-27
