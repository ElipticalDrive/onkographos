# HeadNerf

Also called: NeRF-based parametric head model

## Overview
HeadNeRF is a NeRF-based parametric head model that integrates neural radiance fields into the parametric representation of the human head to render high-fidelity head images in real-time while supporting direct control over rendering pose and semantic attributes (identity, expression, albedo, illumination) [S1]. It differs from standard NeRF by conditioning the implicit function on disentangled latent codes for shape and appearance, and by employing a 2D neural rendering module to accelerate the volumetric rendering process from seconds per frame to milliseconds [S1]. It builds on [Conditional and Latent Representations](15989-conditional-and-latent-representations.md) by explicitly separating shape conditioning (identity, expression) from appearance conditioning (albedo, illumination) to prevent mutual intervention [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   Latent codes: $z_{id}$ (identity), $z_{exp}$ (expression), $z_{alb}$ (albedo), $z_{ill}$ (illumination) [S1].
    *   Camera parameters $P$: Extrinsic and intrinsic matrices [S1].
    *   3D points $x \in \mathbb{R}^3$ sampled along rays $r(t)$ emitted from the camera center [S1].
*   **Outputs:**
    *   Final rendered image $I \in \mathbb{R}^{3 \times 256 \times 256}$ [S1].

**Data Structures:**
*   **Implicit Function $h_\theta$:** A Multi-Layer Perceptron (MLP) [S1].
*   **Positional Encoding $\gamma(\cdot)$:** Pre-defined NeRF positional encoding applied to input coordinates [S1].
*   **Feature Vector $F(x)$:** High-dimensional vector, $F(x) \in \mathbb{R}^{256}$ [S1].
*   **Low-Resolution Feature Map $I_F$:** Tensor of shape $\mathbb{R}^{256 \times 32 \times 32}$ [S1].
*   **2D Neural Rendering Module $\pi_\psi$:** Composed of 1x1 Conv2D layers and Leaky ReLU activations, followed by upsampling layers to increase resolution from $32 \times 32$ to $256 \times 256$ [S1].

**Method Steps:**
1.  **Latent Code Extraction:** Extract four types of latent codes from the input image: identity, expression, albedo, and illumination [S3].
2.  **Density and Intermediate Feature Prediction:** For each 3D point $x$ sampled along a ray, compute the positional encoding $\gamma(x)$ [S1]. Concatenate $\gamma(x)$ with the shape latent codes $z_{id}$ and $z_{exp}$ [S1]. Pass this concatenation through the implicit function $h_\theta$ to predict the density $\sigma$ and an intermediate feature vector [S1].
    $$ h_\theta : (\gamma(x), z_{id}, z_{exp}) \rightarrow (\sigma, \text{intermediate feature}) $$
    [S1]
3.  **Appearance Conditioning:** Combine the intermediate feature from Step 2 with the appearance latent codes $z_{alb}$ and $z_{ill}$ to predict the final high-dimensional feature vector $F(x) \in \mathbb{R}^{256}$ [S1]. The viewing direction is explicitly removed from the input to avoid capturing undesired inconsistencies caused by dataset bias [S1].
    $$ F(x) = \text{predict}( \text{intermediate feature}, z_{alb}, z_{ill} ) $$
    [S1]
4.  **Volume Rendering:** Compute the low-resolution 2D feature map $I_F \in \mathbb{R}^{256 \times 32 \times 32}$ by integrating the feature vectors along the rays [S1]. The weight $w(t)$ is defined as:
    $$ w(t) = \exp\left(-\int_t^\infty \sigma(r(s)) ds\right) \sigma(r(t)) $$
    [S1]
    The feature map is calculated as:
    $$ I_F(r) = \frac{\int_0^\infty w(t) F(r(t)) dt}{\int_0^\infty w(t) dt} $$
    [S1]
5.  **2D Neural Rendering:** Map the low-resolution feature map $I_F$ to the final high-resolution image $I \in \mathbb{R}^{3 \times 256 \times 256}$ using the 2D neural rendering module $\pi_\psi$ [S1]. This module uses 1x1 Conv2D layers and Leaky ReLU activations, with upsampling layers to increase resolution, to alleviate multi-view inconsistent artifacts [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class HeadNeRF(nn.Module):
    def __init__(self, pe_dim=60, hidden_dim=256, latent_dim=128):
        super().__init__()
        # Implicit function h_theta: takes gamma(x), z_id, z_exp -> sigma, intermediate_feature
        self.h_theta = nn.Sequential(
            nn.Linear(pe_dim + 2 * latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1 + hidden_dim) # sigma (1) + intermediate_feature (256)
        )
        # Appearance prediction: takes intermediate_feature, z_alb, z_ill -> F
        self.f_predictor = nn.Sequential(
            nn.Linear(hidden_dim + 2 * latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim) # F (256)
        )
        # 2D Neural Rendering Module pi_psi
        self.renderer = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.LeakyReLU(0.2),
            nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False),
            nn.Conv2d(hidden_dim, 3, 1),
        )

    def positional_encoding(self, x, num_bands=10):
        scales = torch.tensor([2**i for i in range(num_bands)], device=x.device)
        xb = torch.reshape((x * scales[:, None]), (x.shape[0], -1))
        return torch.cat((torch.sin(xb), torch.cos(xb)), dim=1)

    def forward(self, x, z_id, z_exp, z_alb, z_ill):
        gamma_x = self.positional_encoding(x)
        shape_input = torch.cat([gamma_x, z_id, z_exp], dim=-1)
        sigma_and_feat = self.h_theta(shape_input)
        sigma = sigma_and_feat[:, :1]
        intermediate_feature = sigma_and_feat[:, 1:]
        appearance_input = torch.cat([intermediate_feature, z_alb, z_ill], dim=-1)
        F = self.f_predictor(appearance_input)
        return sigma, F

    def volume_render(self, origins, directions, z_id, z_exp, z_alb, z_ill, num_samples=128):
        # Standard discrete volume rendering [G]
        t_vals = torch.linspace(0, 1, num_samples, device=origins.device)
        z_vals = origins[..., None, :] + directions[..., None, :] * t_vals[..., None]
        sigma, F = self.forward(z_vals, z_id, z_exp, z_alb, z_ill)
        deltas = t_vals[..., 1:] - t_vals[..., :-1]
        delta_inf = 1e10
        deltas = torch.cat([deltas, delta_inf], dim=-1)
        alpha = 1.0 - torch.exp(-deltas * torch.relu(sigma))
        transmittance = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], dim=-1), dim=-1)[:, :-1]
        weights = alpha * transmittance
        I_F = torch.sum(weights[..., None] * F, dim=-2) / (torch.sum(weights, dim=-1, keepdim=True) + 1e-10)
        return I_F.permute(0, 2, 1) # [B, 256, 32, 32]

    def render(self, rays, z_id, z_exp, z_alb, z_ill):
        I_F = self.volume_render(rays.origins, rays.directions, z_id, z_exp, z_alb, z_ill)
        I = self.renderer(I_F)
        return I
```

**Parameters:**
*   Latent code dimension: Not given in the sources [S1].
*   Feature vector dimension: 256 [S1].
*   Low-resolution feature map size: $32 \times 32$ [S1].
*   Final image size: $256 \times 256$ [S1].
*   Activation: Leaky ReLU [S1].

**Edge Cases and Pitfalls:**
*   **Viewing Direction:** The viewing direction is explicitly removed from the input to avoid capturing undesired inconsistencies caused by dataset bias [S1].
*   **Multi-view Inconsistency:** The 2D neural rendering module is specifically designed to alleviate multi-view inconsistent artifacts [S1].

## Subtopics

### Disentangled Conditional NeRF
Focuses on independent control of shape and appearance using explicit volumetric deformation for shape and deferred conditioning for appearance [16793-disentangled-conditional-nerf.md]. HeadNeRF uses a similar disentanglement strategy but employs a 2D refinement network to improve coarse volumetric rendering results rather than for speed [S2, unofficial].

### Conditional and Latent Representations
The parent framework providing the principles of latent conditioning and disentanglement [15989-conditional-and-latent-representations.md].

## Operating characteristics
*   **Time Complexity:** Rendering time is significantly accelerated compared to standard NeRF. One frame rendering time is reduced from 5s to 25ms [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Can exceed 40fps without sacrificing rendering quality [S1].
*   **Strengths:** Real-time rendering, high-fidelity details (teeth gaps, wrinkles, beards), direct control over semantic attributes (identity, expression, albedo, illumination) [S1].
*   **Limitations:** Relies on a 2D refinement network which may introduce slight accuracy loss compared to pure volumetric rendering [S1]. Not applicable to highly non-rigid deformations or articulated body motion [S2, unofficial].
*   **When to use:** When real-time, high-fidelity head rendering with semantic control is required [S1].
*   **When not to use:** For general non-rigid body animation or when pure volumetric accuracy is prioritized over speed [S2, unofficial].

## Background
HeadNeRF was proposed in 2022 [S1]. It integrates neural radiance fields into the parametric representation of the human head, moving away from traditional 3D textured meshes to generate high-fidelity images [S1]. It addresses the computational expense of original NeRF by integrating 2D neural rendering [S1]. The model is trained on datasets like FaceSEIP, FaceScape, and FFHQ [S1]. It is available at https://github.com/CrisHY1995/headnerf [S1].

## Sources
[S1] HeadNeRF: A Realtime NeRF-based Parametric Head Model, https://doi.org/10.1109/cvpr52688.2022.01973, fetched 2026-10-26
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
