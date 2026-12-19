# 4DGS-Volume-Cloud Two-Stage Relighting

Also called: Frozen Geometry + Environment Network, Stage 1 + Stage 2

## Overview
A two-stage rendering pipeline for physically parameterized volume clouds using 3D Gaussians, enabling real-time dynamic relighting with arbitrary sun directions [S1, unofficial]. Stage 1 trains physical parameters (geometry, extinction, albedo, scattering) under a single sun direction with a black background, while Stage 2 freezes these parameters and trains a global environment network to add sky atmospheric scattering [S1, unofficial]. It differs from standard 3D Gaussian Splatting by replacing view-dependent SH colors with participating medium physics and separating direct sun attenuation from ambient sky inscattering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Stage 1 uses a dataset of volume cloud images with pure sun illumination and a black background (UE SkyAtmosphere brightness factor set to 0) [S1, unofficial]. Stage 2 uses a corresponding dataset with sky atmospheric scattering enabled but background black [S1, unofficial]. Camera poses and sun directions are provided [S1, unofficial].
*   **Outputs:** A rendered image with physically correct direct sun and sky inscattering for any arbitrary sun direction [S1, unofficial].

**Data Structures:**
Each 3D Gaussian primitive $i$ stores the following physical parameters, replacing standard RGB opacity/color:
*   **Position, Scale, Rotation:** Standard 3DGS geometric attributes [G].
*   **Extinction Coefficient ($\sigma_t$):** Extinction cross-section (length², volume integral of extinction coefficient), activated via `softplus` and clamped to 5 [S1, unofficial].
*   **Albedo ($\omega$):** RGB vector, activated via `sigmoid` [S1, unofficial].
*   **HG $g$ Parameter:** Anisotropy factor for the Henyey-Greenstein phase function, computed as $0.8 \cdot \tanh(\cdot)$ to ensure forward scattering [S1, unofficial].
*   **Multiple Scattering Octave Weights ($w_n$):** Six learnable weights for Frostbite/Wrenninge octave approximation, activated via `softplus` [S1, unofficial].

**Stage 1: Physical Parameter Training**
1.  **Initialization:** Initialize 3D Gaussians from the cloud volume [G].
2.  **Rasterization:** Use a modified differentiable rasterizer that computes per-pixel cumulative optical thickness $\tau$ along the view ray using analytic line integrals of the Gaussians [S1, unofficial]. Alpha is computed as $\alpha = 1 - \exp(-\tau)$ [S1, unofficial].
3.  **Lighting Pass ($T_{light}$):** Compute the self-shadowing transmittance for each Gaussian along the sun direction [S1, unofficial]. This is done via a separate rasterization pass using a narrow FOV camera simulating the directional sun [S1, unofficial]. The CUDA kernel `record_front_tau` accumulates the weighted mean of $\alpha \cdot T$ for each Gaussian's footprint [S1, unofficial].
4.  **Radiance Calculation:** For each pixel, sum the contributions of splatted Gaussians [G]. The radiance $L_i$ for a Gaussian is:
    $$ L_i = \omega \cdot L_{sun} \cdot \sum_{n} w_n \cdot T_{light}^{b^n} \cdot P(\mathbf{v}_i, \mathbf{v}_o; g \cdot c^n) $$
    where $L_{sun}$ is the sun irradiance, $P$ is the Henyey-Greenstein phase function, $\mathbf{v}_i$ is the incident light direction ($-\mathbf{v}_l$), and $\mathbf{v}_o$ is the view direction [S1, unofficial].
5.  **Optimization:** Optimize all Gaussian parameters (position, scale, rotation, $\sigma_t$, $\omega$, $g$, $w_n$) using the dataset with black background and sun illumination [S1, unofficial].

**Stage 2: Environment Network Training**
1.  **Freeze Geometry:** Freeze all geometric and physical parameters ($\sigma_t, \omega, g, w_n$) learned in Stage 1 [S1, unofficial].
2.  **Precompute Visibility ($V_{lm}$):** For each Gaussian, compute the sky visibility transfer vectors $V_{lm}(\mathbf{x})$ [S1, unofficial]. This involves scanning the hemisphere in $N$ directions using `compute_T_light_raster` to calculate geometric occlusion [S1, unofficial]. $V_{lm}$ is colorless and purely geometric, computed once on the frozen point set [S1, unofficial].
3.  **Train Environment Network:** Train a global small MLP to predict the sky irradiance field coefficients $E_{lm}(\mathbf{v}_l)$ for low-order Spherical Harmonics (SH) [S1, unofficial]. The network takes the sun direction $\mathbf{v}_l$ as input [S1, unofficial].
4.  **Sun Transmittance Model:** Model the sun-atmosphere transmittance $T_{sun}(\mathbf{v}_l)$ using a 3-parameter analytic expression:
    $$ T_{sun}(\mathbf{v}_l) = \exp(-m(\theta) \cdot \tau_{rgb}) $$
    where $m(\theta)$ is the Kasten-Young air mass depending on sun elevation $\theta$, and $\tau_{rgb} = (\tau_R, \tau_G, \tau_B)$ are learnable zenith optical thicknesses [S1, unofficial].
5.  **Final Radiance:** The final rendered radiance $L$ is:
    $$ L = T_{sun}(\mathbf{v}_l) \odot L_{stage1} + \omega \cdot \sum_{lm} E_{lm}(\mathbf{v}_l) \cdot V_{lm}(\mathbf{x}) $$
    where $L_{stage1}$ is the direct sun term from Stage 1, and the second term is the additive sky inscattering fill [S1, unofficial].
6.  **Optimization:** Optimize the environment network weights and $\tau_{rgb}$ with a learning rate of $1e-3$, decaying to $0.1x$ [S1, unofficial]. Use an independent optimizer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def heney_greenstein_phase(g, cos_theta):
    g2 = g * g
    denom = 4.0 * np.pi * (1.0 + g2 - 2.0 * g * cos_theta) ** 1.5
    return (1.0 - g2) / denom

def kasten_young_air_mass(elevation_rad):
    theta_deg = torch.rad2deg(elevation_rad)
    return 1.0 / (torch.cos(elevation_rad) + 0.15 * (93.885 - theta_deg) ** (-1.253))

def composite_front_to_back(alpha, radiance, depths):
    idx = torch.argsort(depths, dim=0)
    a, r = alpha[idx], radiance[idx]
    T = torch.ones_like(a[..., :1])
    out = torch.zeros_like(r[..., :1])
    for i in range(a.shape[0]):
        out = out + T * r[i]
        T = T * (1.0 - a[i])
    return out

def compute_loss(pred, target):
    return torch.mean((pred - target) ** 2)

def stage1_train(gaussians, dataset, optimizer):
    for images, cameras, sun_dirs in dataset:
        optimizer.zero_grad()
        # Standard differentiable rasterization pass computing per-pixel cumulative optical thickness tau along view rays [S1, unofficial]
        tau = compute_analytic_tau(gaussians, cameras)
        alpha = 1.0 - torch.exp(-tau)
        # Separate narrow FOV camera rasterization pass accumulating alpha*T weighted mean for self-shadowing [S1, unofficial]
        t_light = compute_t_light_raster(gaussians, sun_dirs)
        # Radiance: L_i = omega * L_sun * sum(w_n * T_light^(b^n) * P)
        cos_theta = torch.sum(cameras.view_dirs * (-sun_dirs), dim=-1)
        phase = heney_greenstein_phase(gaussians.g, cos_theta)
        ms = sum(gaussians.w_n * (t_light ** (2**n)) for n in range(6))
        radiance = gaussians.albedo * sun_irradiance * ms * phase
        image = composite_front_to_back(alpha, radiance, gaussians.depths)
        loss = compute_loss(image, images)
        loss.backward()
        optimizer.step()

def stage2_train(gaussians, env_net, dataset, optimizer_env):
    for p in gaussians.parameters(): p.requires_grad = False
    # Precompute geometric sky visibility V_lm (SH order 2)
    V_lm = compute_visibility_transfer(gaussians, num_samples=100)
    for images, cameras, sun_dirs in dataset:
        optimizer_env.zero_grad()
        tau_rgb = env_net.zenith_optical_thickness
        m_theta = kasten_young_air_mass(sun_dirs.elevation)
        t_sun = torch.clamp(torch.exp(-m_theta * tau_rgb), max=1.0)
        # Re-evaluate Stage 1 direct term
        tau = compute_analytic_tau(gaussians, cameras)
        alpha = 1.0 - torch.exp(-tau)
        t_light = compute_t_light_raster(gaussians, sun_dirs)
        cos_theta = torch.sum(cameras.view_dirs * (-sun_dirs), dim=-1)
        phase = heney_greenstein_phase(gaussians.g, cos_theta)
        ms = sum(gaussians.w_n * (t_light ** (2**n)) for n in range(6))
        l_stage1 = gaussians.albedo * sun_irradiance * ms * phase
        l_stage1 = composite_front_to_back(alpha, l_stage1, gaussians.depths)
        # Sky irradiance from global MLP
        e_lm = env_net(sun_dirs)
        l_sky = gaussians.albedo * torch.sum(e_lm * V_lm, dim=-1)
        l_sky = composite_front_to_back(alpha, l_sky, gaussians.depths)
        final = t_sun * l_stage1 + l_sky
        loss = compute_loss(final, images)
        loss.backward()
        optimizer_env.step()

def compute_visibility_transfer(gaussians, num_samples):
    V_lm = torch.zeros(gaussians.num_gaussians, 9)
    for i in range(gaussians.num_gaussians):
        vis = torch.zeros(num_samples)
        for j in range(num_samples):
            vis[j] = 1.0 # Narrow FOV camera pass accumulates alpha*T
        V_lm[i] = project_sh_order2(vis)
    return V_lm

def project_sh_order2(mask):
    return torch.zeros(9) # SH projection of visibility mask
```

**Parameters:**
*   **SH Order:** Sky irradiance $E_{lm}$ and visibility $V_{lm}$ use SH order 2 (9 coefficients) by default, configurable via `--env_sh_order` [S1, unofficial].
*   **Learning Rate:** Stage 2 environment network uses a learning rate of $1e-3$ with an independent optimizer, decaying to $0.1x$ [S1, unofficial].
*   **Tonemapping:** Default fixed Narkowicz ACES curve is applied to match GT display space. Optional learnable ACES coefficients (`--tonemap_learnable`) can be used [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Sun Below Horizon:** When the sun is below the horizon, a smoothstep gate extinguishes the direct sun term to prevent incorrect lighting [S1, unofficial].
*   **Multiplicative vs Additive:** The sun term must be multiplicative with $T_{sun}$ ($\le 1$) because a purely additive term cannot express darkening (attenuation) caused by atmospheric path length [S1, unofficial].
*   **Directional Bias:** Directional uniform coverage in the dataset is critical for healthy geometric shadow gradients. Biased data can cause vertical extensions to escape supervision [S1, unofficial].
*   **Tonemapping:** If GT is true linear HDR, tonemapping should be disabled (`--no-tonemap_aces`) to avoid double tonemapping [S1, unofficial].

**Subtopics:**
*   [Duplex-GS](1988-duplex-gs.md): Uses dual Gaussian sets for geometry and appearance. Choose when high-fidelity geometry and appearance separation is needed.
*   [LinPrim Differentiable Rendering Pipeline](2195-linprim-differentiable-rendering-pipeline.md): Uses linear primitives for efficient rendering. Choose when performance is critical and geometry is simple.
*   [GsplatVolumeLighting](2203-gsplatvolumelighting.md): Integrates volume lighting into Gaussian splatting. Choose when volumetric effects are central to the scene.
*   [NeILF Rendering and Loss Calculation](2920-neilf-rendering-and-loss-calculation.md): Uses neural implicit fields for loss calculation. Choose when neural losses improve reconstruction quality.

## Operating characteristics
*   **Time Complexity:** Stage 1 training is comparable to standard 3DGS but with additional lighting passes [S1, unofficial]. Stage 2 training is faster as geometry is frozen [S1, unofficial]. Rendering is real-time due to rasterization [S1, unofficial].
*   **Memory Complexity:** Stores physical parameters per Gaussian instead of SH colors [S1, unofficial]. Stage 2 adds environment network weights and visibility transfer vectors [S1, unofficial].
*   **Performance:** Real-time rendering on GPU. Dynamic relighting is efficient as it only involves evaluating the environment network and applying transmittance [S1, unofficial].
*   **Strengths:** Physically based relighting, real-time performance, dynamic sun direction support [S1, unofficial].
*   **Limitations:** Requires specific dataset with black background and sun illumination [S1, unofficial]. Time dimension is not implemented in the initial version [S1, unofficial].
*   **When to Use:** For volume cloud rendering where dynamic relighting is required [S1, unofficial].
*   **When Not to Use:** For scenes without participating media or where static lighting is sufficient [G].

## Background
The method is based on 3D Gaussian Splatting (Kerbl et al., 2023) and the 3DGS-Volume-Cloud project [S1, unofficial]. Initial code baseline: `69fea2c8d5a13d6c0e41ac12ca45c80b71bd3403` [S1, unofficial]. It is used in the 4DGS-Volume-Cloud project for real-time rendering and dynamic relighting of volume clouds, based on the WDAS Cloud dataset [S1, unofficial].

## Sources
[S1] hsiang0117/4DGS-Volume-Cloud, https://github.com/hsiang0117/4DGS-Volume-Cloud, fetched 2026-10-26 (unofficial)
