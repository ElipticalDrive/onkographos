# Mip-NeRF
Also called: Anti-aliased Neural Radiance Fields, Mip-NeRF: A Continuous Anti-Aliased Neural Radiance Field, Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, MipNeRF

## Overview
Mip-NeRF is an extension of NeRF that remedies aliasing artifacts by approximating pixel frustums as Gaussian distributions and replacing positional encoding with its expectation over the input Gaussian [S1, S2]. It renders anti-aliased conical frustums instead of rays to reduce aliasing artifacts and improve representation of fine details [S2]. Unlike standard NeRF which uses ray tracing, Mip-NeRF uses cone tracing via Integrated Positional Encoding (IPE), resulting in automatic anti-aliasing and better performance at lower resolutions [S4]. It addresses the limitation where coordinate-based neural representations could previously only be anti-aliased using expensive supersampling [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of images with known camera poses (origin $\mathbf{o}$, direction $\mathbf{d}$), near/far planes, and pixel dimensions.
*   **Output:** A rendered RGB image for a novel viewpoint.

**Data Structures:**
*   **MLP:** A single Multilayer Perceptron (MLP) replaces the coarse/fine split of NeRF. Configuration: 8 layers with a skip connection concatenating input to the fifth layer [S7].
*   **Gaussian Parameters:** For each sampling interval, a multivariate Gaussian is characterized by:
    *   Mean distance along ray: $\mu_t$
    *   Variance along ray: $\sigma_t^2$
    *   Variance perpendicular to ray: $\sigma_r^2$ [S2]

**Numbered Steps:**

1.  **Cone Casting:** For each pixel, cast a cone from the camera center $\mathbf{o}$ along the viewing direction $\mathbf{d}$ passing through the pixel center [S4]. The radius of the cone at the image plane is parameterized as $\dot{r}$ [S2]. Set $\dot{r}$ to the width of the pixel in world coordinates scaled by $2/\sqrt{12}$, which yields a cone whose section on the image plane has a variance in x and y that matches the variance of the pixel's footprint [S2].

2.  **Frustum Definition:** Divide the cone into a series of conical frustums defined by intervals $[t_{i-1}, t_i]$ along the ray axis [S2]. The set of positions $\mathbf{x}$ within a conical frustum between $t_0$ and $t_1$ is given by the indicator function:
    $$ F(\mathbf{x}, \mathbf{o}, \mathbf{d}, \dot{r}, t_0, t_1) = \mathbb{1}\left\{ \left( t_0 < \frac{\mathbf{d}^T(\mathbf{x} - \mathbf{o})}{\|\mathbf{d}\|_2^2} < t_1 \right) \wedge \left( \frac{\mathbf{d}^T(\mathbf{x} - \mathbf{o})}{\|\mathbf{d}\|_2 \|\mathbf{x} - \mathbf{o}\|_2} > \frac{1}{\sqrt{1 + (\dot{r}/\|\mathbf{d}\|_2)^2}} \right) \right\} $$
    where $\mathbb{1}\{\cdot\}$ is 1 if the condition is true, 0 otherwise [S2].

3.  **Gaussian Approximation:** Approximate the conical frustum with a multivariate Gaussian. Because the frustum is circular and symmetric around the cone axis, the Gaussian is fully characterized by $\mu_t$, $\sigma_t^2$, and $\sigma_r^2$ [S2]. These are computed from the interval bounds $t_{i-1}$ and $t_i$ (let $t_\mu = (t_{i-1}+t_i)/2$ and $t_s = (t_i-t_{i-1})/2$):
    $$ \mu_t = t_\mu + \frac{2t_\mu t_s^2}{3t_\mu^2 + t_s^2} $$
    $$ \sigma_t^2 = \frac{t_s^2}{3} - \frac{4t_s^4(12t_\mu^2 - t_s^2)}{15(3t_\mu^2 + t_s^2)^2} $$
    $$ \sigma_r^2 = r^2 \left( \frac{t_\mu^2}{4} + \frac{5t_s^2}{12} - \dots \right) $$
    (Note: The full expression for $\sigma_r^2$ is truncated in the sources [S2].)

4.  **Integrated Positional Encoding (IPE):** Compute the expected positional encoding over the Gaussian distribution. Standard NeRF uses $\gamma_{PE}(\mathbf{z}) = [\sin(2^0 \mathbf{z}), \cos(2^0 \mathbf{z}), \dots, \sin(2^{L-1} \mathbf{z}), \cos(2^{L-1} \mathbf{z})]$ where $L$ is the number of levels [S1]. Mip-NeRF replaces this with $\gamma_{IPE}(\boldsymbol{\mu}, \boldsymbol{\Sigma}) = \mathbb{E}_{\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})}[\gamma_{PE}(\mathbf{X})]$ [S1].
    
    For a 1D input with mean $\mu$ and variance $\sigma^2$, the IPE for level $k$ is:
    $$ \sin(2^k \pi \mu) \cdot e^{-\frac{1}{2}(2^k \pi)^2 \sigma^2} $$
    $$ \cos(2^k \pi \mu) \cdot e^{-\frac{1}{2}(2^k \pi)^2 \sigma^2} $$
    [S4][S9, unofficial]. High-frequency components are attenuated where the frustum is large (large $\sigma$) [S9, unofficial].

5.  **MLP Query:** Feed the IPE features and the viewing direction into the single MLP to predict volume density $\sigma$ and color $\mathbf{c}$ [S2].

6.  **Volume Rendering:** Compute the color using the standard NeRF volume rendering equation. The integration weights $w_i$ depend on the interval length $\Delta_i$ and the predicted density $\sigma_i$, not the Gaussian parameters [S1, S2]. The weight for interval $i$ is:
    $$ w_i = T_i (1 - e^{-\Delta_i \sigma_i}) $$
    where $\Delta_i = t_i - t_{i-1}$ and $T_i = \exp\left(-\sum_{j<i} \Delta_j \sigma_j\right)$ [S1]. The final color is $\mathbf{c}_{out} = \sum w_i \mathbf{c}_i$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def mip_nerf_render(camera_origin, camera_direction, pixel_width_world, near_plane, far_plane, num_samples, num_levels):
    """
    Renders a single pixel using Mip-NeRF principles.
    
    Args:
        camera_origin: 3D vector (o)
        camera_direction: 3D vector (d), assumed normalized
        pixel_width_world: float, width of pixel in world units at distance ||d||
        near_plane: float, t_start
        far_plane: float, t_end
        num_samples: int, number of conical frustums
        num_levels: int, L, number of positional encoding levels
        
    Returns:
        color: 3D RGB vector
    """
    # 1. Cone Radius
    # Scale pixel width by 2/sqrt(12) to match variance of pixel footprint
    r_dot = pixel_width_world * (2.0 / np.sqrt(12.0))
    
    # 2. Sample intervals along the ray
    t_vals = np.linspace(near_plane, far_plane, num_samples + 1)
    
    color_accum = np.zeros(3)
    T_accum = 1.0
    
    for i in range(num_samples):
        t0 = t_vals[i]
        t1 = t_vals[i+1]
        
        # 3. Gaussian Approximation of Frustum
        t_mu = (t0 + t1) / 2.0
        t_s = (t1 - t0) / 2.0
        
        # Mean distance along ray
        mu_t = t_mu + (2.0 * t_mu * t_s**2) / (3.0 * t_mu**2 + t_s**2)
        
        # Variance along ray
        sigma_t_sq = (t_s**2 / 3.0) - (4.0 * t_s**4 * (12.0 * t_mu**2 - t_s**2)) / (15.0 * (3.0 * t_mu**2 + t_s**2)**2)
        
        # Variance perpendicular to ray
        # Note: The full formula for sigma_r^2 is truncated in the sources [S2].
        # A standard approximation for a cone frustum of radius r at distance t is r^2/4.
        r_at_mu = r_dot * t_mu
        sigma_r_sq = r_at_mu**2 / 4.0
        
        # Construct 1D Gaussian parameters for the ray axis and perpendicular axes
        # The IPE is computed per dimension. For simplicity, we assume isotropic 
        # perpendicular variance or handle x,y,z separately if needed.
        # Standard NeRF PE is applied to 3D coordinates.
        
        # 4. Integrated Positional Encoding (IPE)
        # We need the mean and variance of the 3D position X ~ N(mu, Sigma)
        # The mean position is along the ray: mu_pos = camera_origin + mu_t * camera_direction
        mu_pos = camera_origin + mu_t * camera_direction
        
        # The covariance matrix Sigma has sigma_t_sq along the ray direction 
        # and sigma_r_sq in the perpendicular plane.
        # For the IPE calculation, we lift these variances to the PE basis.
        
        pe_features = []
        for k in range(num_levels):
            freq = 2**k * np.pi
            
            # Apply IPE attenuation to each dimension of the position
            # For the ray direction (t), variance is sigma_t_sq
            # For perpendicular directions (r), variance is sigma_r_sq
            
            # This part requires projecting the 3D mean and variances onto the 
            # sinusoidal basis. The source [S4] shows the 1D case:
            # sin(mu_gamma) * exp(-0.5 * diag(Sigma_gamma))
            
            # Assuming standard positional encoding on 3D coordinates:
            # We compute the effective variance for each coordinate axis.
            # Let d_hat = camera_direction.
            # Var(X_j) depends on the projection of the Gaussian covariance onto axis j.
            
            # Simplified: Compute IPE for the scalar distance mu_t with variance sigma_t_sq
            # and assume perpendicular components are handled similarly or zero if 
            # the model only encodes distance (not standard NeRF). 
            # Standard NeRF encodes 3D point x.
            
            # Correct approach for 3D point x:
            # E[sin(2^k pi x)] = sin(2^k pi mu_x) * exp(-0.5 * (2^k pi)^2 * Var(x))
            
            # We need Var(x) for each component of mu_pos.
            # Covariance matrix C = sigma_t_sq * (d_hat d_hat^T) + sigma_r_sq * (I - d_hat d_hat^T)
            # Var(x_i) = C[i,i]
            
            # Calculate diagonal of C
            # C_ii = sigma_t_sq * d_hat[i]^2 + sigma_r_sq * (1 - d_hat[i]^2)
            
            for dim in range(3):
                d_hat_i = camera_direction[dim]
                var_x = sigma_t_sq * (d_hat_i**2) + sigma_r_sq * (1 - d_hat_i**2)
                mu_x = mu_pos[dim]
                
                term_sin = np.sin(freq * mu_x) * np.exp(-0.5 * (freq**2) * var_x)
                term_cos = np.cos(freq * mu_x) * np.exp(-0.5 * (freq**2) * var_x)
                
                pe_features.append(term_sin)
                pe_features.append(term_cos)
                
        pe_vector = np.array(pe_features)
        
        # 5. MLP Query
        # density, color = mlp_forward(pe_vector, camera_direction)
        # [G] Query trained MLP with pe_vector and direction to get density and color. 
        # Architecture: 8 layers, skip connection to 5th layer [S7].
        density, color = 0.1, np.array([0.5, 0.5, 0.5])
        
        # 6. Volume Rendering Weight
        delta = t1 - t0
        alpha = 1.0 - np.exp(-delta * density)
        weight = T_accum * alpha
        
        color_accum += weight * color
        T_accum *= (1.0 - alpha)
        
        # Early exit if transparent
        if T_accum < 1e-4:
            break
            
    return color_accum
```

**Parameters:**
*   $L$: Number of levels of positional encoding [S1].
*   $\dot{r}$: Radius of the cone at the image plane, set to the width of the pixel in world coordinates scaled by $2/\sqrt{12}$ [S2].
*   MLP Configuration: 8 layers with a skip connection concatenating input to the fifth layer [S7].

**Edge Cases and Pitfalls:**
*   **Medical Images:** MipNeRF's regional (canonical) sampling makes each point smooth, which has an adverse effect on capturing the fine detail and complex spatial relationships that characterize medical images [S7]. It consistently shows the lowest performance across experiments in medical images [S7].
*   **Precision:** The approximation of the conical frustum with a Gaussian is an approximation; the integral in the numerator of the IPE has no closed form solution [S2].

## Subtopics

### Mip-NeRF 360
An extension to unbounded scenes (360-degree captures) using non-linear scene contraction and a proposal MLP [S8][S9, unofficial].

### Zip-NeRF
Combines Mip-NeRF anti-aliasing with Instant-NGP hash grids for fast, anti-aliased rendering [S9, unofficial].

### Block-NeRF
Splits the environment into a set of Block-NeRFs that can be independently trained and composited, building on Mip-NeRF [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Mip-NeRF is slightly faster than NeRF ($\sim 7\%$) and has half as many parameters [S2]. It reduces average error rates by 17% on the original NeRF dataset and by 60% on a challenging multiscale variant dataset [S2]. It matches the accuracy of brute-force supersampled NeRF on the multiscale dataset while being 22x faster [S2].
*   **Measured Performance:** On the Abdominal dataset (medical images), MipNeRF PSNR was 17.3 and SSIM was 0.709, with LPIPS 0.512 and GMSD $1.7 \times 10^{-3}$ [S7].
*   **Strengths:** Inherent multi-scale representation and automatic anti-aliasing. Outperforms baseline NeRF especially at lower resolutions [S4].
*   **Limitations:** Requires sampling larger regions (canonical sampling) compared to vanilla NeRF, marginally increasing computational cost but significantly degrading quality in medical images [S7].

## Background
Mip-NeRF was proposed by Barron et al. in 2021 [S2, S3]. It extends NeRF to represent the scene at a continuously-valued scale, unlike traditional mips which use discrete downsampling scales [S2]. It solves the classic anti-aliasing problem resulting from discrete sampling in a continuous space [S8].

## Sources
[S1] Block-NeRF: Scalable Large Scene Neural View Synthesis, https://doi.org/10.1109/cvpr52688.2022.00807, fetched 2026-10-26
[S2] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
[S3] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
[S4] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S5] Learning Heterogeneous Mixture of Scene Experts for Large-Scale Neural Radiance Fields., https://doi.org/10.1109/tpami.2025.3603305, fetched 2026-10-26
[S6] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S7] The Adaption of Recent New Concepts in Neural Radiance Fields and Their Role for High-Fidelity Volume Reconstruction in Medical Images., https://doi.org/10.3390/s24185923, fetched 2026-10-26
[S8] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
[S9] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
