# Sun-aligned Relighting TensoRF

Also called: Fast Sun-aligned Outdoor Scene Relighting based on TensoRF, SR-TensoRF

## Overview
SR-TensoRF is a method for daytime outdoor scene relighting and novel view synthesis that eliminates the need for environment maps by using the sun direction as a direct input for shadow generation, leveraging TensoRF's efficiency and adding a cubemap for unbounded scenes [S1]. It sets itself apart from its sibling [Neural Reflectance and Visibility Fields](22509-neural-reflectance-and-visibility-fields.md) and parent [Neural Relighting](19893-neural-relighting.md) by explicitly disentangling albedo, shadow, and tone, and by replacing the environment map dependency of methods like NeRF-OSR with a direct sun-direction input and a learned cubemap background [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D position $\mathbf{x}$, viewing direction $\mathbf{d}$, sun direction $\mathbf{d}_{sun}$, and a per-image latent vector $\mathbf{l}$ [S1].
*   **Outputs:** Final pixel color $\hat{\mathbf{C}}(\mathbf{r})$ for a ray $\mathbf{r}$ [S1].

**Data Structures:**
The method is built on the TensoRF framework, comprising three core tensors [S1]:
1.  **Density Tensor ($G_\sigma$):** Learns density features [S1].
2.  **Appearance Tensor ($G_a$):** A 4D tensor concatenating albedo and shadow features: $G_a(\mathbf{x}) = G_{albedo}(\mathbf{x}) \oplus G_{shadow}(\mathbf{x})$ [S1].
    *   $G_{albedo}(\mathbf{x})$: Albedo features.
    *   $G_{shadow}(\mathbf{x})$: Shadow features.
3.  **Cubemap Tensor ($G_c$):** Handles unbounded scene backgrounds [S1]. Layout: Six 3D tensors representing the faces of a cube, each with $128 \times 128$ elements [S1].

**Sun Direction Computation:**
The sun direction $\mathbf{d}_{sun}$ is computed from the date, time, and location coordinates of the captured images using PyEphem [S1]. This direction is initially in horizontal coordinates (observer's local horizon as the x-z plane) [S1]. It is aligned with the world coordinates of the training images by rotating it along the y-axis based on how much the first training image deviates from the south, adhering to the convention where the first training image serves as the world coordinate [S1].

**Algorithm Steps:**
1.  **Pretrain Latent Vectors:** Pretrain latent vectors $\mathbf{l}$ using Generative Latent Optimization (GLO) to disentangle tone variations (white balance/brightness) from albedo [S1]. Each training image is assigned a latent vector $\mathbf{l}$ [S1].
2.  **Ray Marching:** For a ray $\mathbf{r}$, sample $N$ points $\mathbf{x}_i$ along the ray [S1].
3.  **Compute Density:** Compute density $\sigma_i$ for each sample point: $\sigma_i = G_\sigma(\mathbf{x}_i)$ [S1].
4.  **Compute Albedo Color:** Retrieve albedo features $G_{albedo}(\mathbf{x}_i)$ and pass them through the Albedo MLP $M_{albedo}$ along with the viewing direction $\mathbf{d}$ and latent vector $\mathbf{l}$: $\mathbf{c}_i = M_{albedo}(G_{albedo}(\mathbf{x}_i), \mathbf{l}, \mathbf{d})$ [S1].
5.  **Compute Shadow Feature:** Retrieve shadow features $G_{shadow}(\mathbf{x}_i)$ and pass them through the Shadow MLP $M_{shadow}$ along with the sun direction $\mathbf{d}_{sun}$: $s_i = M_{shadow}(G_{shadow}(\mathbf{x}_i), \mathbf{d}_{sun})$ [S1]. Note: $s_i \ge 0$ indicates the strength of the shadow at point $\mathbf{x}_i$ [S1].
6.  **Render Albedo and Shadow:** Render albedo $A(\mathbf{r})$ using $\sigma_i$ and $\mathbf{c}_i$ via volume rendering, and render shadow $S(\mathbf{r}) \in [0, 1]$ using $\sigma_i$ and $s_i$ via volume rendering [S1]. Multiply the rendered albedo and shadow results pixel-wise to generate the foreground color [S1].
7.  **Compute Cubemap Background:** Interpolate cubemap feature $G_c(\mathbf{r})$ bilinearly from the six 3D cubemap tensors where the ray intersects [S1]. Compute cubemap background $\mathbf{b}$ by passing $G_c(\mathbf{r})$ and $\mathbf{d}_{sun}$ through the Cubemap MLP $M_{cubemap}$: $\mathbf{b} = M_{cubemap}(G_c(\mathbf{r}), \mathbf{d}_{sun})$ [S1].
8.  **Final Color Computation:** Compute the final color $\hat{\mathbf{C}}(\mathbf{r})$ by summing the volume rendered foreground and the cubemap background contribution: $\hat{\mathbf{C}}(\mathbf{r}) = A(\mathbf{r}) \odot S(\mathbf{r}) + (1 - T_N)\mathbf{b}$, where $T_N = \exp(-\sum_{j=1}^{N} \sigma_j \delta_j)$ is the accumulated transmittance at the end of the ray [S1].

**Formulas:**
*   Volume rendering equation: $\hat{\mathbf{C}}(\mathbf{r}) = \sum_{i=1}^{N} w_i \mathbf{c}_{i} + (1-w_i)\mathbf{b}$, where $w_i = T_i(1-\exp(-\sigma_i \delta_i))$ and $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ [S1].
*   Component outputs: $\sigma = G_\sigma(\mathbf{x})$, $\mathbf{c} = M_{albedo}(G_{albedo}(\mathbf{x}), \mathbf{l}, \mathbf{d})$, $s = M_{shadow}(G_{shadow}(\mathbf{x}), \mathbf{d}_{sun})$ [S1].
*   Background: $\mathbf{b} = M_{cubemap}(G_c(\mathbf{r}), \mathbf{d}_{sun})$ [S1].

**Parameters:**
*   **Cubemap Tensor Size:** $128 \times 128$ elements per facet [S1].
*   **Optimizer:** Adam [S1].
*   **Learning Rate:** 0.01 for tensor parameters, 0.001 for MLPs [S1].
*   **Cubemap Integration Delay:** Cubemap is withheld from integration for the initial 5,000 iterations to prevent overfitting [S1].
*   **Loss Function:** Mean Squared Error (MSE), L1 loss for density tensor, Total Variation (TV) loss for all tensors, and a regularization loss to constrain shadow values from approaching 1 [S1].

**Edge Cases and Pitfalls:**
*   Alpha masks in TensoRF can cause elongated training time, extraneous density learning, artifacts, or cracks in background regions if not handled correctly [S1].
*   For rays where accumulated transmittance is low (small $\sigma$ over the entire ray-marching), the cubemap is necessary to handle the unbounded scene background and prevent hole formation [S1].
*   Ray contraction from MipNeRF-360 is integrated to handle unbounded scenes and improve alpha mask utilization [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def volume_render(sigma, color, delta):
    """Standard volume rendering. Returns rendered color and final transmittance."""
    alpha = 1.0 - np.exp(-sigma * delta)
    T = np.exp(-np.cumsum(sigma * delta))
    T = np.concatenate([np.ones(1), T[:-1]])
    weights = T * alpha
    rendered = np.sum(weights * color, axis=0)
    final_T = T[-1]
    return rendered, final_T

def train_srtensorrf(images, poses, dates, times, locations, num_iterations=50000):
    """Main training loop for SR-TensoRF."""
    # Initialize tensors G_sigma, G_albedo, G_shadow, G_cubemap
    # Initialize MLPs M_albedo, M_shadow, M_cubemap
    # Pretrain latent vectors l using Generative Latent Optimization (GLO) [S1]

    for iteration in range(num_iterations):
        for img_idx, (img, pose, date, time, loc) in enumerate(zip(images, poses, dates, times, locations)):
            # Compute sun direction from date/time/location using PyEphem [S1]
            # Rotate along y-axis to align with first image's world coordinate [S1]
            sun_dir = compute_and_align_sun(date, time, loc, poses[0]) # Not given in the sources.

            # Get per-image latent vector l [S1]
            l = latent_vectors[img_idx]

            # Sample points along ray from pose [S1]
            points, delta = sample_ray(pose, N=128) # Not given in the sources.

            # Compute density
            sigma = G_sigma(points)

            # Compute albedo color
            c = M_albedo(G_albedo(points), l, pose.view_direction)

            # Compute shadow feature
            s = M_shadow(G_shadow(points), sun_dir)

            # Render albedo and shadow separately [S1]
            A_r, T_N = volume_render(sigma, c, delta)
            S_r, _ = volume_render(sigma, s, delta)

            # Multiply pixel-wise [S1]
            foreground = A_r * S_r

            # Compute cubemap background
            G_c_r = interpolate_cubemap(G_cubemap, pose.origin, pose.direction) # Not given in the sources.
            b = M_cubemap(G_c_r, sun_dir)

            # Add background if iteration >= 5000 [S1]
            if iteration >= 5000:
                final_color = foreground + (1.0 - T_N) * b
            else:
                final_color = foreground

            # Compute loss: MSE, L1 for density, TV for all tensors, shadow regularization [S1]
            loss = np.mean((final_color - img) ** 2) + np.sum(np.abs(G_sigma)) + tv_loss(G_sigma, G_albedo, G_shadow, G_cubemap) + shadow_reg_loss(s)
            # Update parameters
            update_parameters(loss)
```

## Operating characteristics
*   **Time Complexity:** Significantly faster than NeRF-OSR [S1]. Training times are approximately tenfold faster (e.g., 1h 11m vs 32h for Site 1, 3h 41m vs 61h for Site 2, 2h 46m vs 58h for Site 3) [S1].
*   **Memory Complexity:** Leverages TensoRF's efficient tensor decomposition, reducing memory footprint compared to standard NeRF [S1].
*   **Strengths:** Eliminates the need for environment maps, simplifying inference [S1]. Handles unbounded scenes effectively with cubemaps [S1]. Fast training and rendering [S1].
*   **Limitations:** Relies on accurate sun direction computation [S1]. Performance may degrade if alpha masks are not handled correctly (artifacts, cracks) [S1].
*   **When to use:** Daytime outdoor scene relighting and novel view synthesis where environment maps are unavailable or difficult to obtain [S1].
*   **When not to use:** Indoor scenes or non-daytime outdoor scenes, as the method is designed for daytime outdoor settings where sunlight is the dominant light source [S1].

## Background
SR-TensoRF was introduced by Jung Yi and Nojun Kwak from Yonsei University in 2023 [S1]. It builds on the TensoRF framework [S1] and addresses the limitations of NeRF-OSR [S1] by removing the dependency on environment maps and accelerating the pipeline [S1]. It is used for outdoor scene relighting and novel view synthesis on the NeRF-OSR dataset [S1].

## Sources
[S1] Fast Sun-aligned Outdoor Scene Relighting based on TensoRF, https://doi.org/10.1109/wacv57701.2024.00359, fetched 2026-10-26
