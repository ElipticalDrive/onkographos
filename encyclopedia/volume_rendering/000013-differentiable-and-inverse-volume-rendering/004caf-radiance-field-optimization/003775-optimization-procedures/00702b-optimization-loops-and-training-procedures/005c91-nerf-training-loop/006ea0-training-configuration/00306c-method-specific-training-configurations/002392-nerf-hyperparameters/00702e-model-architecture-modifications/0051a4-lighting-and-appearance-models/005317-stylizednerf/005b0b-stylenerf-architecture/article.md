# StyleNeRF Architecture

Also called: Style-based 3D-Aware Generator

## Overview
StyleNeRF is a generative radiance field model that synthesizes 3D-consistent images by integrating learned 3D features along camera rays [S1, unofficial]. It differs from standard NeRF by replacing the deterministic coordinate-based MLP with a style-based synthesis network conditioned on latent codes, enabling high-fidelity appearance control similar to StyleGAN2 [S1, unofficial]. Unlike CoRF, which modifies the generator for motion control and removes upsampling blocks, StyleNeRF relies on fixed-resolution ray sampling and standard upsampling within the synthesis backbone [S2]. Siblings include [Physical Imaging Model with Spherical Harmonics](16376-physical-imaging-model-with-spherical-harmonics.md), [StyleRF-VolVis](16573-stylerf-volvis.md), [Non-Photorealistic Style Editing](16597-non-photorealistic-style-editing.md), [StyleNeRF Architecture Configuration](16789-stylenerf-architecture-configuration.md), and [Dual-Branch Hash Encoder NeRF for Stylization](20295-dual-branch-hash-encoder-nerf-for-stylization.md) [S1, unofficial][S2].

## How it works
**Inputs and Outputs**
*   **Inputs:** Camera pose (origin $\mathbf{o}$ and direction $\mathbf{d}$), latent code $\mathbf{z}$ sampled from a standard Gaussian distribution, and optionally a motion representation $\mathbf{m}$ (the baseline StyleNeRF does not condition on $\mathbf{m}$, but CoRF does) [S2].
*   **Outputs:** An RGB image $\mathbf{I}_0$ of fixed resolution $32^2$ during training, upsampled to $256^2$ for evaluation [S1, unofficial].

**Data Structures**
*   **Mapping Network:** Latent codes are sampled from a standard Gaussian and processed by the mapping network; the output vectors are broadcast to the synthesis networks [S1, unofficial].
*   **Synthesis Network Backbone:** Based on NeRF++ [S1, unofficial].
    *   **Foreground NeRF:** Occupies a unit sphere and uses an MLP to predict density $\sigma$ [S1, unofficial].
    *   **Background NeRF:** Uses inverted sphere parameterization for unbounded backgrounds and uses an MLP with fewer parameters than the foreground to predict density [S1, unofficial].
    *   **Shared MLP:** Predicts color (and features) for both foreground and background [S1, unofficial].
*   **Style-Conditioned Block:** Consists of an affine transformation layer and a $1 \times 1$ convolution layer [S1, unofficial]. The convolution weights are modulated with the affine-transformed styles and demodulated for computation [S1, unofficial]. Leaky ReLU is used as the non-linear activation [S1, unofficial].

**Rendering Formula**
The generator $G$ renders an image by casting rays from camera origin $\mathbf{o}$ through image plane pixels [S2]. For a ray $\mathbf{r}(t)$, the aggregated feature $\mathbf{F}_r$ is computed by integrating features $\mathbf{F}$ along the ray between near plane $t_n$ and far plane $t_f$ [S2]:
$$
\mathbf{F}_r = \int_{t_n}^{t_f} T(t)\sigma(\mathbf{r}(t))\mathbf{F}(\mathbf{r}(t), \mathbf{d}, \mathbf{m}, \mathbf{z})dt
$$
where the accumulated transmittance $T(t)$ is:
$$
T(t) = \exp\left(-\int_{t_n}^{t} \sigma(\mathbf{r}(s), \mathbf{m}, \mathbf{z})ds\right)
$$
Here, $\mathbf{d}$ is the ray direction, $\sigma$ is the density, and $\mathbf{F}$ is the feature vector [S2]. In the baseline StyleNeRF, $\mathbf{m}$ is not used; CoRF embeds $\mathbf{m} \in \mathbb{R}^{50}$ via a ReLU mapping network and injects it via weight modulation [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_image(camera_origin, camera_directions, z, m, tn, tf, num_samples):
    # 1. Latent Processing
    style_vectors = mapping_network(z)  # Broadcast to synthesis networks [S1, unofficial]
    
    image = zeros_like(camera_directions)
    
    # 2. Ray Casting & 3. Sampling
    for each pixel:
        ray = ray_from_origin_direction(camera_origin, camera_directions[pixel])
        t_values = linspace(tn, tf, num_samples)
        points = ray.origin + ray.direction * t_values[:, None]
        
        # 4. Feature Query
        densities, features = synthesis_network(points, style_vectors, m)
        
        # 5. Integration
        # Compute transmittance T(t) = exp(-int_{tn}^{t} sigma ds)
        # Using discrete approximation: T[i] = exp(-sum_{j=0}^{i-1} sigma[j] * dt)
        dt = t_values[1] - t_values[0]
        alpha = 1.0 - exp(-densities * dt)
        T = exp(-cumsum(densities) * dt)
        T = concatenate([ones_like(T[:1]), T[:-1]])
        
        # Weighted sum: Fr = sum(T(t) * sigma(t) * F(t) * dt)
        weights = T * alpha
        Fr = sum(weights[:, None] * features, axis=0)
        
        # 6. Color Output
        image[pixel] = Fr  # Assuming Fr maps directly to RGB or is passed to a color head [S2]
        
    # 7. Upsampling
    image = upsample_blocks(image)  # Baseline StyleNeRF uses upsampling blocks [S1, unofficial]
    return image
```

**Parameters**
*   **Input Resolution:** Fixed at $32^2$ for all experiments [S1, unofficial].
*   **Motion Representation:** $\mathbf{m} \in \mathbb{R}^{50}$ (used in CoRF, not baseline StyleNeRF) [S2].

**Edge Cases and Pitfalls**
*   **Motion Conditioning:** The baseline StyleNeRF does not condition on motion [S2]. If motion control is required, the architecture must be modified to embed motion into a latent space and inject it via weight modulation, as done in CoRF [S2].
*   **Resolution Scaling:** StyleNeRF uses upsampling blocks [S1, unofficial]. CoRF avoids these, increasing resolution by sampling more rays [S2]. Implementers must choose the appropriate strategy based on the variant [S2].
*   **3D Consistency:** Improper choice of 3D representation (e.g., using 3x3 convolutions incorrectly) can lead to 3D inconsistent artifacts where shape and appearance change constantly when the camera moves [S1, unofficial].

## Subtopics

### Generative Radiance Field Rendering
A radiance field generator $G$ that renders an RGB image $\mathbf{I}_0$ from a noise vector $\mathbf{z}$ and motion representation $\mathbf{m}$ by integrating 3D point features along camera rays [S2]. Rays are cast from camera origin $\mathbf{o}$ through image plane pixels, accumulating sampled density $\sigma$ and feature values $\mathbf{F}$ along rays between near plane $t_n$ and far plane $t_f$ [S2]. The aggregated feature $\mathbf{F}_r$ is computed using the rendering equation [S2]:
$$
\mathbf{F}_r = \int_{t_n}^{t_f} T(t)\sigma(\mathbf{r}(t))\mathbf{F}(\mathbf{r}(t), \mathbf{d}, \mathbf{m}, \mathbf{z})dt, \quad \text{where } T(t) = \exp\left(-\int_{t_n}^{t} \sigma(\mathbf{r}(s), \mathbf{m}, \mathbf{z})ds\right)
$$
Here $\mathbf{d}$ is ray direction, $T(t)$ is accumulated transmittance, $\sigma$ is density, and $\mathbf{F}$ is feature [S2]. The motion representation $\mathbf{m}$ is a vector in $\mathbb{R}^{50}$ used to condition the generator for motion control [S2]. Unlike StyleNeRF, the CoRF variant does not contain upsampling blocks; instead, image resolution is increased by sampling more rays [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2].
*   **Strengths:** Achieves high quality and 3D consistency compared to baselines like HoloGAN, GARF, and $\pi$-GAN. Outperforms GIRAFFE in 3D consistency [S1, unofficial].
*   **Limitations:** Training can be unstable on small datasets (e.g., FF-Archive), requiring fine-tuning from pretrained models (e.g., FFHQ) [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial][S2].
*   **When not to use:** Not given in the sources [S1, unofficial][S2].

## Background
StyleNeRF was introduced as a style-based 3D-aware generator for image synthesis [S1, unofficial]. It builds on the success of StyleGAN2 by applying its style-based synthesis to radiance fields [S1, unofficial]. The architecture uses NeRF++ to handle unbounded backgrounds, combining a foreground NeRF in a unit sphere with a background NeRF using inverted sphere parameterization [S1, unofficial]. It adopts a non-saturating GAN objective with R1 regularization and a NeRF path regularization to enforce 3D consistency [S1, unofficial].

## Sources
[S1] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S2] Controllable Radiance Fields for Dynamic Face Synthesis, https://doi.org/10.1109/3dv57658.2022.00075, fetched 2026-10-29
