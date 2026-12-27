# CodeNeRF

Also called: Disentangled Neural Radiance Fields for Object Categories

## Overview
CodeNeRF is an implicit 3D neural representation that learns the variation of object shapes and textures across a semantic category, enabling the synthesis of novel views for unseen objects from a single unposed input image [S2]. Unlike standard NeRF which is scene-specific, CodeNeRF disentangles shape and texture by learning separate latent embeddings, allowing for explicit editing of object geometry and appearance by modifying these codes [S2]. It differs from [PixelNeRF](13911-transformer-and-vision-model-integration.md) by using an auto-decoder architecture with decoupled embedding spaces rather than conditioning on image features [S2].

## How it works
**Inputs and Outputs:**
*   **Training Inputs:** A set of $N$ images $\mathcal{V} = \{I_i, K_i, T_i\}_{i=1}^N$ depicting $M$ objects, where $K_i$ and $T_i$ are the intrinsic and extrinsic camera parameters for each image [S2].
*   **Inference Input:** A single unposed reference image $I_{\text{test}}$ of an unseen object [S2].
*   **Outputs:** Rendered novel views, estimated camera pose (azimuth $\phi$, elevation $\theta$, distance $\rho$), and disentangled shape $\mathbf{z}_s$ and texture $\mathbf{z}_t$ latent codes [S2].

**Data Structures:**
*   **Network Weights $\Theta$:** Parameters for two MLPs, $\text{F}^s_{\Theta_s}$ and $\text{F}^t_{\Theta_t}$ [S2].
*   **Latent Embeddings:**
    *   Shape code $\mathbf{z}_s$ (dimensions not given in the sources)
    *   Texture code $\mathbf{z}_t$ (dimensions not given in the sources)
    *   During training, a set $\{\mathbf{z}_s^j, \mathbf{z}_t^j\}_{j=1}^M$ is maintained for each object instance [S2].
*   **Camera Parameters:** Optimized as azimuth $\phi$, elevation $\theta$, and distance $\rho$ [S2].

**Network Architecture:**
The model uses a decoupled auto-decoder architecture [S2].
1.  **Shape Network $\text{F}^s_{\Theta_s}$:** Takes positional encoding of 3D coordinates $\gamma_x(\mathbf{x})$ and shape code $\mathbf{z}_s$ as input. It outputs volume density $\sigma$ and an intermediate feature vector $\mathbf{v} \in \mathbb{R}^{256}$ [S2].
2.  **Texture/Color Network $\text{F}^t_{\Theta_t}$:** Takes the feature vector $\mathbf{v}$, positional encoding of viewing direction $\gamma_d(\mathbf{d})$, and texture code $\mathbf{z}_t$ as input. It outputs view-dependent RGB color $\mathbf{c}$ [S2].

The combined radiance field is defined as:
$$
\text{F}^s_{\Theta_s}: (\gamma_x(\mathbf{x}), \mathbf{z}_s) \rightarrow (\sigma, \mathbf{v})
$$
$$
\text{F}^t_{\Theta_t}: (\mathbf{v}, \gamma_d(\mathbf{d}), \mathbf{z}_t) \rightarrow (\mathbf{c})
$$
$$
\text{F}_\Theta: \text{F}^t_{\Theta_t} \circ \text{F}^s_{\Theta_s}
$$
Positional encoding uses 10 frequencies for $\mathbf{x}$ and 4 frequencies for $\mathbf{d}$ [S2].

**Rendering Equation:**
Color is rendered using standard volumetric rendering along ray $\mathbf{r}(t) = \mathbf{c} + t\mathbf{d}$ [S2]:
$$
\hat{C}(\mathbf{r}) = \sum_{i=1}^{N-1} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
$$
where $\delta_i = t_{i+1} - t_i$ and $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ [S2]. The final sample's density is typically ignored or $\delta_N=0$ to avoid boundary artifacts.

**Training Procedure:**
1.  Initialize network weights $\Theta$ and latent codes $\{\mathbf{z}_s^j, \mathbf{z}_t^j\}_{j=1}^M$ [S2].
2.  For each training iteration:
    a. Sample a batch of 4094 rays using known intrinsic and extrinsic parameters [S2].
    b. Sample 64 points uniformly along each ray between near and far bounds [S2].
    c. For each point $\mathbf{x}$ on ray $\mathbf{r}$ associated with object $j$, compute $\sigma$ and $\mathbf{v}$ using $\text{F}^s_{\Theta_s}(\gamma_x(\mathbf{x}), \mathbf{z}_s^j)$ [S2].
    d. Compute $\mathbf{c}$ using $\text{F}^t_{\Theta_t}(\mathbf{v}, \gamma_d(\mathbf{d}), \mathbf{z}_t^j)$ [S2].
    e. Render pixel color $\hat{C}(\mathbf{r})$ [S2].
    f. Compute loss:
    $$
    \mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}} ||\hat{C}(\mathbf{r}) - C(\mathbf{r})||_2^2 + \frac{1}{\nu^2} \sum_{j=1}^M (||\mathbf{z}_s^j||_2^2 + ||\mathbf{z}_t^j||_2^2)
    $$
    where $\nu$ is a regularization parameter [S2].
    g. Update $\Theta$ and $\{\mathbf{z}_s^j, \mathbf{z}_t^j\}$ using AdamW with initial learning rates $10^{-4}$ and $10^{-3}$ respectively [S2].

**Inference Procedure:**
Given a single unposed image $I_{\text{test}}$:
1.  Initialize shape code $\mathbf{z}_s$ and texture code $\mathbf{z}_t$ with the mean vector of the trained embeddings [S2].
2.  Initialize camera parameters $\phi, \theta, \rho$ (initialization values not given in the sources) [G].
3.  Fix network weights $\Theta$ [S2].
4.  Optimize $\mathbf{z}_s, \mathbf{z}_t, \phi, \theta, \rho$ jointly by minimizing the photometric loss:
    $$
    \min_{\mathbf{z}_s, \mathbf{z}_t, \phi, \theta, \rho} \sum_{\mathbf{r} \in \mathcal{R}} ||\hat{C}(\mathbf{r}) - C(\mathbf{r})||_2^2 + \frac{1}{\nu^2} (||\mathbf{z}_s||_2^2 + ||\mathbf{z}_t||_2^2)
    $$
    using AdamW with initial learning rates $10^{-2}$ for latents and $10^{-2}, 10^{-1}, 10^{-1}$ for $\phi, \theta, \rho$ respectively [S2].
5.  Run optimization for 299 iterations [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(x, num_freqs):
    """Standard positional encoding for NeRF. x: list of 3 floats. Returns list of 3*2*num_freqs floats."""
    pe = []
    for i in range(num_freqs):
        freq = 2.0 ** i
        for val in x:
            pe.append(math.sin(freq * math.pi * val))
            pe.append(math.cos(freq * math.pi * val))
    return pe

def forward_shape(x, z_s, net_s_params, num_shape_freqs):
    """Shape network forward pass. Returns sigma (float), v (list of 256 floats)."""
    pe_x = positional_encoding(x, num_shape_freqs)
    input_s = pe_x + z_s
    h = input_s
    for W, b in net_s_params:
        h = [sum(w * inp for w, inp in zip(row, h)) + b for row in W]
        h = [max(0.0, val) for val in h]
    sigma = h[0]
    v = h[1:]
    return sigma, v

def forward_texture(v, d, z_t, net_t_params, num_view_freqs):
    """Texture network forward pass. Returns c (list of 3 floats)."""
    pe_d = positional_encoding(d, num_view_freqs)
    input_t = v + pe_d + z_t
    h = input_t
    for W, b in net_t_params:
        h = [sum(w * inp for w, inp in zip(row, h)) + b for row in W]
        h = [max(0.0, val) for val in h]
    c = h[:3]
    return c

def render_ray(ray_o, ray_d, z_s, z_t, near, far, num_samples, net_s_params, net_t_params, num_shape_freqs, num_view_freqs):
    """Render a single ray using volumetric integration."""
    t_vals = [near + i * (far - near) / (num_samples - 1) for i in range(num_samples)]
    pts = [[ray_o[k] + ray_d[k] * t for k in range(3)] for t in t_vals]
    sigmas = []
    colors = []
    for pt in pts:
        sigma, v = forward_shape(pt, z_s, net_s_params, num_shape_freqs)
        c = forward_texture(v, ray_d, z_t, net_t_params, num_view_freqs)
        sigmas.append(max(0.0, sigma)) # Clamp density to prevent negative transmittance
        colors.append(c)
    
    deltas = [t_vals[i+1] - t_vals[i] for i in range(num_samples - 1)]
    alphas = [1.0 - math.exp(-sigmas[i] * deltas[i]) for i in range(num_samples - 1)]
    
    T = [1.0]
    for a in alphas:
        T.append(T[-1] * (1.0 - a))
        
    weights = [alphas[i] * T[i] for i in range(num_samples - 1)]
    color = [sum(w * colors[i][k] for i, w in enumerate(weights)) for k in range(3)]
    return color

def compute_camera_rays(phi, theta, rho, image_width, image_height, focal_length):
    """Generate rays from camera pose parameters. Standard camera projection [G]."""
    rays_o = []
    rays_d = []
    for u in range(image_width):
        for v in range(image_height):
            # Convert pixel coordinates to normalized device coordinates
            ndc_x = (2.0 * u - image_width) / image_width
            ndc_y = (2.0 * v - image_height) / image_height
            # Backproject to 3D direction based on spherical camera parameters
            dir_x = math.sin(theta) * math.cos(phi) * ndc_x
            dir_y = math.sin(theta) * math.sin(phi) * ndc_y
            dir_z = math.cos(theta)
            rays_o.append([0.0, 0.0, 0.0]) # Camera origin at world center
            rays_d.append([dir_x, dir_y, dir_z])
    return rays_o, rays_d

def train_step(rays_o, rays_d, gt_colors, z_s, z_t, nu, net_s_params, net_t_params, num_shape_freqs, num_view_freqs):
    """Compute training loss for a batch of rays."""
    pred_colors = [render_ray(o, d, z_s, z_t, 0.0, 1.0, 64, net_s_params, net_t_params, num_shape_freqs, num_view_freqs) for o, d in zip(rays_o, rays_d)]
    photometric_loss = sum((p - g)**2 for pr, gr in zip(pred_colors, gt_colors) for p, g in zip(pr, gr))
    reg_loss = (1.0 / nu**2) * (sum(z**2 for z in z_s) + sum(z**2 for z in z_t))
    return photometric_loss + reg_loss

def inference_optimize(single_image, gt_color, z_s_init, z_t_init, num_iters=299, lr_latent=1e-2, lr_phi=1e-2, lr_theta=1e-1, lr_rho=1e-1):
    """Optimize latent codes and camera pose for a single image."""
    z_s_opt = z_s_init[:]
    z_t_opt = z_t_init[:]
    phi, theta, rho = 0.0, 0.0, 1.0
    # Optimization loop structure using AdamW with specified learning rates [S2]
    for i in range(num_iters):
        rays_o, rays_d = compute_camera_rays(phi, theta, rho, single_image.width, single_image.height, single_image.focal)
        loss = train_step(rays_o, rays_d, gt_color, z_s_opt, z_t_opt, 1.0, net_s_params, net_t_params, 10, 4)
        # Gradient update step for z_s_opt, z_t_opt, phi, theta, rho
        # (Standard AdamW update omitted for brevity, applied per [S2])
    return z_s_opt, z_t_opt, phi, theta, rho
```

## Operating characteristics
*   **Time Complexity:** Training requires joint optimization of network weights and latent codes for all objects, which is computationally intensive [S2]. Inference requires iterative optimization (299 iterations) for each new object instance [S2].
*   **Memory Complexity:** Stores latent codes for each object in the training set [S2].
*   **Strengths:** Disentangles shape and texture, allowing independent editing [S2]. Does not require known camera poses at inference [S2]. Generalizes well to unseen objects [S2].
*   **Limitations:** Inference is slow due to iterative optimization [S2]. Convergence of camera pose optimization is not guaranteed (85% convergence rate in experiments despite initial rotation errors averaging 80 degrees) [S2].
*   **When to use:** When single-image 3D reconstruction of unseen objects from a known category is required, and explicit control over shape/texture is desired [S2].
*   **When not to use:** For scene-specific NeRFs where high-fidelity reconstruction of a single static scene is needed without editing requirements [G].

## Background
CodeNeRF was introduced by Jiang et al. in 2021 [S2]. It extends the continuous volumetric scene representation [G] and adopts an auto-decoder architecture with decoupled embedding spaces [S2]. It addresses the limitation of scene-specific representations by learning a category-level prior [S2]. The method was evaluated on the SRN benchmark for object categories such as cars and chairs [S2].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] CodeNeRF: Disentangled Neural Radiance Fields for Object Categories, https://doi.org/10.1109/iccv48922.2021.01271, fetched 2026-10-26
[S3] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
