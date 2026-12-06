# HyperNeRF

Also called: Hyper-Space Template, Hyper-space Neural Radiance Fields, HyperNeRF (2021), HyperNeRF Template

## Overview
HyperNeRF models non-rigidly deforming scenes with topological variations (e.g., mouth opening/closing, peeling) by extending the canonical 3D coordinate space of a NeRF into a higher-dimensional "hyper-space" [S1, S3][S4, unofficial]. It addresses the limitation of continuous deformation fields, which cannot model the discontinuities required for topological changes, by treating each observation frame as a non-planar slice through this hyperdimensional radiance field [S3][S5, unofficial]. Unlike strictly deformation-based approaches like Nerfies, HyperNeRF sacrifices hard spatial correspondences to allow the scene topology to vary smoothly along the additional ambient dimensions [S2, unofficial][S3].

## How it works
HyperNeRF builds on [Deformable NeRF (Nerfies)](3065-nerf-hyperparameters.md) by combining deformation-based motion modeling with a higher-dimensional implicit representation [S3].

### Inputs and Outputs
*   **Inputs:** A set of $N$ RGB images $\{I_i\}_{i=1}^N$ with known camera poses, view directions, and per-frame latent deformation codes $\omega_i$ [S3].
*   **Outputs:** A rendered RGB image for a given camera pose and moment, and a learned implicit representation of the dynamic scene [S3].

### Data Structures and Parameters
1.  **Template NeRF ($F$):** An MLP mapping coordinates to color and density.
    *   Input: $(x, w, d, \psi_i)$.
    *   $x \in \mathbb{R}^3$: Canonical spatial coordinate.
    *   $w \in \mathbb{R}^W$: Ambient (higher-dimensional) coordinate.
    *   $d \in \mathbb{R}^3$: View direction.
    *   $\psi_i \in \mathbb{R}^{D_\psi}$: Latent appearance code for frame $i$ [S3].
    *   Output: $(c, \sigma)$, where $c \in \mathbb{R}^3$ is color and $\sigma \in \mathbb{R}$ is density [S3].
2.  **Deformation Field ($W$):** Maps observation-space coordinates to canonical-space coordinates. Inherited from Deformable NeRF (Nerfies) [S3].
    *   Implemented as an MLP $W: (x, \omega_i) \rightarrow (r, v)$ [S3].
    *   $\omega_i \in \mathbb{R}^{D_\omega}$: Per-observation latent deformation code [S3].
    *   $(r, v) \in \mathfrak{se}(3)$: Rotation and translation parameters [S3].
    *   Output: Transformed spatial coordinate $x' = \text{ApplySE3}(x, r, v)$ [S3].
3.  **Slicing Surface Field ($H$):** Defines the non-planar slice through the hyper-space for each view.
    *   Implemented as an MLP $H: (x, \omega_i) \rightarrow w$ [S3].
    *   Input: Canonical spatial position $x'$ and deformation code $\omega_i$ [S3].
    *   Output: Ambient coordinate $w$ [S3].
4.  **Positional Encoding ($\gamma$):**
    *   Standard NeRF sinusoidal encoding: $\gamma(x) = [\sin(x), \cos(x), \dots, \sin(2^{m-1}x), \cos(2^{m-1}x)]^T$ [S3].
    *   Windowed encoding $\gamma_\alpha(x)$ used for coarse-to-fine optimization [S3].
5.  **Hyper-parameters:**
    *   $W$: Number of ambient dimensions. Typical value: 2 [S3].
    *   $m$: Number of sinusoids in positional encoding. $m=6$ for spatial input $x$ to $H$; $m=1$ for ambient input $w$ to $F$ [S3].
    *   $\alpha$: Bandwidth control parameter for windowed encoding, linearly increased from 0 to $m$ over 10k iterations [S3].

### Algorithm Steps
1.  **Initialize** the Template NeRF $F$, Deformation Field $W$, and Slicing Surface $H$ with random weights. Initialize latent codes $\omega_i$ and $\psi_i$ for each input image $i$ [G].
2.  **For each training iteration:**
    a. **Sample Rays:** For each input image $i$, sample rays through the camera. For each point $x_{obs}$ on a ray, retrieve its view direction $d$ [G].
    b. **Compute Deformation:** Query the deformation field to get the transformation parameters:
       $$ (r, v) = W(x_{obs}, \omega_i) $$
       Apply the rigid transformation to map $x_{obs}$ to the canonical spatial coordinate $x'$:
       $$ x' = \text{ApplySE3}(x_{obs}, r, v) $$
       [G] `ApplySE3` constructs the $4\times4$ transformation matrix from rotation $r$ and translation $v$ and applies it to $x_{obs}$.
    c. **Compute Slicing Coordinate:** Query the slicing surface field to determine the ambient coordinate $w$ corresponding to the spatial location $x'$:
       $$ w = H(x', \omega_i) $$
    d. **Form Hyper-Space Input:** Construct the full input vector for the template NeRF by concatenating the canonical spatial coordinate, the ambient coordinate, the view direction, and the appearance code:
       $$ \text{Input}_F = [x', w, d, \psi_i] $$
    e. **Evaluate Radiance Field:** Pass $\text{Input}_F$ through the Template NeRF $F$ to obtain density $\sigma$ and color $c$:
       $$ (c, \sigma) = F(\text{Input}_F) $$
    f. **Volume Rendering:** Perform standard volume rendering along the ray using the sampled points to compute the final pixel color $C_i$ [G].
    g. **Compute Loss:** Calculate the photometric loss between the rendered image and the ground truth image $I_i$ [G].
    h. **Regularization:** The elastic regularization from Nerfies is omitted, as it violates assumptions for topological changes [S3]. Smoothness in higher dimensions is encouraged via the windowed positional encoding optimization strategy [S3].
    i. **Update:** Update parameters of $F$, $W$, $H$, and latent codes $\omega_i, \psi_i$ using gradient descent [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import jax.numpy as jnp

def positional_encoding(x, m=6):
    freq_bands = 2.0 ** jnp.arange(m)
    x_scaled = x * freq_bands
    return jnp.concatenate([jnp.sin(x_scaled), jnp.cos(x_scaled)], axis=-1)

def windowed_positional_encoding(x, m=6, alpha=0.0):
    freq_bands = 2.0 ** jnp.arange(m)
    x_scaled = x * freq_bands
    j_indices = jnp.arange(m)
    window_weights = (1.0 - jnp.cos(jnp.pi * jnp.clip(alpha - j_indices, 0, 1))) / 2.0
    sin_part = jnp.sin(x_scaled) * window_weights
    cos_part = jnp.cos(x_scaled) * window_weights
    return jnp.concatenate([sin_part, cos_part], axis=-1)

def apply_se3(x, r, v):
    theta = jnp.linalg.norm(r)
    r_hat = r / (theta + 1e-8)
    K = jnp.array([[0, -r_hat[2], r_hat[1]],
                   [r_hat[2], 0, -r_hat[0]],
                   [-r_hat[1], r_hat[0], 0]])
    R = jnp.eye(3) + jnp.sin(theta) * K + (1 - jnp.cos(theta)) * (K @ K)
    return R @ x + v

def mlp_forward(x, weights):
    return jnp.dot(x, weights['W']) + weights['b']

def hypernerf_forward(x_obs, d, omega_i, psi_i, params):
    r, v = mlp_forward(jnp.concatenate([x_obs, omega_i]), params['W'])
    x_prime = apply_se3(x_obs, r, v)
    w = mlp_forward(jnp.concatenate([x_prime, omega_i]), params['H'])
    input_f = jnp.concatenate([x_prime, w, d, psi_i])
    enc_x = windowed_positional_encoding(x_prime, m=6, alpha=params['alpha'])
    enc_w = windowed_positional_encoding(w, m=1, alpha=params['alpha'])
    enc_d = windowed_positional_encoding(d, m=6, alpha=params['alpha'])
    feature_vector = jnp.concatenate([enc_x, enc_w, enc_d, psi_i])
    return mlp_forward(feature_vector, params['F'])

def render_ray(ray_origin, ray_direction, t_min, t_max, num_samples,
               omega_i, psi_i, params):
    t_vals = jnp.linspace(t_min, t_max, num_samples)
    points = ray_origin + ray_direction * t_vals
    colors, densities = [], []
    for point in points:
        c, s = hypernerf_forward(point, ray_direction, omega_i, psi_i, params)
        colors.append(c)
        densities.append(s)
    colors = jnp.stack(colors)
    densities = jnp.stack(densities)
    dt = t_vals[1] - t_vals[0]
    alphas = 1.0 - jnp.exp(-densities * dt)
    transmittance = jnp.concatenate([jnp.ones(1), jnp.cumprod(1.0 - alphas[:-1])])
    weights = alphas * transmittance
    return jnp.sum(weights[:, None] * colors, axis=0)

def generate_rays(pose, img_shape):
    # [G] Standard pinhole camera ray generation from camera pose and image grid
    h, w = img_shape[:2]
    origins = jnp.broadcast_to(pose[:3, 3], (h, w, 3))
    directions = pose[:3, :3] @ jnp.stack(jnp.meshgrid(jnp.arange(w), jnp.arange(h), indexing='xy'), axis=-1).reshape(-1, 2).T
    return origins, directions

def train_step(params, images, poses, omega_codes, psi_codes):
    total_loss = 0.0
    for i, (img, pose) in enumerate(zip(images, poses)):
        origins, directions = generate_rays(pose, img.shape)
        rendered = jnp.vectorize(
            lambda o, d: render_ray(o, d, 0.0, 5.0, 128, omega_codes[i], psi_codes[i], params)
        )(origins, directions)
        rendered = rendered.reshape(img.shape)
        total_loss += jnp.mean((rendered - img) ** 2)
    return total_loss
```

### Edge Cases and Pitfalls
*   **Topological Changes:** Continuous deformation fields (like those in Nerfies) fail to model topological changes (e.g., mouth opening) because they require discontinuities that band-limited MLPs cannot represent easily [S3]. HyperNeRF solves this by using higher dimensions [S3].
*   **Elastic Regularization:** The elastic regularization loss from Nerfies, which penalizes non-unit singular values of the Jacobian to encourage as-rigid-as-possible deformations, is ill-suited for scenes with topological variations because these variations violate its assumptions [S3].
*   **Camera Registration:** HyperNeRF is dependent on accurate camera registration; poor registration leads to artifacts or degraded performance [S4, unofficial].
*   **Occlusion and Rapid Motion:** The method is limited to observed data and cannot faithfully reconstruct rapid motion or occluded regions [S4, unofficial].
*   **Illumination and Transients:** HyperNeRF fails on real-world photos with varying illumination and transient occluders [S4, unofficial].
*   **Ambient Dimensions:** Increasing the number of ambient dimensions $W$ beyond 2 did not improve performance in the reported experiments, suggesting $W=2$ is sufficient for the tested sequences [S3].

## Operating characteristics
*   **Time Complexity:** Training is computationally intensive due to the additional MLP evaluations for deformation and slicing surfaces per ray sample [S3].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** HyperNeRF reduces average error rates by 4.1% for interpolation and 8.6% for novel-view synthesis compared to Nerfies, as measured by LPIPS [S3].
*   **Strengths:** Capable of synthesizing views in scenes with topological changes (e.g., human mouth opening, banana peeling) [S1, S3]. Combines deformation-based and modulation-based approaches for well-behaved optimization and topological flexibility [S3].
*   **Limitations:** Dependent on camera registration [S4, unofficial]. Limited to observed data [S4, unofficial]. Fails on real-world photos with varying illumination and transient occluders [S4, unofficial]. Computational overhead is high [S4, unofficial].

## Background
*   **Origin:** HyperNeRF was introduced by Keunhong Park, Utkarsh Sinha, Peter Hedman, Jonathan T. Barron, Sofien Bouaziz, Dan B. Goldman, Ricardo Martin-Brualla, and Steven M. Seitz in June 2021 [S1, S3].
*   **History:** The method is inspired by level set methods pioneered in the late 1980s by Osher and Sethian, which model moving scenes as static objects in a higher-dimensional ambient space [S3]. It extends Deformable NeRF (Nerfies) [S1][S2, unofficial] and addresses the limitations of continuous deformation fields in modeling topological changes [S3].
*   **Usage:** Used for reconstructing dynamic scenes with topological variations, such as human avatars with facial expressions (mouth opening) or deforming objects (peeling) [S1, S3].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] HyperNeRF, https://doi.org/10.1145/3478513.3480487, fetched 2026-10-28
[S4] Lecture 7 – Neural Radiance Fields Prof. Dr., https://virtualhumans.mpi-inf.mpg.de/3DVision25/slides25/pdf/Lecture_07_Neural_Radiance_Fields.pdf, fetched 2026-10-27 (unofficial)
[S5] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
