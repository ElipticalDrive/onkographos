# NeuTex

Also called: Neural Texture Mapping

## Overview
NeuTex is a neural scene representation that explicitly disentangles scene geometry from appearance by representing geometry as a continuous 3D volume and appearance as a continuous 2D texture map in an automatically discovered UV space [S1]. Unlike standard NeRF, which uses a single MLP to regress both density and radiance in 3D, NeuTex uses three separate MLPs for geometry, texture mapping, and texture, enabling disentangled modeling and texture editing [S1]. It achieves this by introducing a 3D-to-2D texture mapping network constrained by an inverse mapping network and a cycle consistency loss [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view images of a scene, camera poses, and optionally a coarse point cloud for initialization [S1].
*   **Outputs:** A rendered image for a given camera pose, and the parameters for four MLPs: $F_\sigma$ (geometry), $F_{uv}$ (texture mapping), $F_{tex}$ (texture), and $F_{uv}^{-1}$ (inverse texture mapping) [S1].

**Data Structures:**
The method relies on four Multi-Layer Perceptrons (MLPs) [S1]. The input coordinates $\mathbf{x} \in \mathbb{R}^3$ (position) and $\mathbf{d} \in \mathbb{R}^3$ (view direction) are mapped to higher dimensions using hierarchical positional encoding $\gamma(\cdot)$ as defined in the parent article [S1].
*   **$F_\sigma$ (Geometry):** Takes encoded position features. Outputs volume density $\sigma \in \mathbb{R}$ [S1].
*   **$F_{uv}$ (Texture Mapping):** Takes raw position features. Outputs 2D UV coordinate $\mathbf{u} \in \mathbb{R}^2$ [S1]. The UV space is parameterized as a 2D unit sphere, where $\mathbf{u}$ is interpreted as a point on the sphere [S1].
*   **$F_{tex}$ (Texture):** Takes the 2D UV coordinate $\mathbf{u}$ (represented as a unit vector) and encoded view direction $\mathbf{d}$ [S1]. Outputs radiance $\mathbf{c} \in \mathbb{R}^3$ (RGB) [S1].
*   **$F_{uv}^{-1}$ (Inverse Texture Mapping):** Takes the 2D UV coordinate $\mathbf{u}$ (represented as a unit vector) [S1]. Outputs 3D position $\mathbf{x} \in \mathbb{R}^3$ [S1].

Positional encoding is applied to inputs of $F_\sigma$ and $F_{tex}$ to infer high-frequency details [S1]. Positional encoding is not applied to $F_{uv}$ and $F_{uv}^{-1}$ because the texture mapping is expected to be smooth and uniform [S1].

**Numbered Steps:**

1.  **Ray Sampling:** Generate a ray $r(\lambda) = o_{world} + \lambda d_{world}$ for each pixel [S1]. Sample $N=256$ shading points $\mathbf{x}_i$ along the ray within the normalized scene box using stratified sampling [S1].
2.  **Geometry Query:** For each shading point $\mathbf{x}_i$, compute encoded position $\gamma(\mathbf{x}_i)$ and query $F_\sigma$ to obtain volume density $\sigma_i = F_\sigma(\gamma(\mathbf{x}_i))$ [S1].
3.  **Texture Mapping:** For each shading point $\mathbf{x}_i$, query $F_{uv}$ to obtain its UV coordinate $\mathbf{u}_i = F_{uv}(\mathbf{x}_i)$ [S1].
4.  **Radiance Query:** For each shading point $\mathbf{x}_i$, compute encoded direction $\gamma(\mathbf{d})$ and query $F_{tex}$ using $\mathbf{u}_i$ and $\gamma(\mathbf{d})$ to obtain radiance $\mathbf{c}_i = F_{tex}(\mathbf{u}_i, \gamma(\mathbf{d}))$ [S1].
5.  **Volume Rendering:** Compute pixel color $\mathbf{I}$ using the volume rendering equation [S1]:
    $$ \mathbf{I} = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
    where $\delta_i$ is the distance between consecutive points, and transmittance $T_i$ is:
    $$ T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
6.  **Inverse Mapping (for Loss):** For each shading point $\mathbf{x}_i$, compute $\mathbf{u}_i = F_{uv}(\mathbf{x}_i)$, then query the inverse network to get $\mathbf{x}'_i = F_{uv}^{-1}(\mathbf{u}_i)$ [S1].
7.  **Loss Computation:** Calculate the total loss $L$ (see Formulas below) and backpropagate to update all four networks [S1].

**Formulas:**

*   **Full Radiance Field:**
    $$ (\sigma, \mathbf{c}) = F_{\sigma, \mathbf{c}}(\mathbf{x}, \mathbf{d}) = (F_\sigma(\mathbf{x}), F_{\text{tex}}(F_{\mathbf{uv}}(\mathbf{x}), \mathbf{d})) $$ [S1]

*   **Rendering Loss:**
    $$ L_{\text{render}} = \|\mathbf{I}_{\text{gt}} - \mathbf{I}\|_2^2 $$ [S1]

*   **Cycle Consistency Loss:**
    Points contributing most to the image are near the surface [S1]. The weight $w_i$ for point $i$ is:
    $$ w_i = T_i(1 - \exp(-\sigma_i \delta_i)) $$ [S1]
    The cycle loss is:
    $$ L_{\text{cycle}} = \sum_{i=1}^{N} w_i \|F_{\mathbf{uv}}^{-1}(F_{\mathbf{uv}}(\mathbf{x}_i)) - \mathbf{x}_i\|_2^2 $$ [S1]

*   **Mask Loss:**
    Using the transmittance of the last point $T_N$ and ground truth mask $M_{\text{gt}}$:
    $$ L_{\text{mask}} = \|M_{\text{gt}} - (1 - T_N)\|_2^2 $$ [S1]

*   **Total Loss:**
    $$ L = L_{\text{render}} + a_1 L_{\text{cycle}} + a_2 L_{\text{mask}} $$ [S1]

**Parameters:**
*   **Shading points per ray:** 256 [S1].
*   **Batch size:** 600 to 800 pixels per iteration [S1].
*   **Batch composition:** 2/3 foreground pixels, 1/3 background pixels [S1].
*   **Cycle loss weight ($a_1$):** 1 [S1].
*   **Mask loss weight ($a_2$):** 1 for most scenes; 0 for scenes with good view coverage [S1].

**Pitfalls and Edge Cases:**
*   **Degenerate Mapping:** Naively adding a texture mapping network to NeRF and supervising only with rendering loss leads to a degenerate texture mapping that does not unwrap the surface [S1].
*   **Empty Space:** Enforcing cycle mapping in empty space away from the surface is meaningless [S1]. The cycle loss is weighted by radiance contribution $w_i$ to focus on surface points [S1].
*   **Missing Views:** If viewpoints do not cover the object entirely, the network may fake shading effects via volume density [S1]. Mask loss is necessary in these cases to prevent this [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(x, L=10):
    """Applies hierarchical positional encoding to each dimension of x."""
    freq_bands = [2.0 ** i for i in range(L + 1)]
    encoded = []
    for f in freq_bands:
        encoded.append(np.sin(f * np.pi * x))
        encoded.append(np.cos(f * np.pi * x))
    return np.concatenate(encoded, axis=-1)

def volume_render(sigma, c, t_vals):
    """Integrates samples along a ray using stratified t-values."""
    deltas = np.diff(t_vals, axis=1)
    alpha = 1.0 - np.exp(-sigma * deltas)
    T = np.concatenate([np.ones_like(alpha[:, :1]), 1.0 - alpha], axis=1)
    T = np.cumprod(T, axis=1)
    weights = T[:, :-1] * alpha
    I = np.sum(weights * c[:, :-1], axis=1)
    return I, weights, T[:, -1]

def forward_step(F_sigma, F_uv, F_tex, F_uv_inv, ray_origins, ray_directions, N_samples=256):
    # 1. Stratified sampling in [0, 1]
    t_vals = np.sort(np.concatenate([np.linspace(0.0, 1.0, N_samples - 1), np.array([1.0])]))
    t_vals = t_vals + np.random.uniform(low=0.0, high=1.0 / N_samples, size=N_samples)
    # 2. March rays
    x_vals = ray_origins[:, None, :] + t_vals[:, :, None] * ray_directions[:, None, :]
    # 3. Encode positions for geometry
    x_enc = positional_encoding(x_vals)
    # 4. Query geometry
    sigma = F_sigma(x_enc)
    # 5. Query texture mapping (raw input)
    uv = F_uv(x_vals)
    # 6. Encode direction for texture
    d_norm = ray_directions / np.linalg.norm(ray_directions, axis=-1, keepdims=True)
    d_enc = positional_encoding(d_norm)
    d_enc = np.broadcast_to(d_enc, (x_vals.shape[0], N_samples, d_enc.shape[-1]))
    # 7. Query texture
    c = F_tex(np.concatenate([uv, d_enc], axis=-1))
    # 8. Volume render
    I, weights, T_N = volume_render(sigma, c, t_vals)
    # 9. Inverse mapping for loss
    uv_flat = uv.reshape(-1, uv.shape[-1])
    x_inv = F_uv_inv(uv_flat).reshape(x_vals.shape)
    return I, sigma, uv, x_vals, x_inv, weights, T_N

def compute_loss(I_rendered, I_gt, sigma, uv, x_vals, x_inv, weights, T_N, M_gt=None, a1=1.0, a2=1.0):
    L_render = np.mean((I_rendered - I_gt) ** 2)
    diff = x_inv - x_vals
    L_cycle = np.mean(weights * np.sum(diff ** 2, axis=-1))
    L_mask = np.mean((M_gt - (1.0 - T_N)) ** 2) if M_gt is not None else 0.0
    return L_render + a1 * L_cycle + a2 * L_mask
```

## Operating characteristics
*   **Time Complexity:** Training is computationally intensive, requiring an initial 50,000 iterations for Chamfer loss initialization followed by approximately 500,000 iterations for full training [S1].
*   **Memory Complexity:** Batch size is limited by GPU memory to 600-800 pixels per iteration [S1].
*   **Performance:** Evaluated on DTU scenes for novel view synthesis, achieving an average PSNR of 28.23 and SSIM of 0.894 [S1]. This is lower than the 30.73 PSNR and 0.938 SSIM reported for NeRF on the same dataset [S1].
*   **Strengths:** Disentangled geometry and appearance; enables intuitive 2D texture editing; discovers more uniform surface parameterization than AtlasNet [S1].
*   **Limitations:** Requires careful tuning of mask loss based on view coverage; initialization of $F_{uv}^{-1}$ can be sensitive to noisy point clouds [S1].

## Background
NeuTex was introduced by Xiang et al. in 2021 [S1]. It was developed to address the "black-box" nature of volumetric neural rendering, where geometry and appearance are entangled, preventing easy editing [S1]. The method builds on NeRF and incorporates concepts from AtlasNet for surface parameterization, but uses differentiable volume rendering and cycle consistency losses instead of noisy point cloud supervision [S1].

## Sources
[S1] NeuTex: Neural Texture Mapping for Volumetric Neural Rendering, https://doi.org/10.1109/cvpr46437.2021.00704, fetched 2026-10-26
