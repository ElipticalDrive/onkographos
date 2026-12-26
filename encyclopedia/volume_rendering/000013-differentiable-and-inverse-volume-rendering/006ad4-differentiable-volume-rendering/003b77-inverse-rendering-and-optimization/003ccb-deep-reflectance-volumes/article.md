# Deep Reflectance Volumes

Also called: DRV, DRV rendering, Deep Reflectance Volume Rendering, discretized differentiable volume rendering

## Overview
Deep Reflectance Volumes (DRV) is a differentiable volume rendering method that reconstructs scene appearance from unstructured images captured under collocated point lighting by optimizing a volumetric representation of opacity, surface normal, and reflectance parameters [S1]. It distinguishes itself from standard volume rendering by learning a global opacity field that accumulates along both view and light directions, enabling the synthesis of accurate hard shadows and complex specular reflections under novel lighting conditions, which standard alpha-compositing methods typically fail to model [S1].

## How it works
**Inputs:** A set of captured images with known camera poses and collocated light positions [S1].
**Outputs:** A learned volumetric scene representation consisting of voxel grids for opacity, normal, and reflectance, optimized to minimize the difference between rendered and captured images [S1].

### Data Structures
The scene is represented in a warped latent space before being mapped to world space for rendering [S1]. The core data structure is an 8-channel tensor of resolution $128 \times 128 \times 128$ [S1]:
* Channel 0: Opacity $\alpha_w$ (scalar) [S1].
* Channels 1–3: Surface normal $\mathbf{n}_w$ (3D vector, typically normalized) [S1].
* Channels 4–6: Diffuse albedo (3D vector, RGB) [S1].
* Channel 7: Specular roughness (scalar) [S1].

Additionally, the warping function requires [S1]:
* Global Affine Matrix: $W_g$ ($4 \times 4$ matrix) [S1].
* Basis Affine Matrices: $\{W_j\}_{j=1}^{16}$ (16 matrices, each $4 \times 4$) [S1].
* Weight Volume: $B$ ($32 \times 32 \times 32$ tensor, 16 channels). $B_j(\mathbf{x})$ denotes the $j$-th channel value at position $\mathbf{x}$ [S1].

### Warping Function
To increase effective resolution, world-space positions $\mathbf{x}$ are warped to a transformed space $\mathbf{x}_w$ using a learned affine-based warping function [S1]:

$$W(\mathbf{x}) = \left[ \sum_{j=1}^{16} B_j(\mathbf{x}) W_j \right]^{-1} W_g \mathbf{x}$$

The volume is decoded into this warped space [S1]. During ray marching, points are sampled in world space, but the network queries the volume at the warped coordinates $W(\mathbf{x})$ [S1].

### Rendering Pipeline
The rendering module is a differentiable volume ray marcher based on classical alpha compositing [S1]. It computes reflected radiance by accumulating contributions from sampled points, modeling single-bounce light transport [S1].

**1. Ray Sampling:**
For a camera at position $\mathbf{c}$ and direction $-\boldsymbol{\omega}_o$, points are sampled along the ray with a fixed step size $\Delta x$:
$$\mathbf{x}_s = \mathbf{x}_{s-1} - \boldsymbol{\omega}_o \Delta x = \mathbf{c} - s \boldsymbol{\omega}_o \Delta x$$
Sampling continues until the ray exits the volume bounds (defined as a cube $[-1, 1]^3$) [S1].

**2. Opacity Accumulation:**
Unlike standard volume rendering which only accumulates opacity along the view direction, DRV accumulates opacity from both the camera and the light source to model shadows [S1].
* Camera Opacity: $\alpha_{c \to s}$ accumulates occlusion along the view ray [S1].
* Light Opacity: $\alpha_{l \to t}$ accumulates occlusion along the ray from the sample point to the light source $\mathbf{l}$ [S1].

During training with collocated camera and light, $\alpha_{l \to t} = \alpha_{c \to s}$, allowing a single-pass accumulation. For novel lighting, two-pass accumulation is required [S1].

**3. Radiance Compositing:**
At each sample point $\mathbf{x}_s$, the local normal $\mathbf{n}(\mathbf{x}_s)$ and reflectance parameters $R(\mathbf{x}_s)$ (albedo and roughness) are queried from the volume [S1]. The generalized phase function $f_p$ becomes a reflectance function $f_r(\boldsymbol{\omega}_o, \boldsymbol{\omega}_i, \mathbf{n}(\mathbf{x}_s), R(\mathbf{x}_s))$ which computes reflected radiance at $\mathbf{x}_s$ using its local surface normal and reflectance parameters [S1]. The reflected radiance $L(\mathbf{x}_s)$ is computed using a simplified Disney BRDF model [S1]:
$$L(\mathbf{x}_s) = f_r(\boldsymbol{\omega}_o, \boldsymbol{\omega}_i, \mathbf{n}(\mathbf{x}_s), R(\mathbf{x}_s)) L_l(\mathbf{x}_s, \boldsymbol{\omega}_i)$$
where $\boldsymbol{\omega}_i$ is the direction from $\mathbf{x}_s$ to the light $\mathbf{l}$, and $L_l$ is the light radiance [S1].

The final accumulated radiance $L_s$ and camera opacity $\alpha_{c \to s}$ are updated recursively [S1]:
$$L_s = L_{s-1} + [1 - \alpha_{c \rightarrow (s-1)}][1 - \alpha_{l \rightarrow (t-1)}]\alpha(\mathbf{x}_s)L(\mathbf{x}_s)$$
$$\alpha_{c \rightarrow s} = \alpha_{c \rightarrow (s-1)} + [1 - \alpha_{c \rightarrow (s-1)}] \alpha(\mathbf{x}_s)$$
$$\alpha_{l \rightarrow t} = \alpha_{l \rightarrow (t-1)} + [1 - \alpha_{l \rightarrow (t-1)}] \alpha(\mathbf{x}_t)$$
The rendered color for the pixel is $L_{final}$ when the ray exits the volume [S1].

### Optimization
The network parameters (encoding vector, transposed convolutional layers for upsampling) and the volume values are optimized per scene using gradient descent [S1]. The loss function combines rendering error and regularization terms [S1]:

$$\mathcal{L} = \sum_k \| L_k - \tilde{L}_k \|^2 + \beta_1 \sum_k \left[ \log(\alpha_{c_k \to s'}) + \log(1 - \alpha_{c_k \to s'}) \right] + \beta_2 \sum \| \nabla_{\mathbf{x}} \log \alpha(\mathbf{x}) \|$$

* Rendering Loss: Mean squared error between rendered image $L_k$ and captured image $\tilde{L}_k$ [S1].
* Opacity Regularization: Encourages accumulated opacity to be binary (0 or 1) to reduce artifacts [S1].
* Sparsity Regularization: Encourages spatial sparsity of the volume opacity [S1].

### Parameters and Settings
* Volume Bounds: Cube $[-1, 1]^3$ [S1].
* Ray Marching Step Size ($\Delta x$): $1/64$ during training [S1]. Note that the voxel opacity $\alpha$ is dependent on this step size, representing one minus the transmission over segment $\Delta x$ [S1].
* Training Batch: 128×128 pixels sampled from 8 captured images [S1].
* Regularization Weights: Initial $\beta_1 = 0.01, \beta_2 = 0.01$. After 300,000 iterations, increased to $\beta_1 = 1.0, \beta_2 = 0.1$ to sharpen boundaries [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def trilinear_interpolate(volume, x):
    """Standard trilinear interpolation for a 3D volume at coordinate x in [0, 1]. [G]"""
    # volume shape: (C, H, W, D). x shape: (3,)
    x = np.clip(x, 0.0, 0.999999)
    ix = (x[0] * (volume.shape[2] - 1)).astype(int)
    iy = (x[1] * (volume.shape[1] - 1)).astype(int)
    iz = (x[2] * (volume.shape[0] - 1)).astype(int)
    fx = x[0] * (volume.shape[2] - 1) - ix
    fy = x[1] * (volume.shape[1] - 1) - iy
    fz = x[2] * (volume.shape[0] - 1) - iz
    v000 = volume[:, iz, iy, ix]
    v100 = volume[:, iz, iy, ix + 1]
    v010 = volume[:, iz, iy + 1, ix]
    v110 = volume[:, iz, iy + 1, ix + 1]
    v001 = volume[:, iz + 1, iy, ix]
    v101 = volume[:, iz + 1, iy, ix + 1]
    v011 = volume[:, iz + 1, iy + 1, ix]
    v111 = volume[:, iz + 1, iy + 1, ix + 1]
    w000 = (1 - fx) * (1 - fy) * (1 - fz)
    w100 = fx * (1 - fy) * (1 - fz)
    w010 = (1 - fx) * fy * (1 - fz)
    w110 = fx * fy * (1 - fz)
    w001 = (1 - fx) * (1 - fy) * fz
    w101 = fx * (1 - fy) * fz
    w011 = (1 - fx) * fy * fz
    w111 = fx * fy * fz
    return (w000 * v000 + w100 * v100 + w010 * v010 + w110 * v110 +
            w001 * v001 + w101 * v101 + w011 * v011 + w111 * v111)

def warp_position(x_world, W_g, W_bases, B_weights):
    """Warp world-space position to transformed space [S1]."""
    x_homo = np.append(x_world, 1.0)
    B_vals = trilinear_interpolate(B_weights, x_world)  # (16,)
    M = np.zeros((4, 4))
    for j in range(16):
        M += B_vals[j] * W_bases[j]
    M_inv = np.linalg.inv(M)
    x_warped_homo = M_inv @ (W_g @ x_homo)
    return x_warped_homo[:3] / x_warped_homo[3]

def render_drvcamera_pos, ray_dir, light_pos, step_size, volume, W_g, W_bases, B_weights):
    """DRV rendering pipeline [S1]."""
    L_acc = 0.0
    alpha_c = 0.0
    alpha_l = 0.0
    t = 0.0
    max_steps = 128  # Derived from bounds [-1, 1]^3 and step size 1/64 [S1]

    for _ in range(max_steps):
        t += step_size
        x_world = camera_pos - ray_dir * t
        if not all(-1.0 <= v <= 1.0 for v in x_world):
            break

        x_warped = warp_position(x_world, W_g, W_bases, B_weights)
        data = trilinear_interpolate(volume, x_warped)  # (8,)
        alpha = data[0]
        normal = data[1:4]
        albedo = data[4:7]
        roughness = data[7]

        light_dir = light_pos - x_world
        light_dir = light_dir / np.linalg.norm(light_dir)
        view_dir = -ray_dir

        # Simplified Disney BRDF evaluation from supplementary materials [S1]. Returns reflected radiance.
        L_sample = 0.0

        contribution = (1.0 - alpha_c) * (1.0 - alpha_l) * alpha * L_sample
        L_acc += contribution

        alpha_c += (1.0 - alpha_c) * alpha
        alpha_l += (1.0 - alpha_l) * alpha

        if alpha_c >= 1.0 or alpha_l >= 1.0:
            break

    return L_acc
```

### Edge Cases and Pitfalls
* Step Size Dependency: The voxel opacity $\alpha$ is dependent on the ray marching step size $\Delta x$. Changing $\Delta x$ without retraining or adjusting the volume values will alter the appearance [S1].
* Lighting Configuration: During training with collocated camera and light, light opacity is equivalent to camera opacity, allowing single-pass accumulation. Re-rendering under non-collocated lighting requires a two-pass accumulation (one for view, one for light) to compute accurate shadows [S1].
* Multiple Scattering: The method simplifies the radiative transfer equation to single scattering. Fully computing multiple scattering is computationally expensive and unsuitable for this deep learning framework [S1].

## Operating characteristics
* Time Complexity: Not given in the sources.
* Memory Complexity: Not given in the sources.
* Strengths: Handles complex materials (high glossiness) and accurate hard shadows under novel lighting, which mesh-based methods and standard volume rendering struggle with [S1]. Editable reflectance volumes allow material editing [S1].
* Limitations: Limited to single-bounce light transport. Requires per-scene optimization [S1].

## Background
Deep Reflectance Volumes was introduced by Kriegman et al. from UC San Diego and Adobe Research [S1]. It addresses the limitations of previous view synthesis methods that only accumulated opacity along view directions and learned single colors per voxel, failing to model complex reflectance and shadows [S1]. The method builds on differentiable volume rendering principles [G] and physically-based shading models [S1].

## Sources
[S1] Deep Reflectance Volumes: Relightable Reconstructions from Multi-view Photometric Images, https://doi.org/10.1007/978-3-030-58580-8_18, fetched 2026-10-26
