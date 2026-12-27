# Minimal NeRF Volumetric Rendering

Also called: Keras NeRF example

## Overview
Minimal NeRF Volumetric Rendering is a simplified implementation of Neural Radiance Fields using a single multi-layer perceptron (MLP) to perform volumetric rendering, depth estimation, and novel-view synthesis [S1, unofficial]. It differs from the full NeRF architecture by omitting coarse/fine hierarchical sampling, importance sampling, and separate geometry/texture networks, relying instead on a single 64-unit MLP with 32 samples per ray [S1, unofficial]. This approach prioritizes code clarity and educational utility over rendering fidelity, serving as a baseline for understanding the core differentiable rendering pipeline [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera pose (4×4 transformation matrix), focal length, image dimensions (height, width), near/far bounds, number of samples per ray, and the trained MLP weights [S1, unofficial].
*   **Outputs:** Rendered RGB image and rendered depth map [S1, unofficial].

**Data Structures:**
*   **Ray Data:** Two tensors of shape `(H, W, 3)` for `ray_origins` and `ray_directions` [S1, unofficial].
*   **Sample Data:** Tensor `t_vals` of shape `(N,)` containing sample distances along the ray [S1, unofficial].
*   **MLP Input:** Tensor of raw 3D coordinates expanded via positional encoding [S1, unofficial].
*   **MLP Output:** Tensor of shape `(N, 4)` containing `(RGB, sigma)` [S1, unofficial].

**Positional Encoding:**
The input coordinates $x \in \mathbb{R}^3$ are expanded using 16 levels of sinusoidal functions [S1, unofficial]. For each dimension $x_d$ of the input, the encoding concatenates the raw coordinates with sine and cosine functions at frequencies $2^i$ for $i \in [0, 15]$:
$$
\text{PE}(x) = [x] \oplus \bigoplus_{i=0}^{15} [\sin(2^i x), \cos(2^i x)]
$$
This expands the 3D coordinates into a higher-dimensional feature vector [S1, unofficial].

**MLP Architecture:**
A single Dense MLP with 8 layers, 64 hidden units, and ReLU activation [S1, unofficial]. Skip connections concatenate the original encoded input features to hidden layers where the layer index $i$ satisfies $i \% 4 == 0$ and $i > 0$ [S1, unofficial]. The final layer outputs 4 values: 3 for RGB color and 1 for volume density $\sigma$ [S1, unofficial].

**Volumetric Rendering Steps:**
1.  **Ray Generation:** Generate a meshgrid of pixel coordinates $(i, j)$ [S1, unofficial]. Compute directions relative to the focal length, rotate by the camera rotation matrix $R = \text{pose}[:3, :3]$, and set origins to the camera position $o = \text{pose}[:3, -1]$ [S1, unofficial].
2.  **Sampling:** Generate $N$ sample distances $t$ linearly spaced between near ($2.0$) and far ($6.0$) bounds [S1, unofficial]. During training, add uniform noise scaled by the interval size to $t$ [S1, unofficial]. Compute 3D points using the ray equation $r(t) = o + t \cdot d$ [S1, unofficial].
3.  **Encoding & Network Forward:** Apply positional encoding to the 3D points [S1, unofficial]. Pass through the MLP to get $\sigma_i$ and $c_i$ (RGB) for each sample $i$ [S1, unofficial].
4.  **Alpha Calculation:** Compute interval lengths $\Delta_i = t_{i+1} - t_i$ [S1, unofficial]. Append $10^{10}$ to the final delta to handle the last interval [S1, unofficial]. Apply ReLU to $\sigma$ to ensure non-negativity [S1, unofficial]. Compute alpha:
    $$
    \alpha_i = 1 - \exp(-\sigma_i \Delta_i)
    $$
5.  **Transmittance:** Compute cumulative transmittance $T_i$, excluding the current sample:
    $$
    T_i = \prod_{j<i} (1 - \alpha_j)
    $$
    Add $10^{-10}$ to $(1 - \alpha_j)$ before the cumulative product to prevent numerical instability (NaNs) from exact zeros [S1, unofficial].
6.  **Weights:** Compute rendering weights:
    $$
    w_i = T_i \alpha_i
    $$
7.  **Accumulation:**
    *   **RGB:** $RGB = \sum_i w_i c_i$ [S1, unofficial]
    *   **Depth:** $Depth = \sum_i w_i t_i$ [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

def positional_encoding(positions, num_levels=16):
    """Expand 3D coordinates using sinusoidal positional encoding per evidence."""
    pe = positions
    for i in range(num_levels):
        freq = 2.0 ** i
        pe = np.concatenate([pe, np.sin(freq * positions), np.cos(freq * positions)], axis=-1)
    return pe

def get_rays(height, width, focal, pose):
    """Generate camera rays from pose and intrinsic parameters."""
    i, j = np.meshgrid(np.arange(width), np.arange(height), indexing='xy')
    dirs = np.stack([
        (i - width / 2.0) / focal,
        (j - height / 2.0) / focal,
        np.ones_like(i)
    ], axis=-1)
    rot_matrix = pose[:3, :3]
    dirs = np.einsum('ij,hwj->hwi', rot_matrix, dirs)
    origins = np.broadcast_to(pose[:3, 3], (height, width, 3))
    return origins, dirs

def render_flat_rays(origins, directions, near, far, num_samples, random_sampling):
    """Sample points along rays."""
    t_vals = np.linspace(near, far, num_samples)
    if random_sampling:
        noise = np.random.uniform(size=t_vals.shape)
        interval = (far - near) / num_samples
        t_vals = t_vals + noise * interval
    origins = origins[..., np.newaxis, :]
    directions = directions[..., np.newaxis, :]
    t_vals = t_vals[np.newaxis, np.newaxis, :]
    rays = origins + t_vals * directions
    return rays, t_vals.squeeze()

def render_rgb_depth(model, rays, t_vals, height, width, is_training):
    """Perform volumetric rendering."""
    B, H, W, N, _ = rays.shape
    rays_flat = rays.reshape(-1, N, 3)
    pe_rays = positional_encoding(rays_flat)
    pe_flat = pe_rays.reshape(-1, pe_rays.shape[-1])
    outputs = model(pe_flat, training=is_training)
    outputs = outputs.reshape(B, H, W, N, 4)
    rgb = outputs[..., :3]
    sigma = outputs[..., 3]
    sigma = np.maximum(sigma, 0.0)
    deltas = t_vals[1:] - t_vals[:-1]
    deltas = np.append(deltas, 1e10)
    deltas = deltas[np.newaxis, np.newaxis, :]
    alpha = 1.0 - np.exp(-sigma * deltas)
    one_minus_alpha = 1.0 - alpha + 1e-10
    cumprod = np.cumprod(one_minus_alpha, axis=-1)
    ones = np.ones_like(one_minus_alpha[..., :1])
    transmittance = np.concatenate([ones, cumprod[..., :-1]], axis=-1)
    weights = transmittance * alpha
    rgb_rendered = np.sum(weights[..., np.newaxis] * rgb, axis=-2)
    t_vals_expanded = t_vals[np.newaxis, np.newaxis, :]
    depth_rendered = np.sum(weights * t_vals_expanded, axis=-1, keepdims=True)
    return rgb_rendered, depth_rendered
```

**Parameters:**
*   Near bound: $2.0$ [S1, unofficial]
*   Far bound: $6.0$ [S1, unofficial]
*   Samples per ray: $32$ [S1, unofficial]
*   Positional encoding levels: $16$ [S1, unofficial]
*   MLP hidden units: $64$ [S1, unofficial]
*   MLP layers: $8$ [S1, unofficial]

**Edge Cases and Pitfalls:**
*   **Numerical Stability:** Adding $10^{-10}$ to $(1 - \alpha)$ before cumulative product prevents NaNs if $\alpha$ is exactly $1.0$ [S1, unofficial].
*   **Last Interval:** Appending $10^{10}$ to the delta array ensures the alpha calculation for the final sample is valid, effectively making the transmittance drop to zero at infinity [S1, unofficial].
*   **Non-negative Density:** ReLU is applied to $\sigma$ to ensure physical validity and numerical stability in the exponential [S1, unofficial].

## Subtopics

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The implementation uses $N=32$ samples per ray and $L=8$ MLP layers, which is significantly faster than full NeRF configurations that use $N=256+$ samples and hierarchical sampling [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. The method maintains a low memory footprint due to the single network and few samples [S1, unofficial].
*   **Performance:** Designed for educational clarity and Colab execution [S1, unofficial]. It does not claim high-fidelity metrics like SSIM or LPIPS [S1, unofficial].
*   **Strengths:** Simple implementation, easy to debug, and low computational cost [S1, unofficial].
*   **Limitations:** Lower visual quality compared to full NeRF due to the lack of hierarchical sampling and multiple networks [S1, unofficial].
*   **When to Use:** Educational purposes, rapid prototyping, and environments with limited computational resources [S1, unofficial].
*   **When Not to Use:** Production-quality novel view synthesis requiring high fidelity [S1, unofficial].

## Background
This method is based on the official Keras NeRF example, adapted for TensorFlow/Keras 3 [S1, unofficial]. It implements the core volumetric rendering principles described in the original NeRF paper [S1, unofficial]. The specific implementation details (64-unit MLP, 32 samples, 16-level PE) are derived from the Keras example repository [S1, unofficial].

## Sources
[S1] BodanampatiMohith/3D-volumetric-rendering-with-NeRF, https://github.com/BodanampatiMohith/3D-volumetric-rendering-with-NeRF, fetched 2026-11-02 (unofficial)
