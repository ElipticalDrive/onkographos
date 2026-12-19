# Ced-NeRF


## Overview
Ced-NeRF is a method for reconstructing dynamic scenes using a hybrid representation that combines a high-resolution voxel grid with a canonical space deformation network [S1]. It solves the problem of overfitting artifacts (such as floaters and noisy geometry) that typically plague hybrid representations in dynamic scenes, where the grid converges too quickly relative to the motion prediction [S1]. It distinguishes itself from other dynamic NeRF variants by employing a high-resolution grid for fast convergence, avoiding the slow rendering of separated static/dynamic fields or the lack of convergence speed in sparse voxel grids [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of images with known camera poses and timestamps $t$. A camera ray $\mathbf{r} = \mathbf{o} + s\mathbf{d}$, where $\mathbf{o}$ is the origin, $\mathbf{d}$ is the direction, and $s$ is the depth [S1].
*   **Outputs:** A predicted pixel color $\bar{C}(\mathbf{r})$ [S1].

**Data Structures:**
*   **Grid $G$:** A 3D grid of learnable feature vectors. The method adopts the 8-cell trilinear interpolation approach from Instant-NGP to retrieve features for a given coordinate $(x, y, z)$ [S1].
*   **Deformation Network $\Phi_d$:** A neural network mapping encoded spatial coordinates and time to a displacement vector [S1].
*   **Radiance Field Network $\Phi_r$:** A neural network predicting density $\sigma$ and color $\mathbf{c}$ from grid and direction features [S1].

**Position Encoding:**
Two encoding schemes are used [S1]:
1.  **Frequency Encoding $\gamma(\cdot)$:** Applied to spatial coordinates $\mathbf{x}$, timestamp $t$, and viewing direction $\mathbf{d}$. For a coordinate $\mathbf{p}$ and $L$ frequency bands:
    $$
    \gamma(\mathbf{p}) = (\sin(2^0 \pi \mathbf{p}), \cos(2^0 \pi \mathbf{p}), \dots, \sin(2^{L-1} \pi \mathbf{p}), \cos(2^{L-1} \pi \mathbf{p}))
    $$
2.  **Grid Encoding $\gamma_{grid}(\cdot)$:** Applied to the deformed spatial coordinate $\mathbf{x}'$ only. It retrieves features from the grid $G$ via interpolation [S1]:
    $$
    \gamma_{grid}(\mathbf{x}') = \text{interp}(x', y', z', G)
    $$

**Algorithm Steps:**
1.  **Sample Points:** For a ray $\mathbf{r}$, sample $N$ points $\mathbf{x}_i = \mathbf{o} + s_i \mathbf{d}$ along the ray, where $s_i$ are depth samples [S1].
2.  **Encode Inputs:** Encode the spatial coordinate $\mathbf{x}_i$ and timestamp $t$ using frequency encoding: $\gamma(\mathbf{x}_i)$ and $\gamma(t)$ [S1].
3.  **Compute Deformation:** Calculate the deformed coordinate $\mathbf{x}'_i$ in the canonical space using the deformation network $\Phi_d$ [S1]:
    $$
    \mathbf{x}'_i = \Phi_d(\gamma(\mathbf{x}_i), \gamma(t)) + \mathbf{x}_i
    $$
4.  **Grid Lookup:** Encode the deformed spatial coordinate $\mathbf{x}'_i$ using grid encoding $\gamma_{grid}(\cdot)$ to retrieve features from $G$ [S1].
5.  **Encode Direction:** Encode the viewing direction $\mathbf{d}$ using frequency encoding: $\gamma(\mathbf{d})$ [S1].
6.  **Predict Radiance:** Pass the grid features $\gamma_{grid}(\mathbf{x}'_i)$ and direction features $\gamma(\mathbf{d})$ into the radiance field network $\Phi_r$ to predict density $\sigma_i$ and color $\mathbf{c}_i$ [S1].
7.  **Volume Rendering:** Compute the final color $\bar{C}(\mathbf{r})$ using the standard volumetric rendering integral [S1]:
    $$
    \bar{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
    $$
    where $\delta_i$ is the distance between samples $s_i$ and $s_{i+1}$, and $T_i$ is the accumulated transmittance:
    $$
    T_i = \prod_{j=1}^{i-1} \exp(-\sigma_j \delta_j)
    $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def frequency_encoding(p, L):
    """Computes sinusoidal positional encoding for coordinates p with L bands."""
    scales = 2.0 ** np.arange(L) * np.pi
    return np.concatenate([np.sin(p[:, None, :] * scales), np.cos(p[:, None, :] * scales)], axis=-1)

def trilinear_grid_lookup(p, G):
    """Retrieves features from grid G via trilinear interpolation of the 8 nearest cells [G]."""
    # Standard implementation: compute fractional indices, find 8 neighbors, interpolate weights, return weighted sum.
    # Omitted for brevity as it is a standard graphics primitive [G].
    return np.zeros((p.shape[0], G.shape[-1]))

def render_ray(ray_origin, ray_direction, timestamp, grid, deformation_net, radiance_net, num_samples, L):
    # 1. Sample points along the ray
    s = np.linspace(0.0, 1.0, num_samples) # Depth samples [G]
    points = ray_origin + s[:, None] * ray_direction # (N, 3)

    # 2. Encode spatial coordinates and timestamp
    pos_freq = frequency_encoding(points, L) # (N, D_freq)
    time_freq = frequency_encoding(np.full((points.shape[0], 1), timestamp), L) # (N, D_freq)

    # 3. Compute deformed coordinate in canonical space
    displacement = deformation_net(pos_freq, time_freq) # (N, 3)
    points_deformed = points + displacement # (N, 3)

    # 4. Encode deformed coordinate with grid
    grid_features = trilinear_grid_lookup(points_deformed, grid) # (N, D_grid)

    # 5. Encode viewing direction
    dir_freq = frequency_encoding(np.tile(ray_direction, (num_samples, 1)), L) # (N, D_freq)

    # 6. Predict density and color
    sigma, color = radiance_net(grid_features, dir_freq) # (N,), (N, 3)

    # 7. Volume rendering
    deltas = np.diff(s) # (N-1,)
    deltas = np.append(deltas, 1e10) # Pad last delta to match N samples [G]
    alphas = 1.0 - np.exp(-sigma * deltas) # (N,)
    transmittance = np.ones(num_samples)
    for i in range(1, num_samples):
        transmittance[i] = transmittance[i-1] * (1.0 - alphas[i-1])
    weights = transmittance * alphas
    final_color = np.sum(weights[:, None] * color, axis=0)
    return final_color
```

**Parameters:**
*   **Grid Resolution:** High-resolution grid cells are used to ensure fast convergence [S1]. Exact resolution values are not given in the sources.
*   **Frequency Bands ($L$):** Not given in the sources.
*   **Number of Samples ($N$):** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Overfitting:** Hybrid representations for dynamic scenes are prone to overfitting due to the grid converging faster than the motion prediction can be learned. This results in artifacts such as floaters and noisy geometry on novel views [S1]. Ced-NeRF mitigates this by using a compact auxiliary network for deformation rather than a large separate field [S1].
*   **Coordinate Mapping:** The deformation network maps to a canonical space. Incorrect alignment between the deformed coordinate $\mathbf{x}'$ and the grid lookup can lead to feature misalignment [S1].

## Operating characteristics
*   **Time Complexity:** The method achieves fast rendering speeds and rapid convergence (e.g., 4 minutes on HyperNeRF scenes) compared to state-of-the-art methods [S1]. This is attributed to the use of a high-resolution grid which converges faster than sparse voxel grids or separated fields [S1].
*   **Memory Complexity:** Uses a high-resolution grid $G$ and a compact deformation network [S1].
*   **Performance:** On HyperNeRF scenes, it achieves 4 minutes training time and 34.2 dB PSNR. On DyNeRF scenes, it achieves 21 minutes training time and 30.6 dB PSNR [S1].
*   **Strengths:** Fast training and rendering; high-quality results; avoids artifacts common in other dynamic hybrid methods [S1].
*   **Limitations:** Relies on the assumption that a canonical space deformation can accurately model the motion. Performance may degrade if the deformation is complex and the compact network cannot capture it [S1].

## Background
Ced-NeRF was proposed to address the limitations of existing dynamic neural radiance field methods [S1]. Traditional NeRF models static scenes [S1]. Extensions to dynamic scenes often use deformation networks (e.g., DNeRF) [S1]. Hybrid representations using voxel grids (e.g., Instant-NGP) accelerate training but suffer from overfitting in dynamic contexts [S1]. Ced-NeRF was introduced at AAAI-24 to provide a compact and efficient solution by combining a high-resolution grid with a canonical space deformation model, avoiding the pitfalls of sparse grids or separated static/dynamic fields [S1].

## Sources
[S1] Ced-NeRF: A Compact and Efficient Method for Dynamic Neural Radiance Fields, https://doi.org/10.1609/aaai.v38i4.28138, fetched 2026-10-26
