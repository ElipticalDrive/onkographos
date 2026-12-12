# DVGO Density and Color Rendering

Also called: DVGO volume rendering

## Overview
DVGO is a method for synthesizing novel views of 3D scenes by combining a 3D voxel grid with a shallow multilayer perceptron (MLP) [S1]. It stores density in a voxel grid while using the MLP only for view-dependent color [S1]. It is distinguished from its siblings by its specific use of a shifted softplus activation for density and post-activation trilinear interpolation, which allows for sharper surface reconstruction with fewer grid cells compared to standard approaches [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid $V$ containing density values $\ddot{\sigma}$ and feature values $V^{(f)}$; a ray $r$ defined by origin and direction $d$; hyperparameter $b$ for softplus; MLP parameters $\Theta$; background color $c_{bg}$; near and far plane distances; number of samples $n$ [S1].
*   **Output:** A single pixel color $\hat{C}(r)$ [S1].

**Data Structures:**
*   **Voxel Grid ($V$):** A 3D array of size $N_x \times N_y \times N_z$ storing density values $\ddot{\sigma}$ and feature vectors $f \in \mathbb{R}^C$ [S1].
*   **MLP ($MLP_\Theta$):** A shallow neural network mapping concatenated inputs to RGB color [S1].

**Numbered Steps:**
1.  **Ray Sampling:** For a given ray $r$, sample $n$ points $x_i$ uniformly between the near and far planes [S1]. Let $\delta_i$ be the distance to the adjacent sampled point [S1].
2.  **Trilinear Interpolation:** For each sampled point $x_i$, retrieve the density value $\ddot{\sigma}_i$ and feature vector $f_i$ from the grid $V$ using trilinear interpolation: $\text{interp}(x_i, V) : \mathbb{R}^3 \to \mathbb{R}^C$ [S1].
3.  **Density Activation (Post-Activation):** Apply the shifted softplus function to the interpolated density value to ensure non-negativity: $\sigma_i = \text{softplus}(\ddot{\sigma}_i) = \log(1 + \exp(\ddot{\sigma}_i + b))$, where $b$ is a hyperparameter shift [S1].
4.  **Positional Encoding:** Apply positional encoding to the position $x_i$ and the ray direction $d$ [S1].
5.  **Color Emission:** Pass the concatenated feature vector, encoded position, and encoded direction through the MLP to obtain the view-dependent color emission: $c_i^{(rgb)} = MLP_\Theta(\text{interp}(x_i, V^{(f)}), x_i, d)$ [S1].
6.  **Termination Probability:** Calculate the alpha value (probability of termination) at point $x_i$: $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ [S1].
7.  **Accumulated Transmittance:** Calculate the transmittance $T_i$ from the near plane to point $x_i$: $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$, with $T_1 = 1$ [S1].
8.  **Volume Rendering Quadrature:** Accumulate the color contribution from all samples and add the background color term: $\hat{C}(r) = \sum_{i=1}^{n} T_i \alpha_i c_i^{(rgb)} + T_{n+1} c_{bg}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def dvgo_render(ray_origin, ray_direction, near_plane, far_plane,
                density_grid, feature_grid, b, mlp, c_bg, n_samples):
    # 1. Sample points along the ray
    t_vals = np.linspace(near_plane, far_plane, n_samples)
    points = np.array([ray_origin + t * ray_direction for t in t_vals])
    delta = (far_plane - near_plane) / (n_samples - 1) if n_samples > 1 else 0.0

    # 2. Trilinear Interpolation
    densities_raw = np.array([trilinear_interp(p, density_grid) for p in points])
    features = np.array([trilinear_interp_vec(p, feature_grid) for p in points])

    # 3. Density Activation (Shifted Softplus)
    densities = np.log(1 + np.exp(densities_raw + b))

    # 4. Positional Encoding
    pos_encs = np.array([positional_encoding(p) for p in points])
    dir_enc = positional_encoding(ray_direction)

    # 5. Color Emission via MLP
    mlp_inputs = np.concatenate([features, pos_encs, np.tile(dir_enc, (n_samples, 1))], axis=1)
    colors = np.array([mlp(inp) for inp in mlp_inputs])

    # 6. Termination Probability (Alpha)
    alphas = 1 - np.exp(-densities * delta)

    # 7. Accumulated Transmittance
    transmittances = np.ones(n_samples)
    for i in range(1, n_samples):
        transmittances[i] = transmittances[i-1] * (1 - alphas[i-1])

    # 8. Volume Rendering Quadrature
    t_final = transmittances[-1] * (1 - alphas[-1])
    weights = transmittances * alphas
    accumulated_color = np.sum(weights[:, np.newaxis] * colors, axis=0)
    final_color = accumulated_color + t_final * c_bg
    return final_color

def trilinear_interp(point, grid):
    # Standard trilinear interpolation with boundary clamping [G]
    # ...
def trilinear_interp_vec(point, grid):
    # Standard trilinear interpolation over feature grid [G]
    # ...
def positional_encoding(point):
    # Standard NeRF-style positional encoding [G]
    # ...
```

**Parameters:**
*   $b$: Hyperparameter shift for softplus. Value not given in the sources [S1].
*   $n$: Number of samples per ray. Value not given in the sources [S1].
*   $\delta$: Step size. Determined by near/far planes and $n$ [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The softplus function $\log(1 + \exp(x))$ can suffer from overflow if $x$ is large. Implementation should use the stable form `softplus(x) = max(x, 0) + log(1 + exp(-|x|))` [G].
*   **Boundaries:** Trilinear interpolation requires handling points outside the voxel grid bounds. Standard practice is to clamp coordinates or return zero/transparent values [G].
*   **Degenerate Input:** If density is zero everywhere, the ray passes through transparently, returning only $c_{bg}$ [S1].
*   **Post-Activation:** Applying non-linear activation functions after trilinear interpolation produces sharp surfaces, requiring fewer cells for surface detail [S1].

## Subtopics

### Mip-NeRF Density Activation
Uses the same shifted softplus activation for density mapping as DVGO [S1]. Chosen when compatibility with Mip-NeRF's density representation is desired [S1].

### Trilinear Interpolation
The standard interpolation method used in DVGO for grid sampling [S1]. Chosen for its balance of speed and smoothness, though post-activation mitigates blurring [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** DVGO produces sharp surfaces with fewer cells compared to standard NeRF, implying faster convergence or lower memory for similar visual quality [S1]. Specific hardware metrics are not given in the sources [S1].
*   **Strengths:** View-dependent color; sharp surfaces via post-activation; lower memory than full NeRF [S1].
*   **Limitations:** Requires voxel grid storage; view-dependent color still requires MLP evaluation per sample; limited by grid resolution for fine details not captured by features [G].
*   **When to use:** When view-dependent effects are important but full NeRF memory is prohibitive [G].
*   **When not to use:** When memory is extremely constrained (use procedural) or when view-independent color is sufficient (use pure voxel rendering) [G].

## Background
DVGO was introduced in the paper "NeRF Synthesis with Shading Guidance" [S1]. It builds upon the principles of NeRF but optimizes the representation by separating density and color into a voxel grid and an MLP respectively [S1]. The method leverages the shifted softplus activation from Mip-NeRF to ensure non-negative densities [S1].

## Sources
[S1] NeRF Synthesis with Shading Guidance, https://link.springer.com/chapter/10.1007/978-981-99-9666-7_16, fetched 2026-10-26
