# NeRFLight

Also called: NeRFLight: Fast and Light Neural Radiance Fields using a Shared Feature Grid

## Overview
NeRFLight is a neural radiance field architecture designed to reduce model size and increase rendering speed by splitting the density field volume into $N$ regions, each with a different decoder, but sharing a single common feature grid [S1, S2, S3]. This forces features to learn a compact representation valid for different parts of the scene, reducing memory footprint while maintaining real-time performance [S2, S3]. Unlike Instant-NGP, NeRFLight avoids multiresolution hash-grids and half-precision storage, instead using multiple density decoders to handle feature collisions, thereby avoiding the rendering speed loss caused by multiple linear interpolations in hash-grids [S1, S2, S3]. Unlike KiloNeRF, NeRFLight does not bake a large number of MLPs, achieving an 8x reduction in total features compared to separate grids per region [S1, S2, S3].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D scene coordinates $\mathbf{x}$, viewing direction $\mathbf{d}$, and a ray $\mathbf{r}(t) = \mathbf{o} + \mathbf{d}t$ [S2].
*   **Output:** Density $\sigma$, intermediate feature vector $\mathbf{h}$, and color $\mathbf{c}$ [S2].

**Data Structures:**
1.  **Shared Feature Grid:** An explicit voxel grid located at the vertices of a grid structure [S2]. The grid is shared across all $N$ regions [S1, S2, S3]. Features are arranged symmetrically on each region [S1, S2, S3].
2.  **Density Decoders:** $N$ separate Multi-Layer Perceptrons (MLPs), denoted $\theta_i$ for region $i \in [1, N]$ [S2]. Each decoder takes the interpolated features from the shared grid as input [S1, S2, S3].
3.  **Color Decoder:** A single shared MLP, denoted $\theta_{color}$, which takes the intermediate representation $\mathbf{h}$ and the viewing direction $\mathbf{d}$ as input [S1, S2, S3].

**Parameters:**
*   $N$: The number of regions the volume is split into. The implementation uses $N=8$ [S1, S2, S3].
*   $\theta_i$: The region-specific density decoder for region $i$ [S2].
*   $\theta_{color}$: The shared color decoder [S2].

**Steps:**
1.  **Volume Splitting:** Split the 3D scene volume into $N$ distinct spatial regions [S1, S3].
2.  **Feature Grid Initialization:** Create a single shared explicit feature grid [S1]. The features are disposed of symmetrically on each region to favor feature pruning after training and allow smooth gradient transitions between neighboring voxels [S1, S2, S3].
3.  **Ray Sampling:** For a ray $\mathbf{r}_j(t) = \mathbf{o}_j + \mathbf{d}_j t$, sample points $\mathbf{x}_j$ along the ray [S2].
4.  **Region Identification:** Determine which region $i$ contains the sampled point $\mathbf{x}_j$ [S2].
5.  **Feature Interpolation:** Retrieve and interpolate features $\hat{\mathbf{f}}(\mathbf{x}_j)$ from the shared feature grid at location $\mathbf{x}_j$ [S2].
6.  **Density Prediction:** Pass the interpolated features $\hat{\mathbf{f}}(\mathbf{x}_j)$ into the region-specific density decoder $\theta_i$ corresponding to region $i$ to obtain density $\sigma_j$ and an intermediate representation $\mathbf{h}_j$ [S1, S2, S3]:
    $$
    \sigma_j, \mathbf{h}_j = \theta_i(\hat{\mathbf{f}}(\mathbf{x}_j)), \quad i \in [1, N]
    $$
7.  **Color Prediction:** Pass the intermediate representation $\mathbf{h}_j$ and the positional encoding of the viewing direction $\gamma(\mathbf{d}_j)$ into the single shared color decoder $\theta_{color}$ to obtain color $\mathbf{c}_j$ [S1, S2, S3]:
    $$
    \mathbf{c}_j = \theta_{color}(\mathbf{h}_j, \gamma(\mathbf{d}_j))
    $$
8.  **Rendering Integration:** Apply deterministic volume integration to accumulate radiance along the ray [S1, S2, S3]. This is preferred over Monte Carlo integration for better representation and speed [S1, S2, S3].
9.  **Training Strategies:** Use implicit feature initialization [S1, S2, S3]. Use a coarse-to-fine strategy to speed up training [S1, S3]. Perform empty space pruning to accelerate model inference [S1, S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(v, num_freq_bands=10):
    """Standard positional encoding for NeRF [G]."""
    encoded = []
    for i in range(num_freq_bands):
        freq = 2.0 ** i
        encoded.extend([math.sin(freq * math.pi * v[k]), math.cos(freq * math.pi * v[k])] for k in range(3))
    return list(v) + encoded

def trilinear_interpolate(grid, x, res):
    """Trilinear interpolation from an explicit voxel grid [G]."""
    scale = res - 1
    sx, sy, sz = x[0] * scale, x[1] * scale, x[2] * scale
    x0, y0, z0 = int(math.floor(sx)), int(math.floor(sy)), int(math.floor(sz))
    x1, y1, z1 = min(x0 + 1, res - 1), min(y0 + 1, res - 1), min(z0 + 1, res - 1)
    wx, wy, wz = sx - x0, sy - y0, sz - z0

    def get_val(ix, iy, iz):
        return grid[ix][iy][iz]

    c000 = get_val(x0, y0, z0)
    c100 = get_val(x1, y0, z0)
    c010 = get_val(x0, y1, z0)
    c110 = get_val(x1, y1, z0)
    c001 = get_val(x0, y0, z1)
    c101 = get_val(x1, y0, z1)
    c011 = get_val(x0, y1, z1)
    c111 = get_val(x1, y1, z1)

    c00 = [c000[k] * (1 - wx) + c100[k] * wx for k in range(len(c000))]
    c01 = [c010[k] * (1 - wx) + c110[k] * wx for k in range(len(c010))]
    c10 = [c001[k] * (1 - wx) + c101[k] * wx for k in range(len(c001))]
    c11 = [c011[k] * (1 - wx) + c111[k] * wx for k in range(len(c011))]

    c0 = [c00[k] * (1 - wy) + c01[k] * wy for k in range(len(c00))]
    c1 = [c10[k] * (1 - wy) + c11[k] * wy for k in range(len(c10))]

    return [c0[k] * (1 - wz) + c1[k] * wz for k in range(len(c0))]

def get_region_index(x, N_regions=8):
    """Determines the octant index (0-7) for coordinate x in [0, 1] [G]."""
    nx, ny, nz = 2 * x[0] - 1, 2 * x[1] - 1, 2 * x[2] - 1
    idx = 0
    if nx >= 0: idx += 1
    if ny >= 0: idx += 2
    if nz >= 0: idx += 4
    return idx

def density_decoder_forward(features, weights):
    """Forward pass for region-specific density MLP [G]."""
    h = features
    for W, b in weights[:-1]:
        h = [max(0.0, sum(h[j] * W[j][k] for j in range(len(h))) + b[k]) for k in range(len(b))]
    W_out, b_out = weights[-1]
    sigma = max(0.0, sum(h[j] * W_out[j][0] for j in range(len(h))) + b_out[0])
    h_inter = [sum(h[j] * W_out[j][k] for j in range(len(h))) + b_out[k] for k in range(1, len(b_out))]
    return sigma, h_inter

def color_decoder_forward(h_inter, d_enc, weights):
    """Forward pass for shared color MLP [G]."""
    h = h_inter + d_enc
    for W, b in weights[:-1]:
        h = [max(0.0, sum(h[j] * W[j][k] for j in range(len(h))) + b[k]) for k in range(len(b))]
    W_out, b_out = weights[-1]
    return [sum(h[j] * W_out[j][k] for j in range(len(h))) + b_out[k] for k in range(len(b_out))]

def sample_points(ray_o, ray_d, num_samples, near, far):
    """Uniform stratified sampling along ray [G]."""
    t_vals = [near + (far - near) * (i + 0.5) / num_samples for i in range(num_samples)]
    return [[ray_o[k] + ray_d[k] * t for k in range(3)] for t in t_vals]

def nerflight_forward(shared_grid, density_decoders, color_decoder_weights, ray_o, ray_d, num_samples, grid_res, N_regions, near, far):
    """NeRFLight forward pass matching the method steps."""
    x_vals = sample_points(ray_o, ray_d, num_samples, near, far)
    densities, colors, h_list = [], [], []
    for x in x_vals:
        region_idx = get_region_index(x, N_regions)
        f_hat = trilinear_interpolate(shared_grid, x, grid_res)
        sigma, h_inter = density_decoder_forward(f_hat, density_decoders[region_idx])
        d_enc = positional_encoding(ray_d)
        c = color_decoder_forward(h_inter, d_enc, color_decoder_weights)
        densities.append(sigma)
        colors.append(c)
        h_list.append(h_inter)
    return densities, colors, x_vals

def render_ray(densities, colors, x_vals, near, far):
    """Deterministic volume rendering [G]."""
    deltas = []
    for i in range(len(x_vals) - 1):
        deltas.append(math.sqrt(sum((x_vals[i+1][k] - x_vals[i][k])**2 for k in range(3))))
    deltas.append(0.0)
    alpha = [1.0 - math.exp(-densities[i] * deltas[i]) for i in range(len(densities))]
    transmittance = [1.0]
    for i in range(1, len(alpha)):
        transmittance.append(transmittance[-1] * (1.0 - alpha[i-1]))
    final_color = [0.0, 0.0, 0.0]
    for i in range(len(colors)):
        for k in range(3):
            final_color[k] += transmittance[i] * alpha[i] * colors[i][k]
    return final_color
```

**Edge Cases and Pitfalls:**
*   **Feature Collisions:** By sharing the grid, features must represent multiple spatial positions [S1, S2, S3].
*   **Region Boundaries:** Discontinuities may occur at region boundaries if the feature symmetry is not properly enforced. The symmetric placement of features favors smooth gradient transitions [S1, S2, S3].
*   **Pruning:** Empty space pruning is used to accelerate inference [S1, S3].

## Operating characteristics
*   **Time Complexity:** Rendering speed is up to 181 FPS [S1, S2, S3]. This is significantly faster than methods using multiresolution hash-grids due to the avoidance of multiple linear interpolations [S1, S2, S3].
*   **Memory Complexity:** Model size is 14MB [S1, S2, S3]. This is an 8x reduction in total features compared to using separate grids for each region [S1, S2, S3].
*   **Performance Metrics:** The FPS/MB ratio is 2x larger than the closest state-of-the-art approach [S1, S2, S3].
*   **Strengths:** Real-time view synthesis (>150 FPS), small model size (14MB), high rendering quality (PSNR/SSIM comparable to larger models) [S1, S2, S3].
*   **Limitations:** The shared feature grid may struggle with very high-frequency details that differ significantly between regions, although the symmetric configuration helps mitigate this [S1, S2, S3].
*   **When to Use:** Bandwidth-constrained applications, real-time view synthesis, scenarios requiring small model footprints [S1, S2, S3].
*   **When Not to Use:** Scenes with extremely complex, high-frequency view-dependent effects that cannot be compactly represented in a shared grid [S1, S2, S3].

## Background
NeRFLight was introduced by Rivas-Manzaneque et al. in 2023 [S1, S2, S3]. It extends grid-based NeRF methods by dividing the scene into eight different regions, effectively splitting NeRF into separate density and color fields, but using a shared feature grid [S4]. This approach avoids the memory demands of baking large numbers of MLPs (as in KiloNeRF) and the interpolation overhead of multiresolution hash-grids (as in Instant-NGP) [S1, S2, S3]. The method leverages deterministic volume integration from [48] for better accuracy and speed [S1, S2, S3].

## Sources
[S1] NeRFLight: Fast and Light Neural Radiance Fields using a Shared Feature Grid, https://doi.org/10.1109/cvpr52729.2023.01195, fetched 2026-10-26
[S2] NeRFLight: Fast and Light Neural Radiance Fields using a ..., https://www.iri.upc.edu/files/scidoc/2861-NeRFLight%3A-Fast-and-Light-Neural-Radiance-Fields-using-a-Shared-Feature-Grid.pdf, fetched 2026-10-27
[S3] NeRFLight: Fast and Light Neural Radiance Fields using a Shared Feature Grid, https://openaccess.thecvf.com/content/CVPR2023/html/Rivas-Manzaneque_NeRFLight_Fast_and_Light_Neural_Radiance_Fields_Using_a_Shared_CVPR_2023_paper.html, fetched 2026-10-27
[S4] Methods and Strategies for Improving the Novel View Synthesis Quality of Neural Radiation Field, https://doi.org/10.1109/access.2024.3382997, fetched 2026-10-30
