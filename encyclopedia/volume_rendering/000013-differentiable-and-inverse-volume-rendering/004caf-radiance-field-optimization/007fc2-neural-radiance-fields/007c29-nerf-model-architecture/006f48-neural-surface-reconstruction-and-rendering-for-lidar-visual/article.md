# Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems
Also called: M2Mapping
## Overview
M2Mapping combines LiDAR-derived occupancy maps with neural radiance fields (NeRF) and signed distance fields (SDF) to reconstruct geometry and render appearance [S1]. It distinguishes itself by using visible-aware occupancy to classify unknown spaces and spatial-varying scale for adaptive sharpness, enabling generalized training for LiDAR-visual systems [S1].
## How it works
**Inputs and Outputs:**
*   **Inputs:** LiDAR point clouds, camera images (RGB), camera poses (extrinsics), and intrinsic parameters [S1].
*   **Outputs:** Volume-rendered RGB images and reconstructed 3D meshes [S1].

**Data Structures:**
1.  **Occupancy Map:** A 3D grid derived from LiDAR observations [S1]. Cells are classified as:
    *   **Occupied:** Intersected by LiDAR rays [S1].
    *   **Free:** Passed through by LiDAR rays without intersection [S1].
    *   **Unknown:** Not intersected or passed through by LiDAR rays [S1].
2.  **Visible-Aware Classification:** Unknown cells are further classified into:
    *   **Visible Unknown:** Unknown grids visible from the camera without any occupied grid in between [S1].
    *   **Invisible Unknown:** Unknown grids occluded by occupied grids from the camera's perspective [S1].
3.  **Neural Network:**
    *   **SDF Network ($f_S$):** Takes 3D position $\mathbf{x}$ as input [S1]. Outputs signed distance value $\hat{s}$ and a scale parameter $\hat{\beta}$ [S1].
    *   **Color Network ($f_C$):** Takes encoded position $\mathbf{x}$ and viewing direction $\mathbf{d}$ as input [S1]. Outputs view-dependent color $\hat{\mathbf{c}}$ [S1].

**Encoding:**
*   **Positional Encoding:** Uses hash encoding for multi-resolution feature encoding of $\mathbf{x}$ [S1].
*   **Directional Encoding:** Uses spherical harmonics encoding for $\mathbf{d}$ [S1].
*   The encoded position and direction features are concatenated and fed into the color network [S1].

**Sampling Strategy:**
*   **Structure-Aware Sampling:** Points are sampled along a pixel ray from the camera origin using structure-aware sampling [S1].

**Rendering Process:**
1.  **SDF to Density Conversion:** For each sample point $\mathbf{x}_k$ along the ray, the SDF network outputs $\hat{s}_k$ and $\hat{\beta}_k$ [S1]. The density $\hat{\sigma}_k$ is computed using the gradient of the SDF along the ray direction (slope $M_k$) [S1]:
    $$
    \hat{\sigma}_k = \max \left( -\frac{\Phi(-\hat{s}_k, \hat{\beta}_k) M_k}{\hat{\beta}_k}, 0 \right)
    $$
    where $M_k = \frac{\partial \hat{s}_k}{\partial \mathbf{x}_k} \cdot \mathbf{d}$ is the gradient of the signed distance value along the ray direction, denoted as the slope [S1]. $\Phi$ is a transformation function relating SDF to density [S1].
2.  **Volume Rendering:** The rendered pixel color $\hat{\mathbf{C}}$ is computed by blending the colors and densities of the samples [S1]:
    $$
    \hat{\mathbf{C}} = \sum_{k} \left( \prod_{j<k} \exp(-\hat{\sigma}_j \delta_j) \right) (1 - \exp(-\hat{\sigma}_k \delta_k)) \hat{\mathbf{c}}_k
    $$
    where $\delta_k = t_{k+1} - t_k$ is the distance between adjacent samples, $\hat{\sigma}_k$ is the density, and $\hat{\mathbf{c}}_k$ is the color predicted by the color network for sample $k$ [S1]. This can be abbreviated as $\hat{\mathbf{C}} = \sum_{k} T_k \alpha_k \hat{\mathbf{c}}_k$, where $\alpha_k = 1 - \exp(-\hat{\sigma}_k \delta_k)$ is the opacity and $T_k = \prod_{j<k} \exp(-\hat{\sigma}_j \delta_j)$ is the transmittance [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_pixel(origin, direction, occupancy_map, sdf_net, color_net, num_samples):
    # 1. Sample points along the ray using structure-aware sampling [S1]
    sample_points = structure_aware_sampling(origin, direction, occupancy_map, num_samples)

    rendered_color = [0.0, 0.0, 0.0]
    transmittance = 1.0

    for i, point in enumerate(sample_points):
        # 2. Query SDF network for signed distance and scale
        s_hat, beta_hat = sdf_net(point)

        # 3. Compute density from SDF gradient (slope)
        grad_s = compute_gradient(s_hat, point)
        M = dot(grad_s, direction)

        # Density formula from source [S1]
        phi_val = phi_function(-s_hat, beta_hat)
        density = max(0.0, -(phi_val * M) / beta_hat)

        # 4. Query Color network
        pos_feat = hash_encoding(point)
        dir_feat = spherical_harmonics_encoding(direction)
        color_input = concatenate(pos_feat, dir_feat)
        color = color_net(color_input)

        # 5. Volume rendering step
        if i < len(sample_points) - 1:
            delta = distance(sample_points[i+1], point)
        else:
            delta = 0.01

        alpha = 1.0 - math.exp(-density * delta)
        weight = transmittance * alpha
        rendered_color = add(rendered_color, multiply_scalar(weight, color))
        transmittance = transmittance * (1.0 - alpha)

        if transmittance < 1e-5:
            break

    return rendered_color

# Helper functions defined per source [S1] and standard operations
def structure_aware_sampling(origin, direction, occupancy_map, num_samples):
    # The source does not specify the exact algorithm for structure-aware sampling.
    # It leverages the occupancy map to prioritize regions with geometric structure.
    return [add(origin, multiply_scalar(t, direction)) for t in linspace(0.0, 1.0, num_samples)]

def hash_encoding(point):
    # Uses hash encoding for multi-resolution feature encoding [S1]
    return [0.0] * 63  # Dimension not specified in sources.

def spherical_harmonics_encoding(direction):
    # Uses spherical harmonics encoding for directional encoding [S1]
    return [0.0] * 27  # Dimension not specified in sources.

def phi_function(s, beta):
    # Transformation function relating SDF to density [S1]
    # The exact implementation is not specified in the source.
    return 1.0

def compute_gradient(value, inputs):
    # Computes the gradient of value with respect to inputs
    return [1.0, 1.0, 1.0]

def dot(a, b): return sum(x * y for x, y in zip(a, b))
def distance(p1, p2): return math.sqrt(sum((x - y)**2 for x, y in zip(p1, p2)))
def add(a, b): return [x + y for x, y in zip(a, b)]
def multiply_scalar(s, v): return [s * x for x in v]
def linspace(start, end, num):
    step = (end - start) / (num - 1)
    return [start + i * step for i in range(num)]
def max(a, b): return a if a > b else b
def concatenate(a, b): return a + b
```

**Parameters:**
*   **Hash Encoding:** Multi-resolution feature encoding for position [S1].
*   **Spherical Harmonics:** Directional encoding for viewing direction [S1].
*   **SDF Network:** Outputs $\hat{s}$ and $\hat{\beta}$ [S1].
*   **Color Network:** Outputs $\hat{\mathbf{c}}$ [S1].
*   **Sampling:** Structure-aware sampling [S1].

**Edge Cases and Pitfalls:**
*   **SDF Gradient:** The density calculation depends on the gradient of the SDF along the ray direction [S1].
*   **Phi Function:** The exact form of the function $\Phi$ in the density formula is not explicitly defined in the source [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Combines the geometric accuracy of LiDAR with the appearance modeling of NeRF [S1]. Visible-aware occupancy helps in handling unknown spaces effectively [S1]. Structure-aware sampling captures fine geometric details [S1].
*   **Limitations:** Not given in the sources.

## Background
M2Mapping was introduced to enable NeRF training for generalized LiDAR-visual systems by leveraging the strong geometric information from LiDAR point clouds [S1]. It addresses the challenge of reconstructing geometry and rendering appearance in environments where LiDAR and visual data are available [S1]. The method builds on the principles of neural surface reconstruction and differentiable volume rendering [S1].

## Sources
[S1] Neural Surface Reconstruction and Rendering for LiDAR-Visual Systems, https://arxiv.org/abs/2409.05310v1, fetched 2026-10-26
