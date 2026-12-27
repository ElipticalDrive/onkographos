# Coarse Ray Renderer
## Overview
The Coarse Ray Renderer (CRR) is a fast rendering technique that provides coarse density estimation for the Fine Voxel Renderer (FVR) and ray features for Progressive Blur Estimation (PBE) [S1][S2, unofficial]. It differs from standard per-voxel ray casting by aggregating features along a ray and inferring color once per ray rather than querying every voxel, which significantly reduces computational cost at the expense of per-voxel accuracy [S1][S2, unofficial]. It builds on [Voxel-based Volume Rendering](3845-voxel-based-volume-rendering.md) by utilizing a decomposed explicit feature volume [S1][S2, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A ray $r_x$ defined by origin and direction, and the ray direction vector $d$.
*   **Output:** Coarse color $\hat{C}_{coar}(r_x)$ and coarse density $\sigma_i^{coar}$ for each sample point $i$ (used by FVR).

**Data Structures:**
*   **Explicit Feature Volume ($G_{coar}$):** A decomposed tensor representing 17 million voxels [S1][S2, unofficial].
    *   **Layout:** Tensor decomposition with channel dimensions $\{64, 16, 16\}$ for the $\{X, Y, Z\}$ axes respectively [S1][S2, unofficial].
    *   **Implementation:** Implemented using tensor decomposition (e.g., TensoRF-style) [S1][S2, unofficial].
*   **MLPs:**
    *   $M_{\sigma}^{coar}$: Two-layer MLP for density estimation. Hidden layer channel size: 64 [S1][S2, unofficial].
    *   $M_{r}^{coar}$: Three-layer MLP for color rendering. Hidden layer channel size: 64 [S1][S2, unofficial].

**Parameters:**
*   **Number of coarse samples ($N_c$):** 64 equidistant points along the ray [S1][S2, unofficial].
*   **Gamma correction:** $\hat{C}(r_x)^{1/2.2}$ is applied as the camera response function [S1][S2, unofficial].

**Steps:**
1.  **Ray Tracing:** Trace $N_c$ equidistant points $X_i$ along the ray $r_x$ [S1][S2, unofficial].
2.  **Feature Querying:** For each point $X_i$, query the explicit feature volume $G_{coar}$ to obtain local features $G_i^{coar}$ [S1].
3.  **Density Estimation:** Compute the density $\sigma_i^{coar}$ for each sample point $X_i$ using the density MLP:
    $$ \sigma_i^{coar} = M_{\sigma}^{coar}(\gamma_L(X_i), G_i^{coar}) $$
    where $\gamma_L$ is a positional encoding function and $G_i^{coar}$ denotes the features retrieved from the volume at $X_i$ [S1].
4.  **Feature Aggregation:** Aggregate the $N_c$ local features into a single ray feature vector $f_{ray}(r_x)$ [G]. The exact aggregation operator is not specified in the sources, but standard practice involves mean pooling or concatenation of the queried features [G].
5.  **Color Rendering:** Compute the coarse color $\hat{C}_{coar}(r_x)$ by passing the aggregated ray feature $f_{ray}(r_x)$ and the ray direction $d$ (encoded via $\gamma_L$) through the color MLP:
    $$ \hat{C}_{coar}(r_x) = M_{r}^{coar}(f_{ray}(r_x), \gamma_L(d)) $$
    [S1][S2, unofficial]. This inference happens once per ray, not per voxel [S1].
6.  **Blur Aggregation (for PBE):** If used for Progressive Blur Estimation, the coarse color is aggregated with blur kernel weights $h(x_k^*)$ at refined kernel locations $x_k^*$:
    $$ \tilde{\hat{C}}_{coar}(r_x) = \sum_{x_k^*} \hat{C}_{coar}(r_{x_k^*}) h(x_k^*) $$
    [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(x, num_freq_bands=6):
    """Standard sinusoidal positional encoding [G]."""
    freq_bands = 2.0 ** np.linspace(0, num_freq_bands - 1, num_freq_bands)
    scaled_x = np.outer(x, freq_bands)
    return np.concatenate([np.sin(scaled_x), np.cos(scaled_x)], axis=-1)

def sample_equidistant(origin, direction, t_min, t_max, N):
    """Sample N equidistant points along a ray segment [G]."""
    t_vals = np.linspace(t_min, t_max, N)
    return origin + np.outer(t_vals, direction)

class FeatureVolume:
    """Interface for querying a decomposed feature tensor [G]."""
    def query(self, point):
        # Returns local feature vector at point from G_coar
        pass

def coarse_ray_renderer(ray_origin, ray_direction, t_min, t_max, G_coar, M_sigma_coar, M_r_coar, Nc=64):
    """
    Renders coarse color and density for a single ray.
    
    Args:
        ray_origin: 3D vector, origin of the ray.
        ray_direction: 3D vector, direction of the ray.
        t_min, t_max: Floats, ray segment bounds.
        G_coar: Decomposed feature volume supporting query(X).
        M_sigma_coar: Two-layer MLP for density (hidden size 64).
        M_r_coar: Three-layer MLP for color (hidden size 64).
        Nc: Number of coarse samples (64).
        
    Returns:
        color: 3D vector, coarse color of the ray.
        densities: Array of Nc floats, densities for importance sampling in FVR.
    """
    # 1. Sample Nc equidistant points along the ray
    points = sample_equidistant(ray_origin, ray_direction, t_min, t_max, Nc)
    
    densities = np.zeros(Nc)
    ray_features = []
    
    for i, point in enumerate(points):
        # 2. Query feature volume at point X_i to get local features G_i^coar
        local_features = G_coar.query(point)
        
        # 3. Estimate density using local features and positional encoding
        # Formula: sigma_i^coar = M_sigma_coar(gamma_L(X_i), G_i^coar) [S1]
        densities[i] = M_sigma_coar(np.concatenate([positional_encoding(point), local_features]))
        
        # 4. Collect features for ray aggregation
        ray_features.append(local_features)
        
    # 5. Aggregate ray features into a single vector f_ray(r_x)
    # [G] The source does not specify the exact aggregation operator.
    # We assume mean pooling over the Nc queried features.
    aggregated_feature = np.mean(ray_features, axis=0)
    
    # 6. Render Color (once per ray)
    # Formula: C_coar(r_x) = M_r_coar(f_ray(r_x), gamma_L(d)) [S1][S2, unofficial]
    color = M_r_coar(np.concatenate([aggregated_feature, positional_encoding(ray_direction)]))
    
    return color, densities
```

**Edge Cases and Pitfalls:**
*   **Accuracy vs. Speed:** CRR infers color once per ray, which is faster but less accurate than per-voxel rendering [S1]. Multi-view observations constrain $f_{ray}$ to coarsely represent surface features [S1][S2, unofficial].
*   **Blur Handling:** When used with PBE, CRR renders color based on refined kernel locations [S1][S2, unofficial]. The photometric loss combines terms for both coarse and refined blur estimates [S1][S2, unofficial].
## Subtopics

### Fine Voxel Renderer
A renderer that uses importance sampling based on CRR's density PDF to sample additional points in high-density regions for high-quality view synthesis [S2, unofficial]. It differs from CRR by querying features per-voxel along the ray and inferring color per sample, using a larger MLP and feature volume [S2, unofficial]. Choose it when high-quality rendering is required after the coarse stage [S2, unofficial].
*   **Definition:** Uses importance sampling based on CRR's density PDF to sample additional points in high-density regions for high-quality view synthesis [S2, unofficial].
*   **Steps:**
    1.  Calculate weights $w_i = T_i^{coar} (1 - \exp(-\sigma_i^{coar} \delta_i))$ for $N_c$ equidistant points from CRR [S2, unofficial].
    2.  Normalize these weights to produce a PDF of ray density [S2, unofficial].
    3.  Use importance sampling to select $N_f$ additional points on high-density regions for finer tracing [S2, unofficial].
    4.  Compute per-voxel color $c_i$ using MLP $M_{fine\_c}$ with feature $f_{X_i}$ and direction $d$ [S2, unofficial].
*   **Formula:** $\tilde{\hat{C}}_{fine}(r_x) = \sum_{x_i} \hat{C}_{fine}(r_{x_i}) h(x_i)$, summing over refined kernel locations $x_i$ with weights $h$ [S2, unofficial].
*   **Parameters:**
    *   Number of fine samples $N_f$: 64 [S2, unofficial].
    *   Explicit feature volume $G_{fine}$: Represents 134 million voxels using tensor decomposition with channel dimensions $\{64, 16, 16\}$ for $\{X, Y, Z\}$ axes [S2, unofficial].
    *   MLP $M_{fine\_\sigma}$: Two-layer MLP with channel size 256 for hidden layers [S2, unofficial].
    *   MLP $M_{fine\_c}$: Three-layer MLP with channel size 256 for hidden layers [S2, unofficial].
*   **Pitfalls:** Voxel pruning is avoided because PBE dynamically generates rays based on gradients; pruning eliminates gradients on many points and forces PBE to optimize based on small ray segments, and high-density voxels may be incorrectly estimated from blurry observations [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Very fast. Color inference is performed once per ray instead of per voxel [S1].
*   **Memory Complexity:** Uses a decomposed feature tensor $G_{coar}$ representing 17 million voxels with channel dimensions $\{64, 16, 16\}$ [S1][S2, unofficial].
*   **Measured Performance:** In PDRF, the model size for a single scene is 160MB [S2, unofficial]. Trained with a batch size of 1024 rays, each with $N_c=64$ coarse samples and $N_f=64$ fine samples [S1][S2, unofficial].
*   **Strengths:** Fast computation; balances speed and performance by coarsely representing surface features [S1][S2, unofficial].
*   **Limitations:** Less accurate than per-voxel rendering; relies on multi-view observations to constrain features [S1].
*   **When to use:** As a coarse approximation in a two-stage rendering pipeline (e.g., PDRF) to provide initial density and features for fine rendering and blur estimation [S1][S2, unofficial].
*   **When not to use:** Not given in the sources.
## Background
The Coarse Ray Renderer was introduced in the PDRF (Progressively Deblurring Radiance Field) paper by Chen et al. in 2023 [S1][S2, unofficial]. It is part of a two-stage design that first estimates blur and then refines the radiance field, leveraging explicit voxel representations [S1][S2, unofficial].
## Sources
[S1] PDRF: Progressively Deblurring Radiance Field for Fast Scene Reconstruction from Blurry Images, https://doi.org/10.1609/aaai.v37i2.25295, fetched 2026-10-26
[S2] PDRF: Progressively Deblurring Radiance Field for Fast and Robust Scene Reconstruction from Blurry Images, https://doi.org/10.48550/arxiv.2208.08049, fetched 2026-10-26 (unofficial)
