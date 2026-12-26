# Sparse Radiance Field (SRF) Representation
## Overview
A Sparse Radiance Field (SRF) is a voxel-grid representation of a 3D scene or object that encodes density and view-dependent radiance colors into a sparse data structure [S1]. Unlike continuous neural radiance fields (NeRFs) that map 6D coordinates to output values via an MLP, SRF stores features at discrete integer voxel coordinates $(i, j, k)$ [S1]. It explicitly leverages the Coordinate Format (COO) to store only non-empty voxels, enabling efficient optimization and volume rendering while supporting direct 3D mesh extraction via Marching Cubes [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Partial Sparse Radiance Fields (SRFs) [S1].
*   **Output:** A Sparse Radiance Field defined as a set of $M$ tuples, where each tuple contains integer coordinates $\mathbf{c}_m$ and a feature vector $\mathbf{f}_m$ [S1].

**Data Structures:**
The SRF is conceptually a dense voxel grid of size $H \times H \times H$ with dimension $1+d$, where $d$ is the dimension of radiance colors and 1 is for density [S1]. It is stored in COO format to handle sparsity [S1].
*   **Grid Dimensions:** $H$ is the resolution in each of the three spatial dimensions [S1]. Typical values are $H \in \{32, 128, 512\}$ [S1].
*   **Feature Dimension ($d$):** For view-dependent radiance using 4 spherical harmonics (SH) factors per RGB channel: $d = 3 \times 4 = 12$ [S1]. For fixed RGB colors: $d = 3 \times 1 = 3$ [S1].
*   **COO Format:** A list of $M$ tuples $\{(\mathbf{c}_m, \mathbf{f}_m)\}_{m=1}^M$ [S1].
    *   $\mathbf{c}_m = (i, j, k) \in \mathbb{Z}^+$: Positive integer coordinates of the voxel [S1].
    *   $\mathbf{f}_m \in \mathbb{R}^{d+1}$: Feature vector containing density $\alpha_{i,j,k} \in \mathbb{R}$ and radiance colors $\boldsymbol{\rho}_{i,j,k} \in \mathbb{R}^d$ [S1].
    *   The ordering of tuples is arbitrary [S1].
*   **Sparsity:** The sparsity is defined as $1 - \frac{M}{H^3}$ [S1]. Typical sparsity is approximately 99% [S1].

**Rendering Integration:**
During training, rays are sampled at points $\mathbf{x}_i$ along the ray [G]. The SRF is queried to retrieve density $\alpha_i = \alpha_{i,j,k}$ and radiance features $\boldsymbol{\rho}_i$ [S1, G]. The pixel color $C(\mathbf{r})$ is computed via volumetric rendering:
$$
C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \boldsymbol{\rho}_i, \quad \text{where } \alpha_i = 1 - \exp(-\alpha_{i,j,k} \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
where $\alpha_{i,j,k}$ is the density from the SRF, $\boldsymbol{\rho}_i$ is the color derived from the SRF radiance features, and $\delta_i$ is the distance between samples [G].

**Optimization and Training:**
SRFs are optimized using an adaptation of Plenoxels [S1]. The optimization process minimizes the difference between rendered images and ground truth images [S1]. Specialized losses address specific challenges:
1.  **Density Loss:** A binary cross-entropy loss is applied to encourage dense surfaces [S1].
2.  **Perceptual Loss:** Ensures rendered images remain close to ground truth, as 3D radiance color supervision alone may not guarantee rendering quality [S1].

**Pitfalls and Edge Cases:**
*   **Low-Density Voxels:** Non-empty voxels may have low densities that do not affect volume rendering but contain random colors that can confuse the network [S1].
*   **Vanishing Gradients:** High sparsity (~99%) and misalignment between input and output SRF coordinates (caused by sparse convolutional strides and pruning) can lead to vanishing gradients [S1].
*   **Partial SRFs:** When dealing with partial SRFs (incomplete objects), input SRFs may be noisy, requiring the use of fixed RGB colors ($d=3$) during intermediate steps, while final outputs use view-dependent SH ($d=12$) for high-quality generation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def quantize(point, H, bbox_min, bbox_max):
    """Map continuous point to integer grid coordinates [0, H-1]."""
    normalized = [(p - bbox_min[k]) / (bbox_max[k] - bbox_min[k]) for k in range(3)]
    normalized = [max(0.0, min(1.0, n)) for n in normalized]
    return tuple(int(n * (H - 1)) for n in normalized)

def evaluate_sh(radiance_features, view_dir):
    """Convert spherical harmonics coefficients to RGB color for a given direction [G]."""
    # Standard SH evaluation: projects view_dir onto SH basis functions
    # and computes dot product with radiance_features.
    # For 3rd order SH (9 coefficients) per channel [G].
    sh_coeffs = radiance_features
    c1 = 0.488603
    x, y, z = view_dir
    sh0 = 0.282095
    sh1 = -c1 * y
    sh2 = c1 * z
    sh3 = c1 * x
    sh4 = c1 * (2 * z**2 - x**2 - y**2)
    sh5 = -2 * c1 * x * y
    sh6 = 2 * c1 * y * z
    sh7 = -2 * c1 * x * z
    sh8 = c1 * (x**2 - y**2)
    basis = [sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7, sh8]
    # Dot product for each RGB channel
    r = sum(sh_coeffs[k] * basis[k] for k in range(9))
    g = sum(sh_coeffs[k + 9] * basis[k] for k in range(9))
    b = sum(sh_coeffs[k + 18] * basis[k] for k in range(9))
    return [r, g, b]

class SRF:
    def __init__(self, resolution_H, feature_dim_d, bbox_min, bbox_max):
        self.H = resolution_H
        self.d = feature_dim_d
        self.bbox_min = bbox_min
        self.bbox_max = bbox_max
        self.tuples = {}  # COO format: dict mapping (i,j,k) to [density, r0,g0,b0,...]

    def add_voxel(self, coords, density, radiance_features):
        self.tuples[coords] = [density] + radiance_features

    def query(self, x, y, z):
        return self.tuples.get((x, y, z), None)

    def render_ray(self, ray_origin, ray_direction, num_samples, ray_length):
        color = [0.0, 0.0, 0.0]
        transmittance = 1.0
        delta = ray_length / num_samples

        for i in range(num_samples):
            t = i * delta
            point = [ray_origin[k] + t * ray_direction[k] for k in range(3)]
            voxel_coords = quantize(point, self.H, self.bbox_min, self.bbox_max)
            features = self.query(*voxel_coords)

            if features is not None:
                density = features[0]
                radiance = features[1:]
                opacity = 1.0 - math.exp(-density * delta)
                color_contrib = evaluate_sh(radiance, ray_direction)

                color = [color[k] + transmittance * opacity * color_contrib[k] for k in range(3)]
                transmittance *= (1.0 - opacity)

            if transmittance < 1e-5:
                break
        return color, transmittance
```

## Subtopics

### Multi-Resolution SRFs
Stores SRFs at multiple grid resolutions ($H \in \{32, 128, 512\}$) to support coarse-to-fine optimization pipelines [S1]. Choose it when scene complexity varies spatially or when iterative refinement is required. [Multi-Resolution SRFs](multi-resolution-srf.md)

### Partial SRFs
Handles noisy or sparse input observations during training [S1]. Choose it for robust novel view synthesis on out-of-distribution poses or partial scans. [Partial SRFs](partial-srf.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Memory scales with the number of non-empty voxels $M$ rather than $H^3$ [S1]. Using RGB instead of SH factors reduces space by 80% [S1].
*   **Measured Performance:** The SPARF dataset maintains high average PSNR across resolutions $H \in \{32, 128, 512\}$ using 400 views per shape [S1].
*   **Scaling:** Reducing SH factors from 9 to 4 per channel reduces optimization time by 10% and space by 40% [S1]. Reducing iterations to 3x12K reduces time by 30% [S1].
*   **Strengths:** Efficient optimization and rendering; direct 3D mesh extraction via Marching Cubes [S1].
*   **Limitations:** Vanishing gradients due to ~99% sparsity and coordinate misalignment; low-density voxels with random colors can confuse the network [S1].
*   **When to use:** When memory efficiency and fast optimization are prioritized over continuous view interpolation, or when direct mesh extraction is needed [S1].
*   **When not:** When continuous view-dependent rendering without discrete voxel artifacts is required [G].

## Background
The Sparse Radiance Field (SRF) representation was introduced in the context of the SPARF dataset, which contains one million 3D sparse radiance fields [S1]. The SPARF dataset includes shapes from 13 different classes, rendered from 400 views [S1].

## Sources
[S1] SPARF: Large-Scale Learning of 3D Sparse Radiance Fields from Few Input Images, https://doi.org/10.1109/iccvw60793.2023.00315, fetched 2026-10-26
[S2] ICCV 2023 Open Access Repository, https://openaccess.thecvf.com/content/ICCV2023W/AI3DCC/html/Hamdi_SPARF_Large-Scale_Learning_of_3D_Sparse_Radiance_Fields_from_Few_ICCVW_2023_paper.html, fetched 2026-10-29 (unofficial)
