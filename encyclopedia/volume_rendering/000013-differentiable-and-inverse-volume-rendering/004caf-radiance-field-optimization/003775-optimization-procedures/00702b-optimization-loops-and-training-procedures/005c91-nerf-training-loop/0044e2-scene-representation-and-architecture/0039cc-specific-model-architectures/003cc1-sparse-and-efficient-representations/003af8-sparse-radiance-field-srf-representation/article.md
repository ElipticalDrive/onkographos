# Sparse Radiance Field (SRF) Representation
## Overview
A Sparse Radiance Field (SRF) is a voxel-grid-based representation that encodes the continuous radiance field of a scene or object into a sparse set of 3D coordinates, serving as a memory-efficient alternative to dense neural radiance fields (NeRFs) [S1]. It differs from dense MLP-based NeRFs and sibling methods like [AdaNeRF](6195-adanerf.md), [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md), and [KiloNeRF](8942-kilonerf.md) by storing explicit density and view-dependent color features only at occupied voxel locations, enabling faster optimization and rendering through sparse data structures [S1][S2, unofficial].

## How it works

### Inputs and Outputs
*   **Input:** A set of posed multi-view images of a scene or object [S1].
*   **Output:** A Sparse Radiance Field $X$, represented as a set of non-empty voxels containing density and radiance features [S1].

### Data Structures
The SRF is defined as a voxel grid of dimension $1+d$, where $d$ is the dimension of the radiance colors and 1 is the dimension for density [S1][S2, unofficial].

*   **Grid Dimensions:** The implicit grid size is $H \times H \times H$ in each of the three spatial dimensions [S1][S2, unofficial].
*   **Feature Vector:** Each voxel at coordinates $(i, j, k)$ stores a feature vector $f \in \mathbb{R}^{1+d}$ [S1][S2, unofficial].
    *   The first component is the density $\alpha_{i,j,k} \in \mathbb{R}$ [S1][S2, unofficial].
    *   The remaining $d$ components are the radiance colors $\rho_{i,j,k} \in \mathbb{R}^d$ [S1][S2, unofficial].
*   **Sparse Format:** The SRF is stored in Coordinate List (COO) format to handle sparsity [S1][S2, unofficial]. It is defined as a set of $M$ tuples:
    $$ X_{\text{non-empty}} = \{(c_m, f_m)\}_{m=1}^M $$
    where:
    *   $c_m = (i, j, k)$ are positive integer coordinates ($c \in \mathbb{Z}^+$) [S1][S2, unofficial].
    *   $f_m$ is the feature vector containing $\alpha_{i,j,k}$ and $\rho_{i,j,k}$ [S1][S2, unofficial].
    *   The ordering of the tuples is arbitrary [S1].
    *   The sparsity is defined as $1 - \frac{M}{H^3}$ [S1][S2, unofficial].

### Parameters
*   **Resolution ($H$):** The grid size in each dimension. Typical values used in the SPARF dataset are $H \in \{32, 128, 512\}$ [S1].
*   **Radiance Dimension ($d$):**
    *   For view-dependent SRFs using 4 spherical harmonics (SH) factors per RGB channel: $d = 3 \times 4 = 12$ [S1].
    *   For fixed RGB colors (no view dependence): $d = 3 \times 1 = 3$ [S1].
    *   Using fewer SH components (e.g., 4 per channel instead of 9) reduces optimization space by 40% and time by 10% while maintaining similar PSNR [S1].
    *   Using raw RGB instead of SH factors reduces PSNR by ~1 dB, space by 80%, and time by 20% [S1].

### Numbered Steps
1.  **Initialization:** Define the implicit voxel grid of size $H^3$ with feature dimension $1+d$ [S1].
2.  **Optimization:** Optimize the SRF from posed images, typically by adapting the Plenoxels optimization pipeline [S1]. Scaling optimization for large datasets uses a large number of images per shape to minimize iterations while maintaining high average PSNR [S1]. Running Plenoxels for fewer iterations (e.g., $3 \times 12$k) reduces time by 30% with no significant PSNR loss [S1].
3.  **Storage:** Store only the non-empty voxels in COO format [S1].
4.  **Rendering:** Perform volume rendering by sampling rays through the sparse voxel grid, processing only voxels present in the COO list [S1].
5.  **Mesh Extraction (Optional):** Extract 3D meshes by applying Marching Cubes to the SRF, as the representation lies on a 3D voxel space [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class SparseRadianceField:
    def __init__(self, H, d):
        """
        Initialize an SRF.
        :param H: Grid resolution in each dimension (int).
        :param d: Dimension of radiance colors (int).
        """
        self.H = H
        self.d = d
        # COO format: list of (coordinates, features)
        # coordinates: tuple of 3 positive integers (i, j, k)
        # features: array of size 1 + d (density + radiance)
        self.voxels = [] 

    def add_voxel(self, coords, density, radiance):
        """
        Add a non-empty voxel to the SRF.
        :param coords: Tuple (i, j, k) where i,j,k > 0.
        :param density: Float value for alpha.
        :param radiance: Array of size d for color features.
        """
        feature_vector = [density] + list(radiance)
        self.voxels.append((coords, feature_vector))

    def get_feature(self, coords):
        """
        Retrieve feature vector for a specific coordinate.
        Returns None if voxel is not in the sparse set.
        """
        for c, f in self.voxels:
            if c == coords:
                return f
        return None

    def render_ray(self, ray_origin, ray_direction, num_samples, step_size):
        """
        Volume render a single ray using the sparse voxel grid.
        Implements standard volumetric rendering accumulation [G].
        """
        color = [0.0, 0.0, 0.0]
        transmittance = 1.0
        for i in range(num_samples):
            t = i * step_size
            point = [ray_origin[j] + ray_direction[j] * t for j in range(3)]
            coords = (int(point[0]), int(point[1]), int(point[2]))
            feature = self.get_feature(coords)
            if feature is not None:
                density = feature[0]
                radiance = feature[1:]
                # Convert density to opacity (alpha)
                alpha = 1.0 - math.exp(-density * step_size)
                if alpha > 1e-4:
                    weight = transmittance * alpha
                    color = [color[j] + weight * radiance[j] for j in range(len(radiance))]
                    transmittance *= (1.0 - alpha)
                if transmittance < 1e-4:
                    break
        return color
```

### Edge Cases and Pitfalls
*   **Low-Density Voxels:** Non-empty voxels may have low densities that do not significantly affect volume rendering but contain random color information. This can confuse the network during learning [S1].
*   **Vanishing Gradients:** High sparsity (typically ~99%) can lead to vanishing gradients [S1].
*   **Coordinate Misalignment:** Misalignment between input SRF coordinates and output SRF coordinates, often caused by sparse convolutional strides and pruning, can further harm gradients and affect the learning process [S1].
*   **Partial SRFs:** When handling partial SRFs (incomplete views), input SRFs may be noisy. It is recommended to use $d=3$ (fixed RGB) for inputs and $d=12$ (view-dependent SH) for final output SRFs to balance robustness and quality [S1].

## Operating characteristics
*   **Memory Complexity:** Memory usage is proportional to the number of non-empty voxels $M$ rather than the total grid size $H^3$, with sparsity defined as $1 - \frac{M}{H^3}$ [S1].
*   **Compute Complexity:** Rendering and optimization are faster than dense NeRFs because computations are skipped for empty space, and using fewer SH components or raw RGB further reduces time [S1].
*   **Strengths:** Efficient optimization and rendering due to sparse representation [S1]. Straightforward mesh extraction via Marching Cubes [S1]. Scalable to large datasets, such as the SPARF dataset containing one million shapes [S1].
*   **Limitations:** Prone to vanishing gradients due to high sparsity (~99%) [S1]. Sensitive to coordinate misalignment during sparse convolutions [S1]. Low-density voxels may introduce noise that confuses the network [S1].
*   **When to Use:** Suitable for 3D object tasks requiring coarse-to-fine approaches and multiple resolutions, or when efficient optimization from posed images is required [S1].
*   **When Not to Use:** Not given in the sources.

## Background
*   **Origin:** The Sparse Radiance Field (SRF) representation was introduced in the context of the SPARF (Large-Scale Learning of 3D Sparse Radiance Fields) dataset and framework [S1].
*   **History:** The method builds upon Plenoxels, adapting its optimization process to scale to a million 3D shapes [S1]. It was developed to address the need for large-scale datasets of 3D radiance fields for training neural networks like SuRFNet [S1].
*   **Usage:** SRFs are used in the SPARF dataset, which includes one million shapes across 13 classes at resolutions 32, 128, and 512 [S1]. They are used for novel view synthesis and 3D mesh extraction [S1].

## Sources
[S1] SPARF: Large-Scale Learning of 3D Sparse Radiance Fields from Few Input Images, https://doi.org/10.1109/iccvw60793.2023.00315, fetched 2026-10-26
[S2] ICCV 2023 Open Access Repository, https://openaccess.thecvf.com/content/ICCV2023W/AI3DCC/html/Hamdi_SPARF_Large-Scale_Learning_of_3D_Sparse_Radiance_Fields_from_Few_ICCVW_2023_paper.html, fetched 2026-10-29 (unofficial)
