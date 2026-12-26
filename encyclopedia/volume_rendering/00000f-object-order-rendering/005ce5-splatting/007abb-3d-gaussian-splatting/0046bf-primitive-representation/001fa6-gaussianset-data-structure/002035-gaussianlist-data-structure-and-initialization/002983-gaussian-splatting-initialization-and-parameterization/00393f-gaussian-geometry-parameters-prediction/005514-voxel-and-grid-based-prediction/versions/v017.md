# Voxel and Grid-Based Prediction

Also called: Direct Multi-Plane Image Gaussian Optimization, DirectMPIGO

## Overview
Voxel and Grid-Based Prediction is a neural rendering method that combines voxel-based density representation with Multi-Plane Image (MPI) depth layers for efficient volume rendering, supporting sparse grids and occupancy caching [S1, unofficial]. It solves the problem of efficient scene representation by replacing dense voxel grids with sparse, occupancy-aware grids and using MPI to handle depth complexity, setting it apart from its sibling [Gaussian Geometry Parameters Prediction](8442-gaussian-geometry-parameters-prediction.md) which focuses on the parameterization of Gaussian primitives rather than the underlying density grid structure [S1, unofficial]. Unlike [DVGO](link-to-dvgo.md) which uses dense voxel grids, this method supports sparse grids (SparseGridSpec) and MPI depth [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera rays (origin $o$, direction $d$), bounding box ($xyz_{min}, xyz_{max}$), scene parameters ($mpi\_depth, fast\_color\_thres, rgbnet\_dim, \dots$) [S1, unofficial].
*   **Outputs:** Rendered image colors, density values, occupancy masks [S1, unofficial].

**Data Structures:**
1.  **Density Grid:** Created via `grid.create_grid` with `density_type` (e.g., 'DenseGrid'), `channels=1`, and `world_size` derived from `_set_grid_resolution` [S1, unofficial].
2.  **Act Shift Grid (`act_shift`):** A `DenseGrid` tensor of shape `[1, 1, mpi_depth]` [S1, unofficial]. It stores logit shifts to equalize initial alpha contributions across MPI depth layers and has `requires_grad=False` [S1, unofficial].
3.  **Color/Feature Grid (`k0`):**
    *   If `rgbnet_dim <= 0`: `channels=3` (raw RGB) and `rgbnet` is set to `None` [S1, unofficial].
    *   If `rgbnet_dim > 0`: `channels=rgbnet_dim` [S1, unofficial].
4.  **Mask Cache (`mask_cache`):** A boolean tensor of shape `mask_cache_world_size` [S1, unofficial]. Initialized to all `True` if no path is provided; otherwise loaded from file [S1, unofficial].

**Parameters:**
*   `xyz_min`, `xyz_max`: Bounding box coordinates (`torch.Tensor`) [S1, unofficial].
*   `mpi_depth`: Number of MPI depth planes [S1, unofficial].
*   `fast_color_thres`: Threshold for occupancy mask updates [S1, unofficial].
*   `rgbnet_dim`: Color feature vector dimension [S1, unofficial].
*   `rgbnet_depth`, `rgbnet_width`: MLP depth and width [S1, unofficial].
*   `viewbase_pe`: Number of positional encoding frequencies for view direction [S1, unofficial].
*   `voxel_size_ratio`: Constant $256.0 / mpi\_depth$ [S1, unofficial].

**Initialization Steps:**
1.  **Density Initialization:** Initialize density values $g[i]$ for all $i \in [0, mpi\_depth)$ as:
    $$g[i] = \frac{1.0}{mpi\_depth} - 10^{-6}$$
    This ensures uniform initial transmittance [S1, unofficial].
2.  **Act Shift Initialization:** Compute conditional probability $p[i]$:
    $$p[0] = 1 - g[0]$$
    $$p[i] = \frac{1 - \sum_{j=0}^{i} g[j]}{1 - \sum_{j=0}^{i-1} g[j]} \quad \text{for } i > 0$$
    Compute `act_shift` grid value at layer $i$:
    $$\text{act\_shift}[i] = \log \left( \left( p[i] \right)^{-1 / \text{voxel\_size\_ratio}} - 1 \right)$$
    where $\text{voxel\_size\_ratio} = 256.0 / mpi\_depth$ [S1, unofficial].
3.  **Color Grid & MLP:**
    *   If `rgbnet_dim <= 0`, create `k0` with 3 channels [S1, unofficial].
    *   If `rgbnet_dim > 0`, create `k0` with `rgbnet_dim` channels [S1, unofficial].
    *   Initialize color MLP:
        *   Input dim: $dim0 = (3 + 3 \cdot \text{viewbase\_pe} \cdot 2) + k0\_dim$ [S1, unofficial].
        *   Layers: Linear($dim0$, `rgbnet_width`), ReLU, (`rgbnet_depth`-2) layers of Linear(`rgbnet_width`, `rgbnet_width`) + ReLU, final Linear(`rgbnet_width`, 3) [S1, unofficial].
        *   Initialize final MLP bias to 0: `nn.init.constant_(self.rgbnet[-1].bias, 0)` [S1, unofficial].
    *   Initialize viewfreq buffer with powers of 2: $[2^0, 2^1, \dots, 2^{\text{viewbase\_pe}-1}]$ [S1, unofficial].
4.  **World Size Calculation:**
    $$\text{world\_size}[0:2] = (xyz_{max}[0:2] - xyz_{min}[0:2]) \cdot r$$
    $$r = \sqrt{\frac{\text{num\_voxels}}{mpi\_depth \cdot \prod(xyz_{max}[0:2] - xyz_{min}[0:2])}}$$
    $$\text{world\_size}[2] = mpi\_depth$$ [S1, unofficial].

**Rendering and Sampling Steps:**
1.  **Ray-Bounding Box Intersection:** For each ray, compute $t_{min}$ and $t_{max}$:
    $$a_x = \frac{xyz_{max}[0] - o[0]}{d[0]}, \quad b_x = \frac{xyz_{min}[0] - o[0]}{d[0]}$$
    (Similarly for $y, z$).
    $$t_{min} = \max(\min(\max(\max(\min(a_x, b_x), \min(a_y, b_y)), \min(a_z, b_z)), far), near)$$
    $$t_{max} = \max(\min(\min(\max(a_x, b_x), \max(a_y, b_y)), \max(a_z, b_z)), far), near)$$
    Handle zero direction components by replacing with $10^{-6}$ [S1, unofficial].
2.  **Sample Points:** Compute number of samples $N = \max(\lceil (t_{max} - t_{min}) \cdot \|d\| / stepdist \rceil, 1)$ [S1, unofficial]. Sample points along rays using $t_{min}$ and normalized direction [S1, unofficial].
3.  **Occupancy Cache Update:**
    *   Query density at cache grid points [S1, unofficial].
    *   Apply `max_pool3d(kernel=3, padding=1)` [S1, unofficial].
    *   Update mask where $\alpha > fast\_color\_thres$ [S1, unofficial].
    *   For `update_occupancy_cache_lt_nviews`: accumulate gradient counts in `ones.grid.grad` and update mask where count $\ge maskout\_lt\_nviews$ [S1, unofficial].
4.  **Scale Volume Grid:** If new world size product $\le 256^3$, recompute mask_cache by combining old mask with alpha $> fast\_color\_thres$ after `max_pool3d` smoothing [S1, unofficial].

**Total Variation Gradient Scaling:**
$$w_{xy} = \text{weight} \cdot \frac{\max(\text{world\_size}[0:2])}{128}$$
$$w_{z} = \text{weight} \cdot \frac{mpi\_depth}{128}$$ [S1, unofficial].

## Subtopics

### 3D Gaussians Prediction from Voxels
Predicts a set of learnable Gaussian parameters for each voxel $v$, including center offset, opacity, covariance, and spherical harmonic color [S2]. It solves the problem of high-frequency detail loss by refining coarse voxel information with per-voxel Gaussian predictions [S2]. The output dimension per Gaussian is 38 (offset 3, opacity 1, covariance 6, SH color 28) [S2]. The final center $\mu_j$ is computed as $\mu_j = r \cdot (\sigma(\bar{\mu}_j) - 0.5) + \text{Center}_j$, where $\sigma$ is sigmoid, $\bar{\mu}_j$ is the predicted offset, $\text{Center}_j$ is the voxel centroid, and $r$ is a scaling factor (set to $3 \times$ voxel size) [S2]. The sigmoid restricts the offset to a localized neighborhood, with the -0.5 shift facilitating symmetrical movement [S2].

### GS-LRM / Long-LRM
Predicts 3D Gaussians directly from input data, bypassing the triplane-to-Gaussians conversion step [S3, unofficial]. This approach results in faster downstream rendering compared to methods that generate intermediate representations like triplanes [S3, unofficial].

### [Gaussian Splatting Attribute Prediction](9961-gaussian-splatting-attribute-prediction.md)
Refines 3D Gaussian primitives by predicting additive residuals to initial rendering attributes, rather than regenerating them from scratch. It solves the problem of high-frequency detail loss in coarse initializations by using a voxel transformer to correct errors on a per-voxel basis. The approach operates on the Gaussian set's geometric and color parameters via residual correction.

### [GO-Surf Neural Feature Grid Optimization](15383-go-surf-neural-feature-grid-optimization.md)
Optimizes a multi-resolution neural feature grid to reconstruct high-fidelity 3D surfaces from RGB-D observations. It solves the problem of fast, dense surface reconstruction by combining explicit grid-based feature storage with implicit SDF decoding, significantly reducing optimization time compared to fully implicit MLP-based methods like NeuralRGB-D. It sets itself apart by using a multi-resolution grid to store geometry and color features, allowing for faster convergence and higher detail capture, albeit at the cost of higher memory usage.

### [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md)
Refers to neural network architectures that predict a complete 3D Gaussian Splatting (3DGS) scene representation directly from one or more input images in a single forward pass, eliminating the need for per-scene iterative optimization. Unlike iterative methods that optimize Gaussian parameters for a specific scene, these methods generalize across scenes by learning a mapping from image features to Gaussian primitives, enabling real-time reconstruction and novel view synthesis. They differ from sibling methods like [Direct Pixel-Wise Regression](18786-direct-pixel-wise-regression.md) by often employing more complex aggregation or voxel-based structures to handle multi-view consistency, and from [Latent Space Representation](19901-latent-space-representation.md) by explicitly outputting renderable 3D Gaussian primitives rather than latent codes.

### [Gaussian Parameter Prediction](18303-gaussian-parameter-prediction.md)
Derives the geometric and appearance parameters of 3D Gaussians from input data to enable novel view synthesis. It solves the problem of regenerating the Gaussian set directly from features or depth maps without iterative optimization. It differs from its siblings by focusing on direct prediction from pooled features or unprojected depth maps rather than iterative densification or mesh embedding.

## Operating characteristics
*   **Strengths:** Efficient volume rendering with MPI, support for sparse grids, and occupancy caching [S1, unofficial].
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Originated from the kakaobrain/nerf-factory repository [S1, unofficial]. Combines voxel-based density representation with Multi-Plane Image (MPI) depth layers [S1, unofficial]. Addresses the limitations of dense voxel grids used in earlier methods like DVGO by introducing sparse grids and MPI depth [S1, unofficial]. The method has been adapted for various applications including feed-forward 3D Gaussian Splatting and surface reconstruction [S2][S1, unofficial].

## Sources
[S1] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S2] VolSplat: Rethinking Feed-Forward 3D Gaussian Splatting with Voxel-Aligned Prediction, https://doi.org/10.1007/978-3-032-37232-1_1, fetched 2026-10-26
[S3] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
