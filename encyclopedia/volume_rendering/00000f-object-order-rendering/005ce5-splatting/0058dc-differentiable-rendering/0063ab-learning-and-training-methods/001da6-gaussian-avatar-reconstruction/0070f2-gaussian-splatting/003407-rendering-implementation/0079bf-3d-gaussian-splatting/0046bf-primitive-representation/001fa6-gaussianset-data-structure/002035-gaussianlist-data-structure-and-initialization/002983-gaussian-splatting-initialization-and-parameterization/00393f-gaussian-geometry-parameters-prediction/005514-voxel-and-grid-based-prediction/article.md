# Voxel and Grid-Based Prediction

Also called: Direct Multi-Plane Image Gaussian Optimization, DirectMPIGO

## Overview
Voxel and Grid-Based Prediction is a neural rendering method that combines voxel-based density representation with Multi-Plane Image (MPI) depth layers for efficient volume rendering, supporting sparse grids and occupancy caching [S1, unofficial]. It sets itself apart from its sibling [Gaussian Geometry Parameters Prediction](8442-gaussian-geometry-parameters-prediction.md) by predicting density and color directly from grid features rather than regenerating Gaussian primitives, and from [DirectMPIGO](9961-direct-multi-plane-image-gaussian-optimization.md) by its specific integration of MPI depth layers with voxel density [S1, unofficial]. Unlike [DVGO](16421-dvgo.md), it supports sparse grids and MPI depth, whereas DVGO uses dense voxel grids [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera rays defined by origin $\mathbf{o}$ and direction $\mathbf{d}$, bounding box defined by $\mathbf{xyz\_min}$ and $\mathbf{xyz\_max}$, and hyperparameters including $mpi\_depth$, $fast\_color\_thres$, $rgbnet\_dim$, $rgbnet\_depth$, $rgbnet\_width$, and $viewbase\_pe$ [S1, unofficial].
*   **Outputs:** Rendered color and alpha for each ray.

**Data Structures:**
1.  **Density Grid:** Created via `grid.create_grid` with `density_type` (e.g., 'DenseGrid'), channels=1, and `world_size` derived from `_set_grid_resolution` [S1, unofficial]. The `world_size` is calculated as:
    $$ \text{world\_size}[0:2] = (\mathbf{xyz\_max}[0:2] - \mathbf{xyz\_min}[0:2]) \times r $$
    $$ \text{world\_size}[2] = mpi\_depth $$
    where $r = \sqrt{\frac{\text{num\_voxels}}{mpi\_depth \times \prod(\mathbf{xyz\_max}[0:2] - \mathbf{xyz\_min}[0:2])}}$ [S1, unofficial].
2.  **Act Shift Grid (`act_shift`):** A `DenseGrid` tensor of shape $[1, 1, mpi\_depth]$, `requires_grad=False` [S1, unofficial]. Initialized to equalize initial alpha contributions across MPI depth layers [S1, unofficial].
3.  **Color/Feature Grid (`k0`):** Created via `grid.create_grid` with `k0_type` [S1, unofficial]. Channels are 3 if $rgbnet\_dim \le 0$ (raw RGB), otherwise $rgbnet\_dim$ [S1, unofficial].
4.  **Mask Cache (`mask_cache`):** A boolean tensor of shape `mask_cache_world_size` [S1, unofficial]. Initialized to all-True if no path is provided [S1, unofficial]. Updated incrementally based on density alpha thresholds [S1, unofficial].
5.  **View Frequency Buffer:** A buffer storing powers of 2: $[2^0, 2^1, \dots, 2^{(viewbase\_pe-1)}]$ [S1, unofficial].

**Parameters:**
*   $\mathbf{xyz\_min}, \mathbf{xyz\_max}$: Scene bounding box coordinates [S1, unofficial].
*   $mpi\_depth$: Number of depth planes [S1, unofficial].
*   $fast\_color\_thres$: Threshold for occupancy mask updates; voxels with alpha below this are considered empty [S1, unofficial].
*   $rgbnet\_dim$: Color feature vector dimension. If $\le 0$, uses raw RGB [S1, unofficial].
*   $rgbnet\_depth$: Depth of the color MLP [S1, unofficial].
*   $rgbnet\_width$: Width of the color MLP [S1, unofficial].
*   $viewbase\_pe$: Number of positional encoding frequencies for view direction [S1, unofficial].
*   $voxel\_size\_ratio$: Constant ratio $256.0 / mpi\_depth$ [S1, unofficial].

**Steps:**

1.  **Initialize Density Grid:**
    Set initial density values $g[i]$ for all $i \in [0, mpi\_depth)$ to:
    $$ g[i] = \frac{1.0}{mpi\_depth} - 10^{-6} $$
    This ensures uniform initial transmittance [S1, unofficial].

2.  **Initialize Act Shift Grid:**
    Compute conditional probability $p[i]$ for $i > 0$:
    $$ p[i] = \frac{1 - \sum_{k=0}^{i} g[k]}{1 - \sum_{k=0}^{i-1} g[k]} $$
    with $p[0] = 1 - g[0]$.
    Compute the act shift value for layer $i$:
    $$ \text{act\_shift}[i] = \log\left( \left( p[i] \right)^{-1 / \text{voxel\_size\_ratio}} - 1 \right) $$
    Store in `act_shift.grid` [S1, unofficial].

3.  **Initialize Color MLP:**
    If $rgbnet\_dim > 0$:
    *   Create `k0` grid with channels=$rgbnet\_dim$ [S1, unofficial].
    *   Initialize MLP: `Linear(dim0, rgbnet_width)`, `ReLU`, $(rgbnet\_depth-2)$ layers of `Linear(rgbnet_width, rgbnet_width)` + `ReLU`, final `Linear(rgbnet_width, 3)` [S1, unofficial].
    *   Set final MLP bias to 0: `nn.init.constant_(self.rgbnet[-1].bias, 0)` [S1, unofficial].
    If $rgbnet\_dim \le 0$:
    *   Create `k0` grid with channels=3 (raw RGB) [S1, unofficial].
    *   Set `rgbnet` to None [S1, unofficial].

4.  **Compute Input Dimension ($dim0$):**
    $$ dim0 = (3 + 3 \times viewbase\_pe \times 2) + k0\_dim $$
    This combines original RGB (3), view PE ($3 \times viewbase\_pe \times 2$), and feature grid ($k0\_dim$) [S1, unofficial].

5.  **Ray Sampling and Bounding Box Intersection:**
    For each ray $(\mathbf{o}, \mathbf{d})$:
    *   Compute intersection $t_{min}$ and $t_{max}$ with the bounding box defined by $\mathbf{xyz\_min}$ and $\mathbf{xyz\_max}$ [S1, unofficial].
    *   Compute number of samples $n_{samples}$ based on ray direction norm and step distance [S1, unofficial].
    *   Sample points along the ray within $[t_{min}, t_{max}]$ [S1, unofficial].

6.  **Occupancy Cache Update:**
    *   **Standard Update (`update_occupancy_cache`):** Query density at cache grid points. Activate voxels. Apply `max_pool3d(kernel=3, padding=1)`. Update mask where alpha $> fast\_color\_thres$ [S1, unofficial].
    *   **Low View Count Update (`update_occupancy_cache_lt_nviews`):** For each ray batch, sample points. Accumulate gradient counts in `ones.grid.grad`. Update mask where count $\ge maskout\_lt\_nviews$ [S1, unofficial].
    *   **Scale Volume Grid (`scale_volume_grid`):** If new `world_size` product $\le 256^3$, recompute mask_cache by combining old mask with alpha $> fast\_color\_thres$ after `max_pool3d` smoothing [S1, unofficial].

7.  **Rendering:**
    *   Query density and color features from grids at sampled points [S1, unofficial].
    *   Apply Total Variation gradient scaling:
        $$ w_{xy} = \text{weight} \times \frac{\max(\text{world\_size}[0:2])}{128} $$
        $$ w_z = \text{weight} \times \frac{mpi\_depth}{128} $$
    *   Render using MPI depth layers and density [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class VoxelGridPrediction:
    def __init__(self, xyz_min, xyz_max, mpi_depth, fast_color_thres,
                 rgbnet_dim, rgbnet_depth, rgbnet_width, viewbase_pe,
                 num_voxels, density_type='DenseGrid', k0_type='DenseGrid'):
        self.xyz_min = xyz_min
        self.xyz_max = xyz_max
        self.mpi_depth = mpi_depth
        self.fast_color_thres = fast_color_thres
        self.rgbnet_dim = rgbnet_dim
        self.rgbnet_depth = rgbnet_depth
        self.rgbnet_width = rgbnet_width
        self.viewbase_pe = viewbase_pe
        self.num_voxels = num_voxels

        # Compute world_size
        r = torch.sqrt(num_voxels / mpi_depth / torch.prod(xyz_max[:2] - xyz_min[:2]))
        self.world_size = torch.cat([(xyz_max[:2] - xyz_min[:2]) * r, torch.tensor([mpi_depth])])

        # Initialize Density Grid
        self.density_grid = self._create_grid(density_type, channels=1, world_size=self.world_size)

        # Initialize Act Shift Grid
        self.act_shift = self._init_act_shift()

        # Initialize Color Grid and MLP
        k0_dim = 3 if rgbnet_dim <= 0 else rgbnet_dim
        self.k0_grid = self._create_grid(k0_type, channels=k0_dim, world_size=self.world_size)

        if rgbnet_dim > 0:
            dim0 = (3 + 3 * viewbase_pe * 2) + k0_dim
            self.rgbnet = self._init_color_mlp(dim0, rgbnet_width, rgbnet_depth)
        else:
            self.rgbnet = None

        # Initialize Mask Cache
        self.mask_cache = self._init_mask_cache()

        # View Frequency Buffer
        self.viewfreq = torch.tensor([2**i for i in range(viewbase_pe)], dtype=torch.float32)

    def _create_grid(self, grid_type, channels, world_size):
        # Allocates a grid tensor or sparse structure based on grid_type
        return torch.zeros(1, channels, *world_size)

    def _init_act_shift(self):
        g = torch.full((self.mpi_depth,), 1.0 / self.mpi_depth - 1e-6)
        cum_g = torch.cumsum(g, dim=0)
        p = torch.zeros(self.mpi_depth)
        p[0] = 1 - g[0]
        for i in range(1, self.mpi_depth):
            p[i] = (1 - cum_g[i]) / (1 - cum_g[i-1])
        voxel_size_ratio = 256.0 / self.mpi_depth
        act_shift_val = torch.log((p ** (-1 / voxel_size_ratio)) - 1)
        return torch.nn.Parameter(act_shift_val.view(1, 1, self.mpi_depth), requires_grad=False)

    def _init_color_mlp(self, dim0, width, depth):
        layers = []
        layers.append(nn.Linear(dim0, width))
        layers.append(nn.ReLU())
        for _ in range(depth - 2):
            layers.append(nn.Linear(width, width))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(width, 3))
        mlp = nn.Sequential(*layers)
        nn.init.constant_(mlp[-1].bias, 0)
        return mlp

    def _init_mask_cache(self):
        # Allocates a boolean tensor of shape mask_cache_world_size
        return torch.ones(1, 1, 64, 64, 64, dtype=torch.bool)

    def update_occupancy_cache(self, density_grid):
        # Sources do not provide full implementation; query density at cache grid points, activate, apply max_pool3d(kernel=3, padding=1), update mask where alpha > fast_color_thres [S1, unofficial].
        pass

    def update_occupancy_cache_lt_nviews(self, ray_batch):
        # Sources do not provide full implementation; for each ray batch, sample points, accumulate gradient counts in ones.grid.grad, update mask where count >= maskout_lt_nviews [S1, unofficial].
        pass

    def render(self, rays_o, rays_d, stepdist, near, far):
        n_rays = rays_o.size(0)
        t_min = torch.zeros(n_rays)
        t_max = torch.zeros(n_rays)
        for i in range(n_rays):
            offset = i * 3
            vx = rays_d[offset] if rays_d[offset] != 0 else 1e-6
            vy = rays_d[offset+1] if rays_d[offset+1] != 0 else 1e-6
            vz = rays_d[offset+2] if rays_d[offset+2] != 0 else 1e-6
            ax = (self.xyz_max[0] - rays_o[offset]) / vx
            ay = (self.xyz_max[1] - rays_o[offset+1]) / vy
            az = (self.xyz_max[2] - rays_o[offset+2]) / vz
            bx = (self.xyz_min[0] - rays_o[offset]) / vx
            by = (self.xyz_min[1] - rays_o[offset+1]) / vy
            bz = (self.xyz_min[2] - rays_o[offset+2]) / vz
            t_min[i] = max(min(max(max(min(ax, bx), min(ay, by)), min(az, bz)), far), near)
            t_max[i] = max(min(min(min(max(ax, bx), max(ay, by)), max(az, bz)), far), near)

        rnorm = torch.sqrt(torch.sum(rays_d**2, dim=1))
        n_samples = torch.clamp(torch.ceil((t_max - t_min) * rnorm / stepdist), min=1).long()

        rays_start = rays_o + rays_d * t_min.unsqueeze(1)
        rays_dir = rays_d / rnorm.unsqueeze(1)

        total_len = n_samples.sum().item()
        rays_pts = torch.zeros(total_len, 3)
        ray_id = torch.zeros(total_len, dtype=torch.long)
        step_id = torch.zeros(total_len, dtype=torch.long)
        idx = 0
        for i in range(n_rays):
            for j in range(n_samples[i]):
                dist = stepdist * j
                rays_pts[idx] = rays_start[i] + rays_dir[i] * dist
                ray_id[idx] = i
                step_id[idx] = j
                idx += 1

        return rays_pts, ray_id, step_id, n_samples, t_min, t_max
```

## Subtopics

### [Gaussian Splatting Attribute Prediction](9961-gaussian-splatting-attribute-prediction.md)
Refines 3D Gaussian primitives by predicting additive residuals to initial rendering attributes using a voxel transformer, correcting errors on a per-voxel basis to preserve high-frequency details.

### [GO-Surf Neural Feature Grid Optimization](15383-go-surf-neural-feature-grid-optimization.md)
Optimizes a multi-resolution neural feature grid for high-fidelity 3D surface reconstruction from RGB-D observations, combining explicit grid-based feature storage with implicit SDF decoding for faster convergence than MLP-based methods.

### [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md)
Maps input images directly to 3D Gaussian primitives in a single network pass, eliminating per-scene optimization and achieving real-time inference by learning scene priors [G].

### [Gaussian Parameter Prediction](18303-gaussian-parameter-prediction.md)
Derives geometric and appearance parameters of 3D Gaussians directly from features or depth maps without iterative optimization, focusing on direct prediction from pooled features.

### 3D Gaussians Prediction from Voxels
Predicts a set of learnable Gaussian parameters for each voxel $v$, including center offset, opacity, covariance, and spherical harmonic color [S2]. The final 3D Gaussian center $\mu_j$ is computed as $\mu_j = r \cdot (\sigma(\bar{\mu}_j) - 0.5) + \text{Center}_j$, where $\sigma$ is sigmoid, $\bar{\mu}_j$ is the predicted offset, $\text{Center}_j$ is the voxel centroid, and $r$ is a scaling factor (set to 3 times the voxel size) [S2]. The output dimension per Gaussian is 38 (offset 3, opacity 1, covariance 6, SH color 28) [S2]. The sigmoid activation restricts the offset to a localized neighborhood, with the -0.5 shift facilitating symmetrical movement from the voxel center [S2].

### GS-LRM / Long-LRM
Predicts 3D Gaussians directly from input data, bypassing the triplane-to-Gaussians conversion step. This approach results in faster downstream rendering compared to methods that generate intermediate representations [S3, unofficial].

## Operating characteristics
*   **Time and Memory Complexity:** Uses sparse grids and occupancy caching to reduce memory usage compared to dense voxel grids [S1, unofficial]. Not given in the sources.
*   **Measured Performance:** Supports sparse grids and MPI depth, offering efficiency gains over dense voxel methods like DVGO [S1, unofficial]. Not given in the sources.
*   **Scaling:** Occupancy cache updates scale with the number of views and voxel density [S1, unofficial]. Not given in the sources.
*   **Strengths:** Efficient memory usage via sparsity; handles depth complexity with MPI; fast occupancy updates [S1, unofficial].

## Background
Originated as DirectMPIGO, combining voxel-based density representation with Multi-Plane Image (MPI) depth layers for efficient volume rendering [S1, unofficial]. It was developed to address the limitations of dense voxel grids in neural rendering, specifically memory usage and depth handling [S1, unofficial]. It is used in neural rendering pipelines that require efficient volume rendering with sparse data [S1, unofficial].

## Sources
[S1] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S2] VolSplat: Rethinking Feed-Forward 3D Gaussian Splatting with Voxel-Aligned Prediction, https://doi.org/10.1007/978-3-032-37232-1_1, fetched 2026-10-26
[S3] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
