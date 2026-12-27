# Voxel and Grid-Based Prediction

Also called: Direct Multi-Plane Image Gaussian Optimization, DirectMPIGO

## Overview
Voxel and Grid-Based Prediction is a neural rendering model that combines voxel-based density representation with Multi-Plane Image (MPI) depth layers for efficient volume rendering [S1, unofficial]. It solves the problem of memory efficiency and sparse scene representation by supporting sparse grids and occupancy caching, unlike DVGO which uses dense voxel grids [S1, unofficial]. It sets itself apart from sibling methods like [GSGEN](8985-gsgen.md) by explicitly predicting Gaussian parameters from voxel features rather than generating them via separate generative networks, and from [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md) by relying on iterative optimization of grid features rather than a single feed-forward pass [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera rays (origin $\mathbf{o}$, direction $\mathbf{d}$), bounding box ($\mathbf{xyz\_min}, \mathbf{xyz\_max}$), and hyperparameters ($mpi\_depth, fast\_color\_thres, rgbnet\_dim$, etc.) [S1, unofficial].
*   **Outputs:** Rendered color and alpha per ray, and optimized grid features (density, color/feature grids) [S1, unofficial].

**Data Structures:**
1.  **Density Grid:** Created via `grid.create_grid` with `density_type` (e.g., 'DenseGrid'), `channels=1`, and `world_size` derived from `_set_grid_resolution` [S1, unofficial].
2.  **Feature/Color Grid ($k_0$):** Created via `grid.create_grid` with `k0_type` [S1, unofficial]. Channels are 3 if `rgbnet_dim <= 0` (raw RGB), otherwise `rgbnet_dim` [S1, unofficial].
3.  **Act Shift Grid:** `DenseGrid` tensor of shape `[1, 1, mpi_depth]`, `requires_grad=False` [S1, unofficial]. Initialized to equalize initial alpha contributions across MPI depth layers [S1, unofficial].
4.  **Mask Cache:** Boolean tensor of shape `mask_cache_world_size` [S1, unofficial]. Loaded from `mask_cache_path` if provided; otherwise initialized to all-True [S1, unofficial].
5.  **Color MLP:** A small neural network for color prediction [S1, unofficial].
    *   Input dimension: $dim_0 = (3 + 3 \cdot viewbase\_pe \cdot 2) + k_0\_dim$ [S1, unofficial].
    *   Architecture: `Linear(dim0, rgbnet_width)` $\rightarrow$ `ReLU` $\rightarrow$ `(rgbnet_depth-2)` layers of `Linear(rgbnet_width, rgbnet_width)` + `ReLU` $\rightarrow$ `Linear(rgbnet_width, 3)` [S1, unofficial].
    *   Initialization: Final layer bias initialized to 0 [S1, unofficial].
6.  **View Frequency Buffer:** Powers of 2: $[2^0, 2^1, \dots, 2^{(viewbase\_pe-1)}]$ [S1, unofficial].

**Parameters:**
*   `xyz_min`, `xyz_max`: Scene bounding box coordinates [S1, unofficial].
*   `mpi_depth`: Number of MPI depth planes [S1, unofficial].
*   `fast_color_thres`: Threshold for occupancy mask updates [S1, unofficial].
*   `rgbnet_dim`: Color feature dimension. If $\le 0$, uses raw RGB [S1, unofficial].
*   `rgbnet_depth`, `rgbnet_width`: MLP depth and width [S1, unofficial].
*   `viewbase_pe`: Number of positional encoding frequencies for view direction [S1, unofficial].
*   `voxel_size_ratio`: Constant $256.0 / mpi\_depth$ [S1, unofficial].

**Steps:**

1.  **Initialize Density Grid:**
    Set initial density values $g[i]$ for each MPI layer $i \in [0, mpi\_depth)$ to ensure uniform initial transmittance:
    $$ g[i] = \frac{1.0}{mpi\_depth} - 10^{-6} $$ [S1, unofficial]

2.  **Compute Conditional Probabilities and Act Shift:**
    Compute conditional probability $p[i]$ for layer $i$:
    $$ p[0] = 1 - g[0] $$
    $$ p[i] = \frac{1 - \sum_{j=0}^{i} g[j]}{1 - \sum_{j=0}^{i-1} g[j]} \quad \text{for } i > 0 $$ [S1, unofficial]
    Initialize `act_shift` grid value at layer $i$:
    $$ \text{act\_shift}[i] = \log\left( \left( p[i] \right)^{-1 / \text{voxel\_size\_ratio}} - 1 \right) $$ [S1, unofficial]

3.  **Compute World Size:**
    Calculate `world_size` based on `mpi_depth` and scene dimensions:
    $$ r = \sqrt{\frac{\text{num\_voxels}}{mpi\_depth \cdot \prod (\mathbf{xyz\_max} - \mathbf{xyz\_min})[:2]}} $$
    $$ \text{world\_size}[0:2] = (\mathbf{xyz\_max} - \mathbf{xyz\_min})[:2] \cdot r $$
    $$ \text{world\_size}[2] = mpi\_depth $$ [S1, unofficial]

4.  **Ray Sampling and Bounding Box Intersection:**
    For each ray $(\mathbf{o}, \mathbf{d})$, compute intersection $[t_{min}, t_{max}]$ with the bounding box:
    $$ t_{min} = \text{clamp}\left(\max\left(\min(a_x, b_x), \min(a_y, b_y), \min(a_z, b_z)\right), \text{near}, \text{far}\right) $$
    $$ t_{max} = \text{clamp}\left(\min\left(\max(a_x, b_x), \max(a_y, b_y), \max(a_z, b_z)\right), \text{near}, \text{far}\right) $$
    Where $a_x = (\mathbf{xyz\_max}_x - o_x)/d_x$ (handling $d_x=0$ as $10^{-6}$), $b_x = (\mathbf{xyz\_min}_x - o_x)/d_x$, etc. [S1, unofficial]
    Compute number of samples $N$ per ray:
    $$ N = \max\left(\left\lceil \frac{(t_{max} - t_{min}) \|\mathbf{d}\|}{\text{stepdist}} \right\rceil, 1\right) $$ [S1, unofficial]
    Sample points along rays within $[t_{min}, t_{max}]$ using `stepdist` [S1, unofficial].

5.  **Occupancy Caching (Optional):**
    *   **Update Occupancy Cache:** Query density at cache grid points. Activate voxels. Apply `max_pool3d(kernel=3, padding=1)`. Update mask where $\alpha > \text{fast\_color\_thres}$ [S1, unofficial].
    *   **Update Occupancy Cache (Low Views):** For each ray batch, sample points. Accumulate gradient counts. Update mask where count $\ge \text{maskout\_lt\_nviews}$ [S1, unofficial].
    *   **Scale Volume Grid:** If new `world_size` product $\le 256^3$, recompute mask_cache by combining old mask with alpha $> \text{fast\_color\_thres}$ after `max_pool3d` smoothing [S1, unofficial].

6.  **Feature Extraction and Rendering:**
    *   Query density grid at sampled points to get density $\sigma$.
    *   Query feature/color grid ($k_0$) at sampled points.
    *   Compute view direction positional encoding using `viewfreq` buffer.
    *   Concatenate: $[\text{RGB from } k_0, \text{View PE}, \text{Feature from } k_0]$.
    *   Pass through Color MLP to get RGB color.
    *   Render using MPI volume rendering with `act_shift` adjustments [S1, unofficial].

7.  **Total Variation Gradient Scaling:**
    Apply scaling weights for total variation loss:
    $$ w_{xy} = \text{weight} \cdot \frac{\max(\text{world\_size}[0:2])}{128} $$
    $$ w_z = \text{weight} \cdot \frac{mpi\_depth}{128} $$ [S1, unofficial]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VoxelGridPrediction:
    def __init__(self, xyz_min, xyz_max, mpi_depth, fast_color_thres, 
                 rgbnet_dim=64, rgbnet_depth=3, rgbnet_width=128, 
                 viewbase_pe=4, voxel_size_ratio=256.0):
        self.xyz_min = xyz_min
        self.xyz_max = xyz_max
        self.mpi_depth = mpi_depth
        self.fast_color_thres = fast_color_thres
        self.rgbnet_dim = rgbnet_dim
        self.voxel_size_ratio = voxel_size_ratio
        
        # Initialize grids (framework-specific creation, initialized as tensors here) [G]
        self.density_grid = nn.Parameter(torch.zeros(1, 1, 1, 1))
        k0_channels = 3 if rgbnet_dim <= 0 else rgbnet_dim
        self.k0_grid = nn.Parameter(torch.zeros(1, k0_channels, 1, 1))
        
        # act_shift grid: [1, 1, mpi_depth]
        self.act_shift = self.init_act_shift()
        
        # Mask cache: initialized to all-True of size mask_cache_world_size [S1, unofficial]
        self.mask_cache = torch.ones(1, dtype=torch.bool)
        
        # Color MLP
        self.viewbase_pe = viewbase_pe
        self.rgbnet_depth = rgbnet_depth
        self.rgbnet_width = rgbnet_width
        self.init_color_mlp()
        
        # View freq buffer
        self.viewfreq = torch.tensor([2**i for i in range(viewbase_pe)], dtype=torch.float)

    def init_act_shift(self):
        # Step 1: Initialize density values g[i]
        g = torch.full((self.mpi_depth,), 1.0 / self.mpi_depth - 1e-6)
        
        # Step 2: Compute conditional probabilities p[i]
        p = torch.zeros(self.mpi_depth)
        p[0] = 1.0 - g[0]
        sum_g = g[0]
        for i in range(1, self.mpi_depth):
            sum_g += g[i]
            p[i] = (1.0 - sum_g) / (1.0 - (sum_g - g[i]))
            
        # Compute act_shift
        act_shift = torch.log((p ** (-1.0 / self.voxel_size_ratio)) - 1.0)
        return nn.Parameter(act_shift.view(1, 1, self.mpi_depth), requires_grad=False)

    def init_color_mlp(self):
        # dim0 = (3 + 3 * viewbase_pe * 2) + k0_dim
        k0_dim = self.rgbnet_dim if self.rgbnet_dim > 0 else 3
        dim0 = 3 + 3 * self.viewbase_pe * 2 + k0_dim
        
        layers = []
        layers.append(nn.Linear(dim0, self.rgbnet_width))
        layers.append(nn.ReLU())
        
        for _ in range(self.rgbnet_depth - 2):
            layers.append(nn.Linear(self.rgbnet_width, self.rgbnet_width))
            layers.append(nn.ReLU())
            
        layers.append(nn.Linear(self.rgbnet_width, 3))
        self.rgbnet = nn.Sequential(*layers)
        
        # Initialize final MLP bias to 0
        nn.init.constant_(self.rgbnet[-1].bias, 0)

    def compute_world_size(self, num_voxels):
        # world_size[:2] = (xyz_max - xyz_min)[:2] * r
        # r = sqrt(num_voxels / mpi_depth / prod(xyz_max - xyz_min)[:2])
        scene_dim_2d = self.xyz_max[:2] - self.xyz_min[:2]
        prod_2d = scene_dim_2d[0] * scene_dim_2d[1]
        r = torch.sqrt(num_voxels / self.mpi_depth / prod_2d)
        world_size = torch.zeros(3)
        world_size[:2] = scene_dim_2d * r
        world_size[2] = self.mpi_depth
        return world_size

    def sample_rays(self, rays_o, rays_d, stepdist, near=0.0, far=100.0):
        # Compute t_min, t_max
        # Handle zero direction components
        d_safe = torch.where(rays_d == 0, 1e-6, rays_d)
        
        ax = (self.xyz_max[0] - rays_o[:, 0]) / d_safe[:, 0]
        ay = (self.xyz_max[1] - rays_o[:, 1]) / d_safe[:, 1]
        az = (self.xyz_max[2] - rays_o[:, 2]) / d_safe[:, 2]
        
        bx = (self.xyz_min[0] - rays_o[:, 0]) / d_safe[:, 0]
        by = (self.xyz_min[1] - rays_o[:, 1]) / d_safe[:, 1]
        bz = (self.xyz_min[2] - rays_o[:, 2]) / d_safe[:, 2]
        
        t_min = torch.clamp(torch.maximum(torch.minimum(ax, bx), torch.minimum(torch.minimum(ay, by), az)), min=near, max=far)
        t_max = torch.clamp(torch.minimum(torch.maximum(ax, bx), torch.maximum(torch.maximum(ay, by), bz)), min=near, max=far)
        
        # Compute n_samples
        rnorm = torch.norm(rays_d, dim=1)
        n_samples = torch.clamp(torch.ceil((t_max - t_min) * rnorm / stepdist), min=1).long()
        
        # Generate points along rays
        total_len = n_samples.sum().item()
        ray_ids = torch.zeros(total_len, dtype=torch.long, device=rays_o.device)
        step_ids = torch.zeros(total_len, dtype=torch.long, device=rays_o.device)
        cumsum = torch.cumsum(n_samples, dim=0)
        ray_ids[cumsum[:-1]] = 1
        ray_ids.cumsum_(0)
        step_ids = torch.arange(total_len, device=rays_o.device) - torch.cat([torch.tensor([0], device=rays_o.device), cumsum[:-1]])

        rays_start = rays_o + rays_d * t_min.unsqueeze(1)
        rays_dir = rays_d / rnorm.unsqueeze(1)
        dists = step_ids.float() * stepdist
        points = rays_start[ray_ids] + rays_dir[ray_ids] * dists.unsqueeze(1)

        mask_outbbox = (points[:, 0] < self.xyz_min[0]) | (points[:, 0] > self.xyz_max[0]) | \
                       (points[:, 1] < self.xyz_min[1]) | (points[:, 1] > self.xyz_max[1]) | \
                       (points[:, 2] < self.xyz_min[2]) | (points[:, 2] > self.xyz_max[2])

        return points, mask_outbbox, ray_ids, step_ids, n_samples, t_min, t_max

    def query_grid(self, grid, points):
        # Trilinear interpolation of grid values at query points [G]
        points_norm = 2.0 * (points - self.xyz_min) / (self.xyz_max - self.xyz_min) - 1.0
        return F.grid_sample(grid.unsqueeze(0), points_norm.unsqueeze(0).unsqueeze(0), mode='trilinear', align_corners=True).squeeze()

    def forward(self, rays_o, rays_d):
        points, masks, ray_ids, step_ids, n_samples, t_min, t_max = self.sample_rays(rays_o, rays_d, stepdist=0.01)
        
        density = self.query_grid(self.density_grid, points)
        features = self.query_grid(self.k0_grid, points)
        
        dir_norm = rays_d[ray_ids] / (torch.norm(rays_d[ray_ids], dim=1, keepdim=True) + 1e-6)
        dir_expanded = dir_norm.unsqueeze(1).repeat(1, self.viewbase_pe * 2, 1).view(-1, 3 * self.viewbase_pe * 2)
        
        if self.rgbnet_dim <= 0:
            rgb_from_grid = features[:, :3]
            mlp_input = torch.cat([rgb_from_grid, dir_expanded, features[:, 3:]], dim=1)
        else:
            mlp_input = torch.cat([dir_expanded, features], dim=1)
            
        color = self.rgbnet(mlp_input)
        # MPI rendering logic relies on act_shift adjustments [S1, unofficial]
        return color
```

## Subtopics

### [Gaussian Splatting Attribute Prediction](9961-gaussian-splatting-attribute-prediction.md)
Gaussian Splatting Attribute Prediction is a method for refining 3D Gaussian primitives by predicting additive residuals to initial rendering attributes, rather than regenerating them from scratch. It solves the problem of high-frequency detail loss in coarse initializations by using a voxel transformer to correct errors on a per-voxel basis. The approach operates on the Gaussian set's geometric and color parameters via residual correction.

### [GO-Surf Neural Feature Grid Optimization](15383-go-surf-neural-feature-grid-optimization.md)
GO-Surf is a differentiable volume rendering method that optimizes a multi-resolution neural feature grid to reconstruct high-fidelity 3D surfaces from RGB-D observations. It solves the problem of fast, dense surface reconstruction by combining explicit grid-based feature storage with implicit SDF decoding, significantly reducing optimization time compared to fully implicit MLP-based methods like NeuralRGB-D. It sets itself apart by using a multi-resolution grid to store geometry and color features, allowing for faster convergence and higher detail capture, albeit at the cost of higher memory usage.

### [Feed-forward and Generalizable Prediction](15832-feed-forward-and-generalizable-prediction.md)
Feed-forward and Generalizable Prediction methods predict 3D Gaussian Splatting (3DGS) parameters directly from input images in a single neural network pass, eliminating the iterative per-scene optimization required by traditional 3DGS [G]. This family solves the latency bottleneck of scene-specific training, enabling real-time novel view synthesis for unseen scenes [G]. It differs from sibling methods like [Gaussian Splatting Attribute Prediction](9961-gaussian-splatting-attribute-prediction.md) by focusing on the end-to-end reconstruction of geometry and appearance from raw pixels, and from [GO-Surf Neural Feature Grid Optimization](15383-go-surf-neural-feature-grid-optimization.md) by operating on explicit Gaussian primitives rather than neural feature grids [G].

### [Gaussian Parameter Prediction](18303-gaussian-parameter-prediction.md)
Gaussian Parameter Prediction derives the geometric and appearance parameters of 3D Gaussians from input data to enable novel view synthesis. It solves the problem of regenerating the Gaussian set directly from features or depth maps without iterative optimization. It differs from its siblings by focusing on direct prediction from pooled features or unprojected depth maps rather than iterative densification or mesh embedding.

### 3D Gaussians Prediction from Voxels
Predicts a set of learnable Gaussian parameters for each voxel $v$, including center offset, opacity, covariance, and spherical harmonic color [S2]. The output dimension per Gaussian is 38, comprising offset (3), opacity (1), covariance (6), and spherical harmonic color (28) [S2]. The final 3D Gaussian center $\mu_j$ is computed by applying a sigmoid activation to the predicted offset $\bar{\mu}_j$, shifting by -0.5, scaling by $r$, and adding the voxel centroid $\text{Center}_j$:
$$ \mu_j = r \cdot (\sigma(\bar{\mu}_j) - 0.5) + \text{Center}_j $$
where $r$ is the scaling factor for the Gaussian center offset, set to 3 times the voxel size [S2]. The sigmoid activation restricts the learnable offset to a localized neighborhood; the -0.5 shift facilitates symmetrical, bi-directional movement from the voxel center [S2].

### GS-LRM / Long-LRM
Predict 3D Gaussians directly (not triplane $\to$ Gaussians). Faster downstream rendering [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of sampled points per ray and the depth of the color MLP [G].
*   **Memory Complexity:** Proportional to the size of the density grid, feature grid, and mask cache [S1, unofficial]. Sparse grids significantly reduce memory usage compared to dense grids [S1, unofficial].
*   **Measured Performance:** Not given in the sources [G].
*   **Scaling:** Supports sparse grids and occupancy caching to handle large scenes [S1, unofficial].
*   **Strengths:** Efficient volume rendering with MPI layers; sparse grid support for memory efficiency; occupancy caching for faster training [S1, unofficial].
*   **Limitations:** Not given in the sources [G].
*   **When to use:** Not given in the sources [G].
*   **When not:** Not given in the sources [G].

## Background
Not given in the sources.

## Sources
[S1] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S2] VolSplat: Rethinking Feed-Forward 3D Gaussian Splatting with Voxel-Aligned Prediction, https://doi.org/10.1007/978-3-032-37232-1_1, fetched 2026-10-26
[S3] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
