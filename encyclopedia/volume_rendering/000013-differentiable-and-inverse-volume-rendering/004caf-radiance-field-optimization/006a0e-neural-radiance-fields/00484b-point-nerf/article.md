# Point-NeRF

Also called: Point-NeRF shading, Point-based Neural Radiance Fields, PointNeRF

## Overview
Point-NeRF is a rendering method that synthesizes novel views by aggregating features from $K$ neighboring neural points in a 3D point cloud to compute view-dependent radiance and volume density at shading locations along rays, avoiding empty space sampling [S1, S2]. It differs from its sibling [NeRF (Neural Radiance Fields)](1185-nerf-neural-radiance-fields.md) by replacing continuous volumetric sampling with a discrete, geometry-aware point cloud representation, which allows it to skip empty space and achieve a 30x faster training time [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of training images with known camera poses; an initial 3D point cloud where each point $p_i$ has a spatial location, a confidence (surface probability) $\gamma_i$, and an unprojected image feature vector $f_i$ [S1].
*   **Outputs:** A rendered RGB image for a novel view [S1, S2].

**Data Structures:**
*   **Neural Point Cloud:** A list of points [S1][S3, unofficial]. Each point $i$ stores:
    *   $p_i \in \mathbb{R}^3$: 3D spatial coordinates.
    *   $\gamma_i \in [0, 1]$: Surface probability (confidence) associated with the point [S1, S2].
    *   $f_i \in \mathbb{R}^D$: Neural feature vector (latent code) of dimension $D$ (embedding size) [S1][S3, unofficial].
*   **Neural PointsVolumetricModel Parameters:**
    *   `neural_point_dir` (str): Directory for neural point data. Default: `None` [S3, unofficial].
    *   `embedding_size` (int): Number of dimensions for latent code embedding. Default: `-1` [S3, unofficial].
    *   `loss_embedding_l2_weight` (float): Weight for the embedding L2 loss. Default: `-1` [S3, unofficial].
    *   `loss_kld_weight` (float): Weight for the VAE KLD loss. Default: `-1` [S3, unofficial].
    *   `compute_depth` (int): Boolean flag (0 or 1) indicating whether to compute depth. If false, depth is only computed when required by losses. Default: `0` [S3, unofficial].
    *   `raydist_mode_unit` (int): Boolean flag (0 or 1). If set, ray distance max is set as one voxel. Default: `0` [S3, unofficial].
    *   `save_point_freq` (int): Frequency of showing training results on console. Default: `100000` [S3, unofficial].
    *   `alter_step` (int): Step interval for alteration. 0 means no alteration. Default: `0` [S3, unofficial].
    *   `prob` (int): Flag for probabilistic training. Set to 0 for normal training and 1 for probabilistic training. Default: `0` [S3, unofficial].
    *   `wcoord_query` (int): Configuration flag to replace pycuda with pytorch cuda functions when using world coordinates to group neural points. Set to `-1` to use pytorch implementation if original setting is `1`. Default: `-1` [S3, unofficial].

**Algorithm Steps:**

1.  **Initialization (Optional but common):**
    *   Generate an initial dense point cloud using a pretrained 3D CNN (e.g., MVSNet) on training views to create a cost volume [S2][S3, unofficial].
    *   Extract image features from training views using a pretrained 2D CNN [S2].
    *   Populate the point cloud: Assign each point $p_i$ a surface probability $\gamma_i$ and a feature vector $f_i$ derived from the unprojected image features [S1, S2].
    *   *Note:* If using MVSNet on datasets with backgrounds (e.g., NeRF-Synthetic), apply background color filtering to improve fairness, as MVSNet handles backgrounds poorly [S3, unofficial].

2.  **Ray Marching and Shading Location Selection:**
    *   For each pixel in the target view, cast a ray $\mathbf{r}$ [G].
    *   Identify shading locations $\mathbf{x}$ along the ray [S1]. Unlike standard NeRF, shading is performed *only* near the neural point cloud to avoid empty space [S1, S2].
    *   For each shading location $\mathbf{x}$, identify the $K$ nearest neighboring neural points $\{p_i\}_{i=1}^K$ from the point cloud [S1].

3.  **Feature Aggregation and Density/Color Regression:**
    *   Compute weights $w_i$ for each neighbor based on the inverse distance to the shading location:
        $$ w_i = \frac{1}{\|p_i - \mathbf{x}\|} $$
    *   Compute the aggregated volume density $\sigma$ at $\mathbf{x}$ using the neighbors' features $f_{i,x}$ (features projected/interpolated at $\mathbf{x}$), surface probabilities $\gamma_i$, and weights $w_i$:
        $$ \sigma = \sum_{i=1}^K \sigma_i \gamma_i \frac{w_i}{\sum_{j=1}^K w_j}, \quad \text{where } \sigma_i = T(f_{i,x}) \quad (7) $$
        Here, $T$ is a small neural network (PointNet-like) that regresses local density from the feature [S1, S2].
    *   Regress the color $\mathbf{c}$ at $\mathbf{x}$ using the same or a similar network conditioned on the aggregated features and view direction [S2].

4.  **Volume Rendering:**
    *   Accumulate the color $\hat{C}(\mathbf{r})$ using the standard emission-absorption model [G]:
        $$ \hat{C}(\mathbf{r}) = \sum_{k=1}^M T_k (1 - \exp(-\sigma_k \delta_k)) \mathbf{c}_k $$
        where $\sigma_k$ and $\mathbf{c}_k$ are the density and color at the $k$-th shading location along the ray, $\delta_k$ is the step size, and $T_k$ is the transmittance [G].

5.  **Optimization:**
    *   Finetune the neural point cloud (positions, features, densities) end-to-end using rendering losses (e.g., MSE between rendered and ground truth images) [S1][S3, unofficial].
    *   Separate optimizers are used for neural point parameters and other network parameters (e.g., Adam) [S3, unofficial].
    *   Apply pruning and growing mechanisms to handle outliers and sparsity in the point cloud [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import numpy as np

class PointNeRFRenderer:
    def __init__(self, points, features, gammas, K=10, embedding_size=64):
        """
        Initialize Point-NeRF renderer.
        
        Args:
            points (Tensor): [N, 3] 3D coordinates of neural points.
            features (Tensor): [N, D] Neural feature vectors for each point.
            gammas (Tensor): [N] Surface probabilities (confidences) for each point.
            K (int): Number of nearest neighbors to aggregate.
            embedding_size (int): Dimension of the feature space used in density/color networks.
        """
        self.K = K
        self.points = points
        self.features = features
        self.gammas = gammas
        self.N = points.shape[0]
        
        # Neural networks for regressing density and color from features
        # T(f) -> density scalar
        self.density_net = nn.Sequential(
            nn.Linear(embedding_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        # C(f, view_dir) -> color RGB
        self.color_net = nn.Sequential(
            nn.Linear(embedding_size + 3, 32), # +3 for view direction
            nn.ReLU(),
            nn.Linear(32, 3)
        )

    def get_k_neighbors(self, query_points):
        """
        Find K nearest neighbors for each query point in the neural point cloud.
        
        Args:
            query_points (Tensor): [M, 3] Shading locations along rays.
            
        Returns:
            neighbor_indices (Tensor): [M, K] Indices of nearest neighbors.
            distances (Tensor): [M, K] Distances to nearest neighbors.
        """
        # Compute pairwise distances between query points and all neural points
        # query_points: [M, 3], points: [N, 3]
        # dist: [M, N]
        dist = torch.cdist(query_points, self.points, p=2)
        
        # Get K nearest neighbors
        neighbor_distances, neighbor_indices = torch.topk(dist, self.K, dim=1, largest=False)
        
        return neighbor_indices, neighbor_distances

    def aggregate_features(self, query_points, view_dirs):
        """
        Aggregate features from K neighbors and regress density and color.
        
        Args:
            query_points (Tensor): [M, 3] Shading locations.
            view_dirs (Tensor): [M, 3] Normalized view directions.
            
        Returns:
            densities (Tensor): [M] Aggregated volume density sigma.
            colors (Tensor): [M, 3] Aggregated color c.
        """
        # 1. Get K neighbors
        neighbor_indices, distances = self.get_k_neighbors(query_points)
        
        # 2. Gather neighbor features, gammas, and points
        # neighbor_indices: [M, K]
        neighbor_features = self.features[neighbor_indices] # [M, K, D]
        neighbor_gammas = self.gammas[neighbor_indices]     # [M, K]
        neighbor_points = self.points[neighbor_indices]     # [M, K, 3]
        
        # 3. Compute weights w_i = 1 / ||p_i - x||
        # distances: [M, K] (already computed as ||p_i - x||)
        # Add small epsilon to avoid division by zero
        eps = 1e-6
        weights = 1.0 / (distances + eps) # [M, K]
        
        # Normalize weights
        weights_sum = torch.sum(weights, dim=1, keepdim=True) # [M, 1]
        normalized_weights = weights / weights_sum            # [M, K]
        
        # 4. Compute per-point density sigma_i = T(f_{i,x})
        # We use the neighbor's feature f_i. In practice, f_{i,x} might be interpolated,
        # but the source [S1] implies using the point's feature directly in the aggregation formula.
        # sigma_i is a scalar from density_net
        sigma_i_raw = self.density_net(neighbor_features) # [M, K, 1]
        
        # 5. Compute aggregated density sigma = sum(sigma_i * gamma_i * w_i / sum(w))
        # sigma_i * gamma_i * normalized_weights
        # sigma_i_raw: [M, K, 1], neighbor_gammas: [M, K], normalized_weights: [M, K]
        sigma_contrib = sigma_i_raw.squeeze(-1) * neighbor_gammas * normalized_weights # [M, K]
        densities = torch.sum(sigma_contrib, dim=1) # [M]
        
        # 6. Compute color
        # Aggregate features using normalized weights
        aggregated_features = torch.sum(neighbor_features * normalized_weights.unsqueeze(-1), dim=1) # [M, D]
        
        # Concatenate view direction
        input_to_color_net = torch.cat([aggregated_features, view_dirs], dim=1) # [M, D+3]
        
        colors = self.color_net(input_to_color_net) # [M, 3]
        
        return densities, colors

    def render_ray(self, ray_origin, ray_direction, num_samples, near, far):
        """
        Render a single ray using Point-NeRF.
        
        Args:
            ray_origin (Tensor): [3] Origin of the ray.
            ray_direction (Tensor): [3] Direction of the ray.
            num_samples (int): Number of shading locations along the ray.
            near (float): Near plane distance.
            far (float): Far plane distance.
            
        Returns:
            color (Tensor): [3] Rendered color.
            depth (Tensor): [1] Rendered depth.
            transmittance (Tensor): [num_samples] Transmittance at each sample.
        """
        # 1. Sample points along the ray. 
        # Shading locations are sampled only near the neural point cloud to avoid empty space [S1].
        # For implementation, restrict sampling bounds to the bounding volume of self.points.
        t_vals = torch.linspace(0., 1., num_samples)
        z_vals = near * (1. - t_vals) + far * t_vals
        ray_points = ray_origin.unsqueeze(0) + z_vals.unsqueeze(1) * ray_direction.unsqueeze(0) # [num_samples, 3]
        
        # 2. Get density and color at each shading location
        view_dirs = ray_direction.unsqueeze(0).expand(num_samples, -1) # [num_samples, 3]
        densities, colors = self.aggregate_features(ray_points, view_dirs) # [num_samples], [num_samples, 3]
        
        # 3. Volume Rendering
        # delta_z between samples
        delta_z = z_vals[1:] - z_vals[:-1]
        delta_z = torch.cat([delta_z, torch.tensor([1e10], device=densities.device)]) # Last sample contributes nothing
        
        # Density to alpha
        # alpha = 1 - exp(-sigma * delta)
        alpha = 1.0 - torch.exp(-densities * delta_z) # [num_samples]
        
        # Transmittance
        # T_i = exp(-sum_{j=1}^{i-1} sigma_j * delta_j)
        transmittance = torch.cumprod(torch.exp(-densities[:-1] * delta_z[:-1]), dim=0)
        transmittance = torch.cat([torch.tensor([1.0], device=densities.device), transmittance]) # [num_samples]
        
        # Color accumulation
        # C = sum(T_i * (1 - exp(-sigma_i * delta_i)) * c_i)
        weights = transmittance * alpha # [num_samples]
        color = torch.sum(weights.unsqueeze(-1) * colors, dim=0) # [3]
        
        # Depth accumulation
        depth = torch.sum(weights * z_vals, dim=0)
        
        return color, depth, transmittance

    def forward(self, ray_origins, ray_directions, near, far):
        """
        Render a batch of rays.
        
        Args:
            ray_origins (Tensor): [H, W, 3] or [B, H, W, 3]
            ray_directions (Tensor): [H, W, 3] or [B, H, W, 3]
            near (float): Near plane.
            far (float): Far plane.
            
        Returns:
            rendered_images (Tensor): [B, H, W, 3]
        """
        # Flatten rays
        H, W, _ = ray_origins.shape[-2:]
        ray_origins_flat = ray_origins.reshape(-1, 3)
        ray_directions_flat = ray_directions.reshape(-1, 3)
        
        num_rays = ray_origins_flat.shape[0]
        all_colors = []
        
        for i in range(num_rays):
            color, _, _ = self.render_ray(
                ray_origins_flat[i], 
                ray_directions_flat[i], 
                num_samples=128, # Typical NeRF sample count
                near=near, 
                far=far
            )
            all_colors.append(color)
            
        rendered_images = torch.stack(all_colors).reshape(H, W, 3)
        return rendered_images
```

## Subtopics

### [VF-based Point Cloud Initialization](7464-vf-based-point-cloud-initialization.md)
VF-based Point Cloud Initialization converts a trained Neural Radiance Field (NeRF) representation into a sparse 3D point cloud using Viewshed Fields (VF) to guide sampling, then applies standard global point cloud registration algorithms to compute an initial rigid transformation between two scenes. It differs from photometric initialization by avoiding iterative gradient-based alignment of camera poses directly; instead, it leverages geometric point cloud registration to provide a coarse alignment that serves as a starting point for subsequent optimization.

### [DGNR (Density-Guided Neural Point Rendering)](12055-dgnr-density-guided-neural-point-rendering.md)
DGNR is a neural point rendering framework that synthesizes novel views of large-scale driving scenes by learning a density space from images, eliminating the need for geometric priors or LiDAR data. Unlike its siblings [Point-NeRF](6569-point-nerf.md) which aggregates features from K neighbors, or [VF-based Point Cloud Initialization](7464-vf-based-point-cloud-initialization.md) which relies on explicit geometry, DGNR constructs a learnable density representation that guides the placement and fusion of neural points, enabling real-time rendering of sparse, unbounded urban environments. It addresses the blurriness and artifacts common in block-based methods like Block-NeRF by using density-guided fusion and depth smoothing regularization.

### [Density Threshold Filtering](12108-density-threshold-filtering.md)
Density Threshold Filtering is a post-processing technique used to extract geometrically accurate 3D point clouds from Neural Radiance Field (NeRF) representations, such as Mega-NeRF, Block-NeRF, and DVGO. It solves the problem of noise and outliers inherent in volumetric sampling by selecting points along camera rays based on a pre-defined global density threshold. Unlike its sibling [NeRF Accumulation Map Thresholding](18589-nerf-accumulation-map-thresholding.md), which operates on accumulated transmittance, Density Threshold Filtering operates directly on the raw volume density field.

### [Point-based Rendering with Ray Bending](14853-point-based-rendering-with-ray-bending.md)
This method synthesizes controllable human motion by deforming a pre-trained point-based radiance field and correcting view-dependent color inconsistencies caused by deformation via ray-bending. It enables physically convincing rendering of deformed scenes by transforming the deformed view direction back to the canonical space before querying the pre-trained model. Unlike methods that twist rays in canonical space or add extra information to features at training, this approach adds a lightweight ray-bending module to the existing point cloud-guided NeRF model, avoiding extra complexity and application limits.

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than standard NeRF [S3, unofficial]. Point-NeRF achieves approximately 30x faster training time compared to baseline NeRF [S3, unofficial]. Rendering speed is also improved, with a reported speed-up by a factor of 3 over baseline NeRF due to skipping empty space sampling [S2].
*   **Memory Complexity:** Depends on the number of neural points $N$ and the embedding size $D$ [G].
*   **Performance:** Achieves high visual quality, surpassing NeRF in some metrics when finetuned [S3, unofficial]. Tested on datasets including NeRF-Synthetic, Colmap NeRF-Synthetic, Tanks & Temples, ScanNet, and DTU [S3, unofficial].
*   **Strengths:** Efficient rendering by avoiding empty space; fast training; compatible with standard 3D reconstruction pipelines (e.g., MVSNet, Colmap) [S1][S3, unofficial].
*   **Limitations:** Performance can degrade if the initial point cloud is sparse or has outliers; requires careful handling of background in datasets like NeRF-Synthetic when using MVSNet [S3, unofficial].
*   **When to use:** When fast training and rendering are priorities, and a good initial point cloud (from MVS or LiDAR) is available [S3, unofficial].
*   **When not to use:** When the scene has no clear geometry for point cloud initialization, or when high-fidelity background rendering is critical without additional filtering [S3, unofficial].

## Background
Point-NeRF was introduced in the CVPR 2022 Oral paper "Point-NeRF: Point-based Neural Radiance Fields" by Qiangeng Xu, Zexiang Xu, Julien Philip, Sai Bi, Zhixin Shu, Kalyan Sunkavalli, and Ulrich Neumann [S3, unofficial]. It builds on the principles of Neural Radiance Fields [Parent] but replaces the continuous MLP-based density field with a discrete neural point cloud representation [S3, unofficial]. The method leverages deep learning for 3D reconstruction (e.g., MVSNet) to initialize the point cloud, which is then optimized end-to-end [S1][S3, unofficial]. It is part of the broader trend of hybrid representations combining the efficiency of point-based methods with the differentiability of neural radiance fields [S4, S5].

## Sources
[S1] Point-NeRF: Point-based Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00536, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] Xharlie/pointnerf, https://github.com/Xharlie/pointnerf, fetched 2026-10-26 (unofficial)
[S4] PointNeRF++: A Multi-scale, Point-Based Neural Radiance Field, https://doi.org/10.1007/978-3-031-72920-1_13, fetched 2026-10-27
[S5] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
