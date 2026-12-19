# Voxel-based Gaussian Splatting

Also called: VoxGS

## Overview
VoxGS is a volume representation that places isometric 3D Gaussians at the fixed centroids of a regular 3D voxel grid to enable efficient Computed Tomography (CT) volume extraction and differentiable X-ray rendering [S1, unofficial]. It differs from standard 3D Gaussian Splatting (3DGS) by fixing Gaussian positions and removing view-dependent spherical harmonic color coefficients, thereby ensuring stable optimization for feed-forward reconstruction and accurate density field extraction [S1, unofficial]. Unlike discrete 3D voxels, VoxGS supports differentiable rendering, allowing gradients from X-ray projections to constrain the training process [S1, unofficial].

## How it works
**Inputs:**
*   A set of $K$ X-ray projection images [S1, unofficial].
*   A regular 3D voxel grid with dimensions $M \times N \times L$ [S1, unofficial].
*   View-specific feature maps $\mathbf{F}_k \in \mathbb{R}^{H \times W \times C}$ for each view $k=1 \dots K$, produced by a transformer encoder [S1, unofficial].
*   Projection matrices $\mathbf{P}_k: \mathbb{R}^3 \to \mathbb{R}^2$ for each view [S1, unofficial].

**Outputs:**
*   A set of $N_p$ 3D Gaussians $\mathcal{G} = \{g_i\}_{i=1}^{N_p}$, where $N_p = M \times N \times L$ [S1, unofficial].
*   A CT density volume $V \in \mathbb{R}^{M \times N \times L}$ [S1, unofficial].

**Data Structures:**
Each Gaussian $g_i$ is defined by the following attributes, stored as floats:
*   **Position** $\boldsymbol{\mu}_i$: Fixed at the centroid of voxel $(x, y, z)$. $\boldsymbol{\mu}_i = (x, y, z)^T$, where $x \in [1, M], y \in [1, N], z \in [1, L]$ (3 floats) [S1, unofficial].
*   **Opacity** $\alpha_i$: Scalar value representing density (1 float) [S1, unofficial].
*   **Scale** $\mathbf{s}_i$: Vector defining the isotropic spread (3 floats) [S1, unofficial].
*   **Rotation** $\mathbf{r}_i$: Quaternion defining orientation (4 floats) [S1, unofficial].
*   **Color**: No spherical harmonic (SH) coefficients are stored; color is not regressed [S1, unofficial].

**Numbered Steps:**

1.  **Grid Initialization:** Define a regular 3D voxel grid with dimensions $M \times N \times L$ [S1, unofficial]. Assign a fixed position $\boldsymbol{\mu}_i$ to each Gaussian $g_i$ corresponding to the centroid of the $i$-th voxel [S1, unofficial].
2.  **Feature Querying:** For each Gaussian $g_i$ with fixed position $\boldsymbol{\mu}_i$ and for each view $k=1 \dots K$:
    *   Project the 3D position to 2D image coordinates using the view's projection matrix: $\mathbf{p}_{k,i} = \mathbf{P}_k(\boldsymbol{\mu}_i)$ [S1, unofficial].
    *   Query the view-specific feature map $\mathbf{F}_k$ at $\mathbf{p}_{k,i}$ using bilinear interpolation to obtain feature vector $\mathbf{F}_k^i$:
        $$
        \mathbf{F}_k^i = \text{Interp}(\mathbf{F}_k, \mathbf{P}_k(\boldsymbol{\mu}_i)) \in \mathbb{R}^C
        $$
        where $\text{Interp}(\cdot)$ denotes bilinear interpolation [S1, unofficial].
3.  **Feature Aggregation:** Aggregate the $K$ queried features for Gaussian $g_i$ using MaxPooling to obtain a single view-invariant feature vector $\mathbf{F}_{max}^i$:
    $$
    \mathbf{F}_{max}^i = \text{MaxPool}(\mathbf{F}_1^i, \mathbf{F}_2^i, \dots, \mathbf{F}_K^i) \in \mathbb{R}^C
    $$
    [S1, unofficial].
4.  **Attribute Regression:** Pass the aggregated feature $\mathbf{F}_{max}^i$ through a prediction Multi-Layer Perceptron (MLP), denoted as $\text{MLPS}$, to predict the Gaussian parameters:
    $$
    [\alpha_i, \mathbf{s}_i, \mathbf{r}_i] = \text{MLPS}(\mathbf{F}_{max}^i) \in \mathbb{R}^{1+3+4}
    $$
    where $\alpha_i$ is opacity, $\mathbf{s}_i$ is scale, and $\mathbf{r}_i$ is rotation [S1, unofficial].
5.  **Volume Extraction:** To extract the CT density volume $V$, directly index the opacity of the Gaussian at the corresponding voxel position:
    $$
    V(x, y, z) = \alpha_i \quad \text{where} \quad \boldsymbol{\mu}_i = (x, y, z)^T
    $$
    This allows for fast indexing without trilinear interpolation [S1, unofficial].
6.  **Differentiable X-ray Rendering:** Render X-ray projections by rasterizing the Gaussians [S1, unofficial]. The opacity $\alpha_i$ and scale $\mathbf{s}_i$ determine the attenuation along the ray [S1, unofficial]. The rasterizer is adapted from prior work to support differentiable rendering [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VoxGS:
    def __init__(self, grid_dims: tuple, feature_dim: int, num_views: int):
        self.M, self.N, self.L = grid_dims
        self.K = num_views
        self.num_gaussians = self.M * self.N * self.L
        
        # Fixed positions for all Gaussians: shape (num_gaussians, 3)
        x_coords = torch.arange(1, self.M + 1).float()
        y_coords = torch.arange(1, self.N + 1).float()
        z_coords = torch.arange(1, self.L + 1).float()
        xx, yy, zz = torch.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
        self.positions = torch.stack([xx.flatten(), yy.flatten(), zz.flatten()], dim=-1)
        
        # MLP to predict attributes from aggregated features
        # Input: C, Output: 1 (alpha) + 3 (scale) + 4 (rotation) = 8
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 8)
        )
        
    def query_and_decode(self, view_features: torch.Tensor, projection_matrices: list):
        """
        Query view features and decode Gaussian attributes.
        
        Args:
            view_features: Tensor of shape (K, H, W, C) containing feature maps for each view.
            projection_matrices: List of K projection matrices/functions P_k: R^3 -> R^2.
            
        Returns:
            alphas: Tensor of shape (num_gaussians,)
            scales: Tensor of shape (num_gaussians, 3)
            rotations: Tensor of shape (num_gaussians, 4)
        """
        K, H, W, C = view_features.shape
        assert K == self.K
        
        # Initialize aggregated features: shape (num_gaussians, C)
        aggregated_features = torch.zeros(self.num_gaussians, C, device=view_features.device)
        
        for k in range(K):
            P_k = projection_matrices[k]
            
            # Project 3D positions to 2D: shape (num_gaussians, 2)
            p_2d = P_k(self.positions)
            
            # Normalize coordinates to [-1, 1] for grid_sample [G]
            x_norm = (p_2d[:, 0] / (W - 1)) * 2 - 1
            y_norm = (p_2d[:, 1] / (H - 1)) * 2 - 1
            grid_coords = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(1).unsqueeze(1) # (num_gaussians, 1, 1, 2)
            
            # Bilinear interpolation: F.grid_sample expects (N, C, H, W) and grid (N, H_out, W_out, 2) [G]
            feat_map = view_features[k].permute(2, 0, 1).unsqueeze(0) # (1, C, H, W)
            sampled = F.grid_sample(feat_map, grid_coords, align_corners=True) # (1, C, 1, num_gaussians)
            F_k_i = sampled.squeeze(0).permute(0, 2, 1).squeeze(1) # (num_gaussians, C)
            
            # MaxPool across views
            aggregated_features = torch.max(aggregated_features, F_k_i)
            
        # Decode attributes using MLP: shape (num_gaussians, 8)
        decoded = self.mlp(aggregated_features)
        
        # Split into alpha, scale, rotation
        alphas = decoded[:, 0]
        scales = decoded[:, 1:4]
        rotations = decoded[:, 4:8]
        
        return alphas, scales, rotations

    def extract_volume(self, alphas: torch.Tensor) -> torch.Tensor:
        """
        Extract CT density volume from Gaussian opacities.
        
        Args:
            alphas: Tensor of shape (num_gaussians,)
            
        Returns:
            volume: Tensor of shape (M, N, L)
        """
        # Reshape alphas to grid dimensions
        volume = alphas.view(self.M, self.N, self.L)
        return volume
```

**Parameters:**
*   **Grid Dimensions ($M, N, L$):** Determined by the desired resolution of the CT volume. Not given in the sources. [S1, unofficial]
*   **Feature Dimension ($C$):** Dimension of the view feature maps $\mathbf{F}_k$. Not given in the sources. [S1, unofficial]
*   **Number of Views ($K$):** Number of X-ray projections. Not given in the sources. [S1, unofficial]

**Edge Cases and Pitfalls:**
*   **Direct 3DGS Application:** Directly using original 3DGS for CT representation leads to inaccurate volume extraction and unstable optimization in feed-forward frameworks [S1, unofficial]. VoxGS solves this by fixing positions and removing SH coefficients [S1, unofficial].
*   **Isotropic Assumption:** The removal of SH coefficients assumes that X-ray attenuation depends only on isotropic density, which may not hold for all materials or anisotropic structures [S1, unofficial].

## Subtopics

### 3D Gaussian Splatting (3DGS)
The parent method that optimizes Gaussian positions, colors, and covariances [G]. VoxGS differs by fixing positions and removing color SHs for stable CT extraction [S1, unofficial]. [3D Gaussian Splatting](4972-3d-gaussian-splatting.md)

### Neural Radiance Fields (NeRF)
The foundational method using MLPs for volume rendering [G]. VoxGS replaces the continuous MLP query with a discrete voxel-grid-based Gaussian representation to enable direct volume extraction [S1, unofficial]. [Neural Radiance Fields](4972-neural-radiance-fields.md)

## Operating characteristics
*   **Time Complexity:** Volume extraction is $O(1)$ per voxel due to direct indexing [S1, unofficial]. Rendering leverages highly optimized rasterization for real-time differentiable rendering [S1, unofficial].
*   **Memory Complexity:** $O(M \times N \times L)$ to store Gaussian attributes [S1, unofficial].
*   **Performance:** X-GRM using VoxGS reconstructs CT volumes within one second, drastically outperforming SOTA methods in inference speed [S1, unofficial].
*   **Strengths:** Efficient CT volume extraction, differentiable X-ray rendering, stable optimization for feed-forward models [S1, unofficial].
*   **Limitations:** Assumes isotropic density; fixed positions may not capture complex geometries as well as optimized positions [S1, unofficial].

## Background
VoxGS was introduced in the paper "X-GRM: Large Gaussian Reconstruction Model for Sparse-view X-rays to Computed Tomography" [S1, unofficial]. It was designed to address the limitations of directly applying 3DGS to CT reconstruction, specifically the instability of optimization and inaccuracy in volume extraction [S1, unofficial]. The method leverages the efficient rendering of 3DGS [28] and adapts it for X-ray imaging by fixing Gaussian positions and removing view-dependent color [S1, unofficial].

## Sources
[S1] X-GRM: Large Gaussian Reconstruction Model for Sparse-view X-rays to Computed Tomography, https://doi.org/10.48550/arXiv.2505.15235, fetched 2026-10-27 (unofficial)
