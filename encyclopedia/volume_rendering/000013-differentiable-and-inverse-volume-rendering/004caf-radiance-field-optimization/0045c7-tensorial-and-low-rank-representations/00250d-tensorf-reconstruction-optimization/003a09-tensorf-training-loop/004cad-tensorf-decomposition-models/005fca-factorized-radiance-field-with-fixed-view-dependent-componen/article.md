# Factorized Radiance Field with Fixed View-Dependent Components

Also called: Point Cloud Fusion NeRF, VM Decomposition NeRF

## Overview
This method reconstructs a radiance field from sparse input views by factorizing geometry and appearance tensors into a fixed number of components equal to the number of input views ($n$), rather than a small fixed constant [S1]. It differs from TensoRF by binding each tensor component to a specific input view, enabling robust point cloud fusion that substitutes inaccurate depth-derived points with accurate ones from other views [S1]. The approach uses Vector-Matrix (VM) decomposition for spatial factors and a global appearance dictionary to abstract commonalities across the scene [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   $n$ input views, each containing an RGB image, a depth map, and camera parameters (intrinsic matrix $K$, rotation matrix $R$, translation vector $t$) [S1].
*   Hyperparameters: $\lambda_{depth}$ (balance between color and depth loss), $\omega_{reg}$ (L1 regularization weight), $P$ (feature decoding MLP dimension, set to 27), $N_0$ (initial grid size, set to 128), $N$ (final grid size), $Q$ (number of shading points per ray) [S1].

**Outputs:**
*   Rendered RGB images and depth maps for novel viewpoints [S1].

### Data Structures

**1. Geometry Grid ($G_\sigma$)**
A factorized 3D tensor representing volume density $\sigma$ [S1]. It is decomposed into $n$ components, one per input view [S1]. Each component $r$ ($1 \le r \le n$) consists of:
*   Three 1D vectors: $v_{\sigma,r}^X \in \mathbb{R}^I$, $v_{\sigma,r}^Y \in \mathbb{R}^J$, $v_{\sigma,r}^Z \in \mathbb{R}^K$ [S1].
*   Three 2D matrices: $M_{\sigma,r}^{XY} \in \mathbb{R}^{I \times J}$, $M_{\sigma,r}^{XZ} \in \mathbb{R}^{I \times K}$, $M_{\sigma,r}^{YZ} \in \mathbb{R}^{J \times K}$ [S1].
*   The grid dimensions are $I \times J \times K$ [S1].

**2. Appearance Grid ($G_c$)**
A factorized 3D tensor representing color $c$ [S1]. It is also decomposed into $n$ components [S1]. Each component $r$ involves:
*   Three 1D vectors: $v_{c,r}^X \in \mathbb{R}^I$, $v_{c,r}^Y \in \mathbb{R}^J$, $v_{c,r}^Z \in \mathbb{R}^K$ [S1].
*   Three 2D matrices: $A_{c,r}^X \in \mathbb{R}^{I \times J}$, $A_{c,r}^Y \in \mathbb{R}^{J \times K}$, $A_{c,r}^Z \in \mathbb{R}^{I \times K}$ [S1].
*   Three basis vectors $b_{3r-2}, b_{3r-1}, b_{3r}$ that are stacked to form the global appearance dictionary [S1].

**3. Global Appearance Dictionary ($B$)**
A matrix of size $P \times 3n$ formed by stacking the $3n$ basis vectors $b_r$ [S1].

### Initialization

1.  **NDC Mapping:** Map depth values to Normalized Device Coordinate (NDC) space to ensure all visible locations fit within a predetermined cubic space [S1].
2.  **Point Cloud Generation:** For each input view $r$, map every 2D pixel location $x_p$ to a 3D world location $x_w$ using the camera parameters:
    $$x_w = R^{-1} (K^{-1} x_p D - t)$$
    where $D$ is the depth value at $x_p$ [S1].
3.  **Grid Assignment:**
    *   **Geometry:** Project points onto the $I \times J \times K$ grid; assign a value of 1 to grid elements corresponding to projections, and 0 to all other elements [S1].
    *   **Appearance:** Assign the average RGB color of projected points to the elements of $A_{c,r}^X, A_{c,r}^Y, A_{c,r}^Z$ corresponding to projections [S1]. Assign random values to $v_{c,r}^X, v_{c,r}^Y, v_{c,r}^Z$ [S1].
4.  **Dictionary Initialization:** Initialize the basis vectors $b_r$ (and thus matrix $B$) [S1].

### Rendering

To render a pixel, march along a ray and sample $Q$ shading points $x_q$ with step size $\Delta_q$ [S1].

1.  **Density Interpolation:** Calculate $\sigma_q = G_\sigma(x_q)$ using trilinear interpolation of the factorized geometry grid [S1]. For a single component $r$, the interpolated value follows $A_{\sigma,r}(x) = v_{\sigma,r}(x) M_{\sigma,r}(y, z)$ [S1].
2.  **Color Interpolation:** Calculate the feature vector by concatenating the interpolated appearance factors for all $n$ components, then multiplying by the dictionary $B$:
    $$f_q = B \oplus [A_{c,r}(x_q)]_{r}$$
    The color $c_q$ is obtained by passing $f_q$ through a feature decoding MLP $S$:
    $$c_q = S(f_q, d)$$
    where $d$ is the view direction [G].
3.  **Volume Rendering:** Compute the pixel color $C$ and transmittance $\tau_q$:
    $$\tau_q = \exp\left(-\sum_{p=1}^{q-1} \sigma_p \Delta_p\right)$$
    $$C = \sum_{q=1}^{Q} \tau_q (1 - \exp(-\sigma_q \Delta_q)) c_q$$
    [S1].

### Optimization

The model is optimized using a composite loss function $L$:
$$L = L_{RGB} + \lambda_{depth} L_{depth}$$

1.  **RGB Loss ($L_{RGB}$):**
    $$L_{RGB} = \|C - \hat{C}\|_2^2 + \omega_{reg} L_{reg}$$
    where $\hat{C}$ is the ground truth color, $C$ is the predicted color, and $L_{reg}$ is the L1 regularization term applied to all tensor factors to promote sparsity and eliminate floaters [S1].
2.  **Depth Loss ($L_{depth}$):**
    $$L_{depth} = \|D - \hat{D}\|_2^2$$
    where $D$ is the rendered depth and $\hat{D}$ is the ground truth depth [S1].

### Coarse-to-Fine Reconstruction

Training starts with a grid of size $N_0^3$ ($N_0=128$) [S1]. The grid is upsampled at specific training steps (2000, 3000, 4000, 5500, 7000) to the final size $N^3$ [S1]. Upsampling is performed by linearly and bilinearly upsampling the XYZ-mode vector and matrix factors [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def interp_1d(grid_1d, coord):
    """1D linear interpolation for vectors along a single axis."""
    idx = coord.long()
    idx = torch.clamp(idx, 0, grid_1d.shape[0] - 2)
    frac = coord - idx.float()
    return grid_1d[idx] * (1 - frac) + grid_1d[idx + 1] * frac

def interp_2d(grid_2d, u, v):
    """2D bilinear interpolation for matrices."""
    u0 = torch.clamp(u.long(), 0, grid_2d.shape[1] - 2)
    u1 = u0 + 1
    v0 = torch.clamp(v.long(), 0, grid_2d.shape[0] - 2)
    v1 = v0 + 1
    w00 = (u1 - u) * (v1 - v)
    w10 = (u - u0) * (v1 - v)
    w01 = (u1 - u) * (v - v0)
    w11 = (u - u0) * (v - v0)
    return (w00 * grid_2d[v0, u0] + w10 * grid_2d[v0, u1] +
            w01 * grid_2d[v1, u0] + w11 * grid_2d[v1, u1])

class FactorizedRadianceField:
    def __init__(self, n_views, I, J, K, P, N0=128):
        self.n = n_views
        self.I, self.J, self.K = I, J, K
        self.P = P
        
        # Geometry factors: n components
        self.v_sigma_X = nn.Parameter(torch.randn(n_views, I))
        self.v_sigma_Y = nn.Parameter(torch.randn(n_views, J))
        self.v_sigma_Z = nn.Parameter(torch.randn(n_views, K))
        self.M_sigma_YZ = nn.Parameter(torch.randn(n_views, J, K))
        self.M_sigma_XZ = nn.Parameter(torch.randn(n_views, I, K))
        self.M_sigma_XY = nn.Parameter(torch.randn(n_views, I, J))
        
        # Appearance factors: n components
        self.v_c_X = nn.Parameter(torch.randn(n_views, I))
        self.v_c_Y = nn.Parameter(torch.randn(n_views, J))
        self.v_c_Z = nn.Parameter(torch.randn(n_views, K))
        self.A_c_YZ = nn.Parameter(torch.randn(n_views, J, K))
        self.A_c_XZ = nn.Parameter(torch.randn(n_views, I, K))
        self.A_c_XY = nn.Parameter(torch.randn(n_views, I, J))
        
        # Global Appearance Dictionary B: P x 3n
        self.B = nn.Parameter(torch.randn(P, 3 * n_views))
        
        # Feature Decoding MLP
        self.mlp = nn.Sequential(nn.Linear(P, 64), nn.ReLU(), nn.Linear(64, 3))
        
        self.lambda_depth = 1.0
        self.omega_reg = 1e-4

    def get_density(self, x, y, z):
        # x, y, z: (batch,)
        vx = interp_1d(self.v_sigma_X, x)
        vy = interp_1d(self.v_sigma_Y, y)
        vz = interp_1d(self.v_sigma_Z, z)
        m_yz = interp_2d(self.M_sigma_YZ, y, z)
        m_xz = interp_2d(self.M_sigma_XZ, x, z)
        m_xy = interp_2d(self.M_sigma_XY, x, y)
        # Sum over r: v_X * M_YZ + v_Y * M_XZ + v_Z * M_XY
        sigma = torch.sum(vx * m_yz + vy * m_xz + vz * m_xy, dim=0)
        return sigma

    def get_color(self, x, y, z, d):
        # d: (batch, 3)
        ax = interp_2d(self.A_c_XY, x, y)
        ay = interp_2d(self.A_c_YZ, y, z)
        az = interp_2d(self.A_c_XZ, x, z)
        # Concatenate features across views: (n, batch) -> (batch, 3n)
        features = torch.cat([ax, ay, az], dim=1).permute(1, 0, 2).reshape(features.shape[1], -1)
        # Multiply by Dictionary B: (batch, 3n) @ (3n, P) -> (batch, P)
        features = torch.matmul(features, self.B)
        colors = self.mlp(features)
        return colors

    def render_ray(self, ray_origins, ray_directions, t_near, t_far, Q=128):
        # Sample points along ray
        t_vals = torch.linspace(t_near, t_far, Q).unsqueeze(0)
        t_vals = t_vals.expand(ray_origins.shape[0], -1)
        points = ray_origins.unsqueeze(1) + t_vals.unsqueeze(2) * ray_directions.unsqueeze(1)
        
        # Map NDC world coordinates to grid coordinates [0, I], [0, J], [0, K]
        x_grid = (points[:, :, 0] + 1) * 0.5 * self.I
        y_grid = (points[:, :, 1] + 1) * 0.5 * self.J
        z_grid = (points[:, :, 2] + 1) * 0.5 * self.K
        
        sigma = self.get_density(x_grid, y_grid, z_grid)
        colors = self.get_color(x_grid, y_grid, z_grid, ray_directions)
        
        # Volume rendering
        deltas = t_vals[:, 1:] - t_vals[:, :-1]
        deltas = torch.cat([deltas, torch.zeros_like(deltas[:, :1])], dim=1)
        alpha = 1.0 - torch.exp(-sigma * deltas)
        T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha[:, :-1]], dim=1), dim=1)
        weights = alpha * T[:, :-1]
        C = torch.sum(weights.unsqueeze(2) * colors[:, :-1], dim=1)
        
        return C

    def loss(self, pred_color, pred_depth, gt_color, gt_depth):
        L_rgb = torch.mean((pred_color - gt_color)**2) + self.omega_reg * torch.mean(torch.abs(self.v_sigma_X))
        L_depth = torch.mean((pred_depth - gt_depth)**2)
        return L_rgb + self.lambda_depth * L_depth
```

## Operating characteristics

**Time and Memory Complexity:**
*   Memory: The number of tensor components is fixed to the number of input views $n$ [S1]. Memory scales with $n \times (I \cdot J + J \cdot K + I \cdot K)$ for geometry and appearance matrices, plus $P \times 3n$ for the dictionary [S1].
*   Time: Rendering involves interpolating factors for each sample point. The density and color are computed by summing contributions over $n$ view-specific components [S1].

**Measured Performance:**
*   **LLFF Dataset (2 views):** PSNR 17.83, SSIM 0.5512, LPIPS 0.3832 [S1].
*   **LLFF Dataset (4 views):** PSNR 20.86, SSIM 0.5967, LPIPS 0.3247 [S1].
*   **DTU Dataset (0% noise):** PSNR 19.34, SSIM 0.7431, LPIPS 0.2576 [S1].
*   **DTU Dataset (10% depth noise):** PSNR 16.63, SSIM 0.4144, LPIPS 0.5561 [S1].

**Strengths and Limitations:**
*   **Strengths:** Robust to inaccurate depth values through point cloud fusion; eliminates floaters via L1 regularization; performs well on sparse views [S1].
*   **Limitations:** Performance degrades with noisy depth maps (e.g., 10% noise significantly reduces PSNR) [S1].

**When to Use:**
*   Sparse view reconstruction where depth maps are available but potentially noisy [S1].
*   Scenes where view-dependent appearance can be abstracted into a global dictionary [S1].

## Background

**Origin:**
The method was introduced in the paper "Depth-Guided Robust and Fast Point Cloud Fusion NeRF for Sparse Input Views" presented at the Thirty-Eighth AAAI Conference on Artificial Intelligence (AAAI-24) [S1].

**History and Development:**
It builds upon TensoRF but modifies the decomposition to fix the number of components to the number of input views, enabling explicit point cloud fusion [S1]. It uses NDC normalization similar to DSNeRF [S1].

**Usage:**
Implemented in PyTorch, optimized on NVIDIA RTX 4090 GPU with a batch size of 4096 pixel rays [S1].

## Sources

[S1] Depth-Guided Robust and Fast Point Cloud Fusion NeRF for Sparse Input Views, https://doi.org/10.1609/aaai.v38i3.27968, fetched 2026-10-29
