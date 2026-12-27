# Optimal Gaussian Splatting

Also called: Optimal Projection, Unit Sphere Based Rasterizer

## Overview
Optimal Gaussian Splatting is a rendering method that reduces projection error by radially projecting each 3D Gaussian onto a unique tangent plane perpendicular to the line connecting the Gaussian mean to the camera center, rather than projecting all Gaussians onto a single plane $z=1$ [S1]. It builds on [Projection Geometry and Coordinate Systems](9313-projection-geometry-and-coordinate-systems.md) by replacing the standard affine approximation with a radial projection onto the unit sphere, ensuring the projection of the Gaussian mean coincides with the geometric projection from the camera center [S1].

## How it works
**Inputs:**
*   3D Gaussian parameters in world space: mean $\boldsymbol{\mu}_{3D}$ and covariance $\boldsymbol{\Sigma}_{3D}$ [G].
*   Camera extrinsics: View matrix $\mathbf{V}$ with rotation block $\mathbf{W}$ and translation $\mathbf{t}$ [G].
*   Camera intrinsics: Principal point $(c_x, c_y)$ and focal lengths $(f_x, f_y)$ [S1].
*   Image resolution: Width $W$, Height $H$ [G].

**Outputs:**
*   Color image $\mathbf{C} \in \mathbb{R}^{H \times W \times 3}$ and Alpha image $\mathbf{A} \in \mathbb{R}^{H \times W}$ [G].

**Data Structures:**
*   Gaussian attributes: $\boldsymbol{\mu}_{3D}$ (vec3), $\boldsymbol{\Sigma}_{3D}$ (symmetric 3x3 matrix or 6-vector), opacity $\alpha$, spherical harmonics coefficients (or base color) [G].
*   Rasterization buffer: Accumulators for color and alpha per pixel [G].

**Steps:**

1.  **Transform to Camera Space:**
    Compute the mean and covariance in camera space using the parent method's steps 1-2 [S1, Parent]:
    $$ \boldsymbol{\mu}' = \mathbf{W} \boldsymbol{\mu}_{3D} + \mathbf{t} $$
    $$ \boldsymbol{\Sigma}' = \mathbf{W} \boldsymbol{\Sigma}_{3D} \mathbf{W}^\top $$
    Let $\boldsymbol{\mu}' = [\mu_x, \mu_y, \mu_z]^\top$ [G].

2.  **Compute Optimal Projection Point:**
    Project the camera-space mean onto the unit sphere to find the normal vector $\mathbf{x}_p$ of the tangent plane [S1]:
    $$ \mathbf{x}_p = \boldsymbol{\mu}' \left( \boldsymbol{\mu}'^\top \boldsymbol{\mu}' \right)^{-1/2} = \frac{\boldsymbol{\mu}'}{\|\boldsymbol{\mu}'\|} $$
    The tangent plane equation is $\mathbf{x}_p^\top (\mathbf{x}' - \mathbf{x}_p) = 0$ [S1].

3.  **Compute Optimal Jacobian:**
    Calculate the Jacobian $\mathbf{J}_p$ of the optimal projection function $\varphi_p$ at $\boldsymbol{\mu}'$ [S1]:
    $$ \mathbf{J}_p = \frac{\partial \varphi_p}{\partial \mathbf{x}'} \bigg|_{\boldsymbol{\mu}'} = \mathbb{I} \left( \mathbf{x}_p^\top \boldsymbol{\mu}' \right)^{-1} - \boldsymbol{\mu}' \left( \mathbf{x}_p^\top \boldsymbol{\mu}' \right)^{-1} \mathbf{x}_p^\top $$
    Since $\mathbf{x}_p = \boldsymbol{\mu}' / \|\boldsymbol{\mu}'\|$, we have $\mathbf{x}_p^\top \boldsymbol{\mu}' = \|\boldsymbol{\mu}'\|$ [G]. Thus:
    $$ \mathbf{J}_p = \frac{1}{\|\boldsymbol{\mu}'\|} \left( \mathbb{I} - \mathbf{x}_p \mathbf{x}_p^\top \right) $$
    Explicitly, for $\boldsymbol{\mu}' = [\mu_x, \mu_y, \mu_z]^\top$ and $N = \mu_x^2 + \mu_y^2 + \mu_z^2$:
    $$ \mathbf{J}_p = \frac{1}{N^{3/2}} \begin{bmatrix} \mu_y^2 + \mu_z^2 & \mu_x \mu_y & \mu_x \mu_z \\ \mu_x \mu_y & \mu_x^2 + \mu_z^2 & \mu_y \mu_z \\ \mu_x \mu_z & \mu_y \mu_z & \mu_x^2 + \mu_y^2 \end{bmatrix} $$
    [S1].

4.  **Compute 2D Covariance and Stabilization:**
    Compute the 3x3 projected covariance $\boldsymbol{\Sigma}_{3D\_proj} = \mathbf{J}_p \boldsymbol{\Sigma}' \mathbf{J}_p^\top$ [S1].
    Unlike the standard Jacobian $\mathbf{J}$, $\mathbf{J}_p$ has rank 2, and $\boldsymbol{\Sigma}_{3D\_proj}$ has non-zero third row/column [S1]. To extract the 2D covariance, an invertible matrix $\mathbf{Q}$ is required [S1]. The source defines $\mathbf{Q}$ as a product of vectors to handle the rank deficiency [S1]. In practice, the 2D covariance $\boldsymbol{\Sigma}_{2D}$ is obtained by taking the top-left 2x2 block of $\boldsymbol{\Sigma}_{3D\_proj}$ [G]. Add stabilization epsilon $\epsilon_{2d}$ to the diagonal of $\boldsymbol{\Sigma}_{2D}$ [G]. Compute the inverse 2D covariance (conic matrix) $\boldsymbol{\Sigma}_{2D}^{-1}$ [Parent].

5.  **Rasterization on Unit Sphere:**
    For each pixel $(u, v)$, compute the ray direction in camera space:
    $$ \mathbf{d} = \left[ \frac{u - c_x}{f_x}, \frac{v - c_y}{f_y}, 1 \right]^\top $$
    Project this direction onto the tangent plane using $\varphi_p$:
    $$ \mathbf{x}_{2D} = \varphi_p(\mathbf{d}) = \mathbf{d} \left( \mathbf{x}_p^\top \mathbf{d} \right)^{-1} $$
    Compute the 2D Gaussian value at $\mathbf{x}_{2D}$:
    $$ G_{2D}(\mathbf{x}_{2D}) = \exp \left\{ -\frac{1}{2} (\mathbf{x}_{2D} - \varphi_p(\boldsymbol{\mu}'))^\top (\boldsymbol{\Sigma}_{2D})^{-1} (\mathbf{x}_{2D} - \varphi_p(\boldsymbol{\mu}')) \right\} $$
    Alpha blend the color and opacity of the Gaussian into the pixel buffer [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def optimal_gaussian_splatting(gaussians, camera_intrinsics, camera_extrinsics, image_width, image_height):
    mu_3d = gaussians['mu_3d']  # (N, 3)
    Sigma_3d = gaussians['Sigma_3d']  # (N, 3, 3)
    opacity = gaussians['opacity']  # (N,)
    color = gaussians['color']  # (N, 3)
    
    W = camera_extrinsics['W']  # (3, 3)
    t = camera_extrinsics['t']  # (3,)
    cx, cy = camera_intrinsics['cx'], camera_intrinsics['cy']
    fx, fy = camera_intrinsics['fx'], camera_intrinsics['fy']
    
    # 1. Transform to Camera Space
    mu_cam = (mu_3d @ W.T) + t  # (N, 3)
    Sigma_cam = torch.einsum('ij,njk,lk->nil', W, Sigma_3d, W)  # (N, 3, 3)
    
    # 2. Compute Optimal Projection Point x_p
    norms = torch.norm(mu_cam, dim=1, keepdim=True)
    norms = torch.clamp(norms, min=1e-6)
    x_p = mu_cam / norms  # (N, 3)
    
    # 3. Compute Jacobian J_p
    mu_x, mu_y, mu_z = mu_cam[:, 0], mu_cam[:, 1], mu_cam[:, 2]
    N = mu_x**2 + mu_y**2 + mu_z**2
    N_32 = N**1.5
    J_p = torch.zeros_like(Sigma_cam)
    J_p[:, 0, 0] = (mu_y**2 + mu_z**2) / N_32
    J_p[:, 0, 1] = (mu_x * mu_y) / N_32
    J_p[:, 0, 2] = (mu_x * mu_z) / N_32
    J_p[:, 1, 0] = (mu_x * mu_y) / N_32
    J_p[:, 1, 1] = (mu_x**2 + mu_z**2) / N_32
    J_p[:, 1, 2] = (mu_y * mu_z) / N_32
    J_p[:, 2, 0] = (mu_x * mu_z) / N_32
    J_p[:, 2, 1] = (mu_y * mu_z) / N_32
    J_p[:, 2, 2] = (mu_x**2 + mu_y**2) / N_32
    
    # 4. Compute 2D Covariance
    Sigma_3D_proj = torch.einsum('nij,njk,nkl->nil', J_p, Sigma_cam, J_p)
    Sigma_2D = Sigma_3D_proj[:, :2, :2]  # (N, 2, 2)
    eps = 0.3
    Sigma_2D[:, 0, 0] += eps
    Sigma_2D[:, 1, 1] += eps
    det = Sigma_2D[:, 0, 0] * Sigma_2D[:, 1, 1] - Sigma_2D[:, 0, 1]**2
    Sigma_2D_inv = torch.zeros_like(Sigma_2D)
    Sigma_2D_inv[:, 0, 0] = Sigma_2D[:, 1, 1] / det
    Sigma_2D_inv[:, 1, 1] = Sigma_2D[:, 0, 0] / det
    Sigma_2D_inv[:, 0, 1] = -Sigma_2D[:, 0, 1] / det
    Sigma_2D_inv[:, 1, 0] = Sigma_2D_inv[:, 0, 1]
    
    # 5. Rasterization
    # Sort Gaussians by depth (z_c) for correct blending
    depths = mu_cam[:, 2]
    sort_idx = torch.argsort(depths)
    mu_cam = mu_cam[sort_idx]
    Sigma_2D_inv = Sigma_2D_inv[sort_idx]
    opacity = opacity[sort_idx]
    color = color[sort_idx]
    
    color_buffer = torch.zeros((image_height, image_width, 3))
    alpha_buffer = torch.zeros((image_height, image_width))
    
    for i in range(len(mu_cam)):
        mu_i = mu_cam[i]
        sigma_inv_i = Sigma_2D_inv[i]
        alpha_i = opacity[i]
        color_i = color[i]
        
        # Bounding box calculation
        # Compute eigenvalues/vectors of Sigma_2D to get radius
        eig_vals, _ = torch.linalg.eigh(Sigma_2D[i])
        radius = torch.sqrt(torch.max(eig_vals) * 3.0)
        radius = max(1.0, int(torch.ceil(radius)))
        
        # Project mean to tangent plane coordinates (x_p is the 3D point on sphere)
        # The 2D coordinates on the tangent plane are effectively x_p itself in the local basis
        # For rasterization, we compute x_2D for each pixel in the bbox
        x_min = max(0, int(torch.floor(mu_i[0] - radius)))
        x_max = min(image_width - 1, int(torch.ceil(mu_i[0] + radius)))
        y_min = max(0, int(torch.floor(mu_i[1] - radius)))
        y_max = min(image_height - 1, int(torch.ceil(mu_i[1] + radius)))
        
        # Precompute phi_p(mu') which equals x_p
        mu_2D_proj = x_p[i]
        
        for y in range(y_min, y_max + 1):
            for x in range(x_min, x_max + 1):
                # Ray direction
                d = torch.tensor([(x - cx) / fx, (y - cy) / fy, 1.0])
                # Project to tangent plane
                x_2D = d / (torch.dot(mu_2D_proj, d))
                
                # Distance squared
                diff = x_2D - mu_2D_proj
                dist_sq = torch.dot(torch.mv(sigma_inv_i, diff), diff)
                
                # Gaussian value
                G = torch.exp(-0.5 * dist_sq)
                
                # Alpha blending
                alpha_blend = alpha_i * G
                color_buffer[y, x] = color_buffer[y, x] * (1.0 - alpha_blend) + color_i * alpha_blend
                alpha_buffer[y, x] = alpha_buffer[y, x] * (1.0 - alpha_blend) + alpha_blend
                
    return color_buffer, alpha_buffer
```

## Operating characteristics
*   **Time Complexity**: Similar to standard 3D-GS, $O(N \cdot K)$ where $N$ is the number of Gaussians and $K$ is the average number of pixels covered per Gaussian [S1]. The additional computation for $\mathbf{J}_p$ and $\mathbf{Q}$ is constant per Gaussian [S1].
*   **Memory Complexity**: $O(N)$ for Gaussian attributes [S1]. No significant additional memory overhead compared to standard 3D-GS [S1].
*   **Performance**: The source [S1] states it is implemented with custom CUDA kernels and uses default 3D-GS parameters [S1]. It achieves higher quality with smaller projection errors but does not specify a speed difference [S1].
*   **Strengths**: Reduces projection error, especially for Gaussians far from the principal axis or at large angles [S1].
*   **Limitations**: More complex Jacobian and covariance handling (rank deficiency, matrix $\mathbf{Q}$) [S1]. Potential numerical instability if $\mathbf{Q}$ is not implemented correctly due to source ambiguities [S1].
*   **When to use**: When high geometric fidelity is required and the standard $z=1$ projection introduces visible artifacts [S1].
*   **When not to use**: When computational resources are extremely limited and the standard method is sufficient [G].

## Background
Optimal Gaussian Splatting was introduced in the paper "On the Error Analysis of 3D Gaussian Splatting and an Optimal Projection Strategy" [S1]. It addresses the error in the standard 3D-GS projection by analyzing the error function and proposing a radial projection onto the unit sphere [S1]. It is implemented based on the PyTorch framework in 3D-GS [17] with custom CUDA kernels [S1].

## Sources
[S1] On the Error Analysis of 3D Gaussian Splatting and an Optimal Projection Strategy, https://doi.org/10.1007/978-3-031-72643-9_15, fetched 2026-10-29
