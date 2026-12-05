# Fisheye-GS

Also called: Differentiable Equidistant Projection for 3DGS, Fisheye 3D Gaussian Splatting, Fisheye-GS Equidistant Projection

## Overview
Fisheye-GS is a method that integrates fisheye camera data into 3D Gaussian Splatting (3DGS) by replacing the standard perspective projection with an equidistant projection model and optimizing the rendering pipeline to handle extreme curvature and wide fields of view [S1, unofficial]. It sets itself apart from standard 3DGS by deriving specific Jacobians for the equidistant projection to maintain image quality across wide angles, and by reducing computational redundancy in tile-based splatting to achieve real-time performance [S1, unofficial].

## How it works
Fisheye-GS extends the standard 3DGS pipeline by modifying the projection function $\phi$ and its Jacobian $\mathbf{J}$ to support fisheye lenses, while optimizing the CUDA kernel for tile traversal [S1, unofficial].

**Inputs and Outputs:**
*   **Inputs:** A set of 3D Gaussians $\mathcal{S}$ defined by means $\boldsymbol{\mu}$, covariances $\boldsymbol{\Sigma}$, opacities $\alpha$, and colors $\mathbf{c}$; camera parameters including focal length $f$, principal point $(c_x, c_y)$, and pixel focal lengths $f_x, f_y$; and the viewing matrix $\mathbf{W}$ and translation $\mathbf{b}$ [S1, unofficial].
*   **Outputs:** A rendered 2D image $\mathbf{C}$ [S1, unofficial].

**Data Structures:**
The method uses the standard 3DGS data structures for Gaussians [S1, unofficial]:
*   $\boldsymbol{\mu} \in \mathbb{R}^3$: Mean position.
*   $\boldsymbol{\Sigma} \in \mathbb{R}^{3\times3}$: Covariance matrix, parameterized as $\boldsymbol{\Sigma} = \mathbf{R}\mathbf{S}\mathbf{S}^T\mathbf{R}^T$, where $\mathbf{R} \in SO(3)$ is the rotation matrix (from quaternions) and $\mathbf{S} = \text{diag}(s_1, s_2, s_3)$ is the scaling matrix [S1, unofficial].
*   $\mathbf{c}$: Color.
*   $\alpha$: Opacity.

**Projection Model:**
Standard 3DGS uses perspective projection [G]. Fisheye-GS uses the **equidistant projection model** [S1, unofficial]. For a point $\mathbf{p}_c = (x_c, y_c, z_c)^T$ in camera coordinates:
1.  Calculate the distance to the z-axis:
    $$ l_z = \sqrt{x_c^2 + y_c^2} $$
2.  Calculate the angle of incidence $\theta$:
    $$ \theta = \arctan\left(\frac{l_z}{z_c}\right) $$
3.  Calculate the pixel coordinates $(x_p, y_p)$:
    $$ x_p = c_x + \frac{f_x \theta x_c}{l_z} $$
    $$ y_p = c_y + \frac{f_y \theta y_c}{l_z} $$
    where $f$ is the focal length (used in $r_d = f\theta$), and $f_x, f_y$ are pixel focal lengths [S1, unofficial].

**Jacobian Derivation:**
The 2D covariance $\boldsymbol{\Sigma}'$ is computed using the Jacobian $\mathbf{J}$ of the projection function $\phi$ with respect to the camera-space coordinates:
$$ \boldsymbol{\Sigma}' = \mathbf{J} \mathbf{W} \boldsymbol{\Sigma} \mathbf{W}^T \mathbf{J}^T $$
The Jacobian $\mathbf{J} \in \mathbb{R}^{2\times3}$ is the derivative of the equidistant projection equations with respect to $(x_c, y_c, z_c)$ [S1, unofficial]. This allows for differentiable training [G].

**Rendering Pipeline:**
1.  **View Transformation:** Transform $\boldsymbol{\mu}$ and $\boldsymbol{\Sigma}$ to camera space: $\boldsymbol{\mu}_c = \mathbf{W}\boldsymbol{\mu} + \mathbf{b}$ [S1, unofficial].
2.  **Projection:** Apply $\phi$ to $\boldsymbol{\mu}_c$ to get $\boldsymbol{\mu}_p$ [S1, unofficial]. Compute $\boldsymbol{\Sigma}'$ using the derived Jacobian [S1, unofficial].
3.  **Tile-Based Rasterization:**
    *   Divide the image plane into $16 \times 16$ tiles [S1, unofficial].
    *   For each Gaussian, compute its axis-aligned bounding box (AABB) in screen space [S1, unofficial].
    *   Traverse tiles intersecting the AABB [S1, unofficial].
    *   Sort Gaussians by depth within each tile [S1, unofficial].
    *   Perform alpha blending for each pixel in the tile:
        $$ \mathbf{C} = \sum_{i=1}^n \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
        where $\alpha_i$ is the opacity of the $i$-th Gaussian evaluated at the pixel [S1, unofficial].

**Optimization:**
The method eliminates computational redundancies in the CUDA kernel, specifically reducing the number of overlapped tiles processed, which is critical for the extreme curvature of fisheye lenses [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def equidistant_projection(xc, yc, zc, cx, cy, fx, fy):
    """Projects a 3D point in camera space to 2D pixel coordinates using equidistant projection."""
    lz = math.sqrt(xc**2 + yc**2)
    if lz == 0:
        return cx, cy
    theta = math.atan(lz / zc)
    xp = cx + (fx * theta * xc) / lz
    yp = cy + (fy * theta * yc) / lz
    return xp, yp

def compute_jacobian_equidistant(xc, yc, zc, fx, fy):
    """Computes the 2x3 Jacobian matrix J of the equidistant projection with respect to (xc, yc, zc)."""
    lz = math.sqrt(xc**2 + yc**2)
    if lz == 0:
        return np.zeros((2, 3))
    theta = math.atan(lz / zc)
    denom = lz**2 + zc**2
    d_theta_d_lz = zc / denom
    d_theta_d_zc = -lz / denom
    d_lz_dxc = xc / lz
    d_lz_dyc = yc / lz

    # A = theta / lz
    A = theta / lz
    # dA/dxc = (d_theta/dxc * lz - theta * d_lz/dxc) / lz^2
    d_theta_dxc = d_theta_d_lz * d_lz_dxc
    d_theta_dyc = d_theta_d_lz * d_lz_dyc
    dA_dxc = (d_theta_dxc * lz - theta * d_lz_dxc) / (lz**2)
    dA_dyc = (d_theta_dyc * lz - theta * d_lz_dyc) / (lz**2)
    dA_dzc = (d_theta_d_zc * lz) / (lz**2)

    # x_p = cx + fx * A * xc
    # y_p = cy + fy * A * yc
    dxp_dxc = fx * (A + xc * dA_dxc)
    dxp_dyc = fx * (xc * dA_dyc)
    dxp_dzc = fx * (xc * dA_dzc)

    dyp_dxc = fy * (yc * dA_dxc)
    dyp_dyc = fy * (A + yc * dA_dyc)
    dyp_dzc = fy * (yc * dA_dzc)

    return np.array([[dxp_dxc, dxp_dyc, dxp_dzc],
                     [dyp_dxc, dyp_dyc, dyp_dzc]])

def compute_ellipse_aabb(mu_p, sigma_prime):
    """Computes the axis-aligned bounding box for a 2D Gaussian ellipse."""
    eigenvalues, eigenvectors = np.linalg.eigh(sigma_prime)
    half_widths = 3.0 * np.sqrt(eigenvalues)
    hw = np.abs(eigenvectors) @ half_widths
    return mu_p - hw, mu_p + hw

def render_fisheye_gaussians(gaussians, camera_params, view_matrix, translation, image_width, image_height):
    """Renders a scene of 3D Gaussians using the Fisheye-GS pipeline."""
    TILE_SIZE = 16
    num_tiles_x = math.ceil(image_width / TILE_SIZE)
    num_tiles_y = math.ceil(image_height / TILE_SIZE)
    tiles = {}

    # 1. Project Gaussians and assign to tiles
    for g in gaussians:
        mu_world = g['mu']
        mu_c = view_matrix @ mu_world + translation
        xc, yc, zc = mu_c

        cx, cy = camera_params['principal_point']
        fx, fy = camera_params['pixel_focal_lengths']

        xp, yp = equidistant_projection(xc, yc, zc, cx, cy, fx, fy)
        mu_p = np.array([xp, yp])

        # Back-face culling
        if zc <= 0.0:
            continue

        sigma = g['covariance']
        W = view_matrix
        J = compute_jacobian_equidistant(xc, yc, zc, fx, fy)
        sigma_prime = J @ W @ sigma @ W.T @ J.T

        x_min, y_min, x_max, y_max = compute_ellipse_aabb(mu_p, sigma_prime)
        tile_x_min = max(0, int(math.floor(x_min / TILE_SIZE)))
        tile_y_min = max(0, int(math.floor(y_min / TILE_SIZE)))
        tile_x_max = min(num_tiles_x - 1, int(math.ceil(x_max / TILE_SIZE)))
        tile_y_max = min(num_tiles_y - 1, int(math.ceil(y_max / TILE_SIZE)))

        for ty in range(tile_y_min, tile_y_max + 1):
            for tx in range(tile_x_min, tile_x_max + 1):
                tile_id = ty * num_tiles_x + tx
                if tile_id not in tiles:
                    tiles[tile_id] = []
                tiles[tile_id].append({
                    'mu_p': mu_p,
                    'sigma_prime': sigma_prime,
                    'opacity': g['opacity'],
                    'color': g['color'],
                    'depth': zc
                })

    # 2. Sort and Rasterize
    image = np.zeros((image_height, image_width, 3))
    for tile_id, tile_gaussians in tiles.items():
        tile_gaussians.sort(key=lambda g: g['depth'])
        ty, tx = divmod(tile_id, num_tiles_x)
        y_start, y_end = ty * TILE_SIZE, min((ty + 1) * TILE_SIZE, image_height)
        x_start, x_end = tx * TILE_SIZE, min((tx + 1) * TILE_SIZE, image_width)

        for y in range(y_start, y_end):
            for x in range(x_start, x_end):
                accumulated_alpha = 0.0
                color = np.zeros(3)
                for g in tile_gaussians:
                    dx, dy = x - g['mu_p'][0], y - g['mu_p'][1]
                    alpha = g['opacity'] * math.exp(-0.5 * np.dot([dx, dy], np.linalg.solve(g['sigma_prime'], [dx, dy])))
                    alpha = np.clip(alpha, 0.0, 1.0)
                    color += g['color'] * alpha * (1.0 - accumulated_alpha)
                    accumulated_alpha += alpha * (1.0 - accumulated_alpha)
                    if accumulated_alpha >= 1.0:
                        break
                image[y, x] = color
    return image
```

## Operating characteristics
*   **Performance:** Achieves a maximum rendering efficiency of 570 FPS at a resolution of 1752 × 1168 [S1, unofficial].
*   **Complexity:** The method reduces computational redundancy compared to standard 3DGS by optimizing the number of overlapped tiles, which is particularly beneficial for the extreme curvature and wide field of view of fisheye lenses [S1, unofficial].
*   **Strengths:** Maintains image quality and precision across extreme curvature; produces distortion-free imagery; suitable for real-time applications [S1, unofficial].

## Background
Fisheye-GS was introduced to address the inefficiencies of tile-based splatting when applied to fisheye cameras, which have wide fields of view (180° or greater) and significant radial distortion [S1, unofficial]. It is the first work to seamlessly integrate fisheye camera data into 3D Gaussian Splatting, enabling applications in virtual reality, gaming, security, and panoramic environments [S1, unofficial].

## Sources
[S1] Fisheye-GS: Efficient Gaussian Splatting for Fisheye Camera, https://zenodo.org/records/11283489, fetched 2026-10-26 (unofficial)
