# View-Dependent Gaussian Splatting

Also called: VDGS

## Overview
View-Dependent Gaussian Splatting (VDGS) replaces the spherical harmonic coefficients of standard 3D Gaussian Splatting with a NeRF-like neural network to predict view-dependent color and opacity [S1][S2, unofficial]. It addresses the limitation of static SH representations in capturing complex, high-frequency view-dependent effects [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussian primitives $\{i\}$, each defined by position $\mathbf{t}_i$, rotation $\mathbf{R}_i$, scale $\mathbf{s}_i$, base opacity $\alpha_i$, and appearance attributes $\mathbf{a}_i$ [G]. Camera intrinsics and extrinsics.
*   **Output:** Pixel color $C(p)$ computed via front-to-back alpha blending [G].

**Data Structures:**
*   **Gaussian Primitive $i$:**
    *   $\mathbf{t}_i \in \mathbb{R}^3$: Position.
    *   $\mathbf{R}_i \in \mathbb{R}^{3 \times 3}$: Rotation matrix.
    *   $\mathbf{s}_i \in \mathbb{R}^3$: Scale vector.
    *   $\alpha_i \in [0, 1]$: Base opacity.
    *   $\mathbf{a}_i$: Appearance attributes passed to the network [G].
*   **NeRF-like Network:** Function $f_{\mathbf{a}_i}(\mathbf{v})$ that predicts view-dependent color $\mathbf{c}_i$ and modulated opacity $\alpha'_i$ [S1][S2, unofficial].

**Steps:**
1.  **Projection:** Project each 3D Gaussian $i$ to 2D screen space. Compute the 2D mean $\mathbf{\mu}'_i$ and covariance $\mathbf{\Sigma}'_i$ using the Jacobian of the projection transformation [G].
2.  **Sorting:** Sort Gaussians front-to-back based on depth along the camera ray [G].
3.  **View-Dependent Attribute Prediction:** For each Gaussian $i$ and covered pixel $p$:
    *   Compute viewing direction $\mathbf{v}$ from the camera center to $\mathbf{t}_i$ [G].
    *   Evaluate $f_{\mathbf{a}_i}(\mathbf{v})$ to predict $\mathbf{c}_i$ and $\alpha'_i$ [S1][S2, unofficial].
4.  **Alpha Computation:** Compute 2D Gaussian alpha: $\alpha_{2d} = \exp(-0.5 (\mathbf{x}_p - \mathbf{\mu}'_i)^\top (\mathbf{\Sigma}'_i)^{-1} (\mathbf{x}_p - \mathbf{\mu}'_i))$ [G].
5.  **Blending:** Accumulate color using front-to-back alpha blending:
    $$
    C(p) = \sum_{i \in \text{sorted}} \mathbf{c}_i \alpha_{2d} \alpha'_i \prod_{j=1}^{i-1} (1 - \alpha_{2d,j} \alpha'_j)
    $$
    where $\mathbf{c}_i$ and $\alpha'_i$ are the network-predicted color and opacity for Gaussian $i$ [G].

**Parameters:**
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** Matrix inversion for covariance transformation requires clamping to avoid singularities [G].
*   **Trade-offs:** The method involves a trade-off between storage bandwidth and computational cost during decoding [S1][S2, unofficial].
*   **Boundaries:** Gaussians intersecting image borders require clamping to prevent out-of-bounds memory access [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def render_vdgs(gaussians, camera, width, height):
    color_buf = np.zeros((height, width, 3))
    alpha_buf = np.zeros((height, width))

    projected = []
    for g in gaussians:
        # 3D covariance from rotation and scale
        S = np.diag(g.s)
        R = g.R
        Sigma_3d = R @ S @ S.T @ R.T

        # Project mean to camera space
        t_cam = camera.view_matrix @ np.append(g.t, 1.0)
        t_cam = t_cam[:3] / t_cam[3]

        # Project to screen space
        t_screen = camera.projection_matrix @ np.append(t_cam, 1.0)
        t_screen = t_screen[:3] / t_screen[3]
        mean_2d = t_screen[:2]

        # Jacobian of projection for covariance transformation
        f_x = camera.fx / t_cam[2]
        f_y = camera.fy / t_cam[2]
        J = np.array([
            [f_x, 0, -t_screen[0] / t_cam[2]],
            [0, f_y, -t_screen[1] / t_cam[2]]
        ])
        cov_2d = J @ Sigma_3d[:3, :3] @ J.T

        projected.append({
            'g': g, 'mean_2d': mean_2d, 'cov_2d': cov_2d,
            'depth': t_cam[2]
        })

    projected.sort(key=lambda x: x['depth'])

    for proj in projected:
        g = proj['g']
        mu = proj['mean_2d']
        cov = proj['cov_2d']
        det = cov[0, 0] * cov[1, 1] - cov[0, 1] * cov[1, 0]
        scale = math.sqrt(max(1e-4, det))

        x_min, y_min = int(math.floor(mu[0] - 3 * scale)), int(math.floor(mu[1] - 3 * scale))
        x_max, y_max = int(math.ceil(mu[0] + 3 * scale)), int(math.ceil(mu[1] + 3 * scale))
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(width - 1, x_max), min(height - 1, y_max)

        inv_cov = np.linalg.inv(cov)
        v = g.t - camera.center
        v = v / np.linalg.norm(v)
        color, mod_alpha = g.network(v)

        for y in range(y_min, y_max + 1):
            for x in range(x_min, x_max + 1):
                dx, dy = x - mu[0], y - mu[1]
                dist_sq = np.dot([dx, dy], inv_cov @ [dx, dy])
                alpha_2d = math.exp(-0.5 * dist_sq)
                eff_alpha = alpha_2d * mod_alpha * g.alpha

                transmittance = 1.0 - alpha_buf[y, x]
                color_buf[y, x] += color * eff_alpha * transmittance
                alpha_buf[y, x] += eff_alpha * transmittance

    return color_buf
```

## Subtopics

### Textured Gaussians
Uses 2D textures mapped via UV coordinates for appearance, offering high fidelity for textured surfaces but requiring UV parameterization [G].

### View-Dependent Appearance Representations
A broader category including VDGS, focusing on methods that model appearance as a function of viewing direction, often using neural networks or higher-order SH [G].

## Operating characteristics
*   **Measured Performance:** On the MipNeRF 360 dataset, VDGS achieves PSNR 27.66, SSIM 0.809, and LPIPS 0.223 [S2, unofficial].
*   **Trade-offs:** Storage bandwidth vs computational cost during decoding [S1][S2, unofficial].

## Background
VDGS was proposed to improve the capability of rendering view-dependent effects in 3D Gaussian Splatting by replacing spherical harmonic coefficients with a NeRF-like neural network [S1][S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
