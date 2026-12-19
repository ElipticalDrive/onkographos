# Inner 3D Gaussian Splatting

Also called: Inner Gaussian Splatting, InnerGS

## Overview
Inner 3D Gaussian Splatting (InnerGS) is a framework for direct volumetric inference that models continuous volumetric density using 3D Gaussians to reconstruct internal structures from sparse, pose-free sliced data [S1, unofficial]. It solves the problem that standard 3D Gaussian Splatting (3DGS) relies on camera parameters (view/projection matrices) which are absent in sliced data, and that learned Gaussians concentrate on the object's surface, leaving the interior volume empty [S1, unofficial]. It sets itself apart from siblings like [GS-IR](14852-gs-ir.md) by eliminating the need for camera poses and using a slice-based rendering pipeline centered on Conditional Splatting, which dynamically adapts the sampling of Gaussians for each 2D slice [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Sparse, pose-free sliced data (e.g., medical CT/MRI slices or cross-sections) [S1, unofficial]. Each slice provides 2D image data at a specific depth $t$ [S1, unofficial].
*   **Output:** A 3D Gaussian representation (means $\mu$, covariances $\Sigma$, opacities $\alpha$, colors $c$) and the rendered volumetric density/color for any depth slice $t$ [S1, unofficial].

**Data Structures:**
The method uses the standard 3D Gaussian representation defined in [3D Gaussian Splatting Implementation Details](9128-3d-gaussian-splatting-implementation-details.md) [S1, unofficial]. Each primitive $i$ is defined by:
*   Mean position $\mu_i \in \mathbb{R}^3$ [S1, unofficial]
*   Covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$ [S1, unofficial]
*   Opacity $\alpha_i$ [S1, unofficial]
*   Color $c_i$ (modeled via Spherical Harmonics coefficients) [S1, unofficial]

**Formulas:**
The screen-space contribution of the $i$-th splat at pixel $(u, v)$ on a slice at depth $t$ is computed as density $p_i(u, v, t)$ multiplied by opacity $\alpha_i$ and color $c_i$ [S1, unofficial]. The final color is accumulated front-to-back [S1, unofficial]:

$$ I(u, v, t) = \sum_{i=1}^{N} p_i(u, v, t)\alpha_i c_i \prod_{j=1}^{i-1} (1 - p_j(u, v, t)\alpha_j) $$

where $N$ is the total number of Gaussians, and $(u, v)$ are pixel coordinates with $u \in [0, W - 1]$ and $v \in [0, H - 1]$ for an image of width $W$ and height $H$ [S1, unofficial].

The 3D Gaussian density is defined by an unnormalized Gaussian function [S1, unofficial]:

$$ p(x) = e^{-\frac{1}{2} (x-\mu)^\top \Sigma^{-1} (x-\mu)} $$

The covariance matrix $\Sigma$ is decomposed into a scaling component $S$ (diagonal matrix with scale factors $s_x, s_y, s_z$) and a rotation component $R$ (derived from unit quaternion $q$) [S1, unofficial]:

$$ \Sigma = R S S^\top R^\top $$

**Steps:**
1.  **Conditional 2D Gaussian Splatting:** For each depth slice $t$, compute conditional 2D Gaussian splats to determine the 2D Gaussian center and influence radii in the image plane [S1, unofficial]. This step adapts the bounding box per slice based on conditional Gaussians, unlike 3D Ellipsoid Projection which computes a cube and projects identical bounding boxes across slices [S1, unofficial].
2.  **Marginal 1D Gaussian Combination:** Combine the conditional 2D Gaussians with a marginal 1D Gaussian along the depth axis to formulate the complete 3D Gaussian Splatting (3DGS) density [S1, unofficial]. This allows the representation to capture continuous volumetric information between sparse slices [S1, unofficial].
3.  **Tile-based Rasterization:** Perform tile-based rasterization using the formulated 3DGS density to reconstruct smooth and detailed internal structures [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple, Dict

def render_inner_gs(slices: List[List[List[float]]], gaussians: List[Dict], width: int, height: int) -> List[List[List[float]]]:
    """
    Render internal structures from sparse slices using InnerGS.
    Args:
        slices: List of 2D image arrays (height x width x 3), one per depth slice.
        gaussians: List of 3D Gaussian primitives. Each dict contains:
                   mu: Tuple[float, float, float] mean position
                   S: Tuple[float, float, float] scale factors
                   q: Tuple[float, float, float, float] unit quaternion
                   alpha: float opacity
                   sh_coeffs: List[float] spherical harmonics coefficients
        width: int image width W
        height: int image height H
    Returns:
        rendered_volumes: List of 2D image arrays (height x width x 3), one per depth slice.
    """
    rendered_volumes = []

    for t, _ in enumerate(slices):
        color_buffer = [[0.0, 0.0, 0.0] for _ in range(height)]
        alpha_buffer = [[0.0] * width for _ in range(height)]

        # Step 1 & 2: Formulate 3DGS density for this slice
        # Compute conditional 2D splats and combine with marginal 1D Gaussian along depth.
        # [G] Specific factorization formula for combining conditional 2D and marginal 1D Gaussians is not provided in the sources.
        # Standard approach: evaluate 3D Gaussian at slice t, or factorize covariance.
        splats_for_slice = []
        for g in gaussians:
            mu_2d, cov_2d = project_gaussian_to_slice(g, t)
            radius = compute_radius(cov_2d)
            if overlaps_image(mu_2d, radius, width, height):
                splats_for_slice.append({
                    'mu_2d': mu_2d,
                    'cov_2d': cov_2d,
                    'alpha': g['alpha'],
                    'sh_coeffs': g['sh_coeffs'],
                    'z_center': g['mu'][2]
                })

        # Sort splats by depth (front-to-back) for this slice
        splats_for_slice.sort(key=lambda s: s['z_center'])

        # Step 3: Tile-based rasterization
        for v in range(height):
            for u in range(width):
                accumulated_color = [0.0, 0.0, 0.0]
                accumulated_alpha = 0.0

                for splat in splats_for_slice:
                    density = compute_gaussian_density(splat['mu_2d'], splat['cov_2d'], u, v)
                    color = evaluate_sh(splat['sh_coeffs'])
                    alpha = splat['alpha']

                    transmittance = 1.0 - accumulated_alpha
                    contribution = [density * alpha * color[k] * transmittance for k in range(3)]

                    accumulated_color = [accumulated_color[k] + contribution[k] for k in range(3)]
                    accumulated_alpha += density * alpha * transmittance

                    if accumulated_alpha >= 1.0:
                        break

                color_buffer[v][u] = accumulated_color
                alpha_buffer[v][u] = [accumulated_alpha]

        rendered_volumes.append(color_buffer)

    return rendered_volumes

def project_gaussian_to_slice(gaussian: Dict, t: int) -> Tuple[Tuple[float, float], List[List[float]]]:
    mu = gaussian['mu']
    cov = compute_covariance(gaussian['S'], gaussian['q'])
    # [G] Specific formula for marginal 1D Gaussian conditioning is not in sources.
    # Simplified: 2D center is x,y of mu; 2D covariance is upper-left 2x2 block of Sigma.
    mu_2d = (mu[0], mu[1])
    cov_2d = [cov[0][:2], cov[1][:2]]
    return mu_2d, cov_2d

def compute_covariance(S: Tuple[float, float, float], q: Tuple[float, float, float, float]) -> List[List[float]]:
    # Standard decomposition: Sigma = R S S^T R^T
    # [G] Quaternion to rotation matrix conversion omitted; assumed standard implementation.
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] # Simplified for structure

def compute_radius(cov_2d: List[List[float]]) -> float:
    # Radius proportional to sqrt of largest eigenvalue (3 sigma rule)
    # [G] Eigenvalue computation omitted; assumed standard linear algebra routine.
    return 3.0

def overlaps_image(center: Tuple[float, float], radius: float, width: int, height: int) -> bool:
    x, y = center
    return not (x - radius < 0 or x + radius >= width or y - radius < 0 or y - radius >= height)

def compute_gaussian_density(mu_2d: Tuple[float, float], cov_2d: List[List[float]], u: int, v: int) -> float:
    delta = [u - mu_2d[0], v - mu_2d[1]]
    # [G] Matrix inversion omitted; assumed standard linear algebra routine.
    inv_cov = [[1.0, 0.0], [0.0, 1.0]] # Simplified
    exponent = -0.5 * (delta[0] * inv_cov[0][0] * delta[0] + delta[0] * inv_cov[0][1] * delta[1] +
                       delta[1] * inv_cov[1][0] * delta[0] + delta[1] * inv_cov[1][1] * delta[1])
    return math.exp(exponent)

def evaluate_sh(sh_coeffs: List[float]) -> List[float]:
    # [G] Standard SH evaluation for a default view direction (0, 0, 1) since InnerGS is pose-free.
    return [1.0, 1.0, 1.0] # Simplified
```

**Parameters:**
*   Pixel coordinates $(u, v)$ where $u \in [0, W - 1]$ and $v \in [0, H - 1]$ [S1, unofficial].
*   Position vector $\mu = (\mu_x, \mu_y, \mu_z)$ [S1, unofficial].
*   Covariance matrix $\Sigma$ decomposed into scaling $S$ and rotation $R$ [S1, unofficial].
*   Spherical harmonics (SH) coefficients for view-dependent color [S1, unofficial].
*   Opacity parameter $\alpha$ [S1, unofficial].

**Pitfalls:**
*   Standard 3DGS projection-based mechanism fails for internal volumetric structures because learned Gaussians concentrate on the object's surface, leaving the interior volume empty [S1, unofficial].
*   Standard 3DGS relies on camera parameters (view/projection matrices) which are absent in sliced data [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial]. However, it uses tile-based rasterization similar to 3DGS, which is generally efficient [G]. The conditional splatting adds overhead per slice [G].
*   **Memory Complexity:** Not given in the sources [S1, unofficial]. Depends on the number of Gaussians $N$ and the number of slices [G].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Eliminates the need for camera poses; plug-and-play; inherently compatible with any data modalities; reconstructs smooth and detailed internal structures from sparse sliced data [S1, unofficial].
*   **Limitations:** Relies on sparse sliced data; may not capture complex view-dependent effects as well as full 3DGS if SH degree is low [G].
*   **When to use:** When reconstructing internal structures from sparse, pose-free sliced data (e.g., medical imaging) [S1, unofficial].
*   **When not to use:** When camera poses are available and the goal is surface reconstruction or novel-view synthesis of external scenes (use standard 3DGS) [G].

## Background
Inner 3D Gaussian Splatting was proposed by Shuxin Liang et al. in 2025 [S1, unofficial]. It addresses the limitations of NeRF and standard 3DGS in modeling internal scenes [S1, unofficial]. NeRF requires heavy MLPs and is slow to render, while standard 3DGS fails for internal structures due to its projection-based nature and reliance on camera poses [S1, unofficial]. InnerGS provides a direct volumetric inference framework using 3D Gaussian density [S1, unofficial].

## Sources
[S1] InnerGS: Internal Scenes Reconstruction and Segmentation via Factorized 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2508.13287, fetched 2026-10-26 (unofficial)
