# Ray Diversity Objective
## Overview
The Ray Diversity Objective quantifies the variation of rays projected from various viewing poses observing a specific face of an object mesh, aiming to ensure highly varied novel views for better reconstruction [S1, unofficial]. It differs from sibling metrics by explicitly combining geometric grazing angle penalties with the spatial variance of observing rays, rather than relying solely on photometric residuals or temporal stability [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of camera poses $\{c_k\}$, a mesh with faces $\{j\}$, surface normals $\{\hat{n}_j\}$, and visibility indicators $V_{ijk}$ (1 if ray $i$ from pose $c_k$ hits face $j$, 0 otherwise) [S1, unofficial].
*   **Outputs:** A scalar score $f_D \in [0, 1]$ representing the normalized effective ray diversity [S1, unofficial].

**Data Structures:**
*   **Ray Data:** For each face $j$, store the 3D direction vectors of all observing rays $i$ [S1, unofficial].
*   **Visibility:** A boolean or float mask $V_{ijk}$ indicating valid observations [S1, unofficial].

**Parameters:**
*   $\alpha_1 = 1$: Controls the magnitude of the outlier score [S1, unofficial].
*   $\alpha_2 = -10$: Controls the grazing angle soft-threshold offset [S1, unofficial].
*   $\alpha_3 = 3$: Smoothing parameter for the final output clipping [S1, unofficial].

**Numbered Steps and Formulas:**
1.  **Compute Augmented Grazing Angle:** For each ray $i$ from camera pose $c_k$ observing face $j$ with normal $\hat{n}_j$, calculate the augmented ray-surface grazing angle $\theta_{ijk}$:
    $$ \theta_{ijk} = \arccos\left(\frac{i \cdot \hat{n}_j}{|i| |\hat{n}_j|}\right) \cdot \frac{180^\circ}{\pi} - 90^\circ $$
    where $\theta_{ijk}$ is the angle in degrees [S1, unofficial].
2.  **Compute Outlier Score:** Apply a soft-thresholding function to penalize rays observing the face at extreme grazing angles (approaching orthogonal to the surface normal):
    $$ \psi_{ijk} = 1 - \frac{\alpha_1}{1 + e^{-\theta_{ijk} + \alpha_2}} $$
    where $\psi_{ijk}$ is the outlier score [S1, unofficial].
3.  **Compute Total Outlier Ratio:** Calculate the weighted average outlier score for face $j$, where weights are the visibility indicators $V_{ijk}$:
    $$ \phi_j = \frac{1}{K_j} \sum_i \sum_k \psi_{ijk} V_{ijk} $$
    where $K_j = \sum_i \sum_k V_{ijk}$ [S1, unofficial]. This simplifies to the expectation $\mathbb{E}[\psi_{ijk}]_\mu$ over valid observations [S1, unofficial].
4.  **Compute Ray Diversity Metric ($\delta_j$):** Calculate the product of the variances of the principal axis values ($x, y, z$) of the observing rays for face $j$:
    $$ \delta_j = 3 \cdot \left(\frac{1}{I} \sum_i (x_i - \bar{x}_i)^2\right) \cdot \left(\frac{1}{I} \sum_i (y_i - \bar{y}_i)^2\right) \cdot \left(\frac{1}{I} \sum_i (z_i - \bar{z}_i)^2\right) $$
    where $I$ is the number of observing rays for face $j$, and $\bar{x}_i, \bar{y}_i, \bar{z}_i$ are the mean values of the ray direction components [S1, unofficial]. This is equivalent to $\sigma_x^2 \sigma_y^2 \sigma_z^2$ [S1, unofficial].
5.  **Compute Normalized Effective Objective ($f_D$):** Average the product of the diversity metric and outlier ratio across all $J$ faces:
    $$ f_D = \frac{1}{J} \sum_{j=1}^{J} \delta_j \phi_j $$
    where $f_D \in \mathbb{R}$ [S1, unofficial].
6.  **Smoothing and Clipping:** Apply the smoothing function $\xi$ to $f_D$ to bound it to $[0, 1]$:
    $$ \xi(x) = \max\left(0, \min\left(1, \frac{1}{1 + e^{-\alpha_3 e^x + \alpha_3 \cdot 0.5 \cdot e}}\right)\right) $$
    where $e \approx 2.718$ is Euler's number [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Zero Visibility:** If $K_j = 0$ (no rays hit face $j$), $\phi_j$ and $\delta_j$ are undefined; skip accumulation for that face [G].
*   **Numerical Stability:** Clamp dot products to $[-1, 1]$ before $\arccos$ to prevent NaNs from floating-point drift [G].
*   **Variance Degeneracy:** If all observing rays for a face are collinear, $\delta_j$ becomes zero, correctly penalizing lack of diversity [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math

def ray_diversity_objective(
    rays: np.ndarray,          # Shape (N, 3), ray direction vectors
    normals: np.ndarray,       # Shape (M, 3), face normals
    visibilities: np.ndarray,  # Shape (M, N), visibilities[j, k] = 1 if ray k hits face j
    alpha1: float = 1.0,
    alpha2: float = -10.0,
    alpha3: float = 3.0
) -> float:
    """
    Computes the Ray Diversity Objective f_D.
    """
    J = normals.shape[0]
    N = rays.shape[0]
    
    # Normalize rays and normals
    rays_norm = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    normals_norm = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    
    total_f_D = 0.0
    valid_faces = 0
    
    for j in range(J):
        n_j = normals_norm[j]
        vis_j = visibilities[j]  # Shape (N,)
        
        # Step 1 & 2: Compute outlier scores for rays hitting this face
        dot_products = np.dot(rays_norm, n_j)  # Shape (N,)
        dot_products = np.clip(dot_products, -1.0, 1.0)  # Numerical stability [G]
        
        # Grazing angle in degrees
        theta_deg = np.arccos(dot_products) * (180.0 / np.pi) - 90.0
        
        # Outlier score psi
        exp_term = np.exp(-theta_deg + alpha2)
        psi = 1.0 - (alpha1 / (1.0 + exp_term))
        
        # Step 3: Compute total outlier ratio phi_j
        valid_psi = psi[vis_j.astype(bool)]
        K_j = np.sum(vis_j)
        
        if K_j == 0:
            continue  # Skip degenerate face [G]
            
        phi_j = np.mean(valid_psi)
        
        # Step 4: Compute ray diversity delta_j
        valid_rays = rays_norm[vis_j.astype(bool)]
        
        var_x = np.var(valid_rays[:, 0])
        var_y = np.var(valid_rays[:, 1])
        var_z = np.var(valid_rays[:, 2])
        
        # delta_j = 3 * var_x * var_y * var_z
        delta_j = 3.0 * var_x * var_y * var_z
        
        # Step 5: Accumulate
        total_f_D += delta_j * phi_j
        valid_faces += 1
        
    # Average over faces
    f_D = total_f_D / valid_faces if valid_faces > 0 else 0.0
        
    # Step 6: Smoothing and clipping
    exponent = -alpha3 * np.exp(f_D) + (alpha3 * 0.5 * math.e)
    smoothed = 1.0 / (1.0 + np.exp(exponent))
    
    return max(0.0, min(1.0, smoothed))
```

## Operating characteristics
*   **Complexity:** Linear with respect to the number of rays and faces. Computing variances is $O(N)$ per face [S1, unofficial].
*   **Strengths:** Explicitly encourages diverse viewing angles, which improves multi-view correspondences and reconstruction quality [S1, unofficial].
*   **Limitations:** Requires ground truth mesh geometry (normals and visibility) by default, limiting applicability to scenes where the mesh is known or can be approximated [S1, unofficial].
*   **Use Case:** Active view planning for NeRF and inverse rendering when view diversity is critical for reconstruction fidelity [S1, unofficial].

## Background
The Ray Diversity Objective was introduced in the context of active view planning for Neural Radiance Fields (NeRF) [S1, unofficial]. It was proposed to address the need for selecting training images that provide highly varied novel views of object faces to improve multi-view correspondences [S1, unofficial]. The method is part of the SO-NeRF framework, which uses surrogate objectives to guide camera pose selection [S1, unofficial].

## Sources
[S1] SO-NeRF: Active View Planning for NeRF using Surrogate Objectives, https://doi.org/10.48550/arXiv.2312.03266, fetched 2026-10-27 (unofficial)
