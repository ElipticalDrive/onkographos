# Radiance Field-Informed Gaussian Splatting

Also called: RadSplat

## Overview
Radiance Field-Informed Gaussian Splatting (RadSplat) is a training method that uses a trained neural radiance field (NeRF) to initialize and supervise a 3D Gaussian Splatting (3DGS) representation, improving robustness to lighting variations and geometry artifacts [S1]. Unlike standard 3DGS which assumes a pinhole camera model, this method leverages NeRF's flexible ray casting, allowing training from arbitrary camera lens types (e.g., fisheye) without modifying the 3DGS gradient formulation [S1].

## How it works
**Inputs:** Posed input images of a scene; a pre-trained NeRF model $f_\theta$ with GLO embeddings [S1].
**Outputs:** A set of 3D Gaussians $\mathcal{P}$ with positions $\mathbf{p}$, opacities $o$, spherical harmonic coefficients $\mathbf{k}$, scales $\mathbf{s}$, and rotations $\mathbf{q}$ [S1].

**Data Structures:**
*   **3D Gaussian Primitive:** Defined by position $\mathbf{p} \in \mathbb{R}^3$, opacity $o \in [0, 1]$, 16 spherical harmonic coefficients $\mathbf{k} \in \mathbb{R}^{16}$, scale $\mathbf{s} \in \mathbb{R}^3$, and rotation $\mathbf{q} \in \mathbb{R}^4$ (unit quaternion) [S1].
*   **Ray:** Defined by origin $\mathbf{r}_0$ and normalized direction $\mathbf{d}_r$ [S1].

**Steps:**

1.  **Train NeRF:** Train a robust NeRF on the input images using GLO embeddings to handle lighting variations [S1].
2.  **Compute Median Depth:** For each pixel/ray $\mathbf{r}$ in the input images, compute the median depth $z_{\text{median}}$ as the distance to the first sample along the ray where the accumulated transmittance $\tau_i > 0.5$ [S1].
3.  **Initialize Points:** Unproject pixels to 3D space to form the initial point set $\mathcal{P}_{\text{init}}$ by uniformly sampling $N_{\text{init}} = 1,000,000$ indices $\mathcal{K}_{\text{rnd}}$ from all rays/pixels [S1]:
    $$ \mathbf{p}_i = \mathbf{r}_0(i) + \mathbf{d}_{r(i)} \cdot z_{\text{median}}(\mathbf{r}(i)) \quad \text{for } i \in \mathcal{K}_{\text{rnd}} \quad (5) $$
4.  **Initialize Scales:** Set the scale $\mathbf{s}_i$ for each point to be isotropic, where $s_i$ is the distance to the nearest neighbor in the initial point set (excluding the point itself) [S1]:
    $$ \mathbf{s}_i = (s_i, s_i, s_i), \quad s_i = \min_{\mathbf{p} \in \mathcal{P}_{\text{init}} \setminus \{\mathbf{p}_i\}} \|\mathbf{p}_i - \mathbf{p}\|_2 $$
5.  **Initialize SH Coefficients:** Initialize the spherical harmonic coefficients $\mathbf{k}_i$ by setting the first 3 coefficients to the color predicted by the NeRF for that ray, and the remaining 13 coefficients to zero [S1]:
    $$ \mathbf{k}_i = (\mathbf{k}_i^{1:3}, \mathbf{k}_i^{4:16}), \quad \mathbf{k}_i^{1:3} = \mathbf{c}_{\text{NeRF}}(\mathbf{r}(i)), \quad \mathbf{k}_i^{4:16} = \mathbf{0}^{\mathbf{1}} \quad (6) $$
    Progressively optimizing $\mathbf{k}_{4:16}$ leads to better results [S1].
6.  **Initialize Opacity and Rotation:** Set initial opacity $o_i = 0.1$ and rotation $\mathbf{q}_i$ to the identity quaternion [S1].
7.  **Generate Clean Supervision Images:** Render the input images using the trained NeRF $f_\theta$ with a constant zero GLO vector $\mathbf{l}_{\text{zero}}$ to generate clean supervision images $\mathcal{I}_f$, removing exposure and lighting noise from the input data [S1]:
    $$ I_f^j = \{\mathbf{c}_{\text{Nerf}}^{j,l}(\mathbf{r}_j(i))\}_{i=1}^W \quad \text{where } \mathbf{l} = \mathbf{l}_{\text{zero}} \quad (8) $$
8.  **Optimize 3D Gaussians:** Optimize the 3D Gaussian parameters $\phi$ by minimizing the loss between the rendered Gaussian image $I_\phi$ and the clean NeRF-rendered image $I_f$ using a combination of L2 and SSIM [S1]:
    $$ \mathcal{L}(\phi) = (1 - \lambda)\|I_f^* - I_\phi^*\|_2^2 + \lambda \text{SSIM}(I_f^*, I_\phi^*) \quad (9) $$
    where $*$ denotes pixels sampled uniformly from the image domain $\mathcal{U}$, and $\lambda = 0.2$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class NeRFModel:
    """External trained NeRF model. Returns density and color arrays."""
    def predict_density(self, points): pass
    def predict_color(self, points, directions, glo_embedding): pass

def radiance_field_informed_gaussian_splatting(input_images, camera_intrinsics, camera_poses, nerf_model):
    # Step 1: Generate rays for all input images
    rays = []
    for img, pose in zip(input_images, camera_poses):
        H, W = img.shape[:2]
        fx, fy = camera_intrinsics['fx'], camera_intrinsics['fy']
        cx, cy = camera_intrinsics['cx'], camera_intrinsics['cy']
        R_cam2world = pose[:3, :3]
        origin_world = pose[:3, 3]
        for u in range(W):
            for v in range(H):
                dx = (u - cx) / fx
                dy = (v - cy) / fy
                dz = 1.0
                dir_cam = np.array([dx, dy, dz])
                dir_cam /= np.linalg.norm(dir_cam)
                dir_world = R_cam2world @ dir_cam
                rays.append({'origin': origin_world, 'direction': dir_world, 'uv': (u, v)})

    # Step 2: Compute median depth for each ray using NeRF
    median_depths = []
    for ray in rays:
        t_vals = np.linspace(0.02, 1.0, 128)
        points = ray['origin'] + ray['direction'] * t_vals
        densities = nerf_model.predict_density(points)
        deltas = np.diff(t_vals, prepend=0.0)
        alpha = 1.0 - np.exp(-densities * deltas)
        # Accumulated transmittance: tau_0 = 1, tau_i = prod_{j=0}^{i-1} (1 - alpha_j)
        tau = np.ones_like(alpha)
        tau[1:] = np.cumprod(1.0 - alpha[:-1])
        # Find first sample where accumulated transmittance > 0.5
        mask = tau > 0.5
        if np.any(mask):
            first_valid_idx = np.where(mask)[0][0]
            median_depths.append(t_vals[first_valid_idx])
        else:
            median_depths.append(t_vals[-1])

    # Step 3: Initialize Points
    N_init = 1000000
    num_rays = len(rays)
    indices = np.random.choice(num_rays, N_init, replace=False)
    positions = np.array([rays[i]['origin'] + rays[i]['direction'] * median_depths[i] for i in indices])

    # Step 4: Initialize Scales
    scales = np.zeros((N_init, 3))
    min_dists = compute_nearest_neighbor_distances(positions)
    scales[:, 0] = min_dists
    scales[:, 1] = min_dists
    scales[:, 2] = min_dists

    # Step 5: Initialize SH Coefficients
    sh_coeffs = np.zeros((N_init, 16))
    glo_zero = np.zeros(3)
    for i, idx in enumerate(indices):
        ray = rays[idx]
        c_nerf = nerf_model.predict_color(positions[i], ray['direction'], glo_zero)
        sh_coeffs[i, :3] = c_nerf

    # Step 6: Initialize Opacity and Rotation
    opacities = np.full(N_init, 0.1)
    rotations = np.tile([1.0, 0.0, 0.0, 0.0], (N_init, 1))

    # Step 7: Generate Clean Supervision Images
    clean_images = []
    for img, pose in zip(input_images, camera_poses):
        H, W = img.shape[:2]
        rendered_img = np.zeros_like(img)
        for u in range(W):
            for v in range(H):
                dx = (u - camera_intrinsics['cx']) / camera_intrinsics['fx']
                dy = (v - camera_intrinsics['cy']) / camera_intrinsics['fy']
                dz = 1.0
                dir_cam = np.array([dx, dy, dz])
                dir_cam /= np.linalg.norm(dir_cam)
                dir_world = pose[:3, :3] @ dir_cam
                ray_origin = pose[:3, 3]
                t_vals = np.linspace(0.02, 1.0, 128)
                pts = ray_origin + dir_world * t_vals
                colors = nerf_model.predict_color(pts, dir_world, glo_zero)
                deltas = np.diff(t_vals, prepend=0.0)
                alphas = 1.0 - np.exp(-nerf_model.predict_density(pts) * deltas)
                tau = np.ones_like(alphas)
                tau[1:] = np.cumprod(1.0 - alphas[:-1])
                contribution = tau * alphas[:, None] * colors
                rendered_img[v, u] = np.sum(contribution, axis=0)
        clean_images.append(rendered_img)

    # Step 8: Optimize 3D Gaussians
    lambda_param = 0.2
    # [G] Standard differentiable rasterization loop minimizing L2 and SSIM loss
    # between rendered Gaussian image I_phi and clean_images I_f
    # Sample pixels uniformly from the image domain for loss computation
    return {
        'positions': positions,
        'scales': scales,
        'sh_coeffs': sh_coeffs,
        'opacities': opacities,
        'rotations': rotations
    }

def compute_nearest_neighbor_distances(points):
    """Compute minimum distance to any other point for each point."""
    n = len(points)
    min_dists = np.full(n, np.inf)
    for i in range(n):
        dists = np.linalg.norm(points - points[i], axis=1)
        dists[i] = np.inf
        min_dists[i] = np.min(dists)
    return min_dists
```

## Operating characteristics
*   **Time Complexity:** Initialization requires $O(N_{\text{init}})$ for ray sampling and depth computation, plus $O(N_{\text{init}}^2)$ for exact nearest-neighbor scale computation [S1]. Optimization follows standard 3DGS rasterization and gradient descent [S1].
*   **Memory Complexity:** Stores $N_{\text{init}} = 1,000,000$ Gaussians initially, with subsequent pruning reducing the count [S1]. NeRF model weights are also stored during initialization [S1].
*   **Performance:** Requires a powerful GPU for real-time rendering; the method aims to accelerate test-time rendering speed through pruning and efficient rasterization [S1].
*   **Strengths:** Robust to lighting variations and exposure noise via NeRF supervision; supports arbitrary camera lens types (e.g., fisheye) without modifying the 3DGS gradient formulation [S1].
*   **Limitations:** Requires training a NeRF first, adding initial computational overhead; the fixed initial point count may require pruning for complex scenes [S1].

## Background
Radiance Field-Informed Gaussian Splatting, also known as RadSplat, was introduced in the paper "RadSplat: Radiance Field-Informed Gaussian Splatting for Robust Real-Time Rendering with 900+ FPS" [S1]. It addresses the limitations of standard 3DGS initialization and sensitivity to lighting conditions by leveraging the robustness of neural radiance fields [S1].

## Sources
[S1] RadSplat: Radiance Field-Informed Gaussian Splatting for Robust Real- Time Rendering with 900+ FPS, https://doi.org/10.1109/3dv66043.2025.00018, fetched 2026-10-26
