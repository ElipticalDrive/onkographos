# DN-Splatter

Also called: DN-Splatter Regularization and Initialization, Depth and Normal Priors for Gaussian Splatting

## Overview
DN-Splatter is a method that enhances 3D Gaussian Splatting (3DGS) by incorporating depth and normal priors to improve geometric reconstruction and photorealism in challenging indoor scenes [S2]. It addresses the lack of geometric constraints in standard 3DGS by regularizing optimization with sensor or monocular depth cues and normal alignment, enabling direct mesh extraction [S2]. Unlike standard 3DGS which relies solely on photometric loss, DN-Splatter adds adaptive depth and normal losses, distinguishing it from siblings like [3D Gaussian Splatting with Normal Information for Mesh Extraction](12069-3d-gaussian-splatting-with-normal-information-for-mesh-extra.md) by its specific use of gradient-aware depth regularization and sensor-depth initialization [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Training images (RGB), optional sensor depth maps (e.g., from iPhone LiDAR) or monocular depth/normal predictions (e.g., from Omnidata, MiDaS), and camera poses [S2].
*   **Outputs:** Optimized 3D Gaussian primitives (means $\mu$, covariances $\Sigma$, opacities $\alpha$, colors $c$), rendered RGB images, rendered depth maps $\hat{D}$, rendered normal maps $\hat{\mathbf{n}}$, and a mesh extracted via Poisson reconstruction [S2].

**Data Structures:**
The Gaussian primitive extends the standard 3DGS representation [S2].
*   **Mean:** $\mu \in \mathbb{R}^3$ [S2].
*   **Covariance:** $\Sigma \in \mathbb{R}^{3 \times 3}$, decomposed into scaling $s \in \mathbb{R}^3$ and rotation quaternion $q \in \mathbb{R}^4$ [S2].
*   **Opacity:** $\alpha \in \mathbb{R}$ [S2].
*   **Color:** $c \in \mathbb{R}^3$ (or spherical harmonics coefficients) [S2].
*   **Normal:** $\mathbf{n} \in \mathbb{R}^3$ [S2]. In DN-Splatter, normal directions are extracted from the Gaussians [S2].

**Numbered Steps:**

1.  **Initialization:**
    *   Initialize Gaussian positions using dense sensor depth back-projected into 3D space [S2].
    *   This initialization outperforms sparse COLMAP SfM initialization [S2].
    *   Set the number of initialized Gaussians to 1M points when using sensor depth initialization [S2].
    *   Initialize other attributes (covariance, opacity, color) as in standard 3DGS [S2].

2.  **Rendering (Forward Pass):**
    *   Sort Gaussians globally by depth in view space for efficiency [S2].
    *   Rasterize color and depth simultaneously per pixel in a single CUDA kernel forward pass to improve inference and training speed [S2].
    *   For each pixel $(u,v)$, compute the accumulated depth $\hat{D}_{uv}$ using the discrete volume rendering approximation:
        $$ \hat{D}_{uv} = \sum_{i \in N} d_i \alpha_i \prod_{j=1}^{i-1} (1-\alpha_j) $$
        where $d_i$ is the $i$-th Gaussian z-depth coordinate in view space [S2].
    *   Compute the rendered normal $\hat{\mathbf{n}}_{uv}$ using alpha compositing:
        $$ \hat{\mathbf{n}}_{uv} = \sum_{i}^{N} \mathbf{n}_{i} \alpha_{i} \prod_{j=1}^{i-1} (1-\alpha_j) $$
        where $\mathbf{n}_i$ is the normal of the $i$-th Gaussian and $\alpha_i$ is its opacity [S2].
    *   Normalize depth estimates with the final accumulated transmittance $T_{uv}$ per pixel to ensure correct depth values where transmittance $\neq 1$:
        $$ \hat{D}_{uv}^{\text{corrected}} = \frac{\hat{D}_{uv}}{T_{uv}} $$
        where $T_{uv} = \prod_{j=1}^{N} (1-\alpha_j)$ [S2].

3.  **Loss Computation:**
    *   **Photometric Loss:** Standard MSE or L1 loss between rendered RGB and ground truth RGB [S2].
    *   **Depth Loss ($L_{\hat{D}}$):** An adaptive, gradient-aware depth loss that uses a logarithmic penalty to result in smoother reconstructions [S2]. The loss is weighted by the image gradient to lower regularization in regions with large image gradients (edges), enforcing regularization more on smoother texture-less regions [S2]:
        $$ L_{\hat{D}} = \sum_{u,v} w_{uv} | \log(\hat{D}_{uv}) - \log(D_{\text{gt}}) | $$
        where $w_{uv}$ is a weight inversely proportional to the RGB image gradient magnitude at $(u,v)$, and $D_{\text{gt}}$ is the ground truth sensor depth or monocular prediction [S2].
    *   **Normal Loss ($L_{\hat{N}}$):** Cosine distance between rendered normal $\hat{\mathbf{n}}_{uv}$ and target normal $\mathbf{n}_{uv}$ (derived from monocular networks or depth gradients) [S2]:
        $$ L_{\hat{N}} = \sum_{u,v} (1 - \hat{\mathbf{n}}_{uv} \cdot \mathbf{n}_{uv}) $$
    *   **Normal Smoothing Prior ($L_{\text{smooth}}$):** A smoothing term applied to rendered normal maps to better align nearby Gaussians during optimization and improve mesh quality [S2]:
        $$ L_{\text{smooth}} = \sum_{u,v} \| \hat{\mathbf{n}}_{uv} - \text{mean}(\hat{\mathbf{n}}_{\text{neighbors}}) \|^2 $$

4.  **Optimization:**
    *   Minimize the total loss:
        $$ \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rgb}} + \lambda_D L_{\hat{D}} + \lambda_N L_{\hat{N}} + \lambda_S L_{\text{smooth}} $$
    *   Train for 30k iterations [S2].

5.  **Mesh Extraction:**
    *   Extract meshes directly from the optimized Gaussian scene using Poisson surface reconstruction [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_2d_cov(cov_3d, view_matrix, intrinsic_matrix, z):
    """Projects 3D covariance to 2D screen space (standard 3DGS projection)."""
    V = view_matrix[:3, :3]
    P = intrinsic_matrix[:3, :3]
    W = P @ V
    cov_2d = W @ cov_3d @ W.T
    cov_2d[:2, :2] /= (z * z)
    return cov_2d[:2, :2]

def get_bounding_box(screen_pos, cov_2d):
    """Computes integer pixel bounding box from 2D covariance."""
    sigma = np.sqrt(np.diag(cov_2d))
    u_min, v_min = screen_pos[0] - 3 * sigma[0], screen_pos[1] - 3 * sigma[1]
    u_max, v_max = screen_pos[0] + 3 * sigma[0], screen_pos[1] + 3 * sigma[1]
    return int(np.floor(u_min)), int(np.floor(v_min)), int(np.ceil(u_max)), int(np.ceil(v_max))

def dn_splatter_step(gaussians, camera, gt_rgb, gt_depth, gt_normal, lambda_d, lambda_n, lambda_s):
    """
    Performs one optimization step for DN-Splatter.
    gaussians: List of dicts with keys 'mu', 'cov', 'alpha', 'color', 'normal'
    camera: Dict with 'view_matrix' (4x4), 'intrinsic_matrix' (3x3)
    gt_rgb: (H, W, 3) Ground truth RGB image
    gt_depth: (H, W) Ground truth depth
    gt_normal: (H, W, 3) Ground truth normal
    lambda_d, lambda_n, lambda_s: Loss weights
    """
    H, W = gt_rgb.shape[:2]
    
    # 1. Render Depth, Normal, and Color
    view_mu = (np.array([g['mu'] for g in gaussians]) @ camera['view_matrix'][:3, :3].T) + camera['view_matrix'][:3, 3]
    sorted_idx = np.argsort(view_mu[:, 2])[::-1]
    
    rendered_depth = np.zeros((H, W))
    rendered_normal = np.zeros((H, W, 3))
    rendered_color = np.zeros((H, W, 3))
    transmittance = np.ones((H, W))
    
    for i in sorted_idx:
        g = gaussians[i]
        z = view_mu[i, 2]
        screen_pos = (g['mu'] @ camera['intrinsic_matrix'][:3, :3].T) / z
        cov_2d = compute_2d_cov(g['cov'], camera['view_matrix'], camera['intrinsic_matrix'], z)
        u_min, v_min, u_max, v_max = get_bounding_box(screen_pos, cov_2d)
        
        for u in range(max(0, u_min), min(W, u_max + 1)):
            for v in range(max(0, v_min), min(H, v_max + 1)):
                dist = np.array([u - screen_pos[0], v - screen_pos[1]])
                sigma = np.exp(-0.5 * dist @ np.linalg.inv(cov_2d) @ dist)
                alpha_contrib = g['alpha'] * sigma
                
                T_prev = transmittance[v, u]
                alpha_final = alpha_contrib * T_prev
                
                rendered_color[v, u] += g['color'] * alpha_final
                rendered_depth[v, u] += z * alpha_final
                rendered_normal[v, u] += g['normal'] * alpha_final
                
                transmittance[v, u] *= (1 - alpha_contrib)
                
    # Normalize depth and normal
    valid = transmittance < 0.99
    rendered_depth[valid] /= transmittance[valid]
    rendered_normal[valid] /= (1 - transmittance[valid, np.newaxis])
    rendered_normal = rendered_normal / (np.linalg.norm(rendered_normal, axis=-1, keepdims=True) + 1e-6)
    
    # 2. Compute Losses
    loss_rgb = np.mean((rendered_color - gt_rgb) ** 2)
    
    # Gradient-aware depth loss
    grad_x = np.abs(gt_rgb[:, 1:, :] - gt_rgb[:, :-1, :])
    grad_y = np.abs(gt_rgb[1:, :, :] - gt_rgb[:-1, :, :])
    grad_mag = np.mean(np.concatenate([grad_x, grad_y], axis=0), axis=-1)
    grad_mag_norm = grad_mag / (np.max(grad_mag) + 1e-6)
    weight = 1.0 - grad_mag_norm
    weight = np.pad(weight, ((0, H - weight.shape[0]), (0, W - weight.shape[1])), mode='edge')
    
    depth_diff = np.log(rendered_depth + 1e-6) - np.log(gt_depth + 1e-6)
    loss_depth = np.mean(weight * np.abs(depth_diff))
    
    # Normal loss
    dot_product = np.sum(rendered_normal * gt_normal, axis=-1)
    dot_product = np.clip(dot_product, -1.0, 1.0)
    loss_normal = np.mean(1 - dot_product)
    
    # Normal smoothing prior (3x3 mean filter)
    kernel = np.ones((3, 3)) / 9.0
    smoothed_normal = np.zeros_like(rendered_normal)
    for c in range(3):
        for i in range(H):
            for j in range(W):
                i_start, i_end = max(0, i-1), min(H, i+2)
                j_start, j_end = max(0, j-1), min(W, j+2)
                smoothed_normal[i, j, c] = np.mean(rendered_normal[i_start:i_end, j_start:j_end, c])
    loss_smooth = np.mean((rendered_normal - smoothed_normal) ** 2)
    
    total_loss = loss_rgb + lambda_d * loss_depth + lambda_n * loss_normal + lambda_s * loss_smooth
    return total_loss, rendered_color, rendered_depth, rendered_normal
```

**Parameters:**
*   **Training Iterations:** 30,000 [S2].
*   **Number of Gaussians:** 1,000,000 (1M) when using sensor depth initialization [S2].
*   **Depth Loss Penalty:** Logarithmic, not linear or quadratic [S2].
*   **Hardware:** Nvidia 4090 GPU [S2].

**Edge Cases and Pitfalls:**
*   **Global Sorting Approximation:** 3DGS uses a single global sort for efficiency rather than per-pixel sorting, making the depth rendering an approximation [S2]. This is handled by normalizing depth estimates with the final accumulated transmittance [S2].
*   **Sensor Depth Inaccuracies:** Sensor depths (e.g., from iPhones) suffer from low resolution and inaccuracies at object edges [S2]. The gradient-aware depth loss mitigates this by lowering regularization at edges [S2].
*   **Monocular Depth Limitations:** Monocular depth supervision (e.g., ZoeDepth, Metric3D) performs worse than sensor depth [S2]. Patch-based Pearson correlation loss helps but remains inferior to direct sensor depth supervision [S2].

## Operating characteristics
*   **Time Complexity:** Training takes approximately 17.9 minutes on a Nvidia 4090 GPU for 30k iterations on MuSHRoom scenes [S2]. Rasterization of color and depth is optimized in a single CUDA kernel forward pass [S2].
*   **Memory Complexity:** Uses 1M Gaussians for initialization, which increases memory usage compared to sparse SfM initialization but improves reconstruction quality [S2].
*   **Performance:** On MuSHRoom (left test set), DN-Splatter achieves Abs Rel 0.0228, Sq Rel 0.0089, RMSE 0.1280, $\delta<1.25$ 0.9854, PSNR 24.58, SSIM 0.8558 [S2]. On ScanNet++, it achieves C-L1 0.0940, NC 0.8316, F1 0.7658 [S2].
*   **Strengths:** Significantly improves mesh quality (normal completeness, F-score) and novel-view synthesis in textureless regions compared to standard 3DGS [S2]. Sensor depth initialization outperforms COLMAP SfM [S2].
*   **Limitations:** Relies on the availability of sensor depth or accurate monocular priors [S2]. Performance degrades if priors are noisy or inaccurate [S2].

## Background
DN-Splatter was introduced by Matias Turkulainen, Xuqian Ren, Iaroslav Melekhov, Otto Seiskari, Esa Rahtu, and Juho Kannala in 2024 [S2]. It builds on 3D Gaussian Splatting to address challenges in high-fidelity 3D reconstruction of indoor scenes for VR/AR applications [S2]. The method leverages readily accessible geometric cues (sensor depth, monocular normals) to regularize optimization [S2].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing, https://doi.org/10.1109/wacv61041.2025.00241, fetched 2026-10-26
