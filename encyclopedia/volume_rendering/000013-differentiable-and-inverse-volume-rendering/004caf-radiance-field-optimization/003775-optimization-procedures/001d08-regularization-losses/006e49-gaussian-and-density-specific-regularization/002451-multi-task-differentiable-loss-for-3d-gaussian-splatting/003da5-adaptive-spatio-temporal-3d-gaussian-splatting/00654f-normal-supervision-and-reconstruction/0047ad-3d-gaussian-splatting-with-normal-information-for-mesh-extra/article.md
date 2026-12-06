# 3D Gaussian Splatting with Normal Information for Mesh Extraction

Also called: GS with Normal Regularization, SDF Gradient Normal Supervision

## Overview
This method extends 3D Gaussian Splatting (3DGS) by introducing a regularization term based on the gradients of an estimated Signed Distance Function (SDF) to enforce surface-aligned geometry [S1]. While standard 3DGS relies on photometric losses that often result in imprecise geometry and noisy normals, this approach uses monocular normal predictions to supervise the SDF gradients, enabling high-quality surface mesh extraction via Poisson reconstruction [S1]. It distinguishes itself from sibling methods like [DN-Splatter](13430-dn-splatter.md) and [Gaussian Splatting Photometric Stereo](14017-gaussian-splatting-photometric-stereo.md) by explicitly estimating an SDF from the Gaussian depth and aligning its gradient with external monocular normals, rather than relying solely on explicit normal storage or photometric stereo constraints [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** Calibrated images with known camera poses from Structure-from-Motion (SfM), and a sparse point cloud for initialization [S1].
*   **Outputs:** Optimized 3D Gaussians (means, covariances, opacities, colors) and a reconstructed surface mesh [S1].

**Data Structures**
The scene is represented by a set of 3D Gaussians [S1]. Each Gaussian $g$ is defined by:
*   Mean position $\mu_g \in \mathbb{R}^3$ [S1].
*   Covariance matrix $\Sigma_g \in \mathbb{R}^{3 \times 3}$, parametrized to ensure positive semi-definiteness as $\Sigma_g = R_g S_g S_g^T R_g^T$, where $R_g$ is a rotation matrix and $S_g$ is a scaling matrix [S1].
*   Opacity $\alpha_g \in [0, 1]$ [S1].
*   Color coefficients (e.g., spherical harmonics) [S1].

**Numbered Steps**

1.  **Initialization:** Initialize the 3D Gaussians using a sparse point cloud obtained from Structure-from-Motion (SfM) [S1].
2.  **Standard Optimization Loop:** Perform standard 3DGS optimization, which includes:
    *   Projecting 3D Gaussians to 2D image planes as splats [S1].
    *   Rasterizing splats using fast tile-based rasterization and $\alpha$-blending to render color images [S1].
    *   Interleaving optimization with adaptive density control: adding Gaussians to empty areas or areas covered by large Gaussians, and pruning transparent Gaussians with opacities near 0 [S1].
3.  **SDF Estimation:** For a point $p$ visible from a training viewpoint, estimate the SDF value $\hat{f}(p)$ as the difference between the depth of $p$ and the depth value in the rendered depth map at the projection of $p$ [S1]. The rendered depth map is obtained by rendering the depth of each Gaussian using the splatting rasterizer [S1]. The density function $d(p)$ at location $p$ is defined as:
    $$ d(p) = \sum_{g} \alpha_g \exp\left(-\frac{1}{2} (p - \mu_g)^T \Sigma_g^{-1} (p - \mu_g)\right) $$
    where the sum is over all Gaussians $g$ [S1].
4.  **Monocular Normal Acquisition:** Obtain target monocular normals $\mathbf{n}_p$ for each pixel $p$ in the training images using a pretrained neural network (e.g., Omnidata or MiDaS) [S1].
5.  **Gradient Projection and Rasterization:**
    *   Compute the gradient of the estimated SDF, $\nabla \hat{f}_p$, at point $p$ [S1].
    *   Project this gradient into camera space using the world-to-view transform [S1].
    *   Obtain the values of the projected gradients at the corresponding pixel positions using the GS rasterizer, denoting the rasterized gradient as $\nabla \hat{f}_p$ [S1].
6.  **Normal Regularization Loss:** Compute the regularization term $R(\hat{f})$ by measuring the cosine similarity between the rasterized SDF gradient $\nabla \hat{f}_p$ and the monocular normal $\mathbf{n}_p$:
    $$ R(\hat{f}) = \sum_{p \in P} \frac{|\nabla \hat{f}_p \cdot \mathbf{n}_p|}{\|\nabla \hat{f}_p\| \|\mathbf{n}_p\|} $$
    where $P$ is the set of pixel points in the training images [S1].
7.  **Total Loss and Update:** Minimize the total loss $\mathcal{L}$ using gradient descent:
    $$ \mathcal{L} = \mathcal{L}_{1} + \lambda_{DSSIM} \mathcal{L}_{DSSIM} + \lambda_r R(\hat{f}) $$
    where $\mathcal{L}_{1}$ is the L1 norm loss, $\mathcal{L}_{DSSIM}$ is the D-SSIM loss, $\lambda_{DSSIM}$ is the weight for D-SSIM, and $\lambda_r$ is the weight for the normal regularization term [S1].
8.  **Opacity Regularization:** Apply entropy regularization for a short number of iterations to encourage opacities to be binary (0 or 1), avoiding semi-transparent Gaussians to better represent a surface [S1].
9.  **Mesh Extraction:** Extract a mesh from the optimized Gaussians by running Poisson reconstruction on points sampled on the Gaussians [S1].

**Parameters**
*   $\lambda_{DSSIM}$: Weight for the D-SSIM loss term. Typical value: 0.2 [S1].
*   $\lambda_r$: Weight for the normal regularization term $R(\hat{f})$. Typical range: 0.1 to 0.4, tuned per scene [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Parameters
lambda_dssim = 0.2
lambda_r = 0.2  # Tuned per scene, typically 0.1-0.4 [S1]
entropy_reg_iters = 1000  # Short duration [S1]
max_iterations = 30000  # Standard 3DGS [G]

# Initialization
gaussians = [Gaussian(mean=p, cov=RSS^T, alpha=0.5, color=SH) for p in sparse_sfm_points]
cameras = load_camera_data(calibrated_images)
# Predict normals using a pretrained network (e.g., Omnidata) [G]
monocular_normals = predict_normals_from_pretrained_model(calibrated_images)

# Optimization Loop
for iteration in range(max_iterations):
    # 1. Standard 3DGS Rasterization and Photometric Loss
    rendered_colors = {}
    rendered_depths = {}
    for cam in cameras:
        for pixel in cam.image_pixels:
            # Tile-based alpha compositing [S1]
            contributing = [g for g in gaussians if g.overlaps_pixel(pixel)]
            contributing.sort(key=lambda g: g.depth_at(pixel))
            alpha_acc = 0.0
            color_acc = [0.0, 0.0, 0.0]
            depth_acc = 0.0
            weight_sum = 0.0
            for g in contributing:
                alpha = g.opacity * g.alpha_at(pixel)
                weight = alpha * (1.0 - alpha_acc)
                color_acc = color_acc + g.color * weight
                depth_acc = depth_acc + g.depth_at(pixel) * weight
                weight_sum += weight
                alpha_acc += weight
            rendered_colors[pixel] = color_acc / max(weight_sum, 1e-8)
            rendered_depths[pixel] = depth_acc / max(weight_sum, 1e-8)
        photometric_loss = sum(abs(rendered_colors[p] - gt_colors[p]) for p in cam.image_pixels) / len(cam.image_pixels)
        ssim_loss = compute_dssim(rendered_colors, gt_colors) # Standard D-SSIM [G]

    # 2. SDF Gradient Estimation & Normal Regularization
    normal_reg_loss = 0.0
    grad_count = 0
    for cam in cameras:
        for pixel in cam.image_pixels:
            # Get 3D point from depth map and camera projection
            point_3d = cam.unproject(pixel, rendered_depths[pixel])
            # Estimate SDF value as depth difference
            sdf_value = point_3d.depth - rendered_depths[pixel]
            # Compute SDF gradient in world space [G]
            grad_sdf_world = compute_gradient(sdf_value, point_3d)
            # Project to camera space
            grad_sdf_camera = cam.world_to_view(grad_sdf_world)
            # Cosine similarity term
            target_normal = monocular_normals[pixel]
            cos_sim = abs(dot(grad_sdf_camera, target_normal)) / (norm(grad_sdf_camera) * norm(target_normal) + 1e-8)
            normal_reg_loss += cos_sim
            grad_count += 1

    if grad_count > 0:
        normal_reg_loss /= grad_count

    # 3. Total Loss
    total_loss = photometric_loss + lambda_dssim * ssim_loss + lambda_r * normal_reg_loss

    # 4. Opacity Entropy Regularization (for short duration)
    if iteration < entropy_reg_iters:
        opacity_entropy = sum(-o * log(o + 1e-8) - (1-o) * log(1-o + 1e-8) for g in gaussians for o in g.opacities)
        total_loss += 0.05 * opacity_entropy # Weight [G]

    # 5. Gradient Descent Step
    update_gaussians_via_gradient_descent(gaussians, total_loss) # Standard optimizer [G]

    # 6. Adaptive Density Control
    gaussians = adaptive_density_control(gaussians, cameras) # Split/prune based on gradients/opacity [G]

# Mesh Extraction
points_on_surface = sample_points_from_gaussians(gaussians) # Sample from Gaussian means/probability density [G]
mesh = poisson_reconstruction(points_on_surface) # Standard Poisson surface reconstruction [G]
return mesh
```

**Edge Cases and Pitfalls**
*   **Semi-transparent Gaussians:** Without entropy regularization, Gaussians may remain semi-transparent, leading to poor surface representation. The method explicitly encourages binary opacities [S1].

## Operating characteristics
*   **Time Complexity:** The method adds overhead for monocular normal prediction (precomputed or online) and SDF gradient computation per iteration. The core rasterization remains efficient due to tile-based rendering [S1].
*   **Memory Complexity:** Similar to standard 3DGS, storing Gaussians. Additional memory for monocular normals if stored, or compute cost if predicted online [S1].
*   **Performance:** Scores higher on photorealism metrics (PSNR, SSIM) compared to other mesh-extracting methods like SuGaR on datasets such as Mip-NeRF360, Tanks and Temples, and Deep-Blending, without compromising mesh quality [S1].
*   **Strengths:** Enables high-quality surface mesh extraction from 3DGS; improves rendering quality in regions with high curvature or fine detail; leverages existing 3DGS efficiency [S1].
*   **Limitations:** Relies on external monocular normal predictions; requires careful tuning of $\lambda_r$ per scene; entropy regularization adds complexity to the optimization schedule [S1].
*   **When to use:** When surface mesh extraction is required from 3DGS, especially for applications in video generation, animation, AR-VR, and gaming [S1].

## Background
*   **Origin:** Proposed by Meenakshi Krishnan, Liam Fowl, and Ramani Duraiswami in "3D Gaussian Splatting with Normal Information for Mesh Extraction and Improved Rendering" (2025) [S1].
*   **History:** Builds on the original 3D Gaussian Splatting paper [1] and density-based surface extraction methods [8]. Addresses the limitation of photometric-only optimization leading to imprecise geometry [S1].
*   **Usage:** Applied to datasets like Mip-NeRF360, Tanks and Temples, and Deep-Blending for downstream applications in video generation, animation, AR-VR, and gaming [S1].

## Sources
[S1] 3D Gaussian Splatting with Normal Information for Mesh Extraction and Improved Rendering, https://doi.org/10.1109/icasspw65056.2025.11011170, fetched 2026-10-26
