# 3D Gaussian Splatting with Normal Information for Mesh Extraction

Also called: GS with Normal Regularization, SDF Gradient Normal Supervision

## Overview
This method augments standard 3D Gaussian Splatting (GS) with a regularization term based on the gradients of an estimated Signed Distance Function (SDF) to enforce surface-aligned geometry, addressing the imprecise geometry and noisy normals inherent in photometric-only optimization [S1]. It differs from sibling methods like [DN-Splatter](13430-dn-splatter.md) and [Gaussian Splatting Photometric Stereo](14017-gaussian-splatting-photometric-stereo.md) by explicitly deriving the supervision signal from the SDF gradient of the Gaussian density field itself, rather than relying solely on external photometric stereo cues or differentiable normal splatting without SDF constraints [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of calibrated training images with known camera poses (from Structure-from-Motion), and optionally monocular normal estimates for these images.
*   **Outputs:** Optimized 3D Gaussians (means $\mu$, covariances $\Sigma$, opacities $\alpha$, colors) and a reconstructed surface mesh.

**Data Structures:**
The scene is represented by a set of $N$ 3D Gaussians. Each Gaussian $g$ is defined by:
*   Mean position $\mu_g \in \mathbb{R}^3$.
*   Covariance matrix $\Sigma_g \in \mathbb{R}^{3 \times 3}$, parametrized via rotation $R_g$ and scaling $S_g$ such that $\Sigma_g = R_g S_g S_g^T R_g^T$ to ensure positive semi-definiteness [S1].
*   Opacity $\alpha_g \in [0, 1]$.
*   Color coefficients (e.g., spherical harmonics).

**Numbered Steps:**

1.  **Initialization:** Initialize the Gaussian cloud using the sparse point cloud obtained from Structure-from-Motion (SfM) [S1].
2.  **Standard Rendering:** Project 3D Gaussians onto the 2D image plane as splats. Compute the rendered color and depth using fast tile-based rasterization and $\alpha$-blending [S1]. The density function at a point $p$ is defined as:
    $$ d(p) = \sum_{g} \alpha_g \exp\left(-\frac{1}{2} (p - \mu_g)^T \Sigma_g^{-1} (p - \mu_g)\right) $$
    [S1]
3.  **SDF Estimation:** For a point $p$ visible from a training viewpoint, estimate the SDF value $\hat{f}(p)$ as the difference between the depth of $p$ and the depth in the corresponding rendered depth map at the projection of $p$ [S1].
4.  **Gradient Computation:** Compute the gradient of the estimated SDF, $\nabla \hat{f}_p$, at point $p$ [S1].
5.  **Normal Supervision Signal:**
    *   Obtain monocular normal estimates $\mathbf{n}_p$ for the training images using a pretrained neural network (e.g., Omnidata or MiDaS) [S1].
    *   Project the SDF gradients $\nabla \hat{f}_p$ into camera space using the world-to-view transform [S1].
    *   Obtain the values of these projected gradients at the corresponding pixel positions using the GS rasterizer, denoting the rasterized gradient as $\nabla \hat{f}_p$ [S1].
6.  **Regularization Loss:** Compute the normal regularization term $R(\hat{f})$ using the cosine similarity between the rasterized SDF gradient and the monocular normal:
    $$ R(\hat{f}) = \sum_{p \in P} \frac{|\nabla \hat{f}_p \cdot \mathbf{n}_p|}{\|\nabla \hat{f}_p\| \|\mathbf{n}_p\|} $$
    where $P$ is the set of pixel points in the training images [S1].
7.  **Total Loss:** The total loss for optimization is:
    $$ \mathcal{L} = \mathcal{L}_1 + \lambda_{\text{DSSIM}} \mathcal{L}_{\text{DSSIM}} + \lambda_r R(\hat{f}) $$
    where $\mathcal{L}_1$ is the L1 norm loss, $\mathcal{L}_{\text{DSSIM}}$ is the D-SSIM loss, and $\lambda_r$ is the weight for the normal regularization term [S1].
8.  **Adaptive Density Control:** Interleave optimization with adaptive density control: add Gaussians to empty areas or areas where a single Gaussian covers large parts of the scene; prune transparent Gaussians with opacities close to 0 [S1].
9.  **Opacity Regularization:** Apply entropy regularization for a short number of iterations to encourage opacities to be binary (avoiding semi-transparent Gaussians) to better represent a surface [S1].
10. **Mesh Extraction:** Extract a mesh from the optimized Gaussians by running Poisson reconstruction on points sampled on the Gaussians [S1].

**Parameters:**
*   $\lambda_{\text{DSSIM}}$: Weight for the D-SSIM loss term, typically set to 0.2 [S1].
*   $\lambda_r$: Weight for the normal regularization term $R(\hat{f})$, tuned per scene, typically between 0.1 and 0.4 [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_gaussians_with_normal_regularization(gaussians, images, cameras, gt_normals):
    """
    Optimizes 3D Gaussians using photometric and SDF gradient normal regularization.
    
    gaussians: List of Gaussian objects with attributes:
        - mu: (3,) mean position
        - R: (3,3) rotation matrix
        - S: (3,) scaling vector
        - alpha: float opacity
        - colors: color coefficients
    images: List of training images (H, W, 3)
    cameras: List of camera objects with 'world_to_view' matrix
    gt_normals: List of monocular normal maps (H, W, 3)
    
    Returns: Optimized list of Gaussians
    """
    # Hyperparameters
    lambda_dssim = 0.2
    lambda_r = 0.2  # Tuned per scene, typically 0.1-0.4
    num_entropy_iters = 100  # Short number of iterations for entropy regularization
    
    for iteration in range(total_iterations):
        loss_total = 0.0
        
        for img_idx, (image, camera, gt_normal) in enumerate(zip(images, cameras, gt_normals)):
            # 1. Standard Rendering
            rendered_color, rendered_depth = render_gaussians(gaussians, camera)
            
            # 2. Photometric Loss
            loss_l1 = compute_l1_loss(rendered_color, image)
            loss_dssim = compute_dssim_loss(rendered_color, image)
            
            # 3. SDF Gradient Normal Regularization
            # Estimate SDF gradient at pixel locations
            # Note: In practice, this requires differentiable depth rendering and gradient computation
            # Here we assume a helper function that computes the rasterized SDF gradient
            # based on the rendered depth map and the 3D positions of contributing Gaussians.
            sdf_gradients = compute_sdf_gradients(gaussians, camera, rendered_depth)
            
            # Project SDF gradients to camera space (if not already in view space)
            # The source states gradients are projected into camera space using world-to-view transform
            # and then rasterized. We assume sdf_gradients are already in the correct space for comparison
            # with gt_normal which is in camera space.
            
            # Compute cosine similarity loss
            # R(f_hat) = sum(|grad_f . n| / (||grad_f|| ||n||))
            grad_norms = np.linalg.norm(sdf_gradients, axis=-1, keepdims=True)
            normal_norms = np.linalg.norm(gt_normal, axis=-1, keepdims=True)
            
            # Avoid division by zero
            valid_mask = (grad_norms > 1e-6) & (normal_norms > 1e-6)
            
            dot_product = np.sum(sdf_gradients * gt_normal, axis=-1)
            cosine_sim = dot_product / (grad_norms * normal_norms)
            cosine_sim = np.clip(cosine_sim, -1.0, 1.0)
            
            # The loss term R(f_hat) uses absolute value of cosine similarity
            # to encourage alignment (gradient direction matches normal direction)
            # Note: The formula in [S1] uses |grad . n|, which is |cos_theta| * ||grad|| * ||n||
            # So the term inside the sum is |cos_theta|
            normal_loss_per_pixel = np.abs(cosine_sim)
            
            # Aggregate loss for this image
            # The source sums over P (pixel points). We can average or sum.
            # Assuming sum over valid pixels for consistency with the formula structure
            loss_normal = np.sum(normal_loss_per_pixel[valid_mask])
            
            # Total loss for this image
            loss_image = loss_l1 + lambda_dssim * loss_dssim + lambda_r * loss_normal
            loss_total += loss_image
            
        # 4. Backpropagation and Update
        loss_total.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        # 5. Adaptive Density Control
        if iteration % density_control_interval == 0:
            gaussians = adaptive_density_control(gaussians, cameras)
            
        # 6. Opacity Regularization (Entropy)
        if iteration < num_entropy_iters:
            opacity_loss = compute_entropy_loss(gaussians)
            opacity_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
    return gaussians

def compute_sdf_gradients(gaussians, camera, rendered_depth):
    """
    Computes the rasterized SDF gradient at each pixel.
    For a point p visible from a training viewpoint, the estimated SDF f_hat(p)
    is the difference between the depth of p and the depth in the corresponding
    rendered depth map at the projection of p.
    
    The gradient is computed by backpropagating through the depth rendering process
    or by finite differences on the rendered depth map if differentiable rendering
    of depth is available.
    
    This is a placeholder for the specific implementation details of SDF gradient
    computation which depends on the differentiable rasterizer used.
    """
    # The source states: "the gradients are projected into the camera space using
    # the world-to-view transform, after which their values at the corresponding
    # pixel positions are obtained using the GS rasterizer."
    # This implies we compute gradients in 3D space and then rasterize them.
    # However, the SDF is defined per pixel based on depth difference.
    # A common approach is to compute the gradient of the depth map itself,
    # but the source specifically mentions SDF gradient.
    
    # Given the complexity, we assume the differentiable rasterizer provides
    # the gradient of the rendered depth with respect to the Gaussian parameters,
    # which can be used to approximate the SDF gradient direction.
    # For the purpose of this article, we note that this step requires
    # a differentiable depth rasterizer.
    pass

def adaptive_density_control(gaussians, cameras):
    """
    Adds Gaussians to empty areas or areas where a single Gaussian covers
    large parts of the scene. Prunes transparent Gaussians.
    """
    # Implementation details for adaptive density control are standard in 3DGS
    # and not the focus of this specific regularization method.
    pass

def compute_entropy_loss(gaussians):
    """
    Encourages opacities to be binary.
    """
    # Entropy loss for opacity alpha
    # L_entropy = -alpha * log(alpha) - (1-alpha) * log(1-alpha)
    alphas = [g.alpha for g in gaussians]
    alphas = np.clip(alphas, 1e-6, 1-1e-6)
    entropy = -alphas * np.log(alphas) - (1-alphas) * np.log(1-alphas)
    return np.sum(entropy)
```

## Operating characteristics
*   **Time Complexity:** The method adds the overhead of computing SDF gradients and monocular normal supervision to the standard 3DGS optimization. The SDF gradient computation requires differentiable depth rendering, which is already part of the pipeline. The normal loss computation is $O(N \cdot H \cdot W)$ per iteration, similar to the photometric loss.
*   **Memory Complexity:** No significant additional memory overhead compared to standard 3DGS, as it reuses the rendered depth maps and normal maps.
*   **Performance:** The method improves rendering quality, particularly in regions with high curvature or fine detail, and enables better surface mesh extraction [S1]. It scores higher on photorealism metrics compared to other mesh-extracting rendering methods without compromising mesh quality [S1].
*   **Strengths:** Addresses the issue of imprecise geometry and noisy normals in photometric-only optimization [S1]. Facilitates better rendering and mesh reconstruction for downstream applications like video generation, animation, AR-VR, and gaming [S1].
*   **Limitations:** Relies on the quality of monocular normal estimation networks (e.g., Omnidata, MiDaS) [S1]. The SDF estimation is approximate and depends on the accuracy of the rendered depth maps [S1].
*   **When to use:** When high-quality surface mesh extraction is required from 3DGS, especially for scenes with complex geometry or fine details [S1].
*   **When not to use:** When real-time rendering is the primary concern and mesh extraction is not needed, as the additional regularization adds computational overhead [S1].

## Background
The method was proposed by Meenakshi Krishnan, Liam Fowl, and Ramani Duraiswami in 2025 [S1]. It builds on the original 3D Gaussian Splatting paper [1] and the SuGaR method [8], which also aims to extract meshes from Gaussians [S1]. The work was presented at ICASSP 2025 [S1].

## Sources
[S1] 3D Gaussian Splatting with Normal Information for Mesh Extraction and Improved Rendering, https://doi.org/10.1109/icasspw65056.2025.11011170, fetched 2026-10-26
