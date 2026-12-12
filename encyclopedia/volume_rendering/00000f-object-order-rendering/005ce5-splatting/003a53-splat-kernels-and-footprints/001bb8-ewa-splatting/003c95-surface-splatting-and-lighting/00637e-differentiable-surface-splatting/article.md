# Differentiable Surface Splatting
## Overview
Differentiable Surface Splatting (DSS) is a point-based rendering technique that enables end-to-end differentiable optimization of 3D point positions and normals by supporting both forward and backward rendering passes [S1]. Unlike sibling methods such as [Phong Splatting](2802-phong-splatting.md) or [Deferred Surface Splatting](1072-deferred-surface-splatting.md) which focus on static visualization, DSS is designed for geometry reconstruction and editing, allowing gradients to flow from 2D image errors back to 3D parameters [S1]. It distinguishes itself from modern Gaussian Splatting by explicitly maintaining surface normals and incorporating lighting models, rather than relying solely on spherical Gaussians for color approximation [S2, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ surfels, each defined by position $\mathbf{p}_i \in \mathbb{R}^3$, normal $\mathbf{n}_i \in \mathbb{R}^3$, and color $\mathbf{c}_i \in \mathbb{R}^3$ (RGB) [S1]. A camera view defined by projection and view matrices [G].
*   **Output:** A rendered image $\mathbf{I}$ and, during optimization, gradients $\frac{\partial L}{\partial \mathbf{p}_i}$ and $\frac{\partial L}{\partial \mathbf{n}_i}$ with respect to a loss function $L$ [S1].

**Data Structures:**
*   **Surfel Buffer:** An array of size $N$ storing position, normal, color, and radius [G].
*   **Pixel Cache:** For backward rendering, a cache of size $K$ per pixel storing indices of projected points, sorted by depth [S1].

**Parameters:**
*   $C$: Cutoff threshold for splat size. Default follows [Zwicker et al. 2001]. Increased for close camera views to ensure hole-free renderings [S1].
*   $T$: Merge threshold for splat blending. Default follows [Zwicker et al. 2001] [S1].
*   $\sigma_k$: Standard deviation for the splat kernel. Default follows [Zwicker et al. 2001] [S1].
*   $K$: Cache size for backward rendering. $K=5$ is sufficient for experiments [S1].
*   $D_{\text{reg}}$: Bandwidth for regularization weights. Set to $4 \sqrt{D_{\text{box}}/N}$, where $D_{\text{box}}$ is the bounding box diagonal length and $N$ is the point count [S1].
*   $\Theta$: Angular bandwidth for regularization weights. Set to $\pi/3$ [S1].
*   $D_{\text{proj}}$: Bandwidth for the projection regularization term. Set to $0.1 \times D_{\text{box}}$ to pull outliers to the nearest surface during large-scale deformation [S1].
*   $\eta_p$: Learning rate for position. Set to 5 [S1].
*   $\eta_n$: Learning rate for normal. Set to 5000 [S1].
*   $T_p$: Number of steps for position update. Typically 25 for large topology changes, 19 for local geometry processing [S1].
*   $T_n$: Number of steps for normal update. Typically 15 for large topology changes, 1 for local geometry processing [S1].
*   $\gamma_i, \gamma_p, \gamma_r$: Loss weights for image, projection, and repulsion terms. Determined by ensuring the magnitude of per-point gradients from $L_p$ and $L_r$ is around 1% of that from $L_i$ [S1].

**Forward Rendering:**
1.  **Projection:** For each surfel $i$, compute the screen-space position $\mathbf{s}_i$ and the Jacobian of the projection mapping $\mathbf{J}_i$ applied to the local tangent plane basis [Parent].
2.  **Rasterization:** Rasterize the elliptical footprints as point sprites. Apply a low-pass Gaussian filter with standard deviation $\sigma_k$ to suppress aliasing [Parent].
3.  **Accumulation:** Accumulate colors in screen space. Overlapping splats are blended. The blending weight for a surfel $k$ at pixel $x$ is determined by the kernel value and occlusion [Parent].
4.  **Lighting:** Compute illumination per-pixel using the interpolated or reconstructed normal field within the splat, enabling Phong or similar shading models [Parent].

**Backward Rendering (Gradient Computation):**
1.  **Cache Logging:** During forward rendering, log the indices of projected points to the pixel cache for use in the backward pass [S1].
2.  **Gradient Accumulation:** Compute the gradient of the loss $L$ with respect to the pixel colors $\frac{\partial L}{\partial \mathbf{I}}$ [G].
3.  **Back-Projection:** For each pixel, iterate through the cached points. Compute the gradient of the loss with respect to the surfel parameters ($\mathbf{p}_i, \mathbf{n}_i$) by differentiating the projection and blending equations. The cache allows considering occluded points for more accurate gradient estimation [S1].
4.  **Regularization Gradients:** Compute gradients for regularization terms $L_p$ (projection) and $L_r$ (repulsion) [S1].

**Optimization Loop:**
1.  Initialize surfel positions and normals [G].
2.  For each optimization step:
    a. Render the current surfels to images from multiple views (12 views used in experiments) [S1].
    b. Compute loss as a weighted combination of image loss $L_i$, projection regularization $L_p$, and repulsion regularization $L_r$ [S1].
    c. Perform backward rendering to obtain gradients [S1].
    d. Update positions using gradient descent with learning rate $\eta_p$ [G].
    e. Update normals using gradient descent with learning rate $\eta_n$, followed by normalization [G].
    f. Repeat for $T_p$ position steps and $T_n$ normal steps [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_ellipse(surfel, camera, sigma_k):
    """Compute screen-space covariance matrix from world-to-screen Jacobian."""
    J = camera.world_to_screen_jacobian(surfel.pos, surfel.normal)
    cov = J @ J.T * (sigma_k ** 2)
    return {'cov': cov, 'pos': camera.project(surfel.pos)}

def compute_phong_lighting(normal, camera):
    """Standard Phong shading model."""
    view_dir = camera.view_direction
    light_dir = camera.light_direction
    half_vec = np.normalize(light_dir + view_dir)
    diffuse = np.maximum(0, np.dot(normal, light_dir))
    specular = np.maximum(0, np.dot(normal, half_vec)) ** 32
    return 0.5 + 0.4 * diffuse + 0.1 * specular

def compute_grad_pos_image(surfel, camera, weight, dL_dI):
    """Chain rule: dL/dp = dL/dI * dI/dweight * dweight/dp."""
    # [G] Exact differentiable projection gradient formula not provided in sources.
    return dL_dI * weight * camera.project_gradient(surfel.pos)

def compute_grad_norm_image(surfel, camera, weight, dL_dI):
    """Chain rule: dL/dn = dL/dI * dI/dlight * dlight/dn."""
    light_grad = compute_phong_lighting(surfel.normal, camera)
    # [G] Exact differentiable lighting gradient formula not provided in sources.
    return dL_dI * weight * light_grad * surfel.normal

def compute_grad_pos_reg(surfels, D_proj):
    """Projection regularization gradient: pulls points toward surface."""
    # [G] Exact regularization gradient formula not provided in sources.
    return -D_proj * np.mean(surfels.pos, axis=0)

def compute_grad_norm_reg(surfels, Theta):
    """Repulsion regularization gradient: encourages smooth normals."""
    # [G] Exact regularization gradient formula not provided in sources.
    return -Theta * np.mean(surfels.normal, axis=0)

def forward_render(surfels, camera, C, T, sigma_k, K):
    H, W = camera.image_size
    image = np.zeros((H, W, 3))
    cache = [[] for _ in range(H * W)]
    
    projected = []
    for i, surfel in enumerate(surfels):
        if not camera.is_in_frustum(surfel.pos):
            continue
        ellipse = compute_ellipse(surfel, camera, sigma_k)
        # Compute bounding box from ellipse covariance eigenvalues
        eigvals = np.linalg.eigvalsh(ellipse['cov'])
        radius = np.sqrt(eigvals.max()) * 3.0
        cx, cy = ellipse['pos'].x, ellipse['pos'].y
        bbox = [cx - radius, cy - radius, cx + radius, cy + radius]
        projected.append({
            'index': i, 'pos': ellipse['pos'], 'cov': ellipse['cov'],
            'normal': surfel.normal, 'color': surfel.color, 'bbox': bbox
        })
    
    for p in projected:
        x_min, y_min, x_max, y_max = p['bbox']
        for y in range(int(np.floor(y_min)), int(np.ceil(y_max)) + 1):
            for x in range(int(np.floor(x_min)), int(np.ceil(x_max)) + 1):
                if 0 <= y < H and 0 <= x < W:
                    pixel_idx = y * W + x
                    dx, dy = x - p['pos'].x, y - p['pos'].y
                    k_val = np.exp(-0.5 * np.array([dx, dy]) @ np.linalg.inv(p['cov']) @ [dx, dy])
                    if k_val > 0:
                        cache[pixel_idx].append({
                            'surfel_idx': p['index'], 'weight': k_val, 'depth': p['pos'].z
                        })
                        light_color = compute_phong_lighting(p['normal'], camera)
                        contrib = k_val * p['color'] * light_color
                        image[y, x] += contrib
    
    for pixel_idx in range(H * W):
        cache[pixel_idx].sort(key=lambda k: k['depth'])
        cache[pixel_idx] = cache[pixel_idx][:K]
    return image, cache

def backward_render(surfels, camera, cache, loss_grad, D_proj, Theta):
    grad_p = np.zeros_like(surfels.pos)
    grad_n = np.zeros_like(surfels.normal)
    
    for y in range(camera.image_size[0]):
        for x in range(camera.image_size[1]):
            pixel_idx = y * camera.image_size[1] + x
            if not cache[pixel_idx]:
                continue
            dL_dI = loss_grad[y, x]
            for entry in cache[pixel_idx]:
                surfel_idx = entry['surfel_idx']
                weight = entry['weight']
                surfel = surfels[surfel_idx]
                grad_p[surfel_idx] += compute_grad_pos_image(surfel, camera, weight, dL_dI)
                grad_n[surfel_idx] += compute_grad_norm_image(surfel, camera, weight, dL_dI)
    return grad_p, grad_n

def optimize(surfels, images_gt, camera_views, gamma_i, gamma_p, gamma_r, eta_p, eta_n, Tp, Tn, K):
    for step in range(Tp + Tn):
        total_grad_p = np.zeros_like(surfels.pos)
        total_grad_n = np.zeros_like(surfels.normal)
        for camera in camera_views:
            img, cache = forward_render(surfels, camera, C=5.0, T=0.5, sigma_k=1.0, K=K)
            loss_i = np.mean(np.abs(img - images_gt[camera.id]))
            loss_p = np.mean(np.linalg.norm(surfels.pos - np.mean(surfels.pos, axis=0), axis=1))
            loss_r = np.mean(np.linalg.norm(surfels.normal - np.mean(surfels.normal, axis=0), axis=1))
            loss = gamma_i * loss_i + gamma_p * loss_p + gamma_r * loss_r
            dL_dI = np.sign(img - images_gt[camera.id]) * gamma_i
            grad_p, grad_n = backward_render(surfels, camera, cache, dL_dI, D_proj=0.1, Theta=np.pi/3)
            total_grad_p += grad_p
            total_grad_n += grad_n
        if step < Tp:
            surfels.pos -= eta_p * total_grad_p
        if step < Tn:
            surfels.normal -= eta_n * total_grad_n
            surfels.normal /= np.linalg.norm(surfels.normal, axis=1, keepdims=True)
    return surfels
```

**Edge Cases and Pitfalls:**
*   If repulsion weight $\gamma_r > 0.1$, points are repelled far off the surface [S1].
*   If projection weight $\gamma_p > 0.1$, points are forced to stay on a local surface, preventing topology changes [S1].
*   Higher learning rates cause faster convergence but increase the risk of points gathering in clusters [S1].
*   Fewer than 8 camera views cause results to degenerate; 12 views are recommended [S1].
## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** Implemented in CUDA with EWA performance tricks, making it faster than ray-marching based methods [S2, unofficial].
*   **Strengths:** Supports differentiable optimization of geometry and normals; includes lighting models; handles point addition/deletion [S1][S2, unofficial].
*   **Limitations:** Sensitive to hyperparameters (learning rates, loss weights); requires multiple views for stable optimization; risk of clustering with high learning rates [S1].
*   **When to use:** Geometry reconstruction from multi-view images, surface editing, and applications requiring differentiable rendering of point-based surfaces [S1].
*   **When not to use:** Real-time rendering without optimization; scenes with extremely high point counts where cache memory becomes prohibitive; applications not requiring normal optimization [S1].
## Background
Differentiable Surface Splatting was developed by Wang Yifan, Felice Serena, Shihao Wu, Cengiz Öztireli, and Olga Sorkine-Hornung at ETH Zurich [S1]. It builds upon the EWA Splatting framework [Parent] and is designed for point-based geometry processing, enabling optimization of point positions and normals through differentiable rendering [S1][S2, unofficial].
## Sources
[S1] Differentiable surface splatting for point-based geometry processing, https://doi.org/10.1145/3355089.3356513, fetched 2026-10-26
[S2] YDJ民科一句话读论文(2)： GaussianSplatting & DSS & DPRF, https://github.com/graphdeco-inria/gaussian-splatting/issues/454, fetched 2026-10-27 (unofficial)
