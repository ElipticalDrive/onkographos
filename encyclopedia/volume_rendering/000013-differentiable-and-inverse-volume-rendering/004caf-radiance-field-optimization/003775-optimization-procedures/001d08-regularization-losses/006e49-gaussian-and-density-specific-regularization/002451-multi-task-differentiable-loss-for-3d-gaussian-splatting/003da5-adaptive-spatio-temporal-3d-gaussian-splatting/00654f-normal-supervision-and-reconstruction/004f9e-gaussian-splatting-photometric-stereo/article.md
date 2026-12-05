# Gaussian Splatting Photometric Stereo

Also called: GS-PS

## Overview
Gaussian Splatting Photometric Stereo (GS-PS) is a calibrated photometric stereo method that represents the scene exclusively using 3D Gaussian primitives to estimate surface normals and albedo [S1][S2, unofficial]. It solves the inverse problem of recovering geometry from multi-light images by optimizing Gaussian parameters (position, covariance, color, opacity) to minimize a combined loss of photometric error and normal alignment [S2, unofficial]. Unlike deep learning-based methods that predict normals directly from images, GS-PS optimizes an explicit physical image formation model, offering greater explainability and geometric interpretability of the optimized parameters [S1][S2, unofficial].

## How it works
**Inputs:** A set of $N$ calibrated images of a static scene taken under different known light directions [S1][S2, unofficial]. The camera intrinsics and extrinsics, as well as the light source directions for each image, are required [S1][S2, unofficial].
**Outputs:** A set of 3D Gaussians representing the scene, where each Gaussian $i$ is defined by:
- Mean position $\boldsymbol{\mu}_i \in \mathbb{R}^3$ [S1][S2, unofficial]
- Covariance matrix $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$ (or rotation $\mathbf{R}_i$ and scale $\mathbf{s}_i$) [S1][S2, unofficial]
- Opacity $\alpha_i \in [0, 1]$ [S1][S2, unofficial]
- Color $\mathbf{c}_i$ (often represented via spherical harmonics for view-dependent effects, though albedo is the primary target) [S1][S2, unofficial]
- Surface normal $\mathbf{n}_i \in \mathbb{R}^3$ (unit vector) [S1][S2, unofficial]

**Data Structures:** The scene is stored as a list or array of Gaussian primitives [S1][S2, unofficial]. Each primitive contains the fields listed above [S1][S2, unofficial]. The rendering engine sorts Gaussians by depth in view space for alpha blending [S1][S2, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Initialize a set of 3D Gaussians [S1][S2, unofficial]. Each Gaussian is assigned an initial normal, often derived from the local surface geometry of the initialization point cloud or set to a default orientation [S2, unofficial].
2.  **Normal Rendering:** For a given camera view and lighting condition, render a normal map $\hat{\mathbf{n}}_{uv}$ and an albedo/color map [S2, unofficial]. The standard Gaussian Splatting renderer is augmented to output normals [S2, unofficial]. For each pixel $(u,v)$, the rendered normal is computed by alpha-blending the normals of contributing Gaussians in depth order:
    $$ \hat{\mathbf{n}}_{uv} = \sum_{i}^{N} \mathbf{n}_{i} \alpha_{i} \prod_{j=1}^{i-1} (1-\alpha_{j}) $$
    where $\mathbf{n}_i$ is the normal of the $i$-th Gaussian, $\alpha_i$ is its opacity, and the product term represents the transparency of preceding Gaussians [S2, unofficial]. The denominator normalizes the accumulated normal vector [G].
3.  **Photometric Rendering:** Render the RGB image $\hat{\mathbf{I}}_{uv}$ for the current view and light direction [S2, unofficial]. The color of each Gaussian is modulated by the lighting model [S2, unofficial]. For a Lambertian surface, the intensity is proportional to the dot product of the surface normal $\mathbf{n}_i$ and the light direction $\mathbf{l}_k$ [S2, unofficial]:
    $$ \hat{\mathbf{I}}_{uv} = \sum_{i}^{N} \mathbf{c}_{i} \max(0, \mathbf{n}_i \cdot \mathbf{l}_k) \alpha_{i} \prod_{j=1}^{i-1} (1-\alpha_{j}) $$
    where $\mathbf{c}_i$ is the albedo of the Gaussian and $\mathbf{l}_k$ is the direction of the $k$-th light source [S2, unofficial]. The composite image from multiple inputs is often defined as the maximum intensity across views: $c(x, y) = \max\{I_1 (x, y), I_2 (x, y), \dots , I_n (x, y)\}$ [S2, unofficial].
4.  **Target Normal Generation:** Compute a target normal map $\mathbf{n}_{uv}$ from an external source [S1][S2, unofficial]. This is derived from the gradient of a depth map [S1][S2, unofficial].
5.  **Loss Calculation:** Compute the total loss $\mathcal{L}$:
    $$ \mathcal{L} = \mathcal{L}_c + \lambda \mathcal{L}_n $$
    where:
    - $\mathcal{L}_c$ is the photometric loss, typically the L1 loss between the rendered image $\hat{\mathbf{I}}$ and the ground truth image $\mathbf{I}_{gt}$: $\mathcal{L}_c = \|\hat{\mathbf{I}} - \mathbf{I}_{gt}\|_1$ [S1][S2, unofficial].
    - $\mathcal{L}_n$ is the normal regularization loss, measuring the alignment between the rendered normal $\hat{\mathbf{n}}_{uv}$ and the target normal $\mathbf{n}_{uv}$ [S1][S2, unofficial]. This is implemented as a cosine distance or similarity loss: $\mathcal{L}_n = 1 - \hat{\mathbf{n}}_{uv} \cdot \mathbf{n}_{uv}$ [S1][S2, unofficial].
    - $\lambda$ is the weighting factor for the normal regularization term [S1].
6.  **Optimization:** Update Gaussian parameters (position $\boldsymbol{\mu}_i$, covariance $\boldsymbol{\Sigma}_i$, color $\mathbf{c}_i$, opacity $\alpha_i$, and normal $\mathbf{n}_i$) using gradient descent [S1][S2, unofficial]. The exclusive use of Gaussians in the rendering engine allows for efficient gradient calculation [S1][S2, unofficial].
7.  **Adaptive Density Control:** During optimization, evolve the number of Gaussians [S1][S2, unofficial]:
    - **Pruning:** Remove Gaussians that are too large or have opacity below a threshold [S1][S2, unofficial].
    - **Cloning/Splitting:** Clone or split Gaussians when more detail is required [S1][S2, unofficial]. This follows the standard 3DGS densification strategy [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gsps_optimize(gaussians, images, light_directions, camera_intrinsics, camera_extrinsics, target_normals, lambda_normal, num_iterations):
    """
    Optimizes 3D Gaussians for photometric stereo using gradient descent.
    gaussians: List of dicts with keys 'mu', 'cov', 'alpha', 'color', 'normal'
    images: List of RGB images (H, W, 3)
    light_directions: List of light direction vectors (3,)
    camera_intrinsics: 3x3 matrix
    camera_extrinsics: 4x4 view matrix
    target_normals: List of target normal maps (H, W, 3)
    lambda_normal: Weight for normal loss
    num_iterations: Total optimization steps
    Returns: Optimized list of Gaussians
    """
    import math
    import numpy as np
    
    # Initialize optimizer state (simple SGD momentum for demonstration)
    velocities = {k: np.zeros_like(g[k]) for g in gaussians for k in ['mu', 'cov', 'alpha', 'color', 'normal']}
    lr = 0.001
    momentum = 0.9
    
    for iteration in range(num_iterations):
        idx = iteration % len(images)
        img = images[idx]
        light_dir = light_directions[idx]
        gt_normal = target_normals[idx]
        H, W = img.shape[:2]
        
        rendered_rgb, rendered_normal = render_gaussians(gaussians, camera_intrinsics, camera_extrinsics, light_dir, H, W)
        
        # Photometric Loss (L1)
        loss_photometric = np.mean(np.abs(rendered_rgb - img))
        
        # Normal Loss (Cosine Distance)
        rendered_normal_norm = normalize(rendered_normal)
        gt_normal_norm = normalize(gt_normal)
        dot_product = np.sum(rendered_normal_norm * gt_normal_norm, axis=-1)
        dot_product = np.clip(dot_product, -1.0, 1.0)
        loss_normal = np.mean(1.0 - dot_product)
        
        # Total Loss
        loss = loss_photometric + lambda_normal * loss_normal
        
        # Compute gradients (simulated via autograd in practice, here shown conceptually)
        # In a real implementation, gradients flow through render_gaussians
        grads = compute_gradients(loss, gaussians)
        
        # Update parameters
        for i, g in enumerate(gaussians):
            for k in ['mu', 'cov', 'alpha', 'color', 'normal']:
                velocities[i][k] = momentum * velocities[i][k] - lr * grads[i][k]
                g[k] = g[k] + velocities[i][k]
                
        # Adaptive Density Control (every 100 iterations)
        if iteration % 100 == 0:
            gaussians = prune_gaussians(gaussians, opacity_threshold=0.005, size_threshold=0.01)
            gaussians = densify_gaussians(gaussians, grad_threshold=0.0002)
            
    return gaussians

def render_gaussians(gaussians, K, W2C, light_dir, H, W):
    """Renders RGB and Normal maps using 3D Gaussian Splatting."""
    import numpy as np
    
    rendered_rgb = np.zeros((H, W, 3))
    rendered_normal = np.zeros((H, W, 3))
    transmittance = np.ones((H, W))
    
    # Transform centers to view space
    view_mu = np.array([transform_point(g['mu'], W2C) for g in gaussians])
    sorted_idx = np.argsort(view_mu[:, 2])[::-1]
    
    for i in sorted_idx:
        g = gaussians[i]
        screen_pos = project_2d(g['mu'], K, W2C)
        cov_2d = compute_2d_cov(g['cov'], K, W2C, screen_pos)
        bbox = get_bounding_box(screen_pos, cov_2d)
        
        for u in range(max(0, int(bbox[0])), min(W, int(bbox[2]))):
            for v in range(max(0, int(bbox[1])), min(H, int(bbox[3]))):
                dist = np.array([u - screen_pos[0], v - screen_pos[1]])
                sigma = np.exp(-0.5 * dist @ np.linalg.inv(cov_2d) @ dist)
                alpha_contrib = g['alpha'] * sigma
                
                T_prev = transmittance[v, u]
                alpha_final = alpha_contrib * T_prev
                
                # Lambertian shading
                shading = max(0.0, np.dot(g['normal'], light_dir))
                
                # Alpha-blend color
                rendered_rgb[v, u] += g['color'] * shading * alpha_final
                
                # Alpha-blend normal
                rendered_normal[v, u] += g['normal'] * alpha_final
                
                transmittance[v, u] *= (1 - alpha_contrib)
                
    # Normalize accumulated normal
    valid = transmittance < 0.99
    rendered_normal[valid] /= (1 - transmittance[valid, np.newaxis])
    rendered_normal = normalize(rendered_normal)
    
    return rendered_rgb, rendered_normal

def transform_point(p, W2C):
    import numpy as np
    p_h = np.append(p, 1.0)
    return (W2C @ p_h)[:3]

def project_2d(p, K, W2C):
    import numpy as np
    p_view = transform_point(p, W2C)
    p_cam = np.array([p_view[0], p_view[1], p_view[2]])
    p_proj = K @ p_cam
    return p_proj[:2] / p_proj[2]

def compute_2d_cov(cov_3d, K, W2C, screen_pos):
    import numpy as np
    # Standard 3DGS 2D covariance projection
    T = W2C[:3, :3]
    J = np.zeros((2, 3))
    J[0, 0] = K[0, 0] / screen_pos[2]
    J[0, 2] = -K[0, 0] * screen_pos[0] / (screen_pos[2]**2)
    J[1, 1] = K[1, 1] / screen_pos[2]
    J[1, 2] = -K[1, 1] * screen_pos[1] / (screen_pos[2]**2)
    W = J @ T
    return W @ cov_3d @ W.T

def get_bounding_box(center, cov_2d):
    import numpy as np
    eigenvalues = np.linalg.eigvals(cov_2d)
    radius = 3.0 * np.sqrt(np.max(eigenvalues))
    return [center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius]

def normalize(v):
    import numpy as np
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-8)
    return v / norm

def compute_gradients(loss, gaussians):
    # Placeholder for autograd engine; in practice, gradients are computed automatically
    return [{k: np.zeros_like(g[k]) for k in g} for g in gaussians]

def prune_gaussians(gaussians, opacity_threshold, size_threshold):
    import numpy as np
    return [g for g in gaussians if g['alpha'] >= opacity_threshold and np.trace(g['cov']) <= size_threshold]

def densify_gaussians(gaussians, grad_threshold):
    # Placeholder for standard 3DGS clone/split logic
    return gaussians
```

## Subtopics

### Optimization with Stochastic Solids
This variant optimizes scenes using photometric loss, normal consistency loss, and multi-view regularization [S3, unofficial]. It retains the standard Gaussian Splatting approximation for RGB and normals but computes depth using a stochastic solid method (Eq. 10 in [S3, unofficial]) to provide denser supervision for optimization [S3, unofficial]. This approach significantly improves shape reconstruction accuracy compared to standard Gaussian Splatting [S3, unofficial]. Experiments are evaluated using half-resolution images [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:** The method relies on the standard 3D Gaussian Splatting rendering pipeline, which is $O(N)$ per pixel where $N$ is the number of Gaussians [S3, unofficial]. Optimization time is comparable to standard 3DGS, though the addition of normal rendering and loss computation adds overhead [S3, unofficial]. Fully volumetric rendering for all modalities is computationally expensive, justifying the use of Gaussian approximations for RGB and normals [S3, unofficial].
**Measured Performance:** On the DiliGenT dataset (Lambertian objects Bear, Cat, Pot1), GS-PS achieved mean angular errors of 8.13° (Cat), 10.11° (Bear), and 4.12° (Pot1) [S2, unofficial]. Note: [S1] reports slightly different values for Cat (8.26°), Bear (8.39°), and Pot1 (6.41°), likely due to different experimental setups or versions [S1]. Compared to baselines like Woodham [12] (Cat: 8.41°, Bear: 8.39°, Pot1: 8.89°), GS-PS performs competitively [S2, unofficial]. Deep learning methods like DANINet [7] and Uni MS-PS [2] achieve lower errors (e.g., DANINet: Cat 4.73°, Bear 4.11°, Pot1 6.41°) [S2, unofficial].
**Strengths:** High explainability due to explicit physical model and geometric interpretation of parameters [S1][S2, unofficial]. Efficient gradient calculation via differentiable rasterization [S1][S2, unofficial].
**Limitations:** Does not account for cast shadows, leading to high angular errors in shadowed regions [S1][S2, unofficial]. Performance on non-Lambertian materials is not explicitly detailed, though specular handling is mentioned as a future direction [S1].

## Background
The method builds on the 3D Gaussian Splatting technique by Kerbl et al. [5] (2023) [S1]. Photometric stereo itself dates back to Woodham [12] (1980) [S1]. GS-PS adapts the explicit, differentiable nature of 3DGS to the classical photometric stereo problem, allowing for joint optimization of geometry and appearance [S1][S2, unofficial].

## Sources
[S1] Photometric Stereo Using Gaussian Splatting And Inverse Rendering, https://hal.science/hal-05553367v1, fetched 2026-10-26
[S2] Stéréophotométrie par Gaussian Splatting et rendu inverse, https://hal.science/hal-05151330v1, fetched 2026-10-26 (unofficial)
[S3] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)
