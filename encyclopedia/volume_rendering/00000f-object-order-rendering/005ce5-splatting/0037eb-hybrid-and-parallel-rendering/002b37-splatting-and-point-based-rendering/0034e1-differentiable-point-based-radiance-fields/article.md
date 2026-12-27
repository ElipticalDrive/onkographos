# Differentiable Point-Based Radiance Fields

Also called: DPBF, Differentiable Splatting, Point Radiance Fields, Point-Based Radiance Fields

## Overview
Differentiable Point-Based Radiance Fields (DPBF) is a scene representation that models radiance using a point cloud augmented with local spherical harmonic coefficients per point, enabling efficient view synthesis via differentiable splat rendering [S1]. It solves the problem of slow training and high memory usage inherent in coordinate-MLP based approaches (like NeRF) by replacing volumetric ray marching with a single forward-pass splat-based rasterization [S1]. Unlike its siblings, DPBF is network-free, optimizing point positions and appearance attributes directly without learned priors or separate geometry networks, resulting in training speeds up to 300x faster than NeRF and memory usage under 10 MB for static scenes [S1].

## How it works
**Inputs:** A set of $N$ training images $I^j$ with known camera intrinsics and extrinsics, and binary object masks for each image defining the visual hull [S1].
**Outputs:** A rendered image $\hat{I}^j$ for any novel view, and an optimized point cloud representation [S1].

**Data Structures:**
*   **Point Cloud:** A list of $M$ points. Each point $i$ stores:
    *   Position $p_i \in \mathbb{R}^3$ (movable xyz coordinates) [S2, unofficial].
    *   Spherical Harmonic (SH) coefficients $h_{i,lm}$ for $l \in [0, l_{max}]$ and $m \in [-l, l]$ [S1].
*   **Splatting Radius:** A scalar $r$ defining the Gaussian kernel width [S1].
*   **Rasterization Limit:** An integer $n$ limiting the number of points considered per pixel [S1].

**Parameters:**
*   Splatting radius $r = 0.008$ [S1].
*   Maximum number of points per pixel $n = 15$ [S1].
*   Maximum SH degree $l_{max} = 2$ [S1].
*   TV weight $\lambda_{TV} = 0.01$ [S1].
*   Learning rate decay factor: $0.93$ per epoch [S1].
*   Total epochs: $20$ [S1].
*   Initial learning rates: $3 \times 10^{-3}$ for SH coefficients, $8 \times 10^{-4}$ for positions [S1].

**Algorithm Steps:**

1.  **Initialization:**
    *   Initialize point positions using rejection sampling within the visual hull: uniformly sample random 3D points, project them into each training image, and keep only points that fall within all object masks [S1].
    *   Initialize SH coefficients by sampling from a normal distribution with zero mean and standard deviation 1 [S1].

2.  **Rendering (Differentiable Splat Rendering):**
    For each pixel $u$ in image $j$:
    *   Identify candidate points within a maximum distance of $u$ with non-negligible opacity [S1].
    *   Compute opacity $\alpha^j_i(u)$ for each point $i$ using a Gaussian kernel:
        $$ \alpha^j_i(u) = \frac{1}{\sqrt{2\pi r^2}} e^{-\frac{\|p^j_i - u\|^2}{2r^2}} $$
        where $p^j_i$ is the 2D projection of point $i$ in image $j$ [S1].
    *   Sort candidate points by z-distance (front-to-back) [S1].
    *   Compute the net contribution $A^j_i(u)$ of the $i$-th point:
        $$ A^j_i(u) = \alpha^j_i(u) \prod_{k=1}^{i-1} (1 - \alpha^j_k(u)) $$
        where points are sorted front-to-back [S1].
    *   Compute per-point color $c_i$ using SH coefficients and view direction $v_i$:
        $$ c_i = \sum_{l=0}^{l_{max}} \sum_{m=-l}^{l} h_{i,lm} Y_{lm}(v_i) $$
        where $Y_{lm}$ are spherical harmonic basis functions [S1].
    *   Compute final pixel color via alpha blending:
        $$ \hat{I}^j(u) = \sum_{i=1}^{n} A^j_i(u) c_i $$
        where $n$ is the number of sorted points considered (up to rasterization limit) [S1].

3.  **Training (Optimization):**
    *   Compute loss $L$:
        $$ L = \sum_{j=1}^{N} ||I^j - \hat{I}^j||^2_2 + \lambda_{TV} TV(\hat{I}^j) $$
        where $TV(\cdot) = |\nabla_x \cdot|_1 + |\nabla_y \cdot|_1$ is the anisotropic total variation penalty [S1].
    *   Update point positions and SH coefficients using stochastic gradient descent with the specified learning rates and decay [S1].

4.  **Coarse-to-Fine Updates (Hybrid Strategy):**
    Repeat the following stages twice [S1]:
    *   **Voxel-based Point Cloud Reduction:** Assume voxel discretization. For each voxel, aggregate all points inside by averaging their position and SH coefficients into a single point. This avoids dense point clusters [S1].
    *   **Outlier Removal:** For each point, compute the distance to its neighbors and the standard deviation of these distances. Filter out outliers whose standard deviation exceeds a threshold [S1].
    *   **Point Generation:** Insert new points by generating one new point for each existing point. Set all parameters (including position) to the average of the point’s nearest $K$ neighbors [S1].

5.  **Refinement:**
    *   Fine-tune the model with half of the original learning rate [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def render_dpbf(points, sh_coeffs, camera_intrinsics, camera_extrinsics, masks, r=0.008, n=15, l_max=2):
    """
    Render an image from a point cloud using differentiable splatting.
    
    Args:
        points: Tensor of shape (M, 3), point positions.
        sh_coeffs: Tensor of shape (M, L, 3), SH coefficients (L = (l_max+1)^2).
        camera_intrinsics: Camera intrinsic matrix.
        camera_extrinsics: Camera extrinsic matrix.
        masks: Tensor of shape (H, W), binary mask of the object.
        r: Splatting radius.
        n: Max points per pixel.
        l_max: Max spherical harmonic degree.
        
    Returns:
        rendered_image: Tensor of shape (H, W, 3).
    """
    # 1. Project points to 2D
    # p_world: (M, 3)
    # p_cam = R @ p_world + t
    # p_img = K @ p_cam
    # Normalize to pixel coordinates
    p_cam = apply_extrinsics(points, camera_extrinsics)
    p_img = apply_intrinsics(p_cam, camera_intrinsics)
    
    # 2. Compute Opacity
    # Distance from pixel center to projected point
    # We iterate over pixels or use vectorized operations
    # For simplicity, assume we compute alpha for all points for all pixels
    # alpha_ij: (M, H, W)
    dist_sq = torch.sum((p_img.unsqueeze(-1).unsqueeze(-1) - pixel_centers.unsqueeze(0).unsqueeze(0))**2, dim=2)
    alpha = torch.exp(-dist_sq / (2 * r**2)) / (2 * torch.pi * r**2)
    
    # 3. Sort points by depth for each pixel
    # Get depths for each point
    depths = p_cam[:, 2] # (M,)
    # Sort indices for each pixel
    # This is complex to vectorize fully without CUDA, but conceptually:
    # sorted_indices: (H, W, n)
    sorted_indices = get_sorted_indices_by_depth(alpha, depths, n)
    
    # 4. Compute Net Contribution A_i(u)
    # A_i = alpha_i * product(1 - alpha_k) for k < i
    # This requires sequential computation per pixel
    A = compute_alpha_blend(alpha, sorted_indices)
    
    # 5. Compute Color c_i
    # View direction v_i for each point relative to camera
    view_dirs = compute_view_directions(points, camera_extrinsics)
    # Evaluate SH
    # sh_coeffs: (M, L, 3)
    # Y_lm: (M, L)
    Y_lm = evaluate_spherical_harmonics(view_dirs, l_max)
    colors = torch.matmul(Y_lm, sh_coeffs) # (M, 3)
    
    # 6. Render
    # I(u) = sum(A_i(u) * c_i)
    # Gather colors for sorted points
    sorted_colors = gather(colors, sorted_indices) # (H, W, n, 3)
    sorted_A = gather(A, sorted_indices) # (H, W, n)
    
    rendered_image = torch.sum(sorted_A.unsqueeze(-1) * sorted_colors, dim=2)
    
    # Optional: Apply mask to background
    # rendered_image = rendered_image * masks.unsqueeze(-1)
    
    return rendered_image

def train_dpbf(points, sh_coeffs, images, masks, lr_pos=8e-4, lr_sh=3e-3, lambda_tv=0.01, epochs=20):
    """
    Train DPBF using coarse-to-fine updates.
    """
    optimizer_pos = torch.optim.Adam([points], lr=lr_pos)
    optimizer_sh = torch.optim.Adam([sh_coeffs], lr=lr_sh)
    
    for epoch in range(epochs):
        # Decay learning rates
        lr_pos *= 0.93
        lr_sh *= 0.93
        optimizer_pos.param_groups[0]['lr'] = lr_pos
        optimizer_sh.param_groups[0]['lr'] = lr_sh
        
        # Forward pass
        rendered = render_dpbf(points, sh_coeffs, ...)
        
        # Loss
        mse_loss = torch.mean((images - rendered)**2)
        tv_loss = compute_total_variation(rendered)
        loss = mse_loss + lambda_tv * tv_loss
        
        # Backward pass
        optimizer_pos.zero_grad()
        optimizer_sh.zero_grad()
        loss.backward()
        optimizer_pos.step()
        optimizer_sh.step()
        
        # Coarse-to-fine updates (every few epochs or as specified)
        # This modifies points and sh_coeffs in place
        coarse_to_fine_update(points, sh_coeffs)
        
    # Refinement step
    refine(points, sh_coeffs, lr_pos/2, lr_sh/2)

def coarse_to_fine_update(points, sh_coeffs):
    """
    Perform one iteration of coarse-to-fine updates.
    """
    # Stage 1: Voxel-based Reduction
    # Group points by voxel, average pos and sh_coeffs
    points, sh_coeffs = voxel_reduce(points, sh_coeffs)
    
    # Stage 2: Outlier Removal
    # Compute std dev of distances to neighbors, remove outliers
    points, sh_coeffs = remove_outliers(points, sh_coeffs)
    
    # Stage 3: Point Generation
    # For each point, add a new point with avg of K nearest neighbors
    points, sh_coeffs = generate_points(points, sh_coeffs)
```

## Subtopics

### [Pulsar Sphere-based Neural Rendering](9397-pulsar-sphere-based-neural-rendering.md)
Pulsar is an efficient, sphere-based differentiable renderer that maps a 3D scene representation of spheres to a feature image, enabling end-to-end optimization of scene geometry, features, and camera parameters. It solves the problem of slow rendering and topological inconsistencies inherent in mesh-based or voxel-based neural rendering by using a sparse, explicit sphere representation that naturally culls empty space without acceleration structures. Unlike its siblings, Pulsar parallelizes over pixels rather than spheres to avoid synchronization overhead, and it decouples geometry projection from appearance via a neural shading network, allowing unlimited spheres to contribute to color while restricting gradient propagation to the first few spheres to avoid high-frequency artifacts.

### [Point-based Differentiable Rendering](19149-point-based-differentiable-rendering.md)
Point-based Differentiable Rendering (PBDR) models a 3D scene as a learnable point cloud of parameterized points and optimizes their attributes via gradient descent to reconstruct the scene from 2D images. Unlike traditional rendering with static geometry, PBDR treats the scene representation as differentiable, enabling direct optimization of appearance and geometry through differentiable splat rendering. It sets itself apart from sibling methods like [Pulsar Sphere-based Neural Rendering](9397-pulsar-sphere-based-neural-rendering.md) by using parameterized ellipsoids (typically Gaussians) rather than spheres or other primitives, enabling efficient view synthesis via splatting.

## Operating characteristics
*   **Time Complexity:** Training is up to 300x faster than NeRF [S1]. Inference is a single forward pass, approximately 400x faster than Point-NeRF [S1].
*   **Memory Complexity:** Less than 10 MB for a static scene [S1]. Significantly less than Kopanas et al. [2021] which requires multiple gigabytes [S1].
*   **Measured Performance:** On novel video view synthesis, achieves 34.6 dB PSNR in 30 min training and 40 ms inference, compared to STNeRF's 32.1 dB in 50 h training and 30 s inference [S1].
*   **Strengths:** Fast training and inference, low memory footprint, no need for neural networks or separate geometry priors [S1].
*   **Limitations:** Requires object masks for initialization, limiting it to foreground components [S1]. Cannot handle semi-transparent objects (e.g., fur) due to splatting nature [S1]. Does not include lighting models [S2, unofficial]. Quality may be slightly lower than NeRF when many input views are provided [S1].
*   **When to Use:** Efficient view synthesis for foreground objects with known masks, where training speed and memory are critical.
*   **When Not to Use:** Scenes with semi-transparent objects, complex lighting, or when background reconstruction is required without masks.

## Background
DPBF was introduced by Qiang Zhang et al. at the ACM SIGGRAPH Asia 2022 conference [S1]. It builds on the concept of point-based radiance fields, departing from volumetric representations to improve memory and runtime efficiency [S1]. The method was developed to address the computational bottlenecks of coordinate-MLP based approaches like NeRF, which require many evaluations per ray [S1]. It is used for novel view and novel video view synthesis tasks [S1].

## Sources
[S1] Differentiable Point-Based Radiance Fields for Efficient View Synthesis, https://doi.org/10.1145/3550469.3555413, fetched 2026-10-26
[S2] YDJ民科一句话读论文(2)： GaussianSplatting & DSS & DPRF, https://github.com/graphdeco-inria/gaussian-splatting/issues/454, fetched 2026-10-27 (unofficial)
