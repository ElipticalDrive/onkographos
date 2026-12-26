# 3D Gaussian Splatting Differentiable Rasterizer

Also called: 3D Gaussian Rasterization, 3D Gaussian Rasterization and Rendering, 3DGS Renderer, 3DGS rasterization pipeline, Differentiable Gaussian Rasterization, Differentiable Tile-based Rasterization, Point Cloud Splatting, differentiable splatting

## Overview
The 3D Gaussian Splatting Differentiable Rasterizer renders a scene represented by a set of 3D Gaussian primitives into a 2D image by projecting them into screen space and performing alpha compositing [S3, S4][S12, unofficial]. It solves the problem of efficiently synthesizing novel views from a point-cloud-based scene representation while maintaining full differentiability with respect to all Gaussian parameters (position, scale, rotation, opacity) and camera poses [S11, S14, unofficial]. Unlike volumetric ray-marching methods like NeRF, which integrate density along rays, this method uses a tile-based rasterization approach that projects 3D Gaussians into 2D elliptical kernels and composites them front-to-back, enabling real-time rendering speeds and efficient gradient backpropagation [S9][S15, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `means3D`: Tensor of shape $(N, 3)$ containing 3D positions [S14, unofficial].
    *   `cov3D_precomp` (or `scales` $(N, 3)$ and `rotations` $(N, 4)$): 3D covariance matrices or their decomposition [S4][S12, unofficial].
    *   `opacities`: Tensor of shape $(N,)$ containing scalar opacity values [S12, unofficial].
    *   `colors`: Tensor of shape $(N, 3)$ for precomputed colors, or Spherical Harmonics (SH) coefficients for view-dependent colors [S4][S12, unofficial].
    *   `viewmatrix`: $4 \times 4$ view matrix [S12, unofficial].
    *   `projmatrix`: $4 \times 4$ projection matrix (or intrinsics $K$ and view matrix) [S12, S14, unofficial].
    *   `image_width`, `image_height`: Integer dimensions of the output image [S12, unofficial].
    *   `bg`: Background color tensor (typically $1 \times 3$ or $3$) [S12, unofficial].
*   **Outputs:**
    *   `rendered_image`: Tensor of shape $(H, W, 3)$ containing the final RGB image [S12, unofficial].
    *   `rendered_opacity`: Tensor of shape $(H, W)$ containing the accumulated opacity [S12, unofficial].
    *   `num_rendered`: Count of Gaussians contributing to the image [S12, unofficial].

**Data Structures:**
*   **GaussianRasterizationSettings:** A configuration struct holding image dimensions, FOV tangents (`tanfovx`, `tanfovy`), principal point (`cx`, `cy`), background color, scale modifier, view/projection matrices, SH degree, camera position (`campos`), and boolean flags (`prefiltered`, `backward_geometry`, `debug`) [S8, S12, unofficial].
*   **Tile Buffer:** The image is divided into fixed-size tiles (typically $16 \times 16$ pixels) [G]. Each tile maintains a list of Gaussians that overlap it [S14, unofficial].
*   **Sorting Buffer:** Within each tile, Gaussians are sorted by their camera-space depth ($z$ coordinate of `means3D` transformed to camera space) to ensure correct front-to-back compositing [S4][S14, unofficial].

**Projection:**
Each 3D Gaussian $i$ with mean $\boldsymbol{\mu}_i$ and covariance $\boldsymbol{\Sigma}_i$ is projected to 2D screen space [G].
1.  Transform the mean to camera space: $\boldsymbol{\mu}_{cam} = \mathbf{W} \boldsymbol{\mu}_i$, where $\mathbf{W}$ is the view matrix [G].
2.  Compute the 2D covariance $\boldsymbol{\Sigma}_{2D}$ using the Jacobian $\mathbf{J}$ of the perspective projection:
    $$
    \boldsymbol{\Sigma}_{2D} = \mathbf{J} \mathbf{W}_{view} \boldsymbol{\Sigma}_i \mathbf{W}_{view}^\top \mathbf{J}^\top
    $$
    where $\mathbf{W}_{view}$ is the upper-left $3 \times 3$ rotation part of the view matrix $\mathbf{W}$ [G].
3.  The Jacobian $\mathbf{J}$ at $\boldsymbol{\mu}_{cam} = (x, y, z)^\top$ is:
    $$
    \mathbf{J} = \begin{bmatrix} \frac{f_x}{z} & 0 & -\frac{x f_x}{z^2} \\ 0 & \frac{f_y}{z} & -\frac{y f_y}{z^2} \end{bmatrix}
    $$
    where $f_x, f_y$ are focal lengths [G].
4.  The 2D mean in pixel coordinates is:
    $$
    \boldsymbol{\mu}_{2D} = \left( \frac{f_x \mu_{cam,x}}{\mu_{cam,z}} + c_x, \frac{f_y \mu_{cam,y}}{\mu_{cam,z}} + c_y \right)
    $$
    [G].

**Culling and Binning:**
1.  Compute the Axis-Aligned Bounding Box (AABB) for each Gaussian in screen space. This is typically derived from the 99th percentile ellipse (3 standard deviations) of $\boldsymbol{\Sigma}_{2D}$ [G].
2.  Cull Gaussians whose AABB does not intersect the image frustum or the specific tile [G].
3.  Bin the remaining Gaussians into the $16 \times 16$ tiles they overlap [S14, unofficial].

**Sorting:**
Within each tile, Gaussians are sorted by their camera-space depth ($z$ coordinate of $\boldsymbol{\mu}_{cam}$) to ensure correct front-to-back alpha compositing [G].

**Rasterization (Alpha Compositing):**
For each pixel in a tile, the accumulated color $C$ and transmittance $T$ are updated by iterating through the sorted Gaussians covering that pixel [G].
1.  Initialize $C = \text{bg}$ and $T = 1.0$ for each pixel [S13, unofficial].
2.  For each Gaussian $i$ in the tile's sorted list:
    *   Compute the displacement vector $\mathbf{d} = p - \boldsymbol{\mu}_{2D}$, where $p$ is the pixel coordinate [G].
    *   Compute the alpha value $\alpha_i$:
        $$
        \alpha_i = o_i \cdot \exp\left( -\frac{1}{2} \mathbf{d}^\top \boldsymbol{\Sigma}_{2D}^{-1} \mathbf{d} \right)
        $$
        where $o_i$ is the opacity [G]. Note: Some implementations clamp $\alpha_i$ to a maximum value (e.g., 0.99) to prevent division by zero or numerical instability in gradients [S13, unofficial].
    *   Update transmittance: $T_{new} = T_{old} \cdot (1 - \alpha_i)$ [G].
    *   Update color: $C_{new} = C_{old} + c_i \cdot \alpha_i \cdot T_{old}$ [G].
    *   Update $T = T_{new}$ and $C = C_{new}$ [G].
    *   Stop processing Gaussians for this pixel if $T_{new}$ falls below a threshold or all covering Gaussians are processed [G].

**Backpropagation:**
The rasterizer is fully differentiable. Gradients flow from the loss (e.g., L1, SSIM) through the alpha compositing equations back to the 2D means, covariances, opacities, and colors [S15, unofficial]. The analytic gradients for position, scale, rotation, and opacity are computed explicitly to ensure efficiency and smoothness, avoiding hard edges where derivatives might be undefined [S15, unofficial]. The screenspace points tensor retains gradients only for visible Gaussians; frustum-culled or zero-radius Gaussians are excluded from gradient updates [S12, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def gaussian_rasterize_forward(means3D, cov3D, opacities, colors, viewmatrix, projmatrix,
                               image_width, image_height, bg_color, tanfovx, tanfovy, cx, cy):
    # 1. Project 3D Gaussians to 2D
    # Transform means to camera space: mu_cam = W * mu_3D
    W_view = viewmatrix[:3, :3]
    t_view = viewmatrix[:3, 3]
    means_cam = (W_view @ means3D.T).T + t_view  # (N, 3)
    
    # Compute 2D covariance: Sigma_2D = J * W_view * Sigma_3D * W_view^T * J^T
    fx = tanfovx * image_width / 2.0
    fy = tanfovy * image_height / 2.0
    x, y, z = means_cam[:, 0], means_cam[:, 1], means_cam[:, 2]
    
    # Jacobian J (N, 2, 3)
    J = torch.zeros(means_cam.shape[0], 2, 3, device=means_cam.device)
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -x * fx / (z ** 2)
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -y * fy / (z ** 2)
    
    # Project covariance
    cov3d_rotated = torch.einsum('nij, njk, nkl -> nil', W_view, cov3D, W_view.transpose(1, 2))
    cov2d = torch.matmul(torch.matmul(J, cov3d_rotated), J.transpose(1, 2))
    
    # Compute 2D means in pixel coordinates
    means2D = torch.stack([
        (fx * x / z) + cx,
        (fy * y / z) + cy
    ], dim=-1)  # (N, 2)
    
    # 2. Culling and Binning
    # Compute AABB from 3-sigma ellipse of cov2d
    eig_vals, _ = torch.linalg.eigh(cov2d) # (N, 2)
    half_widths = 3.0 * torch.sqrt(eig_vals) # (N, 2)
    min_coords = means2D - half_widths
    max_coords = means2D + half_widths
    
    TILE_SIZE = 16
    num_tiles_x = (image_width + TILE_SIZE - 1) // TILE_SIZE
    num_tiles_y = (image_height + TILE_SIZE - 1) // TILE_SIZE
    
    # Bin Gaussians into tiles
    tile_gaussians = [[] for _ in range(num_tiles_y * num_tiles_x)]
    for i in range(means_cam.shape[0]):
        if max_coords[i, 0] < 0 or min_coords[i, 0] >= image_width or \
           max_coords[i, 1] < 0 or min_coords[i, 1] >= image_height:
            continue
        tile_min_x = int(max(0, min_coords[i, 0] // TILE_SIZE))
        tile_max_x = int(min(num_tiles_x - 1, max_coords[i, 0] // TILE_SIZE))
        tile_min_y = int(max(0, min_coords[i, 1] // TILE_SIZE))
        tile_max_y = int(min(num_tiles_y - 1, max_coords[i, 1] // TILE_SIZE))
        
        for ty in range(tile_min_y, tile_max_y + 1):
            for tx in range(tile_min_x, tile_max_x + 1):
                tile_gaussians[ty * num_tiles_x + tx].append(i)
                
    # 3. Sorting
    sorted_tile_gaussians = []
    for tile_idx in range(num_tiles_y * num_tiles_x):
        indices = tile_gaussians[tile_idx]
        if not indices:
            sorted_tile_gaussians.append([])
            continue
        depths = means_cam[indices, 2]
        sorted_indices = indices[torch.argsort(depths)]
        sorted_tile_gaussians.append(sorted_indices)
        
    # 4. Rasterization (Alpha Compositing)
    out_img = torch.zeros((image_height, image_width, 3), device=means_cam.device)
    transmittance = torch.ones((image_height, image_width), device=means_cam.device)
    
    for tile_idx in range(num_tiles_y * num_tiles_x):
        gaussians_in_tile = sorted_tile_gaussians[tile_idx]
        if not gaussians_in_tile:
            continue
            
        ty = tile_idx // num_tiles_x
        tx = tile_idx % num_tiles_x
        y_start, y_end = ty * TILE_SIZE, min((ty + 1) * TILE_SIZE, image_height)
        x_start, x_end = tx * TILE_SIZE, min((tx + 1) * TILE_SIZE, image_width)
        
        pixel_y, pixel_x = torch.meshgrid(torch.arange(y_start, y_end), torch.arange(x_start, x_end), indexing='ij')
        pixel_coords = torch.stack([pixel_x.float(), pixel_y.float()], dim=-1) # (H_t, W_t, 2)
        
        for g_idx in gaussians_in_tile:
            mu_2d = means2D[g_idx]
            sigma_2d = cov2d[g_idx]
            alpha_val = opacities[g_idx]
            color_val = colors[g_idx]
            
            sigma_inv = torch.inverse(sigma_2d)
            d = pixel_coords - mu_2d
            left = torch.matmul(d, sigma_inv)
            exponent = -0.5 * torch.sum(left * d, dim=-1)
            
            alpha = alpha_val * torch.exp(exponent)
            alpha = torch.clamp(alpha, max=0.99)
            
            T_old = transmittance[y_start:y_end, x_start:x_end]
            C_old = out_img[y_start:y_end, x_start:x_end]
            
            T_new = T_old * (1.0 - alpha)
            C_new = C_old + color_val * alpha * T_old
            
            transmittance[y_start:y_end, x_start:x_end] = T_new
            out_img[y_start:y_end, x_start:x_end] = C_new
            
            if torch.all(T_new < 1e-4):
                break
                
    out_img = out_img + bg_color * (1.0 - transmittance.unsqueeze(-1))
    
    return out_img, transmittance
```

## Subtopics

### [Opacity Rendering with SH Colors](7480-opacity-rendering-with-sh-colors.md)
This method performs a rendering pass that uses the model's actual opacity values and precomputes colors from Spherical Harmonics (SH) in Python before rasterization, allowing the rasterizer to use precomputed colors. It differs from rasterizers with built-in SH evaluation by deferring directional color computation to the Python host layer rather than evaluating SH inside the GPU kernel. The source code initializes the color tensor to ones, indicating that actual SH evaluation is expected to be performed externally or as a simplification in the provided snippet.

### [3D Gaussian Unscented Transform (3DGUT)](9154-3d-gaussian-unscented-transform-3dgut.md)
3D Gaussian Unscented Transform (3DGUT) is a rasterization-based rendering technique for 3D Gaussian particles that replaces the standard Elliptical Weighted Average (EWA) splatting formulation with the Unscented Transform (UT). It approximates 3D Gaussian particles using a set of sigma points to enable exact projection under arbitrary nonlinear camera projections, such as those with distortion or rolling shutter effects, while retaining the efficiency of rasterization. Unlike its sibling [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md), which relies on linearization via Jacobians, 3DGUT avoids Jacobian derivation and approximation errors by approximating the particle itself. This alignment with ray-tracing formulations also supports secondary rays for phenomena like reflections and refraction.

### [RoofGS Quadratic Form Expansion and Coefficient Folding](10258-roofgs-quadratic-form-expansion-and-coefficient-folding.md)
RoofGS Quadratic Form Expansion and Coefficient Folding is a rasterization optimization that expands the Gaussian quadratic form to separate pixel-dependent terms from Gaussian-dependent terms, allowing pixel coordinates to be hoisted out of the primitive loop and reducing instruction overhead in the innermost rendering loop. It sets itself apart from standard 3D Gaussian Splatting rasterization by pre-computing and folding opacity and scaling factors into the quadratic coefficients, enabling a streamlined FMA (Fused Multiply-Add) sequence for exponent evaluation.

### [Transmittance of Gaussian Splatting](10263-transmittance-of-gaussian-splatting.md)
This method establishes that the image formation model of Gaussian Splatting (alpha-blending) is equivalent to a ray-marching volumetric rendering model under assumptions of statistical independence and non-overlapping Gaussian primitives. It proves that the discrete accumulation of 2D Gaussian splats corresponds to the continuous integration of a view-dependent attenuation field. This equivalence validates the rasterization approach as a valid approximation of volume rendering, allowing for the interpretation of Gaussian opacity as integrated density along rays.

### [Rendering Pipeline and Configuration](11406-rendering-pipeline-and-configuration.md)
The Rendering Pipeline and Configuration defines the input validation, data preparation, and parameter packaging required to invoke the differentiable 3D Gaussian Splatting rasterizer. It solves the problem of translating high-level scene and camera definitions into the specific numerical formats and tensor layouts expected by the underlying CUDA kernel. It sets itself apart from the rasterizer itself by handling state setup, memory layout, and mutual exclusivity checks for color and covariance representations, rather than performing the pixel-wise projection and blending logic. It builds on [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) and is configured via [GaussianRasterizationSettings](2924-gaussianrasterizationsettings.md).

### [Differentiable Backpropagation Mechanisms](11407-differentiable-backpropagation-mechanisms.md)
This family defines the mathematical and algorithmic mechanisms for computing gradients of the rendering loss with respect to 3D Gaussian parameters (position, scale, rotation, opacity, color) during the training of Gaussian Splatting models [G]. It solves the problem of enabling end-to-end optimization of scene representations by providing differentiable paths from the final pixel color to the underlying 3D attributes [G]. It differs from standard rasterization by explicitly deriving chain-rule gradients for alpha compositing and basis function evaluations, and from non-differentiable methods by supporting arbitrary gradient estimation strategies including per-splat parallelization and stochastic estimation [G].

### [Multi-view Mini-batch Rasterization](13386-multi-view-mini-batch-rasterization.md)
Multi-view mini-batch rasterization is a training strategy that renders multiple viewpoints simultaneously within a single mini-batch to reduce gradient variance and improve convergence speed. It modifies the standard 3D Gaussian Splatting (3DGS) rasterizer pipeline by introducing view-specific frustum culling and a composite sorting ID, allowing the rasterizer to process multiple camera views in parallel while significantly reducing memory consumption compared to naive multi-view rendering. Unlike single-view training, this method increases performance metrics (PSNR/SSIM) but introduces higher memory overhead and preprocessing time.

### [Rasterization Variant](17388-rasterization-variant.md)
This family comprises variants of the differentiable rasterization pipeline for 3D Gaussian Splatting that modify the forward pass, shading model, or output metrics to address specific rendering artifacts, hardware constraints, or application domains [G]. They differ from the standard parent [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) by altering how alpha compositing, covariance projection, or gradient flow is handled [G].

### [Camera Pose Gradient Computation](18044-camera-pose-gradient-computation.md)
This method computes the gradient of the rendering loss $\mathcal{L}$ with respect to virtual camera poses $\mathbf{T}_i$ to enable joint optimization of 3D Gaussian parameters and camera trajectories. It differs from standard differentiable rasterization by explicitly deriving the analytical Jacobian of the Gaussian mean transformation with respect to the camera pose, allowing gradients to flow from the image loss back to the pose parameters. This extends the backpropagation path of the parent method [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) to include extrinsic camera parameters.

### [Continuous Stochastic Solids Volume Rendering](18428-continuous-stochastic-solids-volume-rendering.md)
Continuous Stochastic Solids Volume Rendering is a technique that treats Gaussian primitives as continuous stochastic solids, replacing standard 3D Gaussian Splatting (3DGS) rasterization to improve geometric accuracy and depth synthesis quality. It solves the problem of floating-depth artifacts caused by vanilla 3DGS alpha-blending, which blends foreground and background depths, by allowing transmittance to vary continuously along each ray. Unlike sibling methods such as [3D Gaussian Unscented Transform (3DGUT)](9154-3d-gaussian-unscented-transform-3dgut.md) which use fixed median-depth selection, this method provides a differentiable, continuous formulation for depth and normal rendering.

### [Depth and Normal Estimation](24526-depth-and-normal-estimation.md)
Depth and Normal Estimation in 3D Gaussian Splatting derives per-pixel surface geometry (depth and normals) directly from the geometric properties of the 3D Gaussians during the rasterization process, enabling differentiable supervision for geometric accuracy. Unlike standard color-only rasterization, this family extends the accumulation pipeline to include geometric attributes, allowing gradients to flow from depth or normal losses back to Gaussian parameters (position, scale, rotation). It sets itself apart from post-hoc depth gradient methods by computing normals via alpha-compositing of the Gaussians' intrinsic shortest-axis orientations, ensuring that updates to rotation and scale directly influence the normal estimate.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The rasterization is highly parallelized on the GPU, with thousands of pixels computing their gradients in parallel [S15, unofficial].
*   **Memory Complexity:** Not given in the sources. The method requires storing Gaussian attributes and intermediate buffers for compositing [S13, unofficial].
*   **Measured Performance:** The tile-based rasterization enables real-time rendering speeds (e.g., >100 FPS for 1080p) on modern GPUs, significantly faster than volumetric ray-marching [S15, unofficial].
*   **Strengths:** High rendering speed, full differentiability, support for view-dependent colors (SH), and efficient gradient computation [S15, unofficial].
*   **Limitations:** Memory constraints for very large $N$; Python/PyTorch loops for rasterization are slow and memory-intensive, necessitating CUDA kernels for real-time performance [S13, unofficial]. Frustum-culled Gaussians are excluded from gradient updates, which can lead to disconnected gradients if not handled carefully [S12, unofficial].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The 3D Gaussian Splatting Differentiable Rasterizer originates from the 3D Gaussian Splatting (3DGS) method introduced by Kerbl et al. in 2023 [S4][S14, unofficial]. It was developed to address the slow training and inference times of Neural Radiance Fields (NeRF) by using explicit 3D Gaussian primitives instead of implicit neural networks [S9]. The rasterizer was designed to be fully differentiable, allowing for end-to-end optimization of the Gaussian parameters using gradient descent [S15, unofficial]. The method builds on the concept of Elliptical Weighted Average (EWA) splatting [S15, unofficial] and adapts it for differentiable rendering on GPUs [S14, unofficial].

## Sources
[S1] Differentiable Surface Rendering via Non-Differentiable Sampling, https://doi.org/10.1109/iccv48922.2021.00603, fetched 2026-10-26
[S2] NLI4VolVis: Natural Language Interaction for Volume Visualization via LLM Multi-Agents and Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3633888, fetched 2026-10-26
[S3] Denoise-GS: Self-Supervised Denoising for Sparse-View 3D Gaussian Splatting., https://doi.org/10.3390/s26020651, fetched 2026-10-26
[S4] DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing, https://doi.org/10.1109/wacv61041.2025.00241, fetched 2026-10-26
[S5] ZeroGS: Training 3D Gaussian Splatting from Unposed Images, https://doi.org/10.48550/arxiv.2411.15779, fetched 2026-10-26 (unofficial)
[S6] Point Cloud Unsupervised Pre-training via 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2411.18667, fetched 2026-10-26 (unofficial)
[S7] OpenSplat – 3D gaussian splatting in C++ with CPU and GPU support, https://github.com/pierotofy/OpenSplat, fetched 2026-10-26 (unofficial)
[S8] ldyken53/VEG, https://github.com/ldyken53/VEG, fetched 2026-10-26 (unofficial)
[S9] Visibility-Based Geometry Pruning of Neural Plenoptic Scene Representations, https://doi.org/10.1109/tmm.2025.3618548, fetched 2026-10-26
[S10] Low Latency Point Cloud Rendering with Learned Splatting, https://doi.org/10.1109/cvprw63382.2024.00584, fetched 2026-10-26
[S11] chensjtu/GaussianObject, https://github.com/chensjtu/GaussianObject, fetched 2026-10-27 (unofficial)
[S12] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
[S13] metin-yat/mini-splat, https://github.com/metin-yat/mini-splat, fetched 2026-10-28 (unofficial)
[S14] gsplat: An Open-Source Library for Gaussian Splatting, https://doi.org/10.48550/arXiv.2409.06765, fetched 2026-10-29 (unofficial)
[S15] Gaussian Splats Part 2: From Photos to a Trained Model, https://alphapixeldev.com/gaussian-splats-part-2-creating-gaussian-splats/, fetched 2026-10-29 (unofficial)
[S16] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26
[S17] Gaussian Splatting SLAM, https://arxiv.org/abs/2312.06741, fetched 2026-10-27 (unofficial)
[S18] Feature 3DGS: Supercharging 3D Gaussian Splatting to Enable Distilled Feature Fields, https://doi.org/10.1109/cvpr52733.2024.02048, fetched 2026-10-26
[S19] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
[S20] INPC: Implicit Neural Point Clouds for Radiance Field Rendering, https://doi.org/10.1109/3dv66043.2025.00021, fetched 2026-10-26
[S21] A dual-prior driven Gaussian splatting framework for high-fidelity reconstruction of museum artifacts, https://doi.org/10.1038/s40494-026-02330-z, fetched 2026-10-30
