# 3D Gaussian Splatting Differentiable Rasterizer

Also called: 3D Gaussian Rasterization, 3D Gaussian Rasterization and Rendering, 3DGS Renderer, 3DGS rasterization pipeline, Differentiable Gaussian Rasterization, Differentiable Tile-based Rasterization, Point Cloud Splatting, differentiable splatting

## Overview

The 3D Gaussian Splatting Differentiable Rasterizer renders a scene represented by a set of 3D Gaussian primitives into a 2D image by projecting them to screen space, sorting them by depth, and accumulating color via alpha compositing [S4][S14, unofficial]. It solves the problem of efficiently synthesizing novel views from a point-based scene representation while maintaining full differentiability with respect to all Gaussian parameters (position, scale, rotation, opacity, and color) [S15, unofficial]. Unlike NeRF’s volumetric ray marching, which requires sampling along rays, this method uses a tile-based rasterization approach that projects 3D Gaussians into 2D elliptical kernels and composites them in screen space, offering significantly higher rendering speeds [S9][S13, unofficial].

## How it works

**Inputs and Outputs:**
*   **Inputs:**
    *   `means3D`: Tensor of shape $(N, 3)$ containing 3D positions $\boldsymbol{\mu}_i$ [S14, unofficial].
    *   `cov3D_precomp` (or `scales` and `rotations`): Precomputed 3D covariance matrices $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$, or parameters to compute them where $\boldsymbol{\Sigma}_i = \mathbf{R} \mathbf{S} \mathbf{S}^\top \mathbf{R}^\top$ [S5, S14, unofficial].
    *   `opacities`: Tensor of shape $(N,)$ containing scalar opacity values $o_i$ [S14, unofficial].
    *   `colors_precomp` (or `shs`): Tensor of shape $(N, 3)$ for view-independent colors, or spherical harmonic coefficients for view-dependent colors [S12, unofficial].
    *   `viewmatrix`: $4 \times 4$ view transformation matrix $\mathbf{W}$ [S14, unofficial].
    *   `projmatrix`: $4 \times 4$ projection matrix (often combined with view matrix as `full_proj_transform`) [S14, unofficial].
    *   `image_width`, `image_height`: Integer dimensions of the output image [S14, unofficial].
    *   `tanfovx`, `tanfovy`: Tangents of half the horizontal and vertical field of view [S12, unofficial].
    *   `cx`, `cy`: Principal point coordinates [S8, unofficial].
    *   `bg`: Background color tensor [S14, unofficial].
*   **Outputs:**
    *   `rendered_image`: Tensor of shape $(H, W, 3)$ containing the final RGB image [S12, unofficial].
    *   `rendered_opacity`: Tensor of shape $(H, W)$ containing the accumulated opacity [S12, unofficial].
    *   `num_rendered`: Count of visible Gaussians [S12, unofficial].

**Data Structures:**
The rasterizer typically operates on a tile-based structure [S14, unofficial]. The image is divided into fixed-size tiles, commonly $16 \times 16$ pixels [S14, unofficial].
*   **Gaussian Attributes:** Stored in contiguous arrays or tensors [S14, unofficial].
*   **Tile Binning:** A list of Gaussian indices for each tile [S14, unofficial].
*   **Sorting:** Gaussians are sorted by depth within each tile.
*   **Buffers:** Per-tile or per-pixel buffers for color accumulation ($C$) and transmittance ($T$).

**Steps:**

1.  **Projection:**
    For each 3D Gaussian $i$ with mean $\boldsymbol{\mu}_i$ and covariance $\boldsymbol{\Sigma}_i$:
    a. Transform the mean to camera space: $\boldsymbol{\mu}_{cam} = \mathbf{W} \boldsymbol{\mu}_i$ [S2].
    b. Compute the 2D projected mean $\boldsymbol{\mu}_{2D}$ [S6, unofficial] and covariance $\boldsymbol{\Sigma}_{2D}$ [S2] using the Jacobian of the projective transformation.
    
    The Jacobian $\mathbf{J}$ of the perspective projection at $\boldsymbol{\mu}_{cam} = (x, y, z)^\top$ is:
    $$
    \mathbf{J} = \begin{bmatrix} \frac{f_x}{z} & 0 & -\frac{x f_x}{z^2} \\ 0 & \frac{f_y}{z} & -\frac{y f_y}{z^2} \end{bmatrix}
    $$
    where $f_x, f_y$ are focal lengths derived from `tanfovx`, `tanfovy` and image dimensions [S10].
    
    The projected 2D covariance is:
    $$
    \boldsymbol{\Sigma}_{2D} = \mathbf{J} \mathbf{W}_{view} \boldsymbol{\Sigma}_i \mathbf{W}_{view}^\top \mathbf{J}^\top
    $$
    where $\mathbf{W}_{view}$ is the upper-left $3 \times 3$ rotation part of the view matrix $\mathbf{W}$ [S2][S6, unofficial]. Note: Some implementations simplify this to $\boldsymbol{\Sigma}_{2D} = \mathbf{J} \boldsymbol{\Sigma}_i \mathbf{J}^\top$ if $\boldsymbol{\Sigma}_i$ is already in camera space or if the view rotation is absorbed [S10].
    
    The 2D mean in pixel coordinates is:
    $$
    \boldsymbol{\mu}_{2D} = \left( \frac{f_x \mu_{cam,x}}{\mu_{cam,z}} + c_x, \frac{f_y \mu_{cam,y}}{\mu_{cam,z}} + c_y \right)
    $$
    [S13, unofficial].

2.  **Culling and Bounding Box Calculation:**
    Compute the axis-aligned bounding box (AABB) for each projected Gaussian [S14, unofficial]. This is typically done using the 99th percentile ellipse (3 standard deviations) of the 2D covariance matrix [S14, unofficial].
    $$
    \text{AABB}_i = [\mu_{2D,x} - 3\sqrt{\Sigma_{2D,xx}}, \mu_{2D,y} - 3\sqrt{\Sigma_{2D,yy}}, \mu_{2D,x} + 3\sqrt{\Sigma_{2D,xx}}, \mu_{2D,y} + 3\sqrt{\Sigma_{2D,yy}}]
    $$
    Gaussians whose AABB does not intersect the image frustum are culled [S12, unofficial].

3.  **Binning:**
    Assign each remaining Gaussian to the tiles whose AABB it intersects. [S14, unofficial] A Gaussian is added to the list of primitives for a tile if its bounding box overlaps the tile's boundaries [S14, unofficial].

4.  **Sorting:**
    Sort the Gaussians within each tile by their camera-space depth ($z$ coordinate of $\boldsymbol{\mu}_{cam}$) in descending order (back-to-front) or ascending (front-to-back) depending on the compositing strategy. [S13, unofficial] Standard alpha compositing requires front-to-back processing [S13, S15, unofficial].

5.  **Rasterization (Alpha Compositing):**
    For each tile, iterate through the pixels [S14, unofficial]. For each pixel, iterate through the sorted Gaussians that cover it [S6, unofficial].
    a. Calculate the displacement vector $\mathbf{d}$ from the pixel center to the Gaussian mean $\boldsymbol{\mu}_{2D}$ [S13, unofficial].
    b. Compute the alpha value $\alpha_i$ for the Gaussian at this pixel:
    $$
    \alpha_i = o_i \cdot \exp\left( -\frac{1}{2} \mathbf{d}^\top \boldsymbol{\Sigma}_{2D}^{-1} \mathbf{d} \right)
    $$
    [S4][S14, unofficial].
    c. Clamp $\alpha_i$ to a maximum value (e.g., 0.99) to prevent numerical instability in transmittance [S13, unofficial].
    d. Update the transmittance $T$ and color $C$ for the pixel:
    $$
    T_{new} = T_{old} \cdot (1 - \alpha_i)
    $$
    $$
    C_{new} = C_{old} + c_i \cdot \alpha_i \cdot T_{old}
    $$
    where $c_i$ is the color of the Gaussian (evaluated from SH if applicable) [S4][S13, unofficial].
    e. Stop processing Gaussians for a pixel if $T_{new}$ falls below a threshold or all covering Gaussians are processed [S13, unofficial].

6.  **Background Blending:**
    After processing all Gaussians, blend the accumulated color with the background color `bg` using the final transmittance:
    $$
    C_{final} = C_{accumulated} + \text{bg} \cdot T_{final}
    $$
    [S7, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def rasterize_gaussians(means3D, cov3D_precomp, opacities, colors_precomp, 
                        viewmatrix, projmatrix, tanfovx, tanfovy, 
                        bg, image_width, image_height, sh_degree=3, 
                        scale_modifier=1.0):
    """
    Differentiable rasterization of 3D Gaussians.
    Note: This is a simplified Python representation of the core logic.
    The actual implementation uses CUDA kernels for performance.
    """
    # 1. Projection
    # Transform means to camera space
    means_cam = torch.matmul(viewmatrix[:3, :3], means3D.t()).t() + viewmatrix[:3, 3]
    
    # Compute Jacobian J for perspective projection
    fx = image_width / (2.0 * tanfovx)
    fy = image_height / (2.0 * tanfovy)
    
    z = torch.clamp(means_cam[:, 2], min=1e-6)
    
    # Jacobian matrix J (N, 2, 3)
    J = torch.zeros(means_cam.shape[0], 2, 3, device=means_cam.device)
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -means_cam[:, 0] * fx / (z * z)
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -means_cam[:, 1] * fy / (z * z)
    
    # Project Covariance
    W_view = viewmatrix[:3, :3]
    cov_cam = torch.matmul(torch.matmul(W_view, cov3D_precomp), W_view.transpose(1, 2))
    cov2D = torch.matmul(torch.matmul(J, cov_cam), J.transpose(1, 2))
    
    # 2. Culling and Bounding Box
    # Compute radius for culling based on 3 sigma of covariance
    a = cov2D[:, 0, 0]
    b = cov2D[:, 0, 1]
    c = cov2D[:, 1, 1]
    delta = (a - c)**2 + 4 * b**2
    sqrt_delta = torch.sqrt(torch.clamp(delta, min=1e-6))
    lambda1 = 0.5 * (a + c + sqrt_delta)
    lambda2 = 0.5 * (a + c - sqrt_delta)
    radii = 3.0 * torch.sqrt(torch.max(lambda1, lambda2))
    
    # Frustum culling
    visible_mask = (radii > 0) & (means_cam[:, 2] > 0)
    
    # 3. Binning and Sorting
    visible_indices = torch.where(visible_mask)[0]
    sorted_indices = visible_indices[torch.argsort(means_cam[visible_indices, 2], descending=True)]
    
    # 4. Rasterization
    out_img = torch.zeros((image_height, image_width, 3), device=means3D.device)
    out_alpha = torch.zeros((image_height, image_width), device=means3D.device)
    
    # Pixel-wise accumulation is typically tiled on GPU [S15, unofficial].
    # This Python loop is illustrative only and slow.
    for i in sorted_indices:
        mu_2d = means_cam[i, :2]
        sigma_inv = torch.inverse(cov2D[i])
        opacity = opacities[i]
        color = colors_precomp[i]
        
        # Compute alpha for all pixels covered by this Gaussian
        # Calculate displacement d = pixel_center - mu_2d
        # Power = -0.5 * d^T Sigma_inv d
        # Alpha = opacity * exp(Power)
        # Update transmittance and color:
        # T_new = T_old * (1 - alpha)
        # C_new = C_old + color * alpha * T_old
        # Note: The full pixel-wise accumulation loop is typically tiled on GPU [S15, unofficial].

    # 5. Background Blending
    final_img = out_img + bg.unsqueeze(0).unsqueeze(0) * (1 - out_alpha.unsqueeze(-1))
    
    return final_img, out_alpha
```

**Parameters:**
*   `tanfovx`, `tanfovy`: Derived from camera FOV [S11, unofficial]. Typical values depend on the camera (e.g., 0.5 for 90 degrees) [S12, unofficial].
*   `scale_modifier`: Global multiplier for Gaussian scales. Default 1.0 [S12, unofficial].
*   `sh_degree`: Spherical harmonic degree for color. Commonly 3 [S12, unofficial].
*   `bg`: Background color tensor [S14, unofficial].
*   `prefiltered`: Boolean flag. If False, SH evaluation is performed inside the rasterizer [S11, unofficial].

**Edge Cases and Pitfalls:**
*   **Undefined Alpha Gradient:** If the alpha channel is not used in the loss function, the gradient `v_outAlpha` may be undefined. [S7, unofficial]
*   **Culled Gaussians:** Gaussians that are frustum culled or have a radius of 0 are invisible and excluded from gradient updates. [S12, unofficial]
*   **Boundary Normalization:** Derivatives at occlusion boundaries require normalization by accumulated weights. [S1]
*   **Memory Constraints:** Iterating over all Gaussians in a Python loop is slow and memory-intensive. [S13, unofficial]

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
This article defines the family of differentiable rasterization methods that project 3D Gaussians to 2D screen space and accumulate color per pixel using alpha compositing, allowing gradients to flow back to Gaussian parameters (position, scale, rotation, opacity, color) [G]. It builds on [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) [G]. The family is distinguished by variations in how the projection, culling, blending, and auxiliary outputs are handled to support specific rendering pipelines (e.g., X-ray, hybrid 3D/2D, or mixed geometry) [G].

### [Camera Pose Gradient Computation](18044-camera-pose-gradient-computation.md)
This method computes the gradient of the rendering loss $\mathcal{L}$ with respect to virtual camera poses $\mathbf{T}_i$ to enable joint optimization of 3D Gaussian parameters and camera trajectories. It differs from standard differentiable rasterization by explicitly deriving the analytical Jacobian of the Gaussian mean transformation with respect to the camera pose, allowing gradients to flow from the image loss back to the pose parameters. This extends the backpropagation path of the parent method [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) to include extrinsic camera parameters.

### [Continuous Stochastic Solids Volume Rendering](18428-continuous-stochastic-solids-volume-rendering.md)
Continuous Stochastic Solids Volume Rendering is a technique that treats Gaussian primitives as continuous stochastic solids, replacing standard 3D Gaussian Splatting (3DGS) rasterization to improve geometric accuracy and depth synthesis quality. It solves the problem of floating-depth artifacts caused by vanilla 3DGS alpha-blending, which blends foreground and background depths, by allowing transmittance to vary continuously along each ray. Unlike sibling methods such as [3D Gaussian Unscented Transform (3DGUT)](9154-3d-gaussian-unscented-transform-3dgut.md) which use fixed median-depth selection, this method provides a differentiable, continuous formulation for depth and normal rendering.

### [Depth and Normal Estimation](24526-depth-and-normal-estimation.md)
Depth and Normal Estimation extracts geometric information (surface normals and depth) from the learned 3D Gaussian representation by treating Gaussians as surfels with associated depth and normal attributes, which are accumulated via alpha compositing. Unlike standard color-only rasterization, this method maintains additional per-pixel accumulators for depth and normals, and unlike triangle-based reconstruction, it operates directly on the continuous Gaussian field without explicit mesh extraction during the forward pass. It differs from post-hoc depth-gradient methods by computing normals directly from the geometric properties of the Gaussians during rasterization, ensuring that updates to the Gaussian's rotation and scale directly influence the normal estimate.

### Gaussian Rasterization Kernel Fusion
This variant skips the concatenation of the two SH coefficient buffers (view-independent and view-dependent bands) and passes these buffers separately to the rasterization backend, fusing the concatenation into the rasterization kernel [S16, unofficial]. It also fuses the activation functions for the scales, rotations, and opacities of the Gaussians into the rasterizer to avoid PyTorch-related overhead [S16, unofficial].

### Isotropic Loss
A regularisation term applied during RGB-D optimization to prevent Gaussians from over-stretching along the viewing axis, particularly in textureless regions [S17, unofficial]. Standard rasterisation does not account for elongation along the viewing axis, causing Gaussians to over-stretch without isotropic regularisation [S17, unofficial]. On TUM RGB-D, ATE RMSE changes from 1.43 cm (w/o $E_{iso}$) to 1.47 cm (Ours) [S17, unofficial]. On Replica RGB-D, Ours achieves 2.25 cm average ATE RMSE [S17, unofficial]. On TUM RGB-D, isotropic regularisation yields only marginal performance difference [S17, unofficial]. On Replica RGB-D, it significantly improves camera tracking [S17, unofficial].

### Parallel N-Dimensional Gaussian Rasterization
A point-based alpha-blending technique for rasterizing feature maps alongside RGB, maintaining matching sizes for both to mitigate inconsistent spatial resolution inherent in tile-based rasterization [S18]. Dimensions are flexible to adapt to various foundational models [S18]. It rasterizes features using ParallelRasterizer with inputs X, C, Σ, A, F, V to produce rendered feature map Fs [S18]. If refinement step, iterate over Gaussians (x, q, c, α, f): if opacity α < ε or Gaussian is too large, remove it [S18].

### Simplified Gaussian Rasterization
Rasterizes Gaussians to compute accumulated weights and max counts without full color/SH evaluation [S19, unofficial].

### Differentiable Bilinear Point Splatting
A rasterization technique where each point is splatted to the closest 2x2 pixels after projection, avoiding aliasing and approximate gradients associated with one-pixel point rendering [S20]. It blends all $N$ points in depth order using the computed opacities and weights, following the standard alpha-compositing formulation [S20]. Projection: $p = P \cdot V \cdot p_w$, where $p_w = (x, y, z)^T$ is the point in world coordinates, and $P$ and $V$ are the intrinsic and extrinsic camera matrices respectively. Result is image coordinates $p = (u, v, d)^T$ [S20]. Opacity Weighting: $\alpha = \alpha_h \cdot (1 - |u - u_i|) \cdot (1 - |v - v_i|)$, where $(u_i, v_i)^T$ are the center points of the 2x2 closest pixels ($i \in \{0..3\}$). This weights the point's contribution based on its projected position [S20]. It differs from TRIPS [19] which uses trilinear interpolation into an image pyramid based on a learned per-point radius. [S20] This method renders high-quality feature images without interpolation with respect to a third dimension [S20].

### 3DGS Optimization with Dual Loss
End-to-end adjustment of Gaussian primitive attributes using differentiable rasterization and a combined loss function to match enhanced synthetic views [S21]. It projects 3D Gaussians onto the 2D view plane, performs alpha blending using an efficient tile-based rasterizer to synthesize final pixel colors, backpropagates gradients through the entire differentiable rendering pipeline, and updates all trainable parameters of the Gaussian primitives using the Adam optimizer [S21]. The loss is $L = (1 - \lambda)L_{L1} + \lambda*L_{D-SSIM}$, where $\lambda = 0.2$ [S21].

## Operating characteristics

*   **Time Complexity:** The rasterization step is $O(N \cdot T)$ where $N$ is the number of Gaussians and $T$ is the number of tiles, but effectively linear with respect to the number of visible primitives per pixel due to culling and early termination [S13, unofficial].
*   **Memory Complexity:** $O(N)$ for storing Gaussian attributes and $O(H \cdot W)$ for the output buffers [S13, unofficial].
*   **Measured Performance:** The method is significantly faster than NeRF's volumetric ray marching, enabling real-time rendering speeds on modern GPUs [S9][S13, unofficial]. The original implementation runs tiled on the GPU so thousands of pixels compute their gradients in parallel [S15, unofficial].
*   **Strengths:** High rendering speed, full differentiability, explicit scene representation allows for easy editing and manipulation [S3][S15, unofficial].
*   **Limitations:** Memory constraints for large $N$ in Python loops; requires CUDA for optimal performance; standard rasterization does not account for elongation along the viewing axis without isotropic regularisation [S13, S17, unofficial].
*   **When to Use:** When real-time novel view synthesis from a point cloud or sparse images is required, and differentiability for optimization is needed [S9][S15, unofficial].

## Background

The method originates from research on differentiable Gaussian splatting [S14, unofficial][S15, unofficial]. Not given in the sources.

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
[S16] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
[S17] Gaussian Splatting SLAM, https://arxiv.org/abs/2312.06741, fetched 2026-10-27 (unofficial)
[S18] Feature 3DGS: Supercharging 3D Gaussian Splatting to Enable Distilled Feature Fields, https://doi.org/10.1109/cvpr52733.2024.02048, fetched 2026-10-26
[S19] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
[S20] INPC: Implicit Neural Point Clouds for Radiance Field Rendering, https://doi.org/10.1109/3dv66043.2025.00021, fetched 2026-10-26
[S21] A dual-prior driven Gaussian splatting framework for high-fidelity reconstruction of museum artifacts, https://doi.org/10.1038/s40494-026-02330-z, fetched 2026-10-30
