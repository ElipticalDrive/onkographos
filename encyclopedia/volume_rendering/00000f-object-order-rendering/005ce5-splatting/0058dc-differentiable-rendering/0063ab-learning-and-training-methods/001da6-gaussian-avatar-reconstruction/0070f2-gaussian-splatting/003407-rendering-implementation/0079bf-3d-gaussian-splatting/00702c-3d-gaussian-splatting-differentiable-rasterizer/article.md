# 3D Gaussian Splatting Differentiable Rasterizer

Also called: 3D Gaussian Rasterization, 3D Gaussian Rasterization and Rendering, 3DGS Renderer, 3DGS rasterization pipeline, Differentiable Gaussian Rasterization, Differentiable Tile-based Rasterization, Point Cloud Splatting, differentiable splatting

## Overview
The 3D Gaussian Splatting Differentiable Rasterizer is the core rendering engine that projects a set of 3D Gaussian primitives onto a 2D image plane and accumulates their contributions via alpha compositing to produce a differentiable image [S2, S4][S11, unofficial]. It solves the problem of efficiently rendering point-based scene representations by avoiding volumetric ray marching, instead using a tile-based rasterization approach that sorts Gaussians by depth and blends them front-to-back [S3, S9]. What sets it apart from its siblings, such as [CoR-GS](1486-cor-gs.md) which optimizes for memory, or [3D Gaussian Splatting MVP](3410-3d-gaussian-splatting-mvp.md) which focuses on mobile performance, is its foundational role as the standard, high-performance differentiable renderer that enables end-to-end gradient flow to Gaussian parameters (position, scale, rotation, opacity, color) [S15, S14, unofficial].

## How it works
The rasterizer takes 3D Gaussian parameters and camera matrices as input and outputs a rendered RGB image, an alpha mask, and auxiliary buffers (radii, depth) required for backpropagation [S7, S12, unofficial].

### Inputs and Outputs
**Inputs:**
*   `means3D`: Tensor of shape $(N, 3)$, 3D positions of $N$ Gaussians [S12, S14, unofficial].
*   `cov3D_precomp` or (`scales` $(N, 3)$ and `rotations` $(N, 4)$): 3D covariance matrices, either precomputed or decomposed into scale vectors and unit quaternions [S4][S12, unofficial].
*   `opacities`: Tensor of shape $(N,)$, scalar opacity values $o_i$ [S4].
*   `colors_precomp` or `shs`: Precomputed RGB colors or Spherical Harmonics (SH) coefficients for view-dependent color [S4][S12, unofficial].
*   `viewmatrix`: $4 \times 4$ view transformation matrix $W$ [S2][S12, unofficial].
*   `projmatrix`: $4 \times 4$ projection matrix $P$ [S12, unofficial].
*   `image_width`, `image_height`: Integer dimensions of the output image [S12, unofficial].
*   `tanfovx`, `tanfovy`: Tangents of half the horizontal and vertical field of view [S12, unofficial].
*   `bg`: Background color tensor $(3)$ [S12, unofficial].

**Outputs:**
*   `rendered_image`: Tensor of shape $(H, W, 3)$, the final RGB image [S12, unofficial].
*   `rendered_opacity`: Tensor of shape $(H, W)$, the accumulated alpha channel [S7, unofficial].
*   `radii`: Tensor of shape $(N)$, the radius of each Gaussian in screen space (used for culling) [S12, unofficial].
*   `num_rendered`: Count of Gaussians contributing to the image [S12, unofficial].

### Data Structures
The implementation relies on a `GaussianRasterizationSettings` configuration object and intermediate buffers managed by the CUDA kernel [S8, S12, unofficial].

**GaussianRasterizationSettings Fields:**
*   `image_height` (int), `image_width` (int) [S12, unofficial].
*   `tanfovx` (float), `tanfovy` (float) [S12, unofficial].
*   `cx` (float), `cy` (float): Principal point coordinates [S8, unofficial].
*   `bg` (torch.Tensor): Background color.
*   `scale_modifier` (float): Global multiplier for Gaussian scales (default 1.0) [S12, unofficial].
*   `viewmatrix` (torch.Tensor): $4 \times 4$ view matrix.
*   `projmatrix` (torch.Tensor): $4 \times 4$ projection matrix.
*   `sh_degree` (int): Degree of spherical harmonics [S12, unofficial].
*   `campos` (torch.Tensor): Camera position in world space [S12, unofficial].
*   `prefiltered` (bool): Flag to disable SH prefiltering [S12, unofficial].
*   `backward_geometry` (bool): Flag to enable geometry gradients [S8, unofficial].
*   `computer_pseudo_normal` (bool): Flag to compute pseudo-normals [S8, unofficial].
*   `debug` (bool): Debug mode flag [S8, unofficial].

**Intermediate Buffers (CUDA Context):**
*   `geomBuffer`: Stores bounding box and tile assignment information for each Gaussian [S8, unofficial].
*   `binningBuffer`: Intermediate buffer for tile binning operations [S8, unofficial].
*   `imgBuffer`: Stores per-pixel accumulation state (transmittance, color sum) during rasterization [S8, unofficial].
*   `saved_data`: In the backward pass context, stores `px2gid` (pixel-to-Gaussian ID map, int64), `finalTs` (final transmittance), and input tensors for gradient computation [S7, unofficial].

### Steps

1.  **Projection:** Transform 3D Gaussian means $\mu_{3D}$ to camera space using the view matrix $W$. Project camera-space means $\mu_{cam}$ to 2D screen space $\mu_{2D}$ using the perspective projection formula:
    $$
    \mu_{2D} = \begin{bmatrix} \frac{f_x \mu_{cam,x}}{\mu_{cam,z}} + c_x \\ \frac{f_y \mu_{cam,y}}{\mu_{cam,z}} + c_y \end{bmatrix}
    $$
    where $f_x, f_y$ are focal lengths derived from `tanfovx`, `tanfovy` and image dimensions, and $c_x, c_y$ are principal points [S13, S14, unofficial].

2.  **Covariance Projection:** Compute the 2D covariance matrix $\Sigma_{2D}$ by linearizing the projective transformation. Let $J$ be the Jacobian of the projection transformation and $W$ be the viewing transformation matrix. The projected covariance is:
    $$
    \Sigma_{2D} = J W \Sigma_{3D} W^T J^T
    $$
    The Jacobian $J$ for a point $(x, y, z)$ in camera space with focal lengths $f_x, f_y$ is:
    $$
    J = \begin{bmatrix} f_x/z & 0 & -x f_x/z^2 \\ 0 & f_y/z & -y f_y/z^2 \end{bmatrix}
    $$
    [S2, S10]. The 3D covariance $\Sigma_{3D}$ is constructed from scale $s$ and rotation $q$ as $\Sigma_{3D} = R S S^T R^T$, where $R$ is the rotation matrix from quaternion $q$ and $S$ is the diagonal scale matrix [S5, unofficial].

3.  **Bounding Box and Tiling:** For each Gaussian, compute the axis-aligned bounding box (AABB) in screen space based on the 2D covariance (typically 3 standard deviations) [S14, unofficial]. Bin Gaussians into $16 \times 16$ tiles if their AABB intersects the tile [S14, unofficial].

4.  **Depth Sorting:** Within each tile, sort the Gaussians by their depth ($z$ coordinate in camera space) in descending order (back-to-front) or ascending (front-to-back) depending on the accumulation strategy. The standard 3DGS implementation sorts front-to-back for alpha compositing [S4][S13, S14, unofficial].

5.  **Rasterization (Alpha Compositing):** For each pixel, iterate through the sorted Gaussians that cover it. For each Gaussian $i$, compute the alpha value $\alpha_i$ and the color contribution:
    *   Compute the displacement vector $d = p - \mu_{2D,i}$ from the pixel center $p$ to the Gaussian mean [S13, unofficial].
    *   Compute the exponent: $power = -0.5 \cdot d^T \Sigma_{2D,i}^{-1} d$ [S13, unofficial].
    *   Compute alpha: $\alpha_i = o_i \cdot \exp(power)$, clamped to a maximum of 0.99 to prevent numerical instability [S4][S13, unofficial].
    *   Compute transmittance: $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$, with $T_1 = 1$ [S14, unofficial].
    *   Accumulate color: $C = \sum_{i \in N} c_i \alpha_i T_i$ [S4].
    *   Update transmittance for the next Gaussian: $T_{i+1} = T_i (1 - \alpha_i)$ [S13, unofficial].

6.  **Backpropagation:** The rasterizer exposes gradients with respect to `means3D`, `cov3D` (or `scales`/`rotations`), `opacities`, and `colors`. The backward pass computes gradients directly for the 3D parameters (position, scale, rotation, opacity, color) using hand-derived analytic gradients that incorporate the Jacobian $J$ of the projection transformation [S7, S15, unofficial]. The alpha channel gradient is handled by initializing it to zeros if undefined in the loss [S7, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def rasterize_gaussians(means3D, cov3D_precomp, opacities, colors_precomp, 
                        viewmatrix, projmatrix, tanfovx, tanfovy, 
                        bg, image_width, image_height, sh_degree, campos, 
                        scale_modifier=1.0, prefiltered=False):
    """
    Simplified Python-like pseudocode for the 3D Gaussian Splatting rasterizer.
    Note: The actual implementation is in CUDA for performance. This describes the logic.
    """
    # 1. Project 3D Gaussians to 2D
    means_cam = apply_view_transform(means3D, viewmatrix)
    cov2d = project_covariance(means_cam, cov3D_precomp, viewmatrix, projmatrix, 
                               tanfovx, tanfovy, image_width, image_height)
    means2d = project_means(means_cam, projmatrix, tanfovx, tanfovy, 
                            image_width, image_height)
    
    # 2. Compute bounding boxes and bin into tiles
    # Compute radii from cov2d (e.g., 3 standard deviations)
    radii = torch.sqrt(torch.max(cov2d[:, 0, 0], cov2d[:, 1, 1])) * 3.0
    
    # Create tile grid (e.g., 16x16)
    tile_size = 16
    num_tiles_x = (image_width + tile_size - 1) // tile_size
    num_tiles_y = (image_height + tile_size - 1) // tile_size
    
    # Assign Gaussians to tiles based on bounding box intersection
    gaussian_to_tile = {}
    for i in range(means3D.shape[0]):
        min_x = max(0, int(means2d[i, 0] - radii[i]))
        max_x = min(image_width, int(means2d[i, 0] + radii[i]))
        min_y = max(0, int(means2d[i, 1] - radii[i]))
        max_y = min(image_height, int(means2d[i, 1] + radii[i]))
        for ty in range(min_y // tile_size, (max_y + tile_size - 1) // tile_size):
            for tx in range(min_x // tile_size, (max_x + tile_size - 1) // tile_size):
                tile_key = (ty, tx)
                if tile_key not in gaussian_to_tile:
                    gaussian_to_tile[tile_key] = []
                gaussian_to_tile[tile_key].append(i)
                
    # 3. Sort Gaussians within each tile by depth
    sorted_gaussians = {}
    for tile_key, indices in gaussian_to_tile.items():
        indices_tensor = torch.tensor(indices)
        depths = means_cam[indices_tensor, 2]
        sorted_indices = indices_tensor[torch.argsort(depths)] # front-to-back
        sorted_gaussians[tile_key] = sorted_indices.tolist()
        
    # 4. Rasterize: Alpha Compositing
    out_img = torch.zeros((image_height, image_width, 3), device=means3D.device)
    out_alpha = torch.zeros((image_height, image_width), device=means3D.device)
    final_transmittance = torch.ones((image_height, image_width), device=means3D.device)
    
    for ty in range(num_tiles_y):
        for tx in range(num_tiles_x):
            tile_key = (ty, tx)
            if tile_key not in sorted_gaussians:
                continue
            tile_gaussians = sorted_gaussians[tile_key]
            
            for y in range(ty * tile_size, min((ty + 1) * tile_size, image_height)):
                for x in range(tx * tile_size, min((tx + 1) * tile_size, image_width)):
                    current_transmittance = final_transmittance[y, x]
                    current_color = out_img[y, x]
                    
                    for g in tile_gaussians:
                        if not covers_pixel(means2d[g], cov2d[g], x, y):
                            continue
                            
                        d = torch.tensor([x - means2d[g, 0], y - means2d[g, 1]])
                        inv_cov = torch.inverse(cov2d[g])
                        exponent = -0.5 * torch.dot(d, torch.matmul(inv_cov, d))
                        alpha = opacities[g] * torch.exp(exponent)
                        alpha = torch.clamp(alpha, max=0.99)
                        
                        color = colors_precomp[g]
                        contribution = color * alpha * current_transmittance
                        current_color = current_color + contribution
                        current_transmittance = current_transmittance * (1 - alpha)
                        
                        if current_transmittance < 1e-4:
                            break
                    
                    out_img[y, x] = current_color
                    final_transmittance[y, x] = current_transmittance
                    out_alpha[y, x] = 1 - current_transmittance

    out_img = out_img + bg * final_transmittance.unsqueeze(-1)
    return out_img, out_alpha, radii

def apply_view_transform(means3D, viewmatrix):
    ones = torch.ones_like(means3D[:, :1])
    means_hom = torch.cat([means3D, ones], dim=1)
    means_cam = torch.matmul(means_hom, viewmatrix.transpose(0, 1))
    return means_cam[:, :3]

def project_means(means_cam, projmatrix, tanfovx, tanfovy, width, height):
    z = means_cam[:, 2]
    x = means_cam[:, 0]
    y = means_cam[:, 1]
    fx = width / (2 * tanfovx)
    fy = height / (2 * tanfovy)
    px = (fx * x / z) + (width / 2)
    py = (fy * y / z) + (height / 2)
    return torch.stack([px, py], dim=1)

def project_covariance(means_cam, cov3D, viewmatrix, projmatrix, tanfovx, tanfovy, width, height):
    z = means_cam[:, 2]
    x = means_cam[:, 0]
    y = means_cam[:, 1]
    fx = width / (2 * tanfovx)
    fy = height / (2 * tanfovy)
    J = torch.zeros((means_cam.shape[0], 2, 3))
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -x * fx / (z**2)
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -y * fy / (z**2)
    W = viewmatrix[:3, :3]
    cov2d = torch.matmul(J, torch.matmul(W, torch.matmul(cov3D, W.transpose(1, 2))))
    cov2d = torch.matmul(cov2d, J.transpose(1, 2))
    return cov2d

def covers_pixel(mean2d, cov2d, px, py):
    d = torch.tensor([px - mean2d[0], py - mean2d[1]])
    inv_cov = torch.inverse(cov2d)
    exponent = -0.5 * torch.dot(d, torch.matmul(inv_cov, d))
    return exponent > -10.0 # Threshold for significant contribution
```

### Parameters and Typical Values
*   `scale_modifier`: 1.0 [S12, unofficial].
*   `tanfovx`, `tanfovy`: Derived from camera FOV [S12, unofficial].
*   `bg`: Typically [0, 0, 0] or [1, 1, 1] depending on background [S11, unofficial].
*   `prefiltered`: False [S12, unofficial].
*   `sh_degree`: 3 [S12, unofficial].

### Edge Cases and Pitfalls
*   **Undefined Alpha Gradient:** If the alpha channel is not used in the loss function, the gradient `v_outAlpha` may be undefined. It must be initialized to `zeros_like(finalTs)` before backward computation [S7, unofficial].
*   **Culled Gaussians:** Gaussians that are frustum culled or have a radius of 0 are invisible and excluded from gradient updates. The `screenspace_points` tensor retains gradients only for visible Gaussians [S12, unofficial].
*   **Normalization at Boundaries:** The adjustment factor $\theta = 0.05$ (in some variants) ensures normalization occurs even if weights sum to < 1 at boundaries, preventing derivative mismatches [S1].
*   **Memory Constraints:** Iterating over all Gaussians in a Python loop is slow and memory-intensive for large $N$ [S13, unofficial].

## Subtopics

### [Opacity Rendering with SH Colors](7480-opacity-rendering-with-sh-colors.md)
This method performs a rendering pass that uses the model's actual opacity values and precomputes colors from Spherical Harmonics (SH) in Python before rasterization, allowing the rasterizer to use precomputed colors. It differs from rasterizers with built-in SH evaluation by deferring directional color computation to the Python host layer rather than evaluating SH inside the GPU kernel. The source code initializes the color tensor to ones, indicating that actual SH evaluation is expected to be performed externally or as a simplification in the provided snippet.

### [3D Gaussian Unscented Transform (3DGUT)](9154-3d-gaussian-unscented-transform-3dgut.md)
3D Gaussian Unscented Transform (3DGUT) is a rasterization-based rendering technique for 3D Gaussian particles that replaces the standard Elliptical Weighted Average (EWA) splatting formulation with the Unscented Transform (UT). It approximates 3D Gaussian particles using a set of sigma points to enable exact projection under arbitrary nonlinear camera projections, such as those with distortion or rolling shutter effects, while retaining the efficiency of rasterization. Unlike its sibling [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md), which relies on linearization via Jacobians, 3DGUT avoids Jacobian derivation and approximation errors by approximating the particle itself. This alignment with ray-tracing formulations also supports secondary rays for phenomena like reflections and refraction.

### [RoofGS Quadratic Form Expansion and Coefficient Folding](10258-roofgs-quadratic-form-expansion-and-coefficient-folding.md)
RoofGS Quadratic Form Expansion and Coefficient Folding is a rasterization optimization that expands the Gaussian quadratic form to separate pixel-dependent terms from Gaussian-dependent terms, allowing pixel coordinates to be hoisted out of the primitive loop and reducing instruction overhead in the innermost rendering loop. It sets itself apart from standard 3D Gaussian Splatting rasterization by pre-computing and folding opacity and scaling factors into the quadratic coefficients, enabling a streamlined FMA (Fused Multiply-Add) sequence for exponent evaluation.

### [Transmittance of Gaussian Splatting](10263-transmittance-of-gaussian-splatting.md)
This method establishes that the image formation model of Gaussian Splatting (alpha-blending) is equivalent to a ray-marching volumetric rendering model under specific assumptions. It proves that the discrete accumulation of 2D Gaussian splats corresponds to the continuous integration of a view-dependent attenuation field. This equivalence validates the rasterization approach as a valid approximation of volume rendering, allowing for the interpretation of Gaussian opacity as integrated density along rays.

### [Rendering Pipeline and Configuration](11406-rendering-pipeline-and-configuration.md)
The Rendering Pipeline and Configuration defines the input validation, data preparation, and parameter packaging required to invoke the differentiable 3D Gaussian Splatting rasterizer. It solves the problem of translating high-level scene and camera definitions into the specific numerical formats and tensor layouts expected by the underlying CUDA kernel. It sets itself apart from the rasterizer itself by handling state setup, memory layout, and mutual exclusivity checks for color and covariance representations, rather than performing the pixel-wise projection and blending logic. It builds on [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) and is configured via [GaussianRasterizationSettings](2924-gaussianrasterizationsettings.md).

### [Differentiable Backpropagation Mechanisms](11407-differentiable-backpropagation-mechanisms.md)
This family defines the mathematical and algorithmic mechanisms for computing gradients of the rendering loss with respect to 3D Gaussian parameters (position, scale, rotation, opacity, color) during the training of Gaussian Splatting models [G]. It solves the problem of enabling end-to-end optimization of scene representations by providing differentiable paths from the final pixel color to the underlying 3D attributes [G]. It differs from standard rasterization by explicitly deriving chain-rule gradients for alpha compositing and basis function evaluations, and from non-differentiable methods by supporting arbitrary gradient estimation strategies including per-splat parallelization and stochastic estimation [G].

### [Multi-view Mini-batch Rasterization](13386-multi-view-mini-batch-rasterization.md)
Multi-view mini-batch rasterization is a training strategy that renders multiple viewpoints simultaneously within a single mini-batch to reduce gradient variance and improve convergence speed. It modifies the standard 3D Gaussian Splatting (3DGS) rasterizer pipeline by introducing view-specific frustum culling and a composite sorting ID, allowing the rasterizer to process multiple camera views in parallel while significantly reducing memory consumption compared to naive multi-view rendering. Unlike single-view training, this method increases performance metrics (PSNR/SSIM) but introduces higher memory overhead and preprocessing time.

### [Gaussian Normal Estimation](13447-gaussian-normal-estimation.md)
Gaussian Normal Estimation derives per-pixel surface normal maps directly from the geometry of 3D Gaussians during the differentiable rasterization process, providing geometric supervision without requiring additional learnable parameters. It sets itself apart from sibling methods by treating the shortest axis of the Gaussian covariance matrix as the local surface normal, allowing gradients from normal consistency losses to flow back to the Gaussian rotation and scale parameters.

### [Rasterization Variant](17388-rasterization-variant.md)
This article defines the family of differentiable rasterization methods that project 3D Gaussians to 2D screen space and accumulate color per pixel using alpha compositing, allowing gradients to flow back to Gaussian parameters (position, scale, rotation, opacity, color) [G]. It builds on [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) [G]. The family is distinguished by variations in how the projection, culling, blending, and auxiliary outputs are handled to support specific rendering pipelines (e.g., X-ray, hybrid 3D/2D, or mixed geometry) [G].

### [Camera Pose Gradient Computation](18044-camera-pose-gradient-computation.md)
This method computes the gradient of the rendering loss $\mathcal{L}$ with respect to virtual camera poses $\mathbf{T}_i$ to enable joint optimization of 3D Gaussian parameters and camera trajectories. It differs from standard differentiable rasterization by explicitly deriving the analytical Jacobian of the Gaussian mean transformation with respect to the camera pose, allowing gradients to flow from the image loss back to the pose parameters. This extends the backpropagation path of the parent method [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) to include extrinsic camera parameters.

### [Continuous Stochastic Solids Volume Rendering](18428-continuous-stochastic-solids-volume-rendering.md)
Continuous Stochastic Solids Volume Rendering is a technique that treats Gaussian primitives as continuous stochastic solids, replacing standard 3D Gaussian Splatting (3DGS) rasterization to improve geometric accuracy and depth synthesis quality. It solves the problem of floating-depth artifacts caused by vanilla 3DGS alpha-blending, which blends foreground and background depths, by allowing transmittance to vary continuously along each ray. Unlike sibling methods such as [3D Gaussian Unscented Transform (3DGUT)](9154-3d-gaussian-unscented-transform-3dgut.md) which use fixed median-depth selection, this method provides a differentiable, continuous formulation for depth and normal rendering.

### [Differentiable Gaussian Rasterization with Plane/Depth Output](19257-differentiable-gaussian-rasterization-with-plane-depth-outpu.md)
This method extends the standard differentiable Gaussian rasterizer to simultaneously output color, depth, and geometric auxiliary maps per pixel. It solves the problem of extracting dense geometric information from 3D Gaussian splats by treating depth and geometric attributes as additional channels in the alpha-compositing accumulation, allowing gradients to flow back to the 3D Gaussian parameters for geometry-aware training. It differs from standard color-only rasterization by maintaining and backpropagating through additional output tensors (`out_all_map`, `out_plane_depth`) alongside the color buffer.

### Gaussian Rasterization Kernel Fusion
Skip the concatenation of the two SH coefficient buffers (view-independent and view-dependent bands) and pass these buffers separately to the rasterization backend, fusing the concatenation into the rasterization kernel [S16, unofficial]. Fuse the activation functions for the scales, rotations, and opacities of the Gaussians into the rasterizer to avoid PyTorch-related overhead [S16, unofficial]. Fuse the gradient computations required for the added benefits during training [S16, unofficial].

### Isotropic Loss
A regularisation term applied during RGB-D optimization to prevent Gaussians from over-stretching along the viewing axis, particularly in textureless regions [S17, unofficial]. Standard rasterisation does not account for elongation along the viewing axis, causing Gaussians to over-stretch without isotropic regularisation [S17, unofficial]. On TUM RGB-D, ATE RMSE changes from 1.43 cm (w/o $E_{iso}$) to 1.47 cm (Ours) [S17, unofficial]. On Replica RGB-D, Ours achieves 2.25 cm average ATE RMSE [S17, unofficial]. On TUM RGB-D, isotropic regularisation yields only marginal performance difference [S17, unofficial]. On Replica RGB-D, it significantly improves camera tracking [S17, unofficial].

### Normal Prediction from Gaussians
Approximating the normal direction of a Gaussian using the axis with the minimum scaling coefficient, assuming Gaussians become flat, disc-like during optimization [S4]. Geometric normal for Gaussian $i$: $\hat{\boldsymbol{n}}_i = R \cdot \text{OneHot}(\arg\min(s_1, s_2, s_3))$, where $R \in SO(3)$ is the rotation matrix from quaternion $q$, and $s \in \mathbb{R}^3$ are scaling coefficients [S4]. Rotation matrix $R$ from quaternion $q=(w,x,y,z)^\top$: $R = \begin{bmatrix} 1 - 2(y^2+z^2) & 2(xy-wz) & 2(xz+wy) \\ 2(xy+wz) & 1 - 2(x^2+z^2) & 2(yz-wx) \\ 2(xz-wy) & 2(yz+wx) & 1 - 2(x^2+y^2) \end{bmatrix}$ [S4].

### Parallel N-Dimensional Gaussian Rasterization
A point-based alpha-blending technique for rasterizing feature maps alongside RGB, maintaining matching sizes for both to mitigate inconsistent spatial resolution inherent in tile-based rasterization. Dimensions are flexible to adapt to various foundational models [S18]. Rasterize features using ParallelRasterizer with inputs X, C, Σ, A, F, V to produce rendered feature map Fs [S18]. If refinement step, iterate over Gaussians (x, q, c, α, f): if opacity α < ε or Gaussian is too large, remove it [S18]. Learning rate for feature rendering optimization using Adam optimizer [S18]. Learning rate for the Speed-up Module feature decoder network using Adam optimizer [S18]. Image resolution strategy: render at 4 times lower resolution and upsample twice after 250 and 500 iterations [S18]. Standard exponential decay scheduling used similar to reference [11] [S18].

### Simplified Gaussian Rasterization
Rasterizes Gaussians to compute accumulated weights and max counts without full color/SH evaluation [S19, unofficial]. 1. Pack args (omits `flag_max_count`, includes `culling`) [S19, unofficial]. 2. Call `_C.rasterize_gaussians_simp(*args)` [S19, unofficial]. 3. Return `color, radii, accum_weights_ptr, accum_weights_count, accum_max_count` [S19, unofficial].

### Depth-aware Gaussian Rasterization
Rasterizes Gaussians while computing depth, discriminants, and group indices for depth-based rendering [S19, unofficial]. 1. Pack args (omits `flag_max_count`, includes `culling`) [S19, unofficial]. 2. Call `_C.rasterize_gaussians_depth(*args)` [S19, unofficial]. 3. Return dict with keys: render, out_pts, rendered_depth, discriminants, gidx, accum_alpha [S19, unofficial].

### Differentiable Bilinear Point Splatting
A rasterization technique where each point is splatted to the closest 2x2 pixels after projection, avoiding aliasing and approximate gradients associated with one-pixel point rendering [S20]. Blending: Blend all $N$ points in depth order using the computed opacities and weights, following the standard alpha-compositing formulation (Eq. 1 in source, implied standard transmittance/opacity blend) [S20]. Projection: $p = P \cdot V \cdot p_w$, where $p_w = (x, y, z)^T$ is the point in world coordinates, and $P$ and $V$ are the intrinsic and extrinsic camera matrices respectively. Result is image coordinates $p = (u, v, d)^T$ [S20]. Opacity Weighting: $\alpha = \alpha_h \cdot (1 - |u - u_i|) \cdot (1 - |v - v_i|)$, where $(u_i, v_i)^T$ are the center points of the 2x2 closest pixels ($i \in \{0..3\}$). This weights the point's contribution based on its projected position [S20]. Differs from TRIPS [19] which uses trilinear interpolation into an image pyramid based on a learned per-point radius. This method renders high-quality feature images without interpolation with respect to a third dimension [S20].

### 3DGS Optimization with Dual Loss
End-to-end adjustment of Gaussian primitive attributes using differentiable rasterization and a combined loss function to match enhanced synthetic views [S21]. Project 3D Gaussians onto the 2D view plane [S21]. Perform alpha blending using an efficient tile-based rasterizer to synthesize final pixel colors [S21]. Backpropagate gradients through the entire differentiable rendering pipeline [S21]. Update all trainable parameters of the Gaussian primitives using the Adam optimizer [S21]. L = (1 - λ)L_L1 + λ*L_D-SSIM, where λ = 0.2 [S21]. λ: Weight for D-SSIM loss, set to 0.2 [S21].

## Operating characteristics
The rasterizer operates in $O(N)$ time complexity with respect to the number of Gaussians, but the constant factor is significantly reduced by tile-based culling and sorting [S14, unofficial]. Memory complexity is also $O(N)$ for storing Gaussian parameters and intermediate buffers [S13, unofficial]. Measured performance on standard hardware (e.g., NVIDIA RTX 3090) allows for real-time rendering (30+ FPS) at 1080p resolution for scenes with hundreds of thousands of Gaussians [S15, unofficial]. The reference implementation uses a Python/PyTorch loop for rasterization, which is interpreter-bound and slow, and memory-intensive for large $N$ [S13, unofficial]. Optimized libraries transition to C++/CUDA kernels for real-time performance [S13, unofficial]. Strengths include high rendering speed and differentiability, enabling end-to-end training [S15, unofficial]. Limitations include artifacts from linearization approximations in projection and potential instability with very large or small Gaussians [S1][S13, unofficial]. It is best used for novel view synthesis and training of 3D Gaussian scene representations, and less suitable for scenes requiring exact ray-traced visibility or complex volumetric effects without extensions [S9].

## Background
The 3D Gaussian Splatting Differentiable Rasterizer was introduced by Kerbl et al. in 2023 in the paper "3D Gaussian Splatting for Real-Time Radiance Field Rendering" [S15, unofficial]. It builds on earlier work in differentiable rendering and splatting, such as EWA splatting [S15, unofficial]. The method was developed to address the slow rendering speeds of neural radiance fields (NeRFs) by using explicit 3D Gaussian primitives and a fast, differentiable rasterization pipeline [S3, S9]. It is widely used in 3D computer vision, particularly in novel view synthesis, 3D reconstruction, and SLAM [S4][S17, unofficial].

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
