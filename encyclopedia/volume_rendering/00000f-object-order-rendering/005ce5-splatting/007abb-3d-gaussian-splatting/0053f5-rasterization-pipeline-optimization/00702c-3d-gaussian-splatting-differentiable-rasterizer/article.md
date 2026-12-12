# 3D Gaussian Splatting Differentiable Rasterizer

Also called: 3D Gaussian Rasterization, 3D Gaussian Rasterization and Rendering, 3DGS Renderer, 3DGS rasterization pipeline, Differentiable Gaussian Rasterization, Differentiable Tile-based Rasterization, Point Cloud Splatting, differentiable splatting

## Overview

The 3D Gaussian Splatting Differentiable Rasterizer is a tile-based rendering method that projects a set of 3D Gaussian primitives onto a 2D image plane and accumulates their contributions via alpha compositing to produce an RGB image [S2][S4][S6, unofficial]. It solves the problem of efficiently rendering explicit point-cloud-based scene representations by replacing volumetric ray marching with screen-space rasterization, enabling real-time performance and end-to-end differentiability for gradient-based optimization of Gaussian parameters (position, scale, rotation, opacity, color) [S3][S9][S15, unofficial]. Unlike NeRF’s continuous volumetric integration, this method uses discrete 2D Gaussian splats, estimating opacity by evaluating projected 2D Gaussians rather than integrating density fields [S9]. It sets itself apart from sibling methods by providing the foundational differentiable pipeline upon which variants like [Opacity Rendering with SH Colors](7480-opacity-rendering-with-sh-colors.md) and [Hardware-Accelerated Gaussian Rasterization](7329-hardware-accelerated-gaussian-rasterization.md) are built, focusing on the core projection, sorting, and blending logic [S14, unofficial][S15, unofficial].

## How it works

**Inputs and Outputs:**
*   **Inputs:**
    *   `means3D`: Tensor of shape $(N, 3)$, 3D positions of $N$ Gaussians in world or camera space [S14, unofficial].
    *   `cov3D` or `scales`/`rotations`: 3D covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$, or decomposed scale $s \in \mathbb{R}^3$ and rotation quaternion $q \in \mathbb{R}^4$ [S4][S14, unofficial].
    *   `opacities`: Tensor of shape $(N,)$, scalar opacity values $o_i$ [S14, unofficial].
    *   `colors`: Tensor of shape $(N, 3)$, RGB colors $c_i$ [S14, unofficial].
    *   `viewmatrix`: $4 \times 4$ view transformation matrix $W$ [S2][S14, unofficial].
    *   `projmatrix`: $4 \times 4$ projection matrix (or intrinsics $K$ and focal lengths) [S14, unofficial].
    *   `image_width`, `image_height`: Integer dimensions of the output image [S12, unofficial].
    *   `bg`: Background color tensor [S12, unofficial].
*   **Outputs:**
    *   `rendered_image`: Tensor of shape $(H, W, 3)$, the final RGB image [S12, unofficial].
    *   `radii`: Tensor of shape $(N,)$, radius of each Gaussian in pixels (for culling) [S12, unofficial].
    *   Gradients for input tensors (via autograd) [S15, unofficial].
    *   `rendered_opacity`: Not given in the sources.

**Data Structures:**
*   The rasterizer operates on a tile-based structure [S14, unofficial].
*   The image is divided into fixed-size tiles (typically $16 \times 16$ pixels) [S14, unofficial].
*   Gaussian attributes are stored in contiguous tensors for cache efficiency [S14, unofficial].
*   For each tile, a list of Gaussians that intersect the tile’s bounding box is maintained [S14, unofficial].
*   A sorting buffer stores Gaussian indices sorted by depth within each tile [S14, unofficial].

**Steps:**

1.  **Projection:**
    Project each 3D Gaussian from 3D space to 2D screen space [S12, unofficial].
    *   Transform 3D mean $\mu_{3D}$ to camera space: $\mu_{cam} = W \mu_{3D}$ [S2][S6, unofficial].
    *   Project to 2D pixel coordinates $\mu_{2D}$:
        $$ \mu_{2D} = \begin{bmatrix} \frac{f_x \mu_{cam,x}}{\mu_{cam,z}} + c_x \\ \frac{f_y \mu_{cam,y}}{\mu_{cam,z}} + c_y \end{bmatrix} $$
        where $f_x, f_y$ are focal lengths and $c_x, c_y$ are principal points [S13, unofficial][S14, unofficial].
    *   Compute the 2D covariance matrix $\Sigma_{2D}$ using the Jacobian $J$ of the projective transformation and the viewing matrix $W$:
        $$ \Sigma_{2D} = J W \Sigma_{3D} W^T J^T $$
        where $J$ is the Jacobian of the affine approximation of the projective transformation at the Gaussian center [S2][S6, unofficial]. Specifically, if $J = \begin{bmatrix} f_x/z & 0 & -x f_x/z^2 \\ 0 & f_y/z & -y f_y/z^2 \end{bmatrix}$, then $\Sigma_{2D}$ is a $2 \times 2$ matrix [S10].

2.  **Culling and Binning:**
    *   Compute the axis-aligned bounding box (AABB) for each projected 2D Gaussian, typically based on $3\sigma$ (99th percentile) of the covariance ellipse [S14, unofficial].
    *   Bin Gaussians into tiles: A Gaussian is added to a tile’s list if its AABB intersects the tile’s bounds [S14, unofficial].
    *   Frustum culling: Exclude Gaussians outside the camera frustum or with zero radius [S12, unofficial].

3.  **Depth Sorting:**
    *   Sort the Gaussians in each tile’s list by their depth ($z$ coordinate in camera space) in descending order (back-to-front) or ascending (front-to-back) depending on the compositing implementation [S10][S13, unofficial].

4.  **Rasterization (Alpha Compositing):**
    For each pixel in each tile:
    *   Initialize transmittance $T = 1.0$ and color $C = \text{bg}$ [S13, unofficial].
    *   Iterate through the sorted Gaussians $i$ covering the pixel:
        *   Compute the displacement vector $d = p - \mu_{2D,i}$ from the pixel center to the Gaussian mean [S13, unofficial].
        *   Compute the exponent:
            $$ \text{power} = -0.5 \cdot d^T \Sigma_{2D,i}^{-1} d $$
        *   Compute the alpha value:
            $$ \alpha_i = o_i \cdot \exp(\text{power}) $$
            Clamp $\alpha_i$ to a maximum value (e.g., 0.99) to avoid division by zero or numerical instability [S13, unofficial].
        *   Update transmittance and color:
            $$ C = C + c_i \cdot \alpha_i \cdot T $$
            $$ T = T \cdot (1 - \alpha_i) $$
        *   If $T < \epsilon$ (e.g., $10^{-4}$), break the loop for this pixel [S13, unofficial].
    *   The final pixel color is $C$ [S4][S10].

5.  **Backpropagation:**
    *   Compute gradients of the loss with respect to the output image [S15, unofficial].
    *   Propagate gradients back through the alpha compositing loop to compute gradients for $\alpha_i$, and subsequently for $\mu_{2D,i}$, $\Sigma_{2D,i}$, $o_i$, and $c_i$ [S15, unofficial].
    *   Chain rule gradients flow back to 3D parameters ($\mu_{3D}, \Sigma_{3D}, o, c$) via the projection Jacobians [S14, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def rasterize_gaussians(means3D, cov3D, opacities, colors, viewmatrix, projmatrix, 
                        image_width, image_height, bg_color, tile_size=16):
    """
    Differentiable tile-based rasterization of 3D Gaussians.
    
    Args:
        means3D: (N, 3) Tensor, 3D positions.
        cov3D: (N, 3, 3) Tensor, 3D covariance matrices.
        opacities: (N,) Tensor, scalar opacities.
        colors: (N, 3) Tensor, RGB colors.
        viewmatrix: (4, 4) Tensor, view transformation W.
        projmatrix: (4, 4) Tensor, projection matrix.
        image_width: int, width of the image.
        image_height: int, height of the image.
        bg_color: (3,) Tensor, background color.
        tile_size: int, size of rasterization tiles.
        
    Returns:
        rendered_image: (H, W, 3) Tensor.
        transmittance: (H, W, 1) Tensor.
    """
    N = means3D.shape[0]
    H, W = image_height, image_width
    device = means3D.device
    
    # 1. Project to Camera Space
    means3D_h = torch.cat([means3D, torch.ones(N, 1, device=device)], dim=1)
    means_cam_h = means3D_h @ viewmatrix.T
    means_cam = means_cam_h[:, :3]
    
    # 2. Project to 2D Screen Space
    fx, fy = projmatrix[0, 0], projmatrix[1, 1]
    cx, cy = projmatrix[0, 2], projmatrix[1, 2]
    z_cam = means_cam[:, 2].unsqueeze(1)
    z_cam = torch.clamp(z_cam, min=1e-6)
    
    means2D_x = (fx * means_cam[:, 0] / z_cam) + cx
    means2D_y = (fy * means_cam[:, 1] / z_cam) + cy
    means2D = torch.stack([means2D_x, means2D_y], dim=1)
    
    # 3. Compute 2D Covariance
    R = viewmatrix[:3, :3]
    cov_cam = torch.einsum('ij,njk,lk->nil', R, cov3D, R)
    
    J = torch.zeros(N, 2, 3, device=device)
    z = z_cam.squeeze()
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * means_cam[:, 0] / (z ** 2)
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * means_cam[:, 1] / (z ** 2)
    
    Sigma2D = torch.bmm(torch.bmm(J, cov_cam), J.transpose(1, 2))
    
    # 4. Culling and Binning
    radii = torch.sqrt(torch.max(Sigma2D[:, 0, 0], Sigma2D[:, 1, 1])) * 3.0
    valid_mask = (radii > 0) & (means2D[:, 0] >= 0) & (means2D[:, 0] < W) & (means2D[:, 1] >= 0) & (means2D[:, 1] < H)
    valid_indices = torch.where(valid_mask)[0]
    
    # Initialize tile lists
    num_tiles_x = (W + tile_size - 1) // tile_size
    num_tiles_y = (H + tile_size - 1) // tile_size
    tile_lists = [[] for _ in range(num_tiles_x * num_tiles_y)]
    
    for idx in valid_indices:
        mu = means2D[idx]
        r = radii[idx]
        min_x = max(0, int(mu[0] - r))
        max_x = min(W, int(mu[0] + r))
        min_y = max(0, int(mu[1] - r))
        max_y = min(H, int(mu[1] + r))
        
        for ty in range((min_y // tile_size), (max_y // tile_size) + 1):
            for tx in range((min_x // tile_size), (max_x // tile_size) + 1):
                tile_id = ty * num_tiles_x + tx
                tile_lists[tile_id].append(idx.item())
                
    # 5. Depth Sorting
    for t in range(len(tile_lists)):
        tile_lists[t].sort(key=lambda i: means_cam[i, 2], reverse=True)
        
    # 6. Rasterization
    rendered_image = bg_color.unsqueeze(0).unsqueeze(0).expand(H, W, 3).clone()
    transmittance = torch.ones(H, W, 1, device=device)
    
    for t in range(len(tile_lists)):
        tile_ty = t // num_tiles_x
        tile_tx = t % num_tiles_x
        y_start, y_end = tile_ty * tile_size, min((tile_ty + 1) * tile_size, H)
        x_start, x_end = tile_tx * tile_size, min((tile_tx + 1) * tile_size, W)
        
        for idx in tile_lists[t]:
            mu = means2D[idx]
            cov = Sigma2D[idx]
            alpha = opacities[idx]
            color = colors[idx]
            
            # Precompute inverse covariance for this Gaussian
            try:
                inv_cov = torch.inverse(cov)
            except RuntimeError:
                continue
                
            for y in range(y_start, y_end):
                for x in range(x_start, x_end):
                    pixel = torch.tensor([x, y], device=device, dtype=torch.float32)
                    d = pixel - mu
                    power = -0.5 * torch.dot(d, inv_cov @ d)
                    alpha_i = alpha * torch.exp(power)
                    alpha_i = torch.clamp(alpha_i, max=0.99)
                    
                    T = transmittance[y, x, 0]
                    if T < 1e-4:
                        continue
                        
                    rendered_image[y, x] = rendered_image[y, x] + color * alpha_i * T
                    transmittance[y, x, 0] = T * (1 - alpha_i)
                    
    return rendered_image, transmittance
```

**Parameters:**
*   `tile_size`: Typically $16 \times 16$ pixels [S14, unofficial].
*   `scaling_modifier`: Scalar multiplier for Gaussian scales. Default is 1.0 [S11, unofficial][S12, unofficial].
*   `sh_degree`: Spherical harmonic degree for color representation. Default is 3 [S12, unofficial].
*   `prefiltered`: Boolean flag. If True, assumes colors are precomputed [S12, unofficial].
*   `lambda_dssim`: Weight for SSIM term in loss. Typical value not specified in text [S8, unofficial].
*   `lambda_opacity`: Weight for opacity mask loss. Enabled when $> 0$ [S8, unofficial].
*   `lambda_normal_render_depth`: Weight for normal consistency loss. Typical value 0.01 [S8, unofficial].

**Edge Cases and Pitfalls:**
*   **Undefined Alpha Gradient:** If the alpha channel is not used in the loss, `v_outAlpha` may be undefined. Handle by initializing to `zeros_like(finalTs)` [S7, unofficial].
*   **Frustum Culling:** Gaussians outside the frustum or with zero radius are invisible and excluded from gradient updates [S12, unofficial].
*   **Memory Constraints:** Iterating over all Gaussians in a Python loop is slow and memory-intensive for large $N$ [S13, unofficial].
*   **Normalization:** Derivatives of splat weights need normalization by accumulated weights to match the forward pass, especially at boundaries [S1].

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
Depth and Normal Estimation methods extract dense geometric information (surface normals and depth maps) from 3D Gaussian Splatting representations by extending the differentiable rasterization pipeline. Unlike standard color-only rendering, these methods treat geometric attributes as additional channels in the alpha-compositing accumulation, allowing gradients to flow back to the 3D Gaussian parameters for geometry-aware training. They set themselves apart from sibling methods by providing explicit geometric supervision without requiring additional learnable parameters or external neural networks, relying instead on the intrinsic geometry of the Gaussians themselves.

### Gaussian Rasterization Kernel Fusion
Skips concatenation of SH coefficient buffers and passes them separately to the rasterization backend, fusing concatenation into the kernel [S16, unofficial]. Fuses activation functions for scales, rotations, and opacities into the rasterizer to avoid PyTorch overhead [S16, unofficial]. Fuses gradient computations for added benefits during training [S16, unofficial].

### Isotropic Loss
A regularization term applied during RGB-D optimization to prevent Gaussians from over-stretching along the viewing axis, particularly in textureless regions [S17, unofficial]. Standard rasterization does not account for elongation along the viewing axis, causing over-stretching without it [S17, unofficial]. On TUM RGB-D, ATE RMSE changes from 1.43 cm to 1.47 cm; on Replica RGB-D, it achieves 2.25 cm average ATE RMSE [S17, unofficial]. Yields marginal performance difference on TUM RGB-D but significantly improves camera tracking on Replica RGB-D [S17, unofficial].

### Parallel N-Dimensional Gaussian Rasterization
A point-based alpha-blending technique for rasterizing feature maps alongside RGB, maintaining matching sizes to mitigate inconsistent spatial resolution in tile-based rasterization [S18]. Rasterizes features using ParallelRasterizer with inputs X, C, Σ, A, F, V to produce rendered feature map Fs [S18]. If refinement step, iterates over Gaussians and removes those with opacity < ε or too large [S18]. Uses Adam optimizer for feature rendering and Speed-up Module decoder networks [S18]. Renders at 4x lower resolution and upsamples twice after 250 and 500 iterations, with standard exponential decay scheduling [S18].

### Simplified Gaussian Rasterization
Rasterizes Gaussians to compute accumulated weights and max counts without full color/SH evaluation [S19, unofficial]. Packs args (omits `flag_max_count`, includes `culling`), calls `_C.rasterize_gaussians_simp(*args)`, and returns `color, radii, accum_weights_ptr, accum_weights_count, accum_max_count` [S19, unofficial].

### Differentiable Bilinear Point Splatting
A rasterization technique where each point is splatted to the closest 2x2 pixels after projection, avoiding aliasing and approximate gradients associated with one-pixel point rendering [S20]. Blends all N points in depth order using computed opacities and weights following standard alpha-compositing [S20]. Projection: $p = P \cdot V \cdot p_w$, where $p_w$ is world coordinates, P and V are intrinsic/extrinsic matrices, yielding image coordinates $p = (u, v, d)^T$ [S20]. Opacity weighting: $\alpha = \alpha_h \cdot (1 - |u - u_i|) \cdot (1 - |v - v_i|)$, weighting contribution based on projected position to closest 2x2 pixels [S20]. Differs from TRIPS which uses trilinear interpolation into an image pyramid [S20].

### 3DGS Optimization with Dual Loss
End-to-end adjustment of Gaussian primitive attributes using differentiable rasterization and a combined loss function to match enhanced synthetic views [S21]. Projects 3D Gaussians onto 2D view plane, performs alpha blending using efficient tile-based rasterizer, backpropagates gradients, and updates parameters using Adam optimizer [S21]. Loss: $L = (1 - \lambda)L_{L1} + \lambda L_{D-SSIM}$, where $\lambda = 0.2$ [S21].

## Operating characteristics

Measured performance: Real-time performance (30+ FPS) is achievable on modern GPUs with optimized CUDA kernels [S15, unofficial]. The original Python/PyTorch implementation is slow and interpreter-bound [S13, unofficial].

## Background

The method was introduced as a differentiable rasterization technique for 3D Gaussian Splatting, projecting 3D Gaussians onto a 2D image plane and accumulating colors via alpha blending [S11, unofficial][S14, unofficial]. It enables end-to-end optimization of Gaussian parameters using gradient descent [S15, unofficial].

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
