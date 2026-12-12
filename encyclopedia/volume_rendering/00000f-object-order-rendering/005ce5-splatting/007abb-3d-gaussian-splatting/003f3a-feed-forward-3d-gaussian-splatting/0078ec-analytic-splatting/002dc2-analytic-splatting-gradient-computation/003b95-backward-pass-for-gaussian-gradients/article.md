# Backward Pass for Gaussian Gradients

Also called: Gaussian Splatting Backpropagation, Splatter Backpropagation, Gaussian Rasterization (Backward Pass)

## Overview
The backward pass for Gaussian gradients computes the exact gradient of a scalar loss $\mathcal{L}$ with respect to all 3D Gaussian parameters (means, covariances, opacities, scales, rotations, colors, and spherical harmonic coefficients) given the gradient of the loss with respect to the rendered image pixels [S1, S2, S3, S4, S5, unofficial]. It solves the problem of enabling end-to-end differentiable training of Gaussian splatting by propagating pixel-space errors back through the volume rendering equation and the analytic splatting projection [S2, S5, unofficial]. It is distinct from its parent, [Analytic-Splatting Gradient Computation](5597-analytic-splatting-gradient-computation.md), which only computes gradients for the 2D covariance matrix elements; this method extends that to the full parameter space including 3D means, rotations, and scales, and handles the front-to-back compositing chain rule [S5, unofficial]. It differs from [Gaussian Triangle Rendering](13263-gaussian-triangle-rendering.md) by operating on continuous Gaussian primitives rather than discrete mesh triangles [S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `dL_dpix`: Gradient of the loss with respect to the output color pixels, shape $(H, W, 3)$ [S4, unofficial].
    *   `dL_dfeaturepix`: (Optional) Gradient of the loss with respect to output feature map pixels [S4, unofficial].
    *   Saved tensors from the forward pass: `means3D` $(P, 3)$, `means2D` $(P, 3)$, `conic_opacity` $(P, 2, 2)$ or decomposed covariance/opacity, `colors_precomp` or `sh` coefficients, `radii` $(P)$, `geomBuffer`, `binningBuffer`, `imageBuffer` [S1, S3, S4, unofficial].
    *   Camera parameters: `viewmatrix`, `projmatrix`, `campos`, `tan_fovx`, `tan_fovy`, image dimensions $W, H$ [S4, unofficial].
*   **Outputs:**
    *   Gradients for all input parameters: `grad_means3D` $(P, 3)$, `grad_means2D` $(P, 3)$, `grad_opacities` $(P, 1)$, `grad_scales` $(P, 3)$, `grad_rotations` $(P, 4)$, `grad_cov3Ds_precomp` $(P, 6)$, `grad_colors_precomp` $(P, 3)$, `grad_sh` $(P, M, 3)$, `grad_dc` $(P, 3)$, followed by `None` values for unused buffers [S1, S3, S4, unofficial].

**Data Structures:**
The backward pass reuses the state layouts from the forward pass, reconstructed from the saved buffers [S4, unofficial]:
*   `GeometryState`: Contains `means2D`, `conic_opacity` (or `cov3D`), `clamped` visibility flags, `rgb` (if no precomp colors) [S4, unofficial].
*   `BinningState`: Contains `point_list` for tile-based sorting [S4, unofficial].
*   `ImageState`: Contains `ranges` (start/end indices per tile), `accum_alpha`, `n_contrib` [S4, unofficial].

**Numbered Steps:**

1.  **Initialization and State Reconstruction:**
    *   Extract $P$ (number of Gaussians) and $M$ (number of SH bands) from saved tensors [S3, unofficial].
    *   Allocate gradient tensors of shape $(P, 3)$ for means, $(P, 1)$ for opacity, $(P, 6)$ for covariances, $(P, 3)$ for colors, $(P, M, 3)$ for SH, $(P, 3)$ for scales, $(P, 4)$ for rotations, and $(P, 2, 2)$ for 2D conic gradients [S3, unofficial].
    *   Reconstruct `GeometryState`, `BinningState`, and `ImageState` from the saved buffers [S4, unofficial].
    *   Determine color pointer: use `colors_precomp` if available, otherwise use `geomState.rgb` [S4, unofficial].
    *   Determine covariance pointer: use `cov3D_precomp` if available, otherwise use `geomState.cov3D` [S4, unofficial].
    *   Calculate focal lengths: $f_y = H / (2.0 \cdot \tan\_fovy)$, $f_x = W / (2.0 \cdot \tan\_fovx)$ [S4, unofficial].

2.  **Backward Rendering Kernel (`BACKWARD::render`):**
    *   Launch a CUDA kernel processing tiles in parallel [S4, unofficial]. For each pixel $(x, y)$, iterate through contributing Gaussians in **reverse order** (back to front) as stored in the forward pass [S5, unofficial].
    *   Let $n$ be the index of the Gaussian in the front-to-back order [S5, unofficial]. Let $T_n$ be the transmittance after Gaussian $n$ (with $T_N$ being the final transmittance saved from the forward pass, where $N$ is the last contributing Gaussian) [S5, unofficial].
    *   Compute the gradient of the loss with respect to the color $c_n$, opacity $\alpha_n$, 2D mean $\mu'_n$, and 2D covariance $\Sigma'_n$ of Gaussian $n$ contributing to pixel $i$ [S5, unofficial].

    **Depth Compositing Gradients (Color and Opacity):**
    *   The rendered color is $C_i(k) = \sum_n c_n(k) \alpha_n T_n$ [S5, unofficial].
    *   Gradient w.r.t. color $c_n(k)$:
        $$ \frac{\partial C_i(k)}{\partial c_n(k)} = \alpha_n T_n \quad (22) $$
        Thus, $\frac{\partial \mathcal{L}}{\partial c_n(k)} = \frac{\partial \mathcal{L}}{\partial C_i(k)} \alpha_n T_n$ [S5, unofficial].
    *   Gradient w.r.t. opacity $\alpha_n$:
        $$ \frac{\partial C_i(k)}{\partial \alpha_n} = c_n(k) T_n - \frac{S_n(k)}{1 - \alpha_n} \quad (24) $$
        where $S_n(k) = \sum_{m > n} c_m(k) \alpha_m T_m$ [S5, unofficial].
        To compute $S_n$ efficiently during the backward pass, initialize $S_N(k) = 0$ and iterate backward:
        $$ S_{n-1}(k) = c_n(k) \alpha_n T_n + S_n(k) \quad (25) $$
    *   Gradient w.r.t. transmittance $T_n$ (needed for opacity gradient via chain rule, though often handled implicitly or via the $S_n$ term):
        The transmittance $T_n$ is computed iteratively backward from the saved $T_N$:
        $$ T_{n-1} = \frac{T_n}{1 - \alpha_{n-1}} \quad (23) $$
        In the standard 3DGS backward pass, the opacity gradient formula (24) accounts for the direct effect of $\alpha_n$ on the current pixel and the indirect effect via $T_{n-1}$ on subsequent (front) Gaussians [S5, unofficial]. The term $\frac{S_n(k)}{1-\alpha_n}$ represents the gradient flowing through the transmittance to the front [S5, unofficial].

    **2D Mean and Covariance Gradients:**
    *   The opacity $\alpha_n$ depends on the 2D mean $\mu'_n$ and covariance $\Sigma'_n$ via the exponent $\sigma_n = \frac{1}{2} (\mathbf{p} - \boldsymbol{\mu}'_n)^T (\boldsymbol{\Sigma}'_n)^{-1} (\mathbf{p} - \boldsymbol{\mu}'_n)$, where $\mathbf{p}$ is the pixel coordinate [S5, unofficial].
    *   $\alpha_n = o_n \exp(-\sigma_n)$.
    *   Gradients w.r.t. opacity $o_n$ and $\sigma_n$:
        $$ \frac{\partial \alpha_n}{\partial o_n} = \exp(-\sigma_n), \quad \frac{\partial \alpha_n}{\partial \sigma_n} = -o_n \exp(-\sigma_n) \quad (26) $$
    *   Gradient w.r.t. 2D mean $\mu'_n$:
        $$ \frac{\partial \sigma_n}{\partial \mu'_n} = \Sigma'_n^{-1} \Delta_n \quad (27) $$
        where $\Delta_n = \mathbf{p} - \boldsymbol{\mu}'_n$ [S5, unofficial].
        Thus, $\frac{\partial \mathcal{L}}{\partial \mu'_n} = \frac{\partial \mathcal{L}}{\partial \alpha_n} \frac{\partial \alpha_n}{\partial \sigma_n} \frac{\partial \sigma_n}{\partial \mu'_n}$ [S5, unofficial].
    *   Gradient w.r.t. 2D covariance $\Sigma'_n$:
        Let $Y = (\Sigma'_n)^{-1}$. The Jacobian of $\sigma_n$ w.r.t. $Y$ is:
        $$ \frac{\partial \sigma_n}{\partial Y} = \frac{1}{2} \Delta_n \Delta_n^\top \quad (28) $$
        Using the identity $\frac{\partial Y}{\partial x} = -Y \frac{\partial \Sigma'_n}{\partial x} Y$, the gradient w.r.t. $\Sigma'_n$ is:
        $$ \frac{\partial \sigma_n}{\partial \Sigma'_n} = -\frac{1}{2} \Sigma'_n^{-1} \Delta_n \Delta_n^\top \Sigma'_n^{-1} \quad (31) $$
        Thus, $\frac{\partial \mathcal{L}}{\partial \Sigma'_n} = \frac{\partial \mathcal{L}}{\partial \alpha_n} \frac{\partial \alpha_n}{\partial \sigma_n} \frac{\partial \sigma_n}{\partial \Sigma'_n}$ [S5, unofficial].

3.  **Preprocessing Kernel (`BACKWARD::preprocess`):**
    *   This kernel computes gradients for 3D parameters from the 2D gradients ($\frac{\partial \mathcal{L}}{\partial \mu'_n}, \frac{\partial \mathcal{L}}{\partial \Sigma'_n}$) obtained in Step 2 [S2, S4, unofficial].
    *   **Projection Gradients:**
        *   Compute gradients w.r.t. camera coordinates $t$ (the 3D mean projected into camera space, homogeneous) [S5, unofficial].
        *   Gradient w.r.t. 2D mean contribution to $t$:
            $$ \frac{\partial \mathcal{L}_{\mu'}}{\partial t} = \frac{1}{2} P^{\top} \begin{bmatrix} w/t_w & 0 & 0 & -w \cdot t_x / t_w^2 \\ 0 & h/t_w & 0 & -w \cdot t_y / t_w^2 \end{bmatrix}^{\top} \frac{\partial \mathcal{L}}{\partial \mu'} \quad (33) $$
            where $P$ is the projection matrix and $t_w$ is the homogeneous coordinate [S5, unofficial].
        *   Gradient w.r.t. covariance contribution to $t$ (via $\Sigma' = T \Sigma T^\top$):
            $$ \frac{\partial \mathcal{L}}{\partial T} = \frac{\partial \mathcal{L}}{\partial \Sigma'} T \Sigma^\top + \frac{\partial \mathcal{L}}{\partial \Sigma'} T \Sigma \quad (36) $$
            The gradient flows through the transformation matrix $T$ [S5, unofficial].
        *   Gradients w.r.t. camera coordinates $t$ via Jacobians of $J$ (projection):
            $$ \frac{\partial J}{\partial t_x} = \begin{bmatrix} 0 & 0 & -f_x/t_x^2 \\ 0 & 0 & 0 \end{bmatrix}, \quad \frac{\partial J}{\partial t_y} = \begin{bmatrix} 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & -f_y/t_y^2 \end{bmatrix}, \quad (37) $$
            $$ \frac{\partial J}{\partial t_z} = \begin{bmatrix} -f_x/t_z^2 & 0 & 2f_x t_x/t_z^3 \\ 0 & -f_y/t_z^2 & 2f_y t_y/t_z^3 \end{bmatrix}, \quad \frac{\partial J}{\partial t_u} = \mathbf{0}^{2 \times 3}. \quad (38) $$
        *   Sum gradients $\frac{\partial \mathcal{L}}{\partial t}$ from mean and covariance contributions [S5, unofficial].
    *   **3D Mean and View Matrix Gradients:**
        *   Gradient w.r.t. view matrix $T_{CW}$ and 3D mean $\mu$:
            $$ \frac{\partial \mathcal{L}}{\partial T_{CW}} = \frac{\partial \mathcal{L}}{\partial t} q^\top \quad (40) $$
            $$ \frac{\partial \mathcal{L}}{\partial \mu} = R_{CW}^\top \left[ \frac{\partial \mathcal{L}}{\partial t_x} \quad \frac{\partial \mathcal{L}}{\partial t_y} \quad \frac{\partial \mathcal{L}}{\partial t_z} \right]^\top \quad (40) $$
            where $q = [\mu, 1]^\top$ and $R_{CW}$ is the rotation part of $T_{CW}$ [S5, unofficial].
    *   **Scale and Rotation Gradients:**
        *   Decompose 3D covariance $\Sigma = M M^\top = R S S^\top R^\top$ [S5, unofficial].
        *   Gradient w.r.t. rotation $R$ and scale $S$:
            $$ \frac{\partial \mathcal{L}}{\partial R} = \frac{\partial \mathcal{L}}{\partial M} S^T, \quad \frac{\partial \mathcal{L}}{\partial S} = R^T \frac{\partial \mathcal{L}}{\partial M} \quad (44) $$
        *   Gradient w.r.t. quaternion $q=(w,x,y,z)$ using Jacobians:
            $$ \frac{\partial R}{\partial w} = 2 \begin{bmatrix} 0 & -z & y \\ z & 0 & -x \\ -y & x & 0 \end{bmatrix}, \quad \frac{\partial R}{\partial x} = 2 \begin{bmatrix} 0 & y & z \\ y & -2x & -w \\ z & w & -2x \end{bmatrix}, \quad (45) $$
            $$ \frac{\partial R}{\partial y} = 2 \begin{bmatrix} -2y & x & w \\ x & 0 & z \\ -w & z & -2y \end{bmatrix}, \quad \frac{\partial R}{\partial z} = 2 \begin{bmatrix} -2z & -w & x \\ w & -2z & y \\ x & y & 0 \end{bmatrix}. \quad (46) $$
    *   **SH Coefficients:**
        *   Gradients for SH coefficients are computed directly from the color gradient $\frac{\partial \mathcal{L}}{\partial c_n}$ using the SH basis evaluation at the view direction [G].

4.  **Return Gradients:**
    *   Return the tuple of gradients: `grad_means3D`, `grad_means2D`, `grad_dc`, `grad_sh`, `grad_colors_precomp`, `grad_opacities`, `grad_scales`, `grad_rotations`, `grad_cov3Ds_precomp`, `None`, `None`, `None` [S1, S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def backward(dL_dpix, saved_tensors, raster_settings):
    # 1. Extract and Allocate
    P = saved_tensors['means3D'].shape[0]
    M = saved_tensors['sh'].shape[1] if saved_tensors['sh'] is not None else 0
    
    # Allocate gradient tensors
    dL_dmeans3D = allocate_zeros((P, 3))
    dL_dmeans2D = allocate_zeros((P, 3))
    dL_dopacity = allocate_zeros((P, 1))
    dL_dcolors = allocate_zeros((P, 3))
    dL_dcov3D = allocate_zeros((P, 6))
    dL_dsh = allocate_zeros((P, M, 3)) if M > 0 else None
    dL_dscales = allocate_zeros((P, 3))
    dL_drotations = allocate_zeros((P, 4))
    dL_dconic = allocate_zeros((P, 2, 2)) # Intermediate 2D covariance gradient
    
    # 2. Launch CUDA Backward Kernel
    # The kernel handles the tile-based iteration and accumulation
    launch_backward_kernel(
        P, raster_settings.degree, M, raster_settings.radius,
        raster_settings.background, raster_settings.width, raster_settings.height,
        saved_tensors['means3D'], saved_tensors['sh'], saved_tensors['colors_precomp'],
        saved_tensors['scales'], saved_tensors['scale_modifier'], saved_tensors['rotations'],
        saved_tensors['cov3Ds_precomp'],
        raster_settings.viewmatrix, raster_settings.projmatrix,
        raster_settings.campos, raster_settings.tan_fovx, raster_settings.tan_fovy,
        saved_tensors['radii'],
        saved_tensors['geomBuffer'], saved_tensors['binningBuffer'], saved_tensors['imageBuffer'],
        dL_dpix, dL_dmeans2D, dL_dconic, dL_dopacity, dL_dcolors, dL_dmeans3D,
        dL_dcov3D, dL_dsh, dL_dscales, dL_drotations,
        debug=False
    )
    
    # 3. Return Gradients
    return (dL_dmeans3D, dL_dmeans2D, dL_dcolors, dL_dsh, dL_dopacity, 
            dL_dscales, dL_drotations, dL_dcov3D, None, None, None)

def allocate_zeros(shape):
    # Standard memory allocation for a zero-initialized tensor of the given shape
    return [0.0] * prod(shape) # Conceptual allocation

def launch_backward_kernel(*args):
    # Calls the CUDA backward kernel to compute gradients for all Gaussian parameters
    pass
```

**Edge Cases and Pitfalls:**
*   **Numerical Stability:** Naïvely reconstructing intermediate opacity by dividing accumulated opacity by Gaussian $\alpha$ is prone to division by zero [S9, unofficial]. Clamping opacity $\alpha$ from above with 0.99 and skipping blending for $\alpha < \epsilon$ (e.g., $1/255$) is recommended [S9, unofficial].
*   **Invisible Gaussians:** Gaussians outside the viewing frustum can be skipped during the backward pass to accelerate training and reduce VRAM, though this may cause inconsistencies and performance regressions compared to the original implementation [S7, unofficial].
*   **Precision:** Use float32 for gradient accumulation to balance speed and precision [S3, unofficial].

## Subtopics

### Skip Invisible Gaussian Updates
An optional extension that skips parameter updates for invisible Gaussians (those outside the viewing frustum or with zero radius) during the backward pass [S7, unofficial]. It is distinct from the standard backward pass by omitting parameter updates for these Gaussians, reducing VRAM and training time [S7, unofficial]. Choose this when training speed is prioritized over maximum quality, as it can cause slight quality degradation (PSNR drop) and inconsistencies compared to the original implementation [S7, unofficial]. On Mip-NeRF360 outdoor scenes (RTX 4090), it reduces training time from 5m31s to 3m03s and VRAM from 6.0GiB to 5.1GiB, while PSNR drops from 24.72 to 24.59 [S7, unofficial].

### Gradient Derivation for Masked Gaussian Attributes
Analytical derivation of gradients for Gaussian attributes (e.g., mean $\mu$) during rendering, accounting for the multiplicative effect of a selection mask $\hat{M}_i$ and 2D projection coefficients [S8]. It is distinct by explicitly handling the mask $\hat{o}_i = o_i \cdot \hat{M}_i$ in the chain rule [S8]. Choose this when using masked rendering or selective attribute optimization [S8]. The gradient for $\mu_i$ is:
$$ \frac{\partial L_s}{\partial \mu_i} = G_2 \cdot \left( \frac{\partial L_s}{\partial \hat{o}_i} \cdot o_i \cdot \hat{M}_i \right) + o_i \cdot \hat{M}_i \cdot \left( \frac{\partial L_s}{\partial G_2} \cdot \frac{\partial G_2}{\partial \mu_i} \right) $$
where $G_2(i, p)$ is the effect coefficient of the 2D projection of Gaussian $i$ onto pixel $p$ [S8].

### Numerical Stability Handling for Backward Pass
A technique to prevent numerical instabilities during gradient computation by reconstructing intermediate opacity values and clamping/skipping low-opacity Gaussians [S9, unofficial]. It is distinct by actively managing opacity values ($\alpha < \epsilon$ skip, $\alpha > 0.99$ clamp) to avoid division by zero in transmittance calculations [S9, unofficial]. Choose this when training is unstable or produces NaN gradients [S9, unofficial]. Pitfall: Naïvely reconstructing intermediate opacity by dividing accumulated opacity by Gaussian $\alpha$ is prone to numerical instabilities [S9, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(P \cdot N_{tile})$ where $P$ is the number of Gaussians and $N_{tile}$ is the number of tiles, but effectively $O(N_{contrib})$ where $N_{contrib}$ is the number of Gaussian-pixel contributions [S4, S5, unofficial]. The backward pass mirrors the forward pass complexity [S6].
*   **Memory Complexity:** $O(P)$ for storing gradients and saved tensors [S1, S3, unofficial]. The backward pass requires storing the forward pass state (geomBuffer, binningBuffer, imageBuffer) [S1, unofficial].
*   **Measured Performance:** On an RTX 4090, the backward pass is a significant part of the training time. Skipping invisible Gaussians reduces training time by ~45% (5m31s to 3m03s) and VRAM by ~15% (6.0GiB to 5.1GiB) [S7, unofficial].
*   **Strengths:** Exact gradients enable stable convergence [G]. Tile-based parallelization ensures scalability [S4, unofficial].
*   **Limitations:** Numerical instability if opacity is not clamped [S9, unofficial]. Skipping invisible Gaussians may degrade quality [S7, unofficial].
*   **When to use:** Standard differentiable training of 3D Gaussian Splatting [S2, S5, unofficial].
*   **When not to use:** When approximate gradients are acceptable for speed, or when using non-differentiable rendering pipelines [G].

## Background
The backward pass for Gaussian gradients was introduced in the original 3D Gaussian Splatting paper by Kerbl et al. (2023) [S9, unofficial]. It enables the end-to-end training of Gaussian splatting by providing exact gradients for all Gaussian parameters [S5, unofficial]. The method builds on the analytic splatting gradient computation [S5, unofficial] and extends it to the full parameter space [S2, S5, unofficial]. It has become the standard for training 3D Gaussian Splatting models [S1, S2, S3, S4, unofficial].

## Sources
[S1] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
[S2] Ruyi-Zha/r2_gaussian, https://github.com/Ruyi-Zha/r2_gaussian, fetched 2026-10-26 (unofficial)
[S3] otakuxiang/gaussian-splatting-jittor, https://github.com/otakuxiang/gaussian-splatting-jittor, fetched 2026-10-27 (unofficial)
[S4] Mercerai/PFGS, https://github.com/Mercerai/PFGS, fetched 2026-10-28 (unofficial)
[S5] gsplat: An Open-Source Library for Gaussian Splatting, https://doi.org/10.48550/arXiv.2409.06765, fetched 2026-10-29 (unofficial)
[S6] Lightplane: Highly-Scalable Components for Neural 3D Fields, https://doi.org/10.1109/3dv66043.2025.00058, fetched 2026-10-29
[S7] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
[S8] FlexGS: Train Once, Deploy Everywhere with Many-in-One Flexible 3D Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.01523, fetched 2026-10-29
[S9] 3D Gaussian Splatting for Real-Time Radiance Field Rendering [pdf], https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_low.pdf, fetched 2026-10-26 (unofficial)
