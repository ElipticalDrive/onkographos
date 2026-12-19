# Gaussian Splatting Rendering Pipeline

Also called: 3D Gaussian Splatting Rendering Pipeline, Gaussian Splatting Rasterization Pipeline Setup, Gaussian Splatting Rasterization and Rendering Pipeline

## Overview
The Gaussian Splatting Rendering Pipeline orchestrates the differentiable rasterization of a scene represented as a set of 3D Gaussians into a 2D image for a specific camera viewpoint [S1][S6, unofficial]. It solves the problem of efficiently rendering millions of adaptive Gaussian primitives by projecting them to screen space, computing their 2D covariances, evaluating view-dependent colors via Spherical Harmonics (SH), and compositing them using a custom CUDA (or MLX) rasterizer [S3, S5, unofficial]. It sets itself apart from standard volume rendering by using object-order splatting with explicit 2D Gaussian projections rather than ray marching, and from standard rasterization by handling soft, overlapping primitives with alpha blending [S1][S6, unofficial]. It builds on [Gaussian Splatting](link) and is configured by [GaussianRasterizationSettings](2924-gaussianrasterizationsettings.md) [S3, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `pc`: A `GaussianModel` object containing:
        *   `xyz`: 3D means, shape $[N, 3]$ [S5, S6, unofficial].
        *   `features_dc`, `features_rest`: SH coefficients, shape $[N, 3]$ and $[N, K]$ respectively, where $K = (max\_sh\_degree+1)^2 - 1$ [S6, unofficial].
        *   `scaling`: Log-scales, shape $[N, 3]$ [S6, unofficial].
        *   `rotation`: Quaternions $(w, x, y, z)$, shape $[N, 4]$ [S5, S6, unofficial].
        *   `opacity`: Raw opacity values, shape $[N]$ [S6, unofficial].
    *   `viewpoint_camera`: Camera object containing:
        *   `world_view_transform`: $4 \times 4$ view matrix [S4, unofficial].
        *   `full_proj_transform`: $4 \times 4$ projection matrix [S4, unofficial].
        *   `camera_center`: 3D camera position [S4, unofficial].
        *   `FoVx`, `FoVy`: Field of view angles in radians [S4, unofficial].
        *   `image_width`, `image_height`: Resolution [S4, unofficial].
    *   `pipe`: Pipeline configuration object (see Parameters) [S4, unofficial].
    *   `bg`: Background color tensor, shape $[3]$ [S4, unofficial].
*   **Outputs:**
    *   `render`: Rendered image tensor, shape $[H, W, 3]$ (RGB) or $[H, W, D]$ depending on mode [S5, S6, unofficial].
    *   `viewspace_points`: Tensor of 2D screen-space means, shape $[N, 3]$ (x, y, depth) [S4, unofficial].
    *   `visibility_filter`: Boolean tensor, shape $[N]$, true if Gaussian radius $> 0$ [S4, unofficial].
    *   `radii`: Integer tensor, shape $[N]$, screen-space radius of each Gaussian [S4, unofficial].

**Data Structures:**
*   `GaussianRasterizationSettings`: Holds camera intrinsics/extrinsics and rasterization parameters. Fields include `image_width`, `image_height`, `tanfovx`, `tanfovy`, `bg`, `scale_modifier`, `viewmatrix`, `projmatrix`, `sh_degree`, `campos`, `prefiltered`, `debug` [S4, S8, unofficial].
*   `GaussianModel`: Stores Gaussian parameters. Accessors `get_xyz`, `get_scaling`, `get_rotation`, `get_opacity`, `get_features`, `get_covariance` [S4, S7, unofficial].

**Parameters:**
*   `pipe.compute_cov3D_python`: Boolean. If `True`, compute 3D covariance in Python before rasterization [S3, S7, unofficial]. If `False`, pass scales/rotations to rasterizer to compute internally [S3, S7, unofficial]. Default: `False` [S3, S7, unofficial].
*   `pipe.convert_SHs_python`: Boolean. If `True`, convert SH to RGB in Python. If `False`, pass SH coefficients to rasterizer [S3, S7, unofficial]. Default: `False` [S3, S7, unofficial].
*   `scale_modifier`: Float. Multiplier for Gaussian scales. Default: `1.0` [S3, S7, unofficial].
*   `near_plane`: Float. Near clipping plane. Default: `0.01` [S5, unofficial].
*   `far_plane`: Float. Far clipping plane. Default: `1e10` [S5, unofficial].
*   `tile_size`: Int. Side length of tiles for rasterization. Default: `16` [S5, unofficial].
*   `eps2d`: Float. Regularization added to 2D covariance diagonal [S5, unofficial]. Default: `0.3` [S5, unofficial].
*   `alpha_max`: Float. Maximum alpha value to prevent instability [S6, unofficial]. Default: `0.99` [S6, unofficial].
*   `alpha_cutoff`: Float. Alpha cutoff for early termination. Default: `1/255` [S6, unofficial].
*   `pix_guard`: Int. Pixel guard band width for culling. Default: `64` [S6, unofficial].
*   `chi_square_clip`: Float. Chi-square clipping threshold for covariance regularization [S6, unofficial]. Default: `9.21` [S6, unofficial].

**Steps:**

1.  **Initialize Screenspace Points:**
    Create a zero tensor `screenspace_points` on the CUDA device with the same dtype and shape as `pc.get_xyz` ($[N, 3]$), setting `requires_grad=True` to capture gradients for 2D means [S2, S8, unofficial]. Attempt to call `retain_grad()` on this tensor to ensure gradients are retained during backpropagation [S2, S8, unofficial].

2.  **Compute Camera Parameters:**
    Calculate half-field-of-view tangents:
    $$ \text{tanfovx} = \tan(\text{viewpoint\_camera.FoVx} \times 0.5) $$
    $$ \text{tanfovy} = \tan(\text{viewpoint\_camera.FoVy} \times 0.5) $$
    [S4, S8, unofficial]. Extract camera position `campos` from the view matrix $V = [R | t; 0 1]$ as $\text{campos} = -R^T t$ [S5, unofficial].

3.  **Configure Rasterization Settings:**
    Construct `GaussianRasterizationSettings` with:
    *   `image_height`, `image_width` from `viewpoint_camera` [S4, unofficial].
    *   `tanfovx`, `tanfovy` from Step 2 [S4, unofficial].
    *   `bg` from input [S4, unofficial].
    *   `scale_modifier` from `pipe` (default 1.0) [S3, S7, unofficial].
    *   `viewmatrix` from `viewpoint_camera.world_view_transform` [S4, unofficial].
    *   `projmatrix` from `viewpoint_camera.full_proj_transform` [S4, unofficial].
    *   `sh_degree` from `pc.active_sh_degree` [S4, unofficial].
    *   `campos` from Step 2 [S4, unofficial].
    *   `prefiltered=False`, `debug` from `pipe.debug` [S4, unofficial].

4.  **Prepare Gaussian Attributes:**
    *   **Means:** Assign `means3D = pc.get_xyz` [S4, S8, unofficial].
    *   **Opacity:** Assign `opacity = pc.get_opacity` [S4, S8, unofficial].
    *   **Covariance:**
        *   If `pipe.compute_cov3D_python` is `True`: Compute `cov3D_precomp = pc.get_covariance(scaling_modifier)` [S3, S4, S8, unofficial]. This involves converting quaternions and scales to a 3D covariance matrix, then projecting to 2D using the Jacobian $J$ of the affine approximation of the projective transformation and the view matrix $W$: $\Sigma_{2D} = J W \Sigma_{3D} W^T J^T$ [S1][S6, unofficial].
        *   If `False`: Set `cov3D_precomp = None`, `scales = pc.get_scaling`, `rotations = pc.get_rotation` [S3, S4, S8, unofficial]. The rasterizer computes covariances internally [S3, S7, unofficial].
    *   **Colors:**
        *   If `override_color` is provided: `colors_precomp = override_color` [S4, unofficial].
        *   Else if `pipe.convert_SHs_python` is `True`:
            1.  Extract SH features: `shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)` [S3, S7, unofficial].
            2.  Compute view directions: `dir_pp = pc.get_xyz - viewpoint_camera.camera_center.repeat(N, 1)` [S3, S4, unofficial].
            3.  Normalize: `dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)` [S3, S4, unofficial].
            4.  Evaluate SH: `sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)` [S3, S4, unofficial].
            5.  Clamp: `colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)` [S3, S4, unofficial].
        *   Else: Set `shs = pc.get_features`, `colors_precomp = None` [S4, unofficial].

5.  **Initialize Rasterizer:**
    Instantiate `GaussianRasterizer` with the configured `GaussianRasterizationSettings` [S2, S8, unofficial].

6.  **Rasterize:**
    Call the rasterizer with arguments: `means3D`, `means2D` (initialized in Step 1, filled by rasterizer), `shs`, `colors_precomp`, `opacity`, `scales`, `rotations`, `cov3D_precomp` [S3, S4, S8, unofficial].
    *   The rasterizer projects 3D Gaussians to 2D screen space [S6, unofficial].
    *   Computes 2D covariances $\Sigma_{2D}$ [S6, unofficial].
    *   Divides image into tiles (size `tile_size`) [S6, unofficial].
    *   Computes tile-Gaussian intersections [S5, unofficial].
    *   Sorts Gaussians per tile/pixel by depth [S6, unofficial].
    *   Composites using alpha blending [S6, unofficial].

7.  **Return Results:**
    Return a dictionary:
    *   `render`: The rendered image [S4, unofficial].
    *   `viewspace_points`: The `screenspace_points` tensor [S4, unofficial].
    *   `visibility_filter`: Boolean tensor `radii > 0` [S4, unofficial].
    *   `radii`: Screen-space radii of visible Gaussians [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def eval_sh(degree, shs_view, dir_pp_normalized):
    """Evaluate spherical harmonics for view-dependent color."""
    N = shs_view.shape[0]
    x, y, z = dir_pp_normalized[:, 0], dir_pp_normalized[:, 1], dir_pp_normalized[:, 2]
    SH_C0 = 0.282095
    sh2rgb = torch.zeros(N, 3, device=shs_view.device)
    sh2rgb[:, 0] = shs_view[:, 0, 0] * SH_C0
    sh2rgb[:, 1] = shs_view[:, 0, 1] * SH_C0
    sh2rgb[:, 2] = shs_view[:, 0, 2] * SH_C0
    if degree >= 1:
        SH_C1 = 0.488603
        sh2rgb[:, 0] += shs_view[:, 1, 0] * (-SH_C1 * y) + shs_view[:, 2, 0] * (SH_C1 * z) + shs_view[:, 3, 0] * (-SH_C1 * x)
        sh2rgb[:, 1] += shs_view[:, 1, 1] * (-SH_C1 * y) + shs_view[:, 2, 1] * (SH_C1 * z) + shs_view[:, 3, 1] * (-SH_C1 * x)
        sh2rgb[:, 2] += shs_view[:, 1, 2] * (-SH_C1 * y) + shs_view[:, 2, 2] * (SH_C1 * z) + shs_view[:, 3, 2] * (-SH_C1 * x)
    return sh2rgb

class GaussianRasterizationSettings:
    def __init__(self, image_height, image_width, tanfovx, tanfovy, bg, scale_modifier, viewmatrix, projmatrix, sh_degree, campos, prefiltered, debug):
        self.image_height = image_height
        self.image_width = image_width
        self.tanfovx = tanfovx
        self.tanfovy = tanfovy
        self.bg = bg
        self.scale_modifier = scale_modifier
        self.viewmatrix = viewmatrix
        self.projmatrix = projmatrix
        self.sh_degree = sh_degree
        self.campos = campos
        self.prefiltered = prefiltered
        self.debug = debug

def render_gaussian_splatting(viewpoint_camera, pc, pipe, bg, override_color=None):
    N = pc.get_xyz.shape[0]
    
    # Step 1: Initialize screenspace points
    screenspace_points = torch.zeros(N, 3, dtype=pc.get_xyz.dtype, device=pc.get_xyz.device, requires_grad=True)
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    # Step 2: Compute camera parameters
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    view_matrix = viewpoint_camera.world_view_transform
    R = view_matrix[:3, :3]
    t = view_matrix[:3, 3]
    campos = -torch.matmul(R.transpose(0, 1), t)

    # Step 3: Configure Rasterization Settings
    raster_settings = GaussianRasterizationSettings(
        image_height=viewpoint_camera.image_height,
        image_width=viewpoint_camera.image_width,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg,
        scale_modifier=pipe.scale_modifier if hasattr(pipe, 'scale_modifier') else 1.0,
        viewmatrix=view_matrix,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=campos,
        prefiltered=False,
        debug=pipe.debug
    )

    # Step 4: Prepare Attributes
    means3D = pc.get_xyz
    opacity = pc.get_opacity
    
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(pipe.scale_modifier if hasattr(pipe, 'scale_modifier') else 1.0)
        scales = None
        rotations = None
    else:
        cov3D_precomp = None
        scales = pc.get_scaling
        rotations = pc.get_rotation

    if override_color is not None:
        colors_precomp = override_color
        shs = None
    elif pipe.convert_SHs_python:
        features = pc.get_features
        shs_view = features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
        dir_pp = means3D - campos.repeat(N, 1)
        dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
        sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
        colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        shs = None
    else:
        colors_precomp = None
        shs = pc.get_features

    # Step 5 & 6: Rasterize
    # The rasterizer performs: projection, 2D covariance computation, tiling, 
    # tile-Gaussian intersection, depth sorting, and alpha compositing [S5, S6, unofficial].
    # Implementation details for the kernel are not provided in the sources [G].
    rendered_image, radii = rasterize(
        means3D=means3D,
        means2D=screenspace_points,
        shs=shs,
        colors_precomp=colors_precomp,
        opacity=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        settings=raster_settings
    )

    visibility_filter = radii > 0
    return {
        'render': rendered_image,
        'viewspace_points': screenspace_points,
        'visibility_filter': visibility_filter,
        'radii': radii
    }

def rasterize(means3D, means2D, shs, colors_precomp, opacity, scales, rotations, cov3D_precomp, settings):
    # Placeholder for CUDA/MLX kernel launch. 
    # The backend handles projection, covariance, tiling, intersection, sorting, and compositing.
    # Not given in the sources.
    pass
```

**Edge Cases and Pitfalls:**
*   **Precision:** Lower weight precision (e.g., 8-bit) may be required for inference on low-end devices, but training typically uses 32-bit for stable gradients [S1].
*   **Numerical Instability:** `alpha_max` (default 0.99) prevents numerical instability in alpha blending [S6, unofficial]. `eps2d` (default 0.3) regularizes the 2D covariance diagonal to avoid singular matrices [S5, unofficial].
*   **Depth Sorting:** Popping artifacts can arise from depth-sorting swaps as the camera moves [S10].
*   **Culling:** Gaussians behind the near plane should be culled to save computation. A culling condition $z_{\max} < z_{\text{near}}$ can be used, where $z_{\max}$ is the max depth of the Gaussian's AABB [S11].

## Subtopics

### [Neural Gaussian Rasterization Pipeline](7419-neural-gaussian-rasterization-pipeline.md)
The Neural Gaussian Rasterization Pipeline replaces the standard exponential opacity formulation of 3D Gaussian Splatting with direct neural network outputs for per-Gaussian opacity and color, while retaining the standard 2D Gaussian rasterizer for compositing. It computes view-dependent color and density ($\sigma$) for each Gaussian center, maps $\sigma$ directly to opacity, and composites the result using standard alpha blending.

### [Unity 3DGS Rendering Pipeline Integration](8011-unity-3dgs-rendering-pipeline-integration.md)
This method integrates 3D Gaussian Splatting (3DGS) into the Unity engine by treating Gaussian primitives as transparent meshes, allowing them to be rendered via the existing forward rendering path without intermediate render textures. It differs from separate render texture approaches by avoiding an intermediate texture and color space conversion pass after alpha blending, thereby simplifying the pipeline at the cost of requiring the project to use Gamma color space for correct appearance.

### Octree-GS Rendering
Octree-GS Rendering initializes a `GaussianModel` with dataset parameters and applies a compatibility patch to `gaussian_renderer.generate_neural_gaussians` to replace `ape_code[0]` with `ape_code` [S9, unofficial]. It sets an anchor mask for the current view using `gaussians.set_anchor_mask`, prefilters voxels to determine visibility using `prefilter_voxel`, and renders the scene using `render` with a visible mask and `ape_code` argument (default 10) [S9, unofficial]. The rendered image is clamped to `[0.0, 1.0]` and saved, and the number of visible Gaussians per view is recorded [S9, unofficial].

### Per-pixel Depth Comparison for Transparency
A technique to resolve popping artifacts (temporal instability) caused by depth-sorting swaps by replacing global sorting with per-pixel depth comparison or ray-tracing [S10]. Popping artifacts arise from the depth-sorting step, where overlapping Gaussians may swap their sort order as the camera moves, causing a sudden discontinuity in the alpha-blending accumulation [S10].

### Near-plane Culling
A culling method using axis-aligned bounding boxes (AABB) to check depth and remove Gaussian points that are behind the camera near-plane, reducing unnecessary computations and memory accesses [S11]. It filters out Gaussian points that lie behind or too close to the near clipping plane before they enter the rendering pipeline [S11]. The culling condition is $z_{\max} < z_{\text{near}}$, where $z$ is the Gaussian center depth in camera coordinates, $\Delta z \ge 0$ is the half-extent of the AABB along the camera z-axis, $z_{\min} = z - \Delta z$, $z_{\max} = z + \Delta z$, and $z_{\text{near}}$ is the camera near-plane depth [S11]. This can achieve a 56% culling rate, saving 56% of unnecessary Gaussian point computations and memory accesses, and increasing throughput from 15.81% to 35.94% (2.27× gain), raising FPS from 20.4 to 46.4 at 1080p [S11].

### Radiance Field Reconstruction from Gaussians
Reconstructs a radiance field representation by rendering RGB, depth, alpha, and normal maps from a set of Gaussian splats for a given set of viewpoints [S12, unofficial]. It initializes a background color tensor, iterates through viewpoints calling the render function, extracts RGB, alpha, normal, and depth from the render package, and appends them to lists [S12, unofficial]. After processing all viewpoints, it estimates the bounding sphere of the scene [S12, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** $O(N)$ for storing Gaussian parameters and intermediate tensors [S1]. Scenes can consist of millions of Gaussians, requiring several gigabytes of storage and memory [S1].
*   **Measured Performance:** On Apple Silicon (M1/M2/M3/M4) with MLX, 100K Gaussians at 256x256 resolution take ~62.6ms for projection and ~29.8ms for covariance [S5, unofficial]. Full forward pass for 500 Gaussians at 64x64 resolution takes 73ms [S5, unofficial]. Near-plane culling can increase FPS from 20.4 to 46.4 at 1080p [S11].
*   **Scaling:** Scales well with resolution and number of Gaussians, but memory usage grows linearly with $N$ [S1].
*   **Strengths:** Real-time performance on high-end GPUs, differentiable, adaptive scene representation [S1].
*   **Limitations:** High memory usage for large scenes, difficulty integrating with hardware rasterization of polygon models in VR/AR or games [S1], potential popping artifacts from depth sorting [S10].
*   **When to Use:** Novel view synthesis, real-time rendering of complex scenes on GPU [S1][S6, unofficial].
*   **When Not to Use:** Low-end devices with limited VRAM without compression, integration with existing polygon-based rendering pipelines without significant modification [S1].

## Background
The Gaussian Splatting Rendering Pipeline is based on the 3D Gaussian Splatting method introduced by Kerbl et al. [13] (cited in [S1]). It builds upon EWA volume splatting [34] (cited in [S1]) to efficiently compute the projection of 3D Gaussians to 2D. The method models a scene as a set of 3D Gaussians with shape and appearance parameters, optimized via differentiable rendering to match recorded images [S1]. It has been implemented in various frameworks, including the original CUDA-based `diff-gaussian-rasterization` [S3, unofficial], the Jittor port `gaussian-splatting-jittor` [S7, unofficial], the MLX port `gsplat-mlx` [S5, unofficial], and others [S2, S4, S6, S8, S9, S12, unofficial].

## Sources
[S1] Compressed 3D Gaussian Splatting for Accelerated Novel View Synthesis, https://doi.org/10.1109/cvpr52733.2024.00985, fetched 2026-10-26
[S2] ldyken53/VEG, https://github.com/ldyken53/VEG, fetched 2026-10-26 (unofficial)
[S3] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S4] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S5] RobotFlow-Labs/gsplat-mlx, https://github.com/RobotFlow-Labs/gsplat-mlx, fetched 2026-10-27 (unofficial)
[S6] ashu1069/3D-Gaussian-Splatting-for-Novel-View-Synthesis, https://github.com/ashu1069/3D-Gaussian-Splatting-for-Novel-View-Synthesis, fetched 2026-10-27 (unofficial)
[S7] otakuxiang/gaussian-splatting-jittor, https://github.com/otakuxiang/gaussian-splatting-jittor, fetched 2026-10-27 (unofficial)
[S8] Yang-SyZng/AVM-GS, https://github.com/Yang-SyZng/AVM-GS, fetched 2026-10-27 (unofficial)
[S9] 3DAgentWorld/Advanced3DGS, https://github.com/3DAgentWorld/Advanced3DGS, fetched 2026-10-27 (unofficial)
[S10] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S11] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
[S12] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
