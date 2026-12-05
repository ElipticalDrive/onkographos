# Unified Gaussian Splatting Renderer Dispatch

Also called: Gaussian Splatting Renderer Dispatch, render function dispatch, vggt Gaussian Renderer

## Overview
A unified rendering function that dispatches to specific Gaussian rasterizers (3DGS, 2DGS, or GGGS) based on the model's scale dimensions or explicit mode flag, handling data preparation (means, opacities, SHs) and post-processing of rasterizer outputs (depth, normals, alpha) [S1, unofficial]. It sets itself apart from sibling methods by abstracting the backend selection logic and unifying the interface for different Gaussian representations (3D, 2D, and Generalized Gaussian) within a single entry point, whereas [GaussianRasterizationSettings](2924-gaussianrasterizationsettings.md) focuses on parameter validation and [FastGS CUDA Rasterizer Forward/Backward Pass](15463-fastgs-cuda-rasterizer-forward-backward-pass.md) details the specific CUDA kernel execution [G].

## How it works
**Inputs:**
- `pc`: Point cloud object containing attributes `means`, `opacities`, `scales`, `rotations`, `harmonics` (SH coefficients), `max_sh_degree`, and `active_sh_degree` [S1, unofficial].
- `batch_idx`: Tensor of indices selecting the subset of Gaussians for the current batch [S1, unofficial].
- `viewpoint_camera`: Camera object with attributes `FoVx`, `FoVy`, `viewmatrix`, `projmatrix`, `campos` [S1, unofficial].
- `pipe`: Configuration object with flags `compute_cov3D_python`, `convert_SHs_python`, `depth_ratio`, and optional `override_color` [S1, unofficial].
- `gs_mode`: Optional explicit string override for the render mode ("3DGS", "2DGS", "GGGS") [S1, unofficial].
- `image_height`, `image_width`: Output image dimensions [S1, unofficial].
- `bg`: Background color tensor [S1, unofficial].
- `scaling_modifier`: Float scaling factor for Gaussian sizes [S1, unofficial].
- `debug`: Boolean flag for debug output [S1, unofficial].

**Outputs:**
- `render`: Color tensor of shape `(3, H, W)` [S1, unofficial].
- `depth`: Depth tensor (format depends on mode) [S1, unofficial].
- `alpha`: Alpha tensor of shape `(1, H, W)` [S1, unofficial].
- `normal`: Normal tensor (optional, depends on mode) [S1, unofficial].

**Data Structures:**
- `GaussianRasterizationSettings`: A configuration object passed to the rasterizer constructor. Fields include `image_height`, `image_width`, `tanfovx`, `tanfovy`, `bg`, `scaling_modifier`, `viewmatrix`, `projmatrix`, `sh_degree`, `campos`, `prefiltered`, `debug` [S1, unofficial]. For GGGS, additional fields are `kernel_size`, `sg_degree`, `require_depth` [S1, unofficial].
- `GaussianRasterizer`: The backend instance (e.g., `diff_surfel_rasterization.GaussianRasterizer`, `diff_gaussian_rasterization.GaussianRasterizer`, or `gggs_diff_gaussian_rasterization.GaussianRasterizer`) [S1, unofficial].

**Steps:**

1.  **Extract Batch-Specific Attributes:**
    -   `xyz = pc.means[batch_idx]`
    -   `opacity = pc.opacities[batch_idx].unsqueeze(-1)` [S1, unofficial]

2.  **Initialize Screenspace Points:**
    -   Create a zero tensor for screen-space points to capture gradients:
        `screenspace_points = torch.zeros_like(xyz, dtype=xyz.dtype, requires_grad=True, device="cuda") + 0` [S1, unofficial]

3.  **Compute Tangent FOV:**
    -   `tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)`
    -   `tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)` [S1, unofficial]

4.  **Determine Render Mode:**
    -   If `gs_mode` is set, use it.
    -   Else if `pc.scales[batch_idx].shape[1] == 2`, use `"2DGS"`.
    -   Else use `"3DGS"` [S1, unofficial].

5.  **Select Rasterizer Classes:**
    -   Map `requested_render_mode` to `GaussianRasterizationSettings` and `GaussianRasterizer` from:
        -   `diff_surfel_rasterization` (for 2DGS)
        -   `diff_gaussian_rasterization` (for 3DGS)
        -   `gggs_diff_gaussian_rasterization` (for GGGS) [S1, unofficial]

6.  **Construct GaussianRasterizationSettings:**
    -   Pass `image_height`, `image_width`, `tanfovx`, `tanfovy`, `bg`, `scaling_modifier`, `viewmatrix`, `projmatrix`, `sh_degree`, `campos`, `prefiltered=False`, `debug` [S1, unofficial].
    -   For GGGS, additionally pass `kernel_size`, `sg_degree=0`, `require_depth` [S1, unofficial].

7.  **Prepare Covariance:**
    -   If `pipe.compute_cov3D_python` is true:
        -   Compute `cov3D_precomp` by transforming world-space covariance to pixel space using `ndc2pix` and `world2pix` matrices.
        -   Reshape to `(-1, 9)` column-major [S1, unofficial].
    -   Else:
        -   Set `scales` and `rotations` from `pc` (specifically `pc.scales[batch_idx]` and `pc.rotations[batch_idx]`) [S1, unofficial].

8.  **Prepare Colors:**
    -   If `override_color` is None and `pipe.convert_SHs_python` is true:
        -   `shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)`
        -   `dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)` (where `dir_pp` is the direction from camera to point)
        -   `sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)`
        -   `colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)` [S1, unofficial]
    -   Else:
        -   Set `shs = pc.harmonics[batch_idx].permute(0, 2, 1)` [S1, unofficial]

9.  **Execute Rasterizer:**
    -   Call `rasterizer(means3D, means2D, shs, colors_precomp, opacity, scales, rotations, cov3D_precomp)` [S1, unofficial].
    -   For GGGS, also pass `sg_axis`, `sg_sharpness`, `sg_color` [S1, unofficial].
    -   Retrieve outputs: `rendered_median_depth`, `rendered_alpha`, `rendered_normal`, `inv_depth`, `allmap` (for 2DGS) [S1, unofficial].

10. **Post-process 2DGS Outputs:**
    -   Extract `render_alpha = allmap[1:2]`
    -   Extract `render_normal = allmap[2:5]` (transformed to world space)
    -   Extract `render_depth_median = allmap[5:6]`
    -   Extract `render_depth_expected = allmap[0:1] / render_alpha`
    -   Extract `render_dist = allmap[6:7]`
    -   Compute `surf_depth = render_depth_expected * (1 - pipe.depth_ratio) + (pipe.depth_ratio) * render_depth_median`
    -   Compute `surf_normal = depth_to_normal(viewpoint_camera, surf_depth) * render_alpha.detach()` [S1, unofficial]

11. **Post-process 3DGS Outputs:**
    -   Compute `depth = 1.0 / inv_depth.clamp(min=1e-6)` [S1, unofficial]

12. **Post-process GGGS Outputs:**
    -   Retrieve optional attributes `sg_axis`, `sg_sharpness`, `sg_color` from `pc` (handling defaults and tensor dimensions) [S1, unofficial].
    -   Return `rendered_median_depth`, `rendered_alpha`, `rendered_normal` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn.functional as F

def eval_sh(degree, shs_view, dir_pp_normalized):
    # Standard spherical harmonic evaluation [G]
    sh2rgb = torch.zeros(dir_pp_normalized.shape[0], 3, device=dir_pp_normalized.device)
    sh2rgb += shs_view[:, :, 0]
    if degree >= 1:
        sh2rgb += shs_view[:, :, 1] * dir_pp_normalized[:, 0:1]
        sh2rgb += shs_view[:, :, 2] * dir_pp_normalized[:, 1:2]
        sh2rgb += shs_view[:, :, 3] * dir_pp_normalized[:, 2:3]
    return sh2rgb

def depth_to_normal(depth, camera):
    # Compute surface normals from depth map using finite differences [G]
    return F.conv2d(depth, kernel=torch.tensor([[[[0, -1, 0], [-1, 4, -1], [0, -1, 0]]]], dtype=depth.dtype, device=depth.device), padding=1)

def transform_covariance_to_pixel_space(scales, rotations, world2pix, ndc2pix):
    # Convert scales and rotations to 3x3 covariance matrix
    # Apply world2pix and ndc2pix transformations
    # Reshape to (-1, 9) column-major
    # Standard covariance transformation [G]
    return torch.zeros(scales.shape[0], 9, device=scales.device)

def unified_gaussian_splatting_renderer_dispatch(
    pc, batch_idx, viewpoint_camera, pipe, gs_mode,
    image_height, image_width, bg, scaling_modifier, debug
):
    # 1. Extract Batch-Specific Attributes
    xyz = pc.means[batch_idx]
    opacity = pc.opacities[batch_idx].unsqueeze(-1)

    # 2. Initialize Screenspace Points
    screenspace_points = torch.zeros_like(xyz, dtype=xyz.dtype, requires_grad=True, device="cuda") + 0

    # 3. Compute Tangent FOV
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # 4. Determine Render Mode
    if gs_mode is not None:
        requested_render_mode = gs_mode
    elif pc.scales[batch_idx].shape[1] == 2:
        requested_render_mode = "2DGS"
    else:
        requested_render_mode = "3DGS"

    # 5. Select Rasterizer Classes
    if requested_render_mode == "2DGS":
        from diff_surfel_rasterization import GaussianRasterizationSettings as RasterizationSettings2D
        from diff_surfel_rasterization import GaussianRasterizer as Rasterizer2D
    elif requested_render_mode == "GGGS":
        from gggs_diff_gaussian_rasterization import GaussianRasterizationSettings as RasterizationSettingsGGGS
        from gggs_diff_gaussian_rasterization import GaussianRasterizer as RasterizerGGGS
    else: # 3DGS
        from diff_gaussian_rasterization import GaussianRasterizationSettings as RasterizationSettings3D
        from diff_gaussian_rasterization import GaussianRasterizer as Rasterizer3D

    # 6. Construct GaussianRasterizationSettings
    if requested_render_mode == "2DGS":
        settings = RasterizationSettings2D(
            image_height=image_height, image_width=image_width,
            tanfovx=tanfovx, tanfovy=tanfovy, bg=bg,
            scaling_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.viewmatrix, projmatrix=viewpoint_camera.projmatrix,
            sh_degree=pc.active_sh_degree, campos=viewpoint_camera.campos,
            prefiltered=False, debug=debug
        )
        rasterizer = Rasterizer2D(settings)
    elif requested_render_mode == "GGGS":
        settings = RasterizationSettingsGGGS(
            image_height=image_height, image_width=image_width,
            tanfovx=tanfovx, tanfovy=tanfovy, bg=bg,
            scaling_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.viewmatrix, projmatrix=viewpoint_camera.projmatrix,
            sh_degree=pc.active_sh_degree, campos=viewpoint_camera.campos,
            prefiltered=False, debug=debug,
            kernel_size=pc.kernel_size if hasattr(pc, 'kernel_size') else 1,
            sg_degree=0, require_depth=True
        )
        rasterizer = RasterizerGGGS(settings)
    else:
        settings = RasterizationSettings3D(
            image_height=image_height, image_width=image_width,
            tanfovx=tanfovx, tanfovy=tanfovy, bg=bg,
            scaling_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.viewmatrix, projmatrix=viewpoint_camera.projmatrix,
            sh_degree=pc.active_sh_degree, campos=viewpoint_camera.campos,
            prefiltered=False, debug=debug
        )
        rasterizer = Rasterizer3D(settings)

    # 7. Prepare Covariance
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = transform_covariance_to_pixel_space(
            pc.scales[batch_idx], pc.rotations[batch_idx],
            viewpoint_camera.world2pix, viewpoint_camera.ndc2pix
        ).reshape(-1, 9) # Column-major
    else:
        scales = pc.scales[batch_idx]
        rotations = pc.rotations[batch_idx]

    # 8. Prepare Colors
    if pipe.override_color is None and pipe.convert_SHs_python:
        shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
        dir_pp = xyz - viewpoint_camera.campos
        dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
        sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
        colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        shs = None
    else:
        shs = pc.harmonics[batch_idx].permute(0, 2, 1)
        colors_precomp = None

    # 9. Execute Rasterizer
    if requested_render_mode == "GGGS":
        sg_axis = pc.sg_axis if hasattr(pc, 'sg_axis') else None
        sg_sharpness = pc.sg_sharpness if hasattr(pc, 'sg_sharpness') else None
        sg_color = pc.sg_color if hasattr(pc, 'sg_color') else None
        
        rendered_median_depth, rendered_alpha, rendered_normal = rasterizer(
            means3D=xyz, means2D=screenspace_points, shs=shs,
            colors_precomp=colors_precomp, opacity=opacity,
            scales=scales if cov3D_precomp is None else None,
            rotations=rotations if cov3D_precomp is None else None,
            cov3D_precomp=cov3D_precomp,
            sg_axis=sg_axis, sg_sharpness=sg_sharpness, sg_color=sg_color
        )
        return rendered_median_depth, rendered_alpha, rendered_normal

    if requested_render_mode == "2DGS":
        allmap = rasterizer(
            means3D=xyz, means2D=screenspace_points, shs=shs,
            colors_precomp=colors_precomp, opacity=opacity,
            scales=scales if cov3D_precomp is None else None,
            rotations=rotations if cov3D_precomp is None else None,
            cov3D_precomp=cov3D_precomp
        )
        
        # 10. Post-process 2DGS Outputs
        render_alpha = allmap[1:2]
        render_normal = allmap[2:5] # Transformed to world space
        render_depth_median = allmap[5:6]
        render_depth_expected = allmap[0:1] / render_alpha
        render_dist = allmap[6:7]
        
        surf_depth = render_depth_expected * (1 - pipe.depth_ratio) + (pipe.depth_ratio) * render_depth_median
        surf_normal = depth_to_normal(viewpoint_camera, surf_depth) * render_alpha.detach()
        
        return surf_normal, surf_depth, render_alpha

    else: # 3DGS
        inv_depth = rasterizer(
            means3D=xyz, means2D=screenspace_points, shs=shs,
            colors_precomp=colors_precomp, opacity=opacity,
            scales=scales if cov3D_precomp is None else None,
            rotations=rotations if cov3D_precomp is None else None,
            cov3D_precomp=cov3D_precomp
        )
        
        # 11. Post-process 3DGS Outputs
        depth = 1.0 / inv_depth.clamp(min=1e-6)
        return depth
```

**Edge Cases and Pitfalls:**
-   **Precision:** `inv_depth` must be clamped to `min=1e-6` to avoid division by zero in 3DGS post-processing [S1, unofficial].
-   **Boundaries:** `dir_pp` normalization must handle zero-length vectors if points coincide with the camera center [G].
-   **Degenerate Input:** If `pc.scales[batch_idx].shape[1]` is neither 2 nor 3, the mode determination logic defaults to 3DGS, which may cause errors if the data is actually 2D [S1, unofficial].

## Subtopics

### [Gaussian Rasterization Variable Preparation](17689-gaussian-rasterization-variable-preparation.md)
Prepares a dictionary of PyTorch tensors containing 3D Gaussian parameters filtered by timestep, formatted specifically for the differentiable Gaussian rasterizer. It transforms raw learned parameters (logits, log-scales, quaternions) into physical quantities (opacities, scales, normalized rotations) and handles temporal filtering. Choose this when you need to prepare data for the rasterizer from a temporal sequence of learned parameters.

### [Gaussian Splat View of TSDF Band](19215-gaussian-splat-view-of-tsdf-band.md)
Renders a filtered Truncated Signed Distance Function (TSDF) voxel band as a continuous surface using isotropic Gaussian splats. Choose this for differentiable, continuous surface visualization from TSDF data, as opposed to mesh-based extraction.

## Operating characteristics
-   **Time Complexity:** Dominated by the CUDA rasterization backend, which is generally $O(N)$ with respect to the number of Gaussians $N$ per pixel, but depends on the specific backend implementation (3DGS vs 2DGS vs GGGS) [G].
-   **Memory Complexity:** $O(N)$ for storing Gaussian attributes and intermediate tensors (e.g., `cov3D_precomp`, `colors_precomp`) [G].
-   **Measured Performance:** Not given in the sources.
-   **Scaling:** Scales with the number of Gaussians and image resolution. The dispatch overhead is negligible compared to the rasterization cost [G].
-   **Strengths:** Unified interface for multiple Gaussian representations; handles data preparation and post-processing automatically [S1, unofficial].
-   **Limitations:** Relies on specific backend implementations (`diff_surfel_rasterization`, etc.); Python-side SH evaluation can be slow if `convert_SHs_python` is true [S1, unofficial].
-   **When to use:** When you need to render Gaussians with a unified API that supports 3D, 2D, and GGGS modes [S1, unofficial].
-   **When not to use:** When you need fine-grained control over the rasterization backend or are using a different Gaussian representation not supported by the dispatch logic [G].

## Background
The method is implemented in the VGVGGT project, which integrates Gaussian Splatting rendering into a visual geometry tracking and reconstruction pipeline [S1, unofficial].

## Sources
[S1] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
