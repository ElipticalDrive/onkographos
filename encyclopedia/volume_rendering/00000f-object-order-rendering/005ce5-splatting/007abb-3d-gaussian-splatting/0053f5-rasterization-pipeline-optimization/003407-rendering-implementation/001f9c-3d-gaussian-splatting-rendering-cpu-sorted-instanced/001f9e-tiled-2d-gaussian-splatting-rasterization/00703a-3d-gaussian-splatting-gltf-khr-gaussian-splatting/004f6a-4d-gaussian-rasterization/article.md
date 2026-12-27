# 4D Gaussian Rasterization

Also called: 3D Gaussian Rasterization, 4D Gaussian Splatting Forward Pass, 4DGS Render, Gaussian Rasterization Rendering, Q1 Render

## Overview
4D Gaussian Rasterization renders a scene represented by 4D Gaussians (3D spatial + 1D temporal) into a 2D image for a specific viewpoint and timestamp [S2, unofficial]. It handles time-dependent opacity, position offsets, and spherical harmonics evaluation in 4D [S2, unofficial].

## How it works
**Inputs:**
- `viewpoint_camera`: Object containing `FoVx`, `FoVy`, `image_height`, `image_width`, `world_view_transform` (4x4), `full_proj_transform` (4x4), `projection_matrix` (4x4), `camera_center` (3,), and `timestamp` (float) [S1, S2, unofficial].
- `pc`: GaussianModel object containing attributes: `get_xyz` (N,3), `get_opacity` (N,), `get_scaling` (N,3), `get_rotation` (N,4), `get_features` (N, D), `max_sh_degree`, `active_sh_degree`, `active_sh_degree_t`, `rot_4d` (bool), `gaussian_dim` (int, 3 or 4), `force_sh_3d` (bool), `time_duration` (tuple/list), `get_covariance`, `get_scales_t`, `get_ts`, `get_rotations_r`, `get_marginal_t` [S1, S2, unofficial].
- `pipe`: Configuration object containing `compute_cov3D_python` (bool), `convert_SHs_python` (bool), `env_map_res` (int or None) [S2, unofficial].
- `bg_color`: torch.Tensor (3,), background color on GPU.
- `scaling_modifier`: float, default 1.0.

**Outputs:**
- Dictionary with keys: `render` (rendered image tensor), `viewspace_points` (gradients of 2D means), `visibility_filter` (bool tensor), `radii` (int tensor), `depth` (float tensor), `opacity` (float tensor), `alpha` (float tensor), `flow` (float tensor, if applicable), `covs_com` (float tensor, if applicable) [S1, S2, unofficial].

**Data Structures:**
- `GaussianRasterizationSettings`: Struct holding image dimensions, FOV tangents, background, scale modifier, view/projection matrices, SH degrees, camera position, timestamp, time duration, 4D rotation flag, Gaussian dimension, and debug flags [S1, S2, unofficial].
- `GaussianRasterizer`: CUDA kernel wrapper initialized with settings [S1, S2, unofficial].

**Steps:**

1. **Initialization**:
   - If `pc.get_xyz.shape[0] == 0`, return `None` [S1, unofficial].
   - Initialize `screenspace_points` as a zero tensor on CUDA with `requires_grad=True` to store gradients of 2D screen-space means [S2, unofficial].
   - Compute tangent FOV values:
     $$ \text{tanfovx} = \tan(\text{viewpoint\_camera.FoVx} \times 0.5) $$
     $$ \text{tanfovy} = \tan(\text{viewpoint\_camera.FoVy} \times 0.5) $$
     [S1, S2, unofficial].

2. **Rasterization Settings**:
   - Construct `GaussianRasterizationSettings` with:
     - `image_height`, `image_width` from `viewpoint_camera` [S1, unofficial].
     - `tanfovx`, `tanfovy` [S1, S2, unofficial].
     - `bg`: `bg_color` if `pipe.env_map_res` is None, else `torch.zeros(3, device="cuda")` [S2, unofficial].
     - `scale_modifier`: `scaling_modifier` [S1, unofficial].
     - `viewmatrix`: `viewpoint_camera.world_view_transform` [S1, unofficial].
     - `projmatrix`: `viewpoint_camera.full_proj_transform` [S1, unofficial].
     - `sh_degree`: `pc.active_sh_degree` [S1, S2, unofficial].
     - `sh_degree_t`: `pc.active_sh_degree_t` [S2, unofficial].
     - `campos`: `viewpoint_camera.camera_center` [S1, S2, unofficial].
     - `timestamp`: `viewpoint_camera.timestamp` [S2, unofficial].
     - `time_duration`: `pc.time_duration[1] - pc.time_duration[0]` [S2, unofficial].
     - `rot_4d`: `pc.rot_4d` [S2, unofficial].
     - `gaussian_dim`: `pc.gaussian_dim` [S2, unofficial].
     - `force_sh_3d`: `pc.force_sh_3d` [S2, unofficial].
   - Initialize `rasterizer = GaussianRasterizer(raster_settings=raster_settings)` [S1, S2, unofficial].

3. **Attribute Retrieval and Pre-computation**:
   - Set `means3D = pc.get_xyz`, `means2D = screenspace_points`, `opacity = pc.get_opacity` [S1, unofficial].
   - **Covariance**:
     - If `pipe.compute_cov3D_python` is true:
       - Compute `cov3D_precomp = pc.get_covariance(scaling_modifier)` [S1, unofficial].
       - If `pc.gaussian_dim == 4` and `pc.rot_4d` is true, apply mean offset to `means3D` [S2, unofficial].
     - Else:
       - Set `cov3D_precomp = None` [S1, unofficial].
       - Retrieve raw `scales`, `rotations` from `pc` [S2, unofficial].
       - If `pc.get_scaling.shape[-1] == 1`, `scales = pc.get_scaling.repeat(1, 3)`, else `scales = pc.get_scaling` [S1, unofficial].
       - If `pc.gaussian_dim == 4`, retrieve `scales_t`, `ts`, and `rotations_r` (if `pc.rot_4d`) [S2, unofficial].
   - **Opacity Adjustment**:
     - If `pc.gaussian_dim == 4`, multiply opacity by marginal time probability `marginal_t` [S2, unofficial].
   - **Prefiltering**:
     - If `pipe.compute_cov3D_python` and `pc.gaussian_dim == 4`:
       - Create mask where `marginal_t[:,0] > 0.05` [S2, unofficial].
       - Filter all relevant tensors (`means2D`, `means3D`, `ts`, `shs`, `colors_precomp`, `opacity`, `scales`, `scales_t`, `rotations`, `rotations_r`, `cov3D_precomp`, `flow_2d`) using this boolean mask [S2, unofficial].
       - Construct `radii_all` by zero-initializing a tensor of size `mask.shape` (if prefiltered) or using original `radii`. If prefiltered, assign original `radii` to positions indicated by `mask` [S2, unofficial].

4. **Color Computation**:
   - If `pipe.convert_SHs_python` is true:
     - Extract SH features: `shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1)^2)` [S1, unofficial].
     - Compute direction vectors `dir_pp` from means (adjusted by delta_mean if cov3D is precomputed) to camera center: `dir_pp = pc.get_xyz - viewpoint_camera.camera_center.repeat(N, 1)` [S1, unofficial].
     - Normalize: `dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)` [S1, unofficial].
     - If `pc.gaussian_dim == 3` or `force_sh_3d`:
       - Compute `sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)` [S1, S2, unofficial].
     - If `pc.gaussian_dim == 4`:
       - Compute temporal direction `dir_t` [S2, unofficial].
       - Use `eval_shfs_4d` with spatial direction, temporal direction, and time duration [S2, unofficial].
     - Clamp result: `colors_precomp = clamp_min(sh2rgb + 0.5, 0.0)` [S1, S2, unofficial].
   - Else:
     - Set `shs = pc.get_features`, `colors_precomp = None` [S1, unofficial].

5. **Rasterization Call**:
   - Call `rasterizer` with inputs:
     - `means3D`, `means2D`, `shs`, `colors_precomp`, `flow`, `opacities`, `ts`, `scales`, `scales_t`, `rotations`, `rotations_r`, `cov3D_precomp`, `prefilter_var` [S2, unofficial].
     - If prefiltered, use masked inputs [S2, unofficial].
   - Returns: `rendered_image`, `radii`, `depth`, `alpha`, `flow`, `covs_com` [S2, unofficial].
   - If `pipe.env_map_res` is set:
     - Compute environment map background by ray intersection with sphere radius R=60 [S2, unofficial].
     - Sample `pc.env_map` using `F.grid_sample` and add to `rendered_image` weighted by `(1 - alpha)` [S2, unofficial].

6. **Post-processing and Return**:
   - Return dictionary:
     - `'render'`: `rendered_image`.
     - `'viewspace_points'`: `screenspace_points`.
     - `'visibility_filter'`: `radii > 0` (or `radii_all > 0` if prefiltered) [S1, S2, unofficial].
     - `'radii'`: `radii` (or `radii_all`) [S1, S2, unofficial].
     - `'depth'`: `depth`.
     - `'opacity'`: `opacity`.
     - `'alpha'`: `alpha`.
     - `'flow'`: `flow` (if applicable) [S2, unofficial].
     - `'n_touched'`: `n_touched` (if applicable) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def eval_sh(degree, shs_view, dir_pp_normalized):
    # Standard spherical harmonics evaluation logic [G]
    sh2rgb = torch.zeros_like(dir_pp_normalized)
    return sh2rgb

def eval_shfs_4d(shs_view, dir_pp_normalized, dir_t, timestamp, time_duration):
    # 4D spherical harmonics evaluation including temporal direction [G]
    sh2rgb = torch.zeros_like(dir_pp_normalized)
    return sh2rgb

def GaussianRasterizationSettings(image_height, image_width, tanfovx, tanfovy, bg, scale_modifier, viewmatrix, projmatrix, sh_degree, sh_degree_t, campos, timestamp, time_duration, rot_4d, gaussian_dim, force_sh_3d, prefiltered, debug):
    # Struct to hold rasterization parameters [S1, S2, unofficial]
    return {
        'image_height': image_height, 'image_width': image_width,
        'tanfovx': tanfovx, 'tanfovy': tanfovy, 'bg': bg,
        'scale_modifier': scale_modifier, 'viewmatrix': viewmatrix,
        'projmatrix': projmatrix, 'sh_degree': sh_degree,
        'sh_degree_t': sh_degree_t, 'campos': campos,
        'timestamp': timestamp, 'time_duration': time_duration,
        'rot_4d': rot_4d, 'gaussian_dim': gaussian_dim,
        'force_sh_3d': force_sh_3d, 'prefiltered': prefiltered,
        'debug': debug
    }

def GaussianRasterizer(raster_settings):
    # Wrapper for the CUDA rasterization kernel [S1, S2, unofficial]
    class Rasterizer:
        def __call__(self, means3D, means2D, shs, colors_precomp, flow, opacities, ts, scales, scales_t, rotations, rotations_r, cov3D_precomp, prefilter_var):
            # Calls the underlying CUDA kernel: RasterizeGaussiansCUDA
            # Returns rendered_image, radii, depth, alpha, flow, covs_com
            pass
    return Rasterizer()

def render_4d_gaussians(viewpoint_camera, pc, pipe, bg_color, scaling_modifier=1.0):
    # 1. Initialization
    if pc.get_xyz.shape[0] == 0:
        return None

    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # 2. Rasterization Settings
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color if not pipe.env_map_res else torch.zeros(3, device="cuda"),
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        sh_degree_t=pc.active_sh_degree_t,
        campos=viewpoint_camera.camera_center,
        timestamp=viewpoint_camera.timestamp,
        time_duration=pc.time_duration[1]-pc.time_duration[0],
        rot_4d=pc.rot_4d,
        gaussian_dim=pc.gaussian_dim,
        force_sh_3d=pc.force_sh_3d,
        prefiltered=False,
        debug=False
    )
    rasterizer = GaussianRasterizer(raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # 3. Covariance and Attributes
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
        if pc.gaussian_dim == 4 and pc.rot_4d:
            # Apply mean offset to means3D [S2, unofficial]
            pass
    else:
        cov3D_precomp = None
        scales = pc.get_scaling
        if scales.shape[-1] == 1:
            scales = scales.repeat(1, 3)
        rotations = pc.get_rotation
        if pc.gaussian_dim == 4:
            scales_t = pc.get_scales_t()
            ts = pc.get_ts()
            rotations_r = pc.get_rotations_r() if pc.rot_4d else None

    # Opacity adjustment for 4D
    if pc.gaussian_dim == 4:
        marginal_t = pc.get_marginal_t()
        opacity = opacity * marginal_t[:, 0]

    # Prefiltering
    prefiltered = False
    if pipe.compute_cov3D_python and pc.gaussian_dim == 4:
        mask = marginal_t[:, 0] > 0.05
        prefiltered = True
        means3D = means3D[mask]
        means2D = means2D[mask]
        opacity = opacity[mask]
        if cov3D_precomp is not None:
            cov3D_precomp = cov3D_precomp[mask]
        if pc.gaussian_dim == 4:
            ts = ts[mask]
            scales = scales[mask]
            scales_t = scales_t[mask]
            rotations = rotations[mask]
            if rotations_r is not None:
                rotations_r = rotations_r[mask]
        # Filter SHs and colors_precomp similarly [S2, unofficial]
        radii_all = torch.zeros_like(mask, dtype=torch.int32)

    # 4. Color Computation
    if pipe.convert_SHs_python:
        shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1)**2)
        dir_pp = pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_xyz.shape[0], 1)
        dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
        
        if pc.gaussian_dim == 3 or pc.force_sh_3d:
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
        else:
            # Compute temporal direction dir_t based on timestamp and time_duration [G]
            dir_t = torch.zeros_like(dir_pp_normalized)
            sh2rgb = eval_shfs_4d(shs_view, dir_pp_normalized, dir_t, viewpoint_camera.timestamp, pc.time_duration)
        
        colors_precomp = torch.clamp(sh2rgb + 0.5, min=0.0)
    else:
        shs = pc.get_features
        colors_precomp = None

    # 5. Rasterization
    if prefiltered:
        rendered_image, radii, depth, alpha, flow, covs_com = rasterizer(
            means3D=means3D, means2D=means2D,
            shs=shs[mask] if not pipe.convert_SHs_python else None,
            colors_precomp=colors_precomp[mask] if colors_precomp is not None else None,
            opacities=opacity, scales=scales, rotations=rotations,
            cov3D_precomp=cov3D_precomp,
            ts=ts if pc.gaussian_dim == 4 else None,
            scales_t=scales_t if pc.gaussian_dim == 4 else None,
            rotations_r=rotations_r if pc.gaussian_dim == 4 else None,
            flow=None, prefilter_var=0.0
        )
        radii_all[mask] = radii
        radii = radii_all
    else:
        rendered_image, radii, depth, alpha, flow, covs_com = rasterizer(
            means3D=means3D, means2D=means2D,
            shs=shs if not pipe.convert_SHs_python else None,
            colors_precomp=colors_precomp if colors_precomp is not None else None,
            opacities=opacity, scales=scales, rotations=rotations,
            cov3D_precomp=cov3D_precomp,
            ts=ts if pc.gaussian_dim == 4 else None,
            scales_t=scales_t if pc.gaussian_dim == 4 else None,
            rotations_r=rotations_r if pc.gaussian_dim == 4 else None,
            flow=None, prefilter_var=0.0
        )

    # 6. Environment Map
    if pipe.env_map_res:
        # Compute ray intersection with sphere R=60, sample pc.env_map, add to rendered_image weighted by (1-alpha) [S2, unofficial]
        pass

    # 7. Return
    return {
        'render': rendered_image,
        'viewspace_points': screenspace_points,
        'visibility_filter': radii > 0,
        'radii': radii,
        'depth': depth,
        'opacity': opacity,
        'alpha': alpha,
        'flow': flow,
        'covs_com': covs_com
    }
```

**Parameters:**
- `gaussians_per_splat`: Number of Gaussians to splat in one function call. Default 2048. If -1, all Gaussians are splatted. Higher values increase speed but also GPU memory consumption [S3, unofficial].
- `rgbfunction`: String specifying the RGB function. Default 'rgbv1' [S5, unofficial].
- `loader`: String specifying the data loader. Default 'colmap' [S5, unofficial].

**Edge Cases and Pitfalls:**
- If `pc.get_xyz.shape[0] == 0`, return `None` [S1, unofficial].
- Precision issues in 4D SH evaluation may require clamping [S2, unofficial].
- Prefiltering mask threshold (0.05) is specific to the implementation in [S2, unofficial].

## Subtopics

### [4D Gaussian Splatting (DreamGaussian4D)](14897-4d-gaussian-splatting-dreamgaussian4d.md)
4D Gaussian Splatting, specifically the DreamGaussian4D method, generates dynamic 4D scenes from a single reference image or video. It differs from sibling methods like AYG by learning motion from a driving video generated by an image-to-video model rather than using a video diffusion prior directly on the scene. It builds on 3D Gaussian Splatting Rendering (CPU-Sorted, Instanced) by extending the static representation to 4D using HexPlane deformations.

### [DOF Gaussian Rendering Interface](21453-dof-gaussian-rendering-interface.md)
The method serves as the entry point for rendering a scene with Depth-of-Field Gaussian Splatting, accepting camera, model, pipeline, and optical parameters.

### [4D Gaussian Slicing](23170-4d-gaussian-slicing.md)
4D Gaussian Slicing calculates the 3D center position and 3D covariance of a 4D Gaussian at a specific time $t$ by intercepting the 4D Gaussian with the $t$-plane. It sets itself apart from [4D Gaussian Splatting (DreamGaussian4D)](14897-4d-gaussian-splatting-dreamgaussian4d.md) by explicitly deriving the 3D Gaussian parameters via block matrix inversion to avoid numerical instability.

### Dynamic Reconstruction with Deformation Field
An extension to dynamic MRI data modeling temporal variations of anatomical structures from time-resolved MRI sequences using a static set of 3D Gaussians and a learned deformation field network [S4, unofficial]. It initializes a static set of 3D Gaussians representing canonical anatomy, pretrained on slices from the first frame to provide a stable anatomical prior. A learned deformation field network (spatiotemporal encoder + lightweight MLP) predicts per-frame changes in position, covariance, color, and opacity [S4, unofficial]. On Wrist Motion MRI (38 temporal frames, 12 views, 64x64 resolution, 35^3 Gaussians), it achieves SSIM=0.9224 and PSNR=26.9297 at Time=32, outperforming a baseline that uses the ground-truth image from the preceding timestamp (t-1) as prediction [S4, unofficial].

### SpacetimeGaussians Rendering Pipeline
Retrieves the rendering pipeline and rasterizer settings via `getrenderpip(option)` [S5, unofficial]. Options include 'test_ours_full' (using `diff_gaussian_rasterization_ch9`), 'test_ours_lite' (using `forward_lite`), 'test_ours_full_fused' (using `forward_full`), 'test_ours_fullss' (using `diff_gaussian_rasterization_ch9`), 'test_ours_fullss_fused' (using `forward_full`), and 'test_ours_litess' (using `forward_lite`) [S5, unofficial]. For each view, it calls the `render` function with the view, gaussians, pipeline, background, `scaling_modifier=1.0`, `basicfunction=rbfbasefunction`, `GRsetting`, and `GRzer`, outputting a dictionary with the rendered image at key 'render' with shape `(C, H, W)` [S5, unofficial]. It saves the rendered image as a PNG file with a zero-padded 5-digit index [S5, unofficial].

### Efficient4D
Directly converts 3D Gaussian into 4D Gaussian [S6, unofficial]. It enhances the temporal continuity of SyncDreamer by fusing spatial volumes of adjacent timestamps, achieving synchronization to generate better cross-time multi-view images for supervision [S6, unofficial].

## Operating characteristics

## Background
4D Gaussian Rasterization originates from the extension of 3D Gaussian Splatting to 4D, enabling dynamic scene representation [S2, unofficial]. It builds on the foundational work of Kerbl et al. (2023) on 3D Gaussian Splatting [S5, unofficial]. The method was further developed to support temporal attributes and 4D SH evaluation, as seen in implementations like `diff-gaussian-rasterization` [S2, unofficial]. It is used in dynamic view synthesis and medical imaging reconstruction [S4, S5, unofficial].

## Sources
[S1] muskie82/MonoGS, https://github.com/muskie82/MonoGS, fetched 2026-10-27 (unofficial)
[S2] LogosIntelligenceLab/4d-gaussian-splatting, https://github.com/LogosIntelligenceLab/4d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S3] ShashwatChawla/Diffusion-guided-3D-Representations, https://github.com/ShashwatChawla/Diffusion-guided-3D-Representations, fetched 2026-10-27 (unofficial)
[S4] InnerGS: Internal Scenes Reconstruction and Segmentation via Factorized 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2508.13287, fetched 2026-10-26 (unofficial)
[S5] oppo-us-research/SpacetimeGaussians, https://github.com/oppo-us-research/SpacetimeGaussians, fetched 2026-10-27 (unofficial)
[S6] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
