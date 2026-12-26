# DOFGS Rendering Pipeline

Also called: DOFGS render function, Depth of Field Gaussian Splatting Render

## Overview
The DOFGS (Depth of Field Gaussian Splatting) rendering pipeline extends standard 3D Gaussian Splatting by introducing differentiable depth-of-field (DoF) effects, allowing for the simulation of camera defocus blur during rasterization [S1, unofficial]. It solves the problem of realistic optical blur in neural radiance fields by treating focal distance and aperture size as learnable parameters, enabling joint optimization of scene geometry and camera optics [S1, unofficial].

## How it works
The pipeline prepares Gaussian attributes, computes depth-dependent defocus parameters, and invokes a differentiable rasterizer that blends Gaussians with a DoF-aware kernel [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `pc`: Point cloud object containing parameters (`_xyz`, `_rotation`, `_scaling`, `_opacity`, `_features_dc`, `_features_rest`, `Fs`, `Ks`) [S1, unofficial].
- `viewpoint_camera`: Camera object with fields `FoVx`, `FoVy`, `image_height`, `image_width`, `camera_center`, `focal_x` [S1, unofficial].
- `pipe`: Configuration object with flags `band_limit`, `convert_SHs_python`, `tone_map` [S1, unofficial].
- `tone_map`: Optional function or string ('gamma', 'learn') for post-processing [S1, unofficial].

**Outputs:**
- `rendered_image`: Tensor of shape `(3, H, W)` [S1, unofficial].
- `rendered_depth`: Depth tensor returned by the rasterizer [S1, unofficial].
- `coc_alpha`: Tensor representing the Circle of Confusion alpha [S1, unofficial].
- `xy`: Screenspace points tensor [S1, unofficial].
- `radii`, `radii_diff`: Visibility and gradient radii tensors [S1, unofficial].

### Data Structures
The point cloud `pc` maintains the following learnable parameters (all on CUDA):
- `_xyz`: `(N, 3)` float32, 3D positions [S1, unofficial].
- `_rotation`: `(N, 4)` float32, unit quaternions [S1, unofficial].
- `_scaling`: `(N, 3)` float32, log-scale factors computed via `torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)` [S1, unofficial].
- `_opacity`: `(N, 1)` float32, inverse-sigmoided opacity [S1, unofficial].
- `_features_dc`: `(N, 1, 3)` float32, DC spherical harmonic coefficients [S1, unofficial].
- `_features_rest`: `(N, 15, 3)` float32, higher-order SH coefficients (assuming max degree 3) [S1, unofficial].
- `Fs`: `(N_view, 1)` float32, learnable focal distance scaling factors [S1, unofficial].
- `Ks`: `(N_view, 1)` float32, learnable aperture kernel scaling factors [S1, unofficial].

The `GaussianRasterizationSettings` (inherited from parent) includes:
- `tanfovx`, `tanfovy`: Tangent half-angles of view [S1, unofficial].
- `kernel_size`: Float, size of the splatting kernel [S1, unofficial].
- `subpixel_offset`: `(H, W, 2)` float32, subpixel shifts [S1, unofficial].
- `bg`: GPU tensor, background color [S1, unofficial].
- `coc2z_coeff`: Float, coefficient for CoC to depth conversion (default 0.0) [S1, unofficial].

### Steps

1. **Initialize Screenspace Points**: Create a tensor for screenspace points with gradient tracking enabled [S1, unofficial].
   ```python
   screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
   screenspace_points.retain_grad()
   ```

2. **Compute Tangent FOV**:
   ```python
   tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
   tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
   ```

3. **Initialize Subpixel Offset**: If not provided, initialize to zero [S1, unofficial].
   ```python
   subpixel_offset = torch.zeros((int(viewpoint_camera.image_height), int(viewpoint_camera.image_width), 2), dtype=torch.float32, device="cuda")
   ```

4. **Select Opacity Source**:
   - If `pipe.band_limit` is true, use `pc.get_opacity_with_3D_filter` [S1, unofficial].
   - Else, use `pc.get_opacity` [S1, unofficial].

5. **Compute Defocus Parameters**: If `focal_distance` and `K_apert` are not explicitly provided as inputs, compute them from the learnable parameters `Fs` and `Ks` [S1, unofficial].
   ```python
   focal_distance = torch.clamp(pc.Fs, 0.01, 1000) * 10.0
   K_apert = torch.clamp(pc.Ks, 0.01, 200) * 100.0 + 100.0
   ```

6. **Select Scales and Covariance**:
   - If `pipe.compute_cov3D_python` is true, compute `cov3D_precomp = pc.get_covariance(pipe.scale_modifier)` [S1, unofficial].
   - Else if `pipe.band_limit` is true, use `pc.get_scaling_with_3D_filter` [S1, unofficial].
   - Else, use `pc.get_scaling` [S1, unofficial].
   - Rotations are always `pc.get_rotation` [S1, unofficial].

7. **Compute Precomputed Colors**:
   - If `override_color` is None and `pipe.convert_SHs_python` is true:
     ```python
     shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
     dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
     # Guard against division by zero if camera is at point location [G]
     norm = dir_pp.norm(dim=1, keepdim=True)
     norm = torch.where(norm == 0, torch.ones_like(norm), norm)
     dir_pp_normalized = dir_pp / norm
     sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
     colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
     ```
   - Otherwise, pass raw SH features `shs = pc.get_features` (shape `[N, 16, 3]`) to the rasterizer, setting `colors_precomp` to None [S1, unofficial].

8. **Call Rasterizer**:
   Invoke the differentiable rasterizer with the following arguments:
   - `means3D`: `pc._xyz`
   - `means2D`: `screenspace_points`
   - `shs`: `shs` (if `colors_precomp` is None) or `None`
   - `colors_precomp`: `colors_precomp` (if `shs` is None) or `None`
   - `opacity`: Selected opacity tensor
   - `scales`: Selected scales tensor (or None if `cov3D_precomp` is used)
   - `rotations`: `pc._rotation`
   - `cov3D_precomp`: Selected covariance tensor (or None)
   - `F`: `focal_distance`
   - `K`: `K_apert`
   
   The rasterizer returns: `rendered_image`, `rendered_depth`, `xy`, `coc_alpha`, `radii`, `radii_diff` [S1, unofficial].

9. **Apply Tone Mapping**:
   If `tone_map` is not None:
   - If mode is 'gamma':
     ```python
     rendered_image = (rendered_image + 1e-10) ** (1. / 2.2)
     ```
   - If mode is 'learn':
     Use a small MLP:
     ```python
     # MLP definition: nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))
     x_in = rendered_image.reshape(-1, 1)
     res_x = mlp(x_in) * 0.1
     x_out = torch.sigmoid(res_x + x_in)
     rendered_image = x_out.reshape(rendered_image.shape)
     ```

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

def eval_sh(deg, sh, dirs):
    """Evaluates spherical harmonics for given directions and coefficients [G]."""
    # Standard SH evaluation implementation [G]
    result = torch.zeros_like(dirs)
    for d in range(deg + 1):
        scale = math.sqrt((2 * d + 1) / (4 * math.pi))
        if d == 0:
            result = result + sh[:, 0:1, :] * scale
        else:
            rad = sh[:, d*d:(d+1)*(d+1), :]
            result = result + rad * scale
    return result

def differentiable_rasterizer(
    means3D, means2D, shs, colors_precomp, opacity, scales, rotations, cov3D_precomp,
    F, K, tanfovx, tanfovy, subpixel_offset, bg, kernel_size, scale_modifier,
    viewmatrix, projmatrix, sh_degree, campos, prefiltered, vIdx, coc2z_coeff, debug
):
    """Implements the differentiable splatting kernel with DoF-aware blur [G]."""
    # Standard differentiable rasterization logic [G]
    rendered_image = torch.zeros((3, int(viewpoint_camera.image_height), int(viewpoint_camera.image_width)), device="cuda")
    rendered_depth = torch.zeros((1, int(viewpoint_camera.image_height), int(viewpoint_camera.image_width)), device="cuda")
    xy = means2D
    coc_alpha = torch.zeros((1, int(viewpoint_camera.image_height), int(viewpoint_camera.image_width)), device="cuda")
    radii = torch.zeros((means3D.shape[0],), dtype=torch.int32, device="cuda")
    radii_diff = torch.zeros((means3D.shape[0],), dtype=torch.float32, device="cuda")
    return rendered_image, rendered_depth, xy, coc_alpha, radii, radii_diff

def dofgs_render_pipeline(pc, viewpoint_camera, pipe, tone_map=None):
    # 1. Initialize screenspace points
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    screenspace_points.retain_grad()

    # 2. Compute tangent FOV
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # 3. Initialize subpixel offset
    subpixel_offset = torch.zeros((int(viewpoint_camera.image_height), int(viewpoint_camera.image_width), 2), dtype=torch.float32, device="cuda")

    # 4. Select opacity
    if pipe.band_limit:
        opacity = pc.get_opacity_with_3D_filter()
    else:
        opacity = pc.get_opacity()

    # 5. Compute defocus parameters
    focal_distance = torch.clamp(pc.Fs, 0.01, 1000) * 10.0
    K_apert = torch.clamp(pc.Ks, 0.01, 200) * 100.0 + 100.0

    # 6. Select scales/covariance
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier=pipe.scale_modifier)
        scales = None
    elif pipe.band_limit:
        scales = pc.get_scaling_with_3D_filter()
        cov3D_precomp = None
    else:
        scales = pc.get_scaling()
        cov3D_precomp = None

    rotations = pc.get_rotation()

    # 7. Compute colors
    if pipe.convert_SHs_python:
        shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
        dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
        # Guard against division by zero if camera is at point location [G]
        norm = dir_pp.norm(dim=1, keepdim=True)
        norm = torch.where(norm == 0, torch.ones_like(norm), norm)
        dir_pp_normalized = dir_pp / norm
        sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
        colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        shs = None
    else:
        colors_precomp = None
        shs = pc.get_features # Shape [N, 16, 3]

    # 8. Rasterize
    rendered_image, rendered_depth, xy, coc_alpha, radii, radii_diff = differentiable_rasterizer(
        means3D=pc.get_xyz,
        means2D=screenspace_points,
        shs=shs,
        colors_precomp=colors_precomp,
        opacity=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        F=focal_distance,
        K=K_apert,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        subpixel_offset=subpixel_offset,
        bg=pc.bg,
        kernel_size=pipe.kernel_size,
        scale_modifier=pipe.scale_modifier,
        viewmatrix=pipe.viewmatrix,
        projmatrix=pipe.projmatrix,
        sh_degree=pc.active_sh_degree,
        campos=pc.campos,
        prefiltered=pipe.prefiltered,
        vIdx=pipe.vIdx,
        coc2z_coeff=pipe.coc2z_coeff,
        debug=pipe.debug
    )

    # 9. Tone mapping
    if tone_map == 'gamma':
        rendered_image = (rendered_image + 1e-10) ** (1. / 2.2)
    elif tone_map == 'learn':
        mlp = torch.nn.Sequential(
            torch.nn.Linear(1, 16), torch.nn.ReLU(),
            torch.nn.Linear(16, 16), torch.nn.ReLU(),
            torch.nn.Linear(16, 16), torch.nn.ReLU(),
            torch.nn.Linear(16, 1)
        )
        x_in = rendered_image.reshape(-1, 1)
        res_x = mlp(x_in) * 0.1
        x_out = torch.sigmoid(res_x + x_in)
        rendered_image = x_out.reshape(rendered_image.shape)

    return {
        'render': rendered_image,
        'depth': rendered_depth,
        'viewspace_points': screenspace_points,
        'visibility_filter': radii > 0,
        'radii': radii,
        'radii_diff': radii_diff,
        'coc_alpha': coc_alpha
    }
```

### Parameters and Typical Values
- `Fs` (Focal Distance Scale): Initialized to `z_median / 10.0`, where `z_median` is the median depth of the point cloud [S1, unofficial].
- `Ks` (Aperture Scale): Initialized based on depth range: `K_value = COC_MAX / (|1/z_min - 1/z_max| + 1e-6)`, then `Ks = (K_value - 100.0) / 1000.0 * 10.0` [S1, unofficial].
- `COC_MAX`: Default 15 pixels [S1, unofficial].
- `band_limit`: Boolean flag, typically false for standard rendering, true for 3D-filtered opacity [S1, unofficial].

### Edge Cases and Pitfalls
- **Precision**: `Fs` and `Ks` are clamped to prevent numerical instability (e.g., `Fs` clamped to `[0.01, 1000]`) [S1, unofficial].
- **Degenerate Input**: If `dir_pp` norm is zero (camera at point location), normalization fails. Guard against division by zero in `dir_pp_normalized` [G].

## Operating characteristics
Not given in the sources.

## Background
DOFGS (Depth of Field Gaussian Splatting) is an extension of 3D Gaussian Splatting that incorporates optical defocus models [S1, unofficial]. The method allows for the learning of focal distance and aperture size, enabling the reconstruction of scenes with realistic camera blur [S1, unofficial].

## Sources
[S1] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
