# Gaussian Splatting Rasterization Setup & Invocation

Also called: GaussianRasterizer wrapper, render function setup, render variable setup, splat parameter extraction

## Overview
This method handles the Python-side preparation and invocation of the CUDA Gaussian rasterizer, managing camera parameters, Gaussian attributes, spherical harmonic (SH) features, and gradient buffers before calling the core rasterization kernel [S1, unofficial]. It bridges the high-level scene representation and the low-level differentiable rendering engine, ensuring data is correctly formatted for the CUDA backend [S1, unofficial]. It sets itself apart from the raw kernel implementation by handling the translation of PyTorch tensors into the specific layout expected by the rasterizer, including optional pre-computation of covariances and SH colors [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `viewpoint_camera`: An object containing camera intrinsics (`FoVx`, `FoVy`, `image_height`, `image_width`), extrinsics (`world_view_transform`, `full_proj_transform`), and position (`camera_center`) [S1, unofficial].
    *   `pc`: A Gaussian model object providing access to 3D Gaussian parameters via methods like `get_xyz`, `get_opacity`, `get_scaling`, `get_rotation`, `get_features_dc`, `get_features_rest`, and optionally `get_covariance` [S1, unofficial].
    *   `pipe`: A configuration object containing boolean flags such as `compute_cov3D_python`, `convert_SHs_python`, and `debug` [S1, unofficial].
    *   `bg_color`: A PyTorch tensor representing the background color, allocated on the GPU [S1, unofficial].
    *   `scaling_modifier`: A float multiplier for Gaussian scales with a default value of 1.0 [S1, unofficial].
    *   `culling`: An optional boolean tensor of shape `[N]` indicating which Gaussians to rasterize, defaulting to all True when None [S1, unofficial].
    *   `override_color`: An optional tensor to override SH-derived colors, passed as None in the reference implementation [S1, unofficial].
*   **Outputs:**
    *   A dictionary containing:
        *   `"render"`: The rendered image tensor [S1, unofficial].
        *   `"radii"`: A 1D tensor of shape `[N]` storing the screen-space radius of each Gaussian [S1, unofficial].
        *   `"viewspace_points"`: A 2D tensor of shape `[N, 4]` storing 2D screen-space means and gradients [S1, unofficial].
        *   `"visibility_filter"`: A boolean tensor derived from `radii > 0` [S1, unofficial].
        *   `"area_max"`: An optional accumulated maximum count if `flag_max_count` is enabled [S1, unofficial].

**Data Structures:**
*   `RasterizationSettings`: A data container holding image dimensions, tangent FOVs, background color, scale modifier, view/projection matrices, SH degree, camera position, and flags (`prefiltered`, `debug`, `mult`) [S1, unofficial].
*   `screenspace_points`: A PyTorch tensor of shape `[N, 4]` with dtype matching `pc.get_xyz` that stores 2D screen-space means and requires gradient tracking, initialized to zeros on the CUDA device [S1, unofficial].
*   `radii`: A PyTorch tensor of shape `[N]` storing the screen-space radius of each Gaussian after projection, used for visibility filtering and culling [S1, unofficial].

**Steps:**
1.  **Initialize Gradient Buffer:** Create `screenspace_points` as a zero-filled tensor on the CUDA device with shape `[N, 4]` and `requires_grad=True` [S1, unofficial]. Attempt to call `retain_grad()` on it to preserve gradients for intermediate nodes in the computation graph, catching exceptions for PyTorch version compatibility [S1, unofficial].
2.  **Compute Tangent FOVs:** Calculate `tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)` and `tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)` [S1, unofficial].
3.  **Configure Rasterization Settings:** Instantiate `RasterizationSettings` with `image_height` and `image_width` from `viewpoint_camera`, `tanfovx` and `tanfovy`, `bg` set to `bg_color`, `scale_modifier` set to `scaling_modifier`, `viewmatrix` set to `viewpoint_camera.world_view_transform`, `projmatrix` set to `viewpoint_camera.full_proj_transform`, `sh_degree` set to `pc.active_sh_degree`, `campos` set to `viewpoint_camera.camera_center`, `prefiltered=False`, `debug` set to `pipe.debug`, and `mult=0.5` [S1, unofficial].
4.  **Instantiate Rasterizer:** Create the rasterizer object using the configured settings [S1, unofficial].
5.  **Extract Gaussian Attributes:** Assign `means3D = pc.get_xyz`, `opacity = pc.get_opacity`, and `dc, shs = pc.get_features_dc, pc.get_features_rest` [S1, unofficial].
6.  **Handle Covariance Pre-computation:** If `pipe.compute_cov3D_python` is true, compute `cov3D_precomp = pc.get_covariance(scaling_modifier)` [S1, unofficial]. Otherwise, set `scales = pc.get_scaling` and `rotations = pc.get_rotation`, leaving `cov3D_precomp` as None [S1, unofficial].
7.  **Handle Color Pre-computation (Optional):** If `pipe.convert_SHs_python` is true, compute direction vectors `dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))`, normalize them, evaluate SH coefficients to RGB, and clamp the result with `torch.clamp_min(sh2rgb + 0.5, 0.0)` to produce `colors_precomp` [S1, unofficial]. Otherwise, leave `colors_precomp` as None and pass `dc` and `shs` to the rasterizer [S1, unofficial].
8.  **Handle Culling:** If `culling` is None, initialize it as a boolean tensor of shape `[N]]` on the CUDA device [S1, unofficial].
9.  **Invoke Rasterizer:** Call the rasterizer with `means3D`, `means2D` (`screenspace_points`), `dc`, `shs`, `colors_precomp`, `opacities`, `scales`, `rotations`, `cov3D_precomp`, `culling`, and `flag_max_count=False` [S1, unofficial]. The rasterizer returns `rendered_image`, `radii`, and optionally other metrics [S1, unofficial].
10. **Construct Return Dictionary:** Assemble the results into a dictionary with keys `"render"`, `"viewspace_points"`, `"visibility_filter"` (`radii > 0`), and `"radii"` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

class RasterizationSettings:
    def __init__(self, image_height, image_width, tanfovx, tanfovy, bg, scale_modifier, viewmatrix, projmatrix, sh_degree, campos, prefiltered, debug, mult):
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
        self.mult = mult

class Rasterizer:
    def __init__(self, settings):
        self.settings = settings
    def __call__(self, means3D, means2D, dc, shs, colors_precomp, opacities, scales, rotations, cov3D_precomp, culling, flag_max_count):
        # Invokes the CUDA rasterization kernel with the provided parameters [S1, unofficial]
        # Returns rendered_image, radii, and optional metrics
        return torch.zeros((self.settings.image_height, self.settings.image_width, 3), device="cuda"), torch.zeros(means3D.shape[0], device="cuda"), None

def eval_sh(degree, shs, dirs):
    # Standard spherical harmonic evaluation [G]
    # Maps SH coefficients and viewing directions to RGB values
    return torch.clamp_min(torch.sum(shs * dirs.unsqueeze(-1), dim=1) + 0.5, 0.0)

def render(viewpoint_camera, pc, pipe, bg_color: torch.Tensor, scaling_modifier=1.0, override_color=None, culling=None):
    # 1. Initialize Gradient Buffer
    screenspace_points = torch.zeros([pc.get_xyz.shape[0], 4], dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass  # PyTorch version compatibility [S1, unofficial]

    # 2. Compute Tangent FOVs
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # 3. Configure Rasterization Settings
    raster_settings = RasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        mult=0.5
    )

    # 4. Instantiate Rasterizer
    rasterizer = Rasterizer(raster_settings=raster_settings)

    # 5. Extract Gaussian Attributes
    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity
    dc, shs = pc.get_features_dc, pc.get_features_rest

    # 6. Handle Covariance Pre-computation
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # 7. Handle Color Pre-computation (Optional)
    colors_precomp = None
    if pipe.convert_SHs_python:
        dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
        dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
        sh2rgb = eval_sh(pc.active_sh_degree, shs, dir_pp_normalized)
        colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)

    # 8. Handle Culling
    if culling is None:
        culling = torch.zeros(means3D.shape[0], dtype=torch.bool, device='cuda')

    # 9. Invoke Rasterizer
    rendered_image, radii, _ = rasterizer(
        means3D=means3D,
        means2D=means2D,
        dc=dc,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        culling=culling,
        flag_max_count=False
    )

    # 10. Construct Return Dictionary
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii
    }
```

**Parameters:**
*   `bg_color`: Background color tensor. Must be allocated on GPU. Used as the default color for empty pixels [S1, unofficial].
*   `scaling_modifier`: Float multiplier for Gaussian scales. Default value is 1.0 [S1, unofficial].
*   `flag_max_count`: Boolean flag controlling whether to track maximum coverage counts during rasterization. Default is False [S1, unofficial].
*   `culling`: Boolean tensor of shape `[N]` indicating which Gaussians to rasterize. If None, defaults to all True [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **PyTorch Version Compatibility:** `retain_grad()` may raise an exception in older PyTorch versions. It is wrapped in a `try/except` block to prevent crashes [S1, unofficial].
*   **Visibility and Gradients:** Frustum-culled Gaussians or those with radius 0 are excluded from visibility and gradient updates. The visibility filter is derived from `radii > 0` [S1, unofficial].
*   **SH Evaluation:** If `convert_SHs_python` is enabled, the exact implementation of `eval_sh` and direction vector normalization must be consistent with the rasterizer's expectations [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by the CUDA rasterization kernel [S1, unofficial]. The Python setup is $O(N)$ for tensor preparation and attribute extraction [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for storing Gaussian attributes and gradient buffers [S1, unofficial]. `screenspace_points` adds $4 \times N \times \text{dtype\_size}$ bytes [S1, unofficial].
*   **Strengths:** Centralizes the translation between PyTorch tensors and CUDA structures, handling necessary pre-computations and gradient bookkeeping [S1, unofficial].
*   **Limitations:** Relies on specific PyTorch version behaviors (`retain_grad`) [S1, unofficial]. Performance depends heavily on the underlying CUDA kernel efficiency [S1, unofficial].
*   **When to Use:** Standard invocation for differentiable rendering in 3D Gaussian Splatting pipelines [S1, unofficial].
*   **When Not to Use:** If custom rasterization logic is required that bypasses the standard CUDA kernel, or if pre-computation of covariances/colors is handled entirely in CUDA [S1, unofficial].

## Background
This method is part of the rendering pipeline for 3D Gaussian Splatting, specifically the setup and invocation phase [S1, unofficial]. It is commonly found in implementations such as FasterGS and other optimized 3DGS renderers [S1, unofficial]. The approach of separating the Python-side setup from the CUDA kernel allows for flexible configuration of SH evaluation and covariance pre-computation [S1, unofficial].

## Sources
[S1] GoogolplexGoodenough/FasterGS, https://github.com/GoogolplexGoodenough/FasterGS, fetched 2026-11-16 (unofficial)
