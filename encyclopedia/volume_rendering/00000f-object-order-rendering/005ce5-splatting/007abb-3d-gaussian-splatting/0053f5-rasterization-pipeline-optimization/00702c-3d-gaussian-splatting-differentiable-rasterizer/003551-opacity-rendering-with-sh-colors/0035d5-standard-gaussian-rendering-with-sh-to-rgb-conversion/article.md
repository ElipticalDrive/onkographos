# Standard Gaussian Rendering with SH-to-RGB Conversion

Also called: Render Gaussians (Standard), SH-to-RGB post-rasterization rendering, Spherical Harmonics Color Rendering

## Overview
This method renders 3D Gaussians by converting Spherical Harmonics (SH) coefficients to RGB colors in Python before the rasterization pass, bypassing the rasterizer's built-in SH evaluation [S2, unofficial]. It differs from [Opacity Rendering with SH Colors](7480-opacity-rendering-with-sh-colors.md) by computing colors explicitly in Python rather than relying on the rasterizer's internal SH evaluation or precomputed color buffers [S2, unofficial].

## How it works
**Inputs and Outputs:**
- `gaussians`: Model object containing `get_xyz` (shape $(N, 3)$, world-space centers), `get_features` (SH coefficients), `max_sh_degree` (integer), `active_sh_degree` (integer), `get_cov3D_precomp` (precomputed covariances), `get_opacity`, `get_scale`, and `get_rotation` [S2, unofficial].
- `viewpoint_camera`: Camera object containing `camera_center` (shape $(3)$) [S2, unofficial].
- `pipeline`: Configuration object containing the `background` color [S2, unofficial].
- `background`: Tensor of shape $(3)$, background color (e.g., white or black) [S2, unofficial].
- **Outputs:** Dictionary containing `render` (RGB image), `depth` (depth image), `alpha` (alpha mask), `viewspace_points`, `visibility_filter` (boolean mask where `radii > 0`), `radii`, `opacity`, and `color` (computed RGB) [S2, unofficial].

**Data Structures:**
- SH features are reshaped to `(-1, 3, K)` where $K = (\text{max\_sh\_degree} + 1)^2$ [S2, unofficial].
- View directions are normalized 3D vectors [S2, unofficial].

**Numbered Steps and Formulas:**
1. **Compute View Directions:** Calculate the vector from the camera center to each Gaussian center: $\vec{d}_i = \mathbf{p}_i - \mathbf{c}_{cam}$, where $\mathbf{p}_i$ is the $i$-th Gaussian center and $\mathbf{c}_{cam}$ is the camera center [S2, unofficial]. Normalize these vectors: $\hat{\mathbf{d}}_i = \frac{\vec{d}_i}{\|\vec{d}_i\|}$ [S2, unofficial].
2. **Reshape SH Coefficients:** Transpose and reshape SH features for evaluation: $\mathbf{S}_{view} = \text{reshape}(\text{transpose}(\mathbf{F}, 1, 2), (-1, 3, K))$, where $K = (\text{max\_sh\_degree} + 1)^2$ [S2, unofficial].
3. **Evaluate SH to RGB:** Evaluate Spherical Harmonics to get RGB values: $\mathbf{C}_{raw} = \text{eval\_sh}(\text{active\_sh\_degree}, \mathbf{S}_{view}, \hat{\mathbf{d}})$, where `eval_sh` computes the SH basis functions for the given degree and evaluates them against the coefficients $\mathbf{S}_{view}$ using directions $\hat{\mathbf{d}}$ [S2, unofficial].
4. **Clamp Colors:** Add the SH bias (0.5) and clamp to non-negative values: $\mathbf{C}_{rgb} = \text{clamp\_min}(\mathbf{C}_{raw} + 0.5, 0.0)$ [S2, unofficial]. For SH0-only rendering, the formula uses a full clamp: $\mathbf{C}_{rgb} = \text{clamp}(\mathbf{C}_{raw} \times C_0 + 0.5, 0, 1)$ where $C_0 \approx 0.282095$ [S1, unofficial].
5. **Rasterize:** Call the standard rendering backend with means, scales, quaternions, opacities, precomputed RGB colors, view matrix, projection matrix, image dimensions, and background color [S1, S2, unofficial].

**Parameters:**
- `active_sh_degree`: Integer, controls the order of spherical harmonics used for color evaluation [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Division by Zero:** When computing view directions, if a Gaussian center coincides with the camera center, the norm is zero, requiring a guard to prevent NaNs [G].
- **SH Coefficient Layout:** The layout of SH coefficients in `gaussians.get_features` must match the expected input of `eval_sh`, requiring the transpose and view operation specified in the reference implementation [S2, unofficial].
- **Clamping:** Colors must be clamped to non-negative values after adding the bias, with SH0 rendering additionally clamped to $[0, 1]$ [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def eval_sh(degree, sh_coeffs, directions):
    """Evaluate spherical harmonics to RGB.
    sh_coeffs: (N, 3, K) tensor, K = (degree+1)^2
    directions: (N, 3) tensor, normalized view directions
    Returns: (N, 3) RGB tensor
    """
    rgb = torch.zeros(sh_coeffs.shape[0], 3, device=sh_coeffs.device)
    if degree >= 0:
        # Degree 0: constant basis 0.282095
        rgb += sh_coeffs[:, :, 0:1] * 0.282095
    if degree >= 1:
        # Degree 1: linear basis
        x, y, z = directions[:, 0:1], directions[:, 1:2], directions[:, 2:3]
        c = 0.488603
        rgb[:, 0] += sh_coeffs[:, 0, 1] * (-c * y) + sh_coeffs[:, 0, 2] * (c * z) + sh_coeffs[:, 0, 3] * (-c * x)
        rgb[:, 1] += sh_coeffs[:, 1, 1] * (-c * y) + sh_coeffs[:, 1, 2] * (c * z) + sh_coeffs[:, 1, 3] * (-c * x)
        rgb[:, 2] += sh_coeffs[:, 2, 1] * (-c * y) + sh_coeffs[:, 2, 2] * (c * z) + sh_coeffs[:, 2, 3] * (-c * x)
    return rgb

def render_standard_gaussian(gaussians, viewpoint_camera, pipeline, background):
    # 1. Compute view directions
    xyz = gaussians.get_xyz
    cam_center = viewpoint_camera.camera_center
    dir_pp = xyz - cam_center.repeat(xyz.shape[0], 1)
    norm = dir_pp.norm(dim=1, keepdim=True)
    # Guard against division by zero [G]
    norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
    dir_pp_normalized = dir_pp / norm

    # 2. Reshape SH coefficients
    shs = gaussians.get_features
    shs_view = shs.transpose(1, 2).view(-1, 3, (gaussians.max_sh_degree + 1)**2)

    # 3. Evaluate SH to RGB
    sh2rgb = eval_sh(gaussians.active_sh_degree, shs_view, dir_pp_normalized)

    # 4. Clamp colors
    colors_rgb = torch.clamp_min(sh2rgb + 0.5, 0.0)

    # 5. Rasterize
    # Call standard rendering backend with precomputed colors [S2, unofficial]
    render_pkg = render(
        viewpoint_camera=viewpoint_camera,
        gaussians=gaussians,
        pipeline=pipeline,
        background=background,
        inference=True
    )
    return render_pkg
```

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Not given in the sources. [G]
- **Strengths:** Decouples SH evaluation from rasterization, allowing explicit RGB tensor generation before the rasterization pass [S2, unofficial].
- **Limitations:** Requires Python-side SH evaluation and clamping for every view [S2, unofficial].
- **When to Use:** When the pipeline requires explicit RGB tensors for the rasterizer input [S2, unofficial].
- **When Not to Use:** Not given in the sources. [G]

## Background
This method is part of the 3D Gaussian Splatting rendering pipeline, specifically the variant that handles color via Spherical Harmonics [S2, unofficial].

## Sources
[S1] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
[S2] Fictionarry/DNGaussian, https://github.com/Fictionarry/DNGaussian, fetched 2026-10-27 (unofficial)
