# Depth Rendering with Constant Opacity

Also called: Depth-Only Rendering Mode

## Overview
Depth Rendering with Constant Opacity is a specialized rendering pass for 3D Gaussian Splatting that forces uniform opacity and color across all Gaussians to extract clean depth maps without shading or opacity variations [S1, unofficial]. Unlike standard alpha-compositing which weights depth contributions by per-Gaussian opacity, this method ensures that the rasterizer's depth accumulation is driven strictly by geometric distance [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A Gaussian model object `pc` containing tensors for 3D positions (`xyz`), scaling (`scaling`), rotation (`rotation`), spherical harmonics coefficients (`shs`), and base opacity (`opacity`); a viewpoint camera object providing field of view angles (`FoVx`, `FoVy`) and projection matrices; and a pipeline configuration object [S1, unofficial].
*   **Outputs:** A dictionary containing the rendered image (`render`), depth map (`depth`), alpha mask (`alpha`), viewspace points (`viewspace_points`), visibility filter (`visibility_filter`), and radii (`radii`) [S1, unofficial].

**Data Structures:**
*   `pc`: Container for Gaussian attributes and helper methods (`get_xyz`, `get_scaling`, `get_rotation`, `get_covariance`) [S1, unofficial].
*   `screenspace_points`: Tensor of shape `(num_gaussians, 2)` initialized to zeros, storing projected 2D means and retaining gradients for backpropagation [S1, unofficial].
*   `rendered_depth`: Output tensor of shape `(H, W)` containing the accumulated depth [S1, unofficial].
*   `rendered_alpha`: Output tensor of shape `(H, W)` containing the accumulated opacity [S1, unofficial].
*   `radii`: Output tensor indicating which Gaussians cover at least one pixel [S1, unofficial].

**Parameters:**
*   `value`: Constant opacity multiplier applied to all Gaussians. Default is `0.95` [S1, unofficial].

**Steps:**
1. Initialize `screenspace_points` with zeros, matching the dtype and device of `pc.get_xyz()`, and enable gradient retention [S1, unofficial].
2. Compute tangent half-field-of-view values from the camera [S1, unofficial].
3. Configure rasterization settings with image dimensions, FOV tangents, background color, scale modifier, view/projection matrices, SH degree, camera position, `prefiltered=False`, and debug flag [S1, unofficial].
4. Prepare Gaussian attributes: set opacity to a tensor of ones multiplied by `value`; set `colors_precomp` to a tensor of ones matching `pc.get_xyz()` shape to remove color information; set `shs` to `None`; detach scales and rotations from the computation graph, or compute `cov3D_precomp` if `pipe.compute_cov3D_python` is true [S1, unofficial].
5. Call the rasterizer with the prepared attributes to produce the output tensors [S1, unofficial].
6. Assemble and return the result dictionary [S1, unofficial].

**Formulas:**
$$ \text{tanfovx} = \tan\left(\frac{\text{FoVx}}{2}\right) $$
$$ \text{tanfovy} = \tan\left(\frac{\text{FoVy}}{2}\right) $$
$$ \text{opacity} = \mathbf{1}_{N \times 1} \times \text{value} $$
where $N$ is the number of Gaussians [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_depth_constant_opacity(pc, viewpoint_camera, pipeline, value=0.95):
    # 1. Initialize screenspace_points tensor
    screenspace_points = zeros_like(pc.get_xyz(), dtype=pc.get_xyz().dtype, requires_grad=True) + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # 2. Compute camera FOV tangents
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # 3. Configure rasterization settings
    settings = GaussianRasterizationSettings(
        image_height=pc.image_height, image_width=pc.image_width,
        tanfovx=tanfovx, tanfovy=tanfovy,
        background=[1,1,1] if pc.white_background else [0,0,0],
        scale_modifier=pipeline.scale_modifier,
        viewmatrix=viewpoint_camera.viewmatrix,
        projmatrix=viewpoint_camera.projmatrix,
        sh_degree=pipeline.sh_degree,
        cam_pos=viewpoint_camera.cam_pos,
        prefiltered=False, debug=False
    )

    # 4. Prepare Gaussian attributes
    means3D = pc.get_xyz()
    means2D = screenspace_points
    opacities = ones((pc.get_xyz().shape[0], 1)) * value
    colors_precomp = ones_like(pc.get_xyz())
    shs = None

    with no_grad():
        if pipeline.compute_cov3D_python:
            cov3D_precomp = pc.get_covariance(pipeline.scaling_modifier)
            scales = None
            rotations = None
        else:
            cov3D_precomp = None
            scales = pc.get_scaling().detach()
            rotations = pc.get_rotation().detach()

    # 5. Rasterize
    rendered_image, radii, rendered_depth, rendered_alpha = rasterizer(
        means3D=means3D, means2D=means2D,
        shs=shs, colors_precomp=colors_precomp, opacities=opacities,
        scales=scales, rotations=rotations, cov3D_precomp=cov3D_precomp,
        settings=settings
    )

    # 6. Return results
    return {
        "render": rendered_image,
        "depth": rendered_depth,
        "alpha": rendered_alpha,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii
    }
```
*Note: `zeros_like`, `ones`, `ones_like`, `no_grad`, and `rasterizer` are standard tensor/graphics operations [G].*

**Edge Cases and Pitfalls:**
*   Gradient leakage: Failing to detach `scales` and `rotations` or properly retain gradients on `screenspace_points` can cause incorrect gradient flow during training [S1, unofficial].

## Subtopics

### [Normalized Depth Rendering](8298-normalized-depth-rendering.md)
Computes a depth map corrected for transparency artifacts by dividing the accumulated depth buffer by the accumulated opacity buffer.

### [Depth Rendering with Variable Opacity](12622-depth-rendering-with-variable-opacity.md)
Computes depth based on the actual alpha-weighted contribution of the splats, respecting variable opacity.

### [Depth Rendering with Weighted Average](17682-depth-rendering-with-weighted-average.md)
Calculates a weighted average of Gaussian depths along a ray using alpha-compositing weights, differing from constant opacity by allowing opacity to influence depth accumulation.

## Operating characteristics

## Background
This method is implemented in the DNGaussian framework [S1, unofficial]. It is used to generate depth maps for training or evaluation by simplifying the rendering equation to focus on geometric position rather than material properties [S1, unofficial].

## Sources
[S1] Fictionarry/DNGaussian, https://github.com/Fictionarry/DNGaussian, fetched 2026-10-27 (unofficial)
