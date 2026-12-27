# Gaussian Rasterization Configuration Setup

Also called: GaussianRasterizationSettings Initialization, Rasterization Settings Setup

## Overview
This method initializes the `GaussianRasterizationSettings` configuration object and prepares auxiliary state tensors required to invoke the differentiable Gaussian rasterizer [S1, unofficial]. It translates high-level camera parameters and scene constraints into the numerical formats expected by the rendering kernel [S1, unofficial].

## How it works
**Inputs:**
- `viewpoint_camera`: Object containing `FoVx`, `FoVy`, and `world_view_transform` [S1, unofficial].
- `pc`: Object providing `get_xyz()` to determine tensor device and data type [S1, unofficial].
- `image_height`, `image_width`: Target render dimensions [S1, unofficial].
- `bg_color`: Background color tensor [S1, unofficial].
- `scale_modifier`: Multiplier for Gaussian scales [S1, unofficial].
- `return_depth`: Boolean flag for depth output [S1, unofficial].

**Outputs:**
- `settings`: Initialized configuration object [S1, unofficial].
- `screenspace_points`: Zero-initialized tensor for gradient accumulation [S1, unofficial].

**Data Structures:**
1. `GaussianRasterizationSettings`: Holds `image_height` (int), `image_width` (int), `tanfovx` (float), `tanfovy` (float), `bg_color` (tensor), `scale_modifier` (float), `world_view_transform` (tensor), and `return_depth` (bool) [S1, unofficial].
2. `screenspace_points`: Tensor matching the shape, dtype, and device of `pc.get_xyz()`, initialized to zeros, with `requires_grad=True` [S1, unofficial].

**Steps:**
1. Compute the tangent of half the horizontal and vertical fields of view [S1, unofficial]:
   $$ \text{tanfovx} = \tan\left(\frac{\text{FoV}_x}{2}\right) $$
   $$ \text{tanfovy} = \tan\left(\frac{\text{FoV}_y}{2}\right) $$
2. Cast `image_height` and `image_width` to integers [S1, unofficial].
3. Initialize the `GaussianRasterizationSettings` object with the computed tangents, dimensions, background color, scale modifier, and world view transform [S1, unofficial].
4. Retrieve the device and data type from the Gaussian positions via `pc.get_xyz()` [S1, unofficial].
5. Create a `screenspace_points` tensor of zeros with the same shape, dtype, and device [S1, unofficial].
6. Set `requires_grad=True` on `screenspace_points` [S1, unofficial].
7. Attempt to call `screenspace_points.retain_grad()` [S1, unofficial]. If unavailable (e.g., older PyTorch versions), pass silently [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch

class GaussianRasterizationSettings:
    def __init__(self, image_height, image_width, tanfovx, tanfovy, bg_color, scale_modifier, world_view_transform, return_depth=False):
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.tanfovx = tanfovx
        self.tanfovy = tanfovy
        self.bg_color = bg_color
        self.scale_modifier = scale_modifier
        self.world_view_transform = world_view_transform
        self.return_depth = return_depth

def setup_gaussian_rasterization(viewpoint_camera, pc, image_height, image_width, bg_color, scale_modifier=1.0, return_depth=False):
    # 1. Compute tan(fov/2)
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # 2. Initialize Settings Object
    settings = GaussianRasterizationSettings(
        image_height=image_height,
        image_width=image_width,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg_color=bg_color,
        scale_modifier=scale_modifier,
        world_view_transform=viewpoint_camera.world_view_transform,
        return_depth=return_depth
    )

    # 3. Prepare screenspace_points tensor
    xyz = pc.get_xyz()
    screenspace_points = torch.zeros_like(xyz, dtype=xyz.dtype, device=xyz.device, requires_grad=True)

    # 4. Retain gradients for backward pass
    try:
        screenspace_points.retain_grad()
    except AttributeError:
        pass

    return settings, screenspace_points
```

**Parameters:**
- `scale_modifier`: Multiplier applied to Gaussian scales during rasterization. Default value is 1.0 [S1, unofficial].
- `return_depth`: Boolean flag controlling whether depth information is returned alongside the color render [S1, unofficial].

**Edge Cases:**
- PyTorch Version Compatibility: `retain_grad()` may not be available in older PyTorch versions; a try-except fallback handles this [S1, unofficial].
- Device Mismatch: Ensure `bg_color` and other tensors are on the same device as the Gaussian positions to avoid CUDA errors [G].

## Subtopics

### [Gaussian Rasterization Setup](13929-gaussian-rasterization-setup.md)
This step prepares the scene data and computational buffers required to invoke the differentiable Gaussian rasterizer.

## Operating characteristics
Not given in the sources.

## Background
This configuration setup is part of the rendering pipeline for 3D Gaussian Splatting, specifically within the differentiable rasterizer implementation [S1, unofficial].

## Sources
[S1] Yang-SyZng/AVM-GS, https://github.com/Yang-SyZng/AVM-GS, fetched 2026-10-27 (unofficial)
