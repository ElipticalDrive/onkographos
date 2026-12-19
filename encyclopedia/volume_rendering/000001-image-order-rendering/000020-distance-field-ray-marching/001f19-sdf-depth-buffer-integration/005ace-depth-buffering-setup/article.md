# Depth Buffering Setup

Also called: Depth State Setup, Depth Write Configuration

## Overview
Configures the graphics pipeline's depth state so that ray-marched Signed Distance Field (SDF) surfaces correctly participate in the depth buffer and occlude other geometry [G]. This setup aligns with the `SV_Depth` output used in image-order rendering [G]. It differs from [Deferred SDF Rendering](13554-deferred-sdf-rendering.md) by focusing on immediate depth buffer integration rather than deferred shading passes [G].

## How it works
Inputs and Outputs: Not given in the sources.

Data Structures: Not given in the sources.

Steps:
1. Set the depth comparison function to `Less` [S1, unofficial].
2. Enable depth writing [S1, unofficial].
3. Attach the configured depth state to the render pipeline [G].

Formulas: Not given in the sources.

Parameters:
- `depth_compare_func`: Must be `Less` [S1, unofficial].
- `depth_write_enabled`: Must be `true` [S1, unofficial].

Edge Cases and Pitfalls: Not given in the sources.

Pseudocode:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_depth_buffering(pipeline_config):
    """
    Configures the depth state for SDF ray marching.
    """
    depth_state = {
        'func': 'less',
        'write_enabled': True
    }
    pipeline_config.depth_state = depth_state
    return pipeline_config
```

## Subtopics

### [Depth Buffer Integration for Occlusion](16810-depth-buffer-integration-for-occlusion.md)
Pixel-based culling technique within hybrid Extended Depth Peeling (EDP) schemes to handle deeper volume layers. It reuses the depth buffer from a preliminary object rendering pass to discard volume fragments behind opaque geometry. Unlike Extended Depth Peeling, which uses wider area occluders for higher accuracy at greater computational cost, this method treats a single back-projected pixel as the occluder, offering a lighter-weight alternative for deep layers where visibility gains from complex culling diminish.

### Mesh Depth Buffer Rendering
Renders ground-truth depth maps by extracting the z-buffer from a single-pass mesh rasterization [S2, unofficial].

Definition: Renders ground-truth depth maps by extracting the z-buffer from a single-pass mesh rasterization [S2, unofficial].

Steps:
1. Rasterize the mesh with `RasterizationSettings`: `image_size=(H, W)`, `blur_radius=0.0`, `faces_per_pixel=1` [S2, unofficial].
2. Extract the depth buffer from the rasterizer output: `render_img = rasterizer(mesh).zbuf[0, ..., 0]` [S2, unofficial].
3. Clamp negative depth values to zero: `render_img[render_img < 0] = 0` [S2, unofficial].
4. Scale depth values by 1000 and cast to `uint16` for storage: `render_img = (render_img * 1000).astype(np.uint16)` [S2, unofficial].

Parameters:
- `depth_scale`: Multiplier applied to z-buffer values before saving. Set to 1000 [S2, unofficial].

Pitfalls:
- Negative depth values may appear due to coordinate system conventions or clipping; handled by clamping to 0 [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] statusfailed/wgpu-voxel-terrain, https://github.com/statusfailed/wgpu-voxel-terrain, fetched 2026-10-27 (unofficial)
[S2] maturk/dn-splatter, https://github.com/maturk/dn-splatter, fetched 2026-10-27 (unofficial)
