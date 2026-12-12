# Multi-pass GPU Ray-casting

Also called: Ray Casting Volume Rendering Pipeline, RayCasting101

## Overview
Multi-pass GPU ray-casting decomposes the volume rendering pipeline into distinct rendering passes to decouple ray intersection calculation from the final compositing step [S2, unofficial]. Unlike single-pass approaches that compute all ray parameters within a single fragment shader invocation, this method uses intermediate textures to store geometric ray data (entry and exit positions) before performing the final ray-marching compositing [S2, unofficial].

## How it works
The method executes a sequence of three rendering passes [S2, unofficial]. It assumes a standard hardware-accelerated sampling setup where volume data resides in 3D texture memory [G].

**Inputs and Outputs:**
*   **Inputs:** Volume texture (3D), World-View-Projection matrix ($WVP$), Scale factor, Step size, Volume dimensions ($W, H, D$), and maximum iteration count [S2, unofficial].
*   **Outputs:** Final composited image in `SampleRenderView` [S2, unofficial].
*   **Intermediate Data:** `FrontTexture` (stores ray entry points), `RearTexture` (stores ray exit points) [S2, unofficial].

**Data Structures:**
*   `FrontTexture`: 2D texture matching screen resolution, storing 3D position vectors (entry points) [S2, unofficial].
*   `RearTexture`: 2D texture matching screen resolution, storing 3D position vectors (exit points) [S2, unofficial].
*   `VolumeTexture`: 3D texture containing the scalar field data [S2, unofficial].

**Numbered Steps:**

1.  **Calculate Ray Parameters:** Compute the World-View-Projection matrix $WVP = \text{World} \times \text{View} \times \text{Proj}$ [S2, unofficial].
2.  **Render Rear Positions (Exit Points):**
    *   Set blend state to disable blending [S2, unofficial].
    *   Bind `RearTexture` as the render target view [S2, unofficial].
    *   Set rasterizer state to back culling (cull front-facing triangles of the volume bounding box) [S2, unofficial].
    *   Set shader constants: $WVP$, Scale Factor [S2, unofficial].
    *   Execute technique `RayCasting101FX_RenderPosition` [S2, unofficial].
    *   Flush the context [S2, unofficial].
3.  **Render Front Positions (Entry Points):**
    *   Set blend state to disable blending [S2, unofficial].
    *   Bind `FrontTexture` as the render target view [S2, unofficial].
    *   Set rasterizer state to front culling (cull back-facing triangles of the volume bounding box) [S2, unofficial].
    *   Set shader constants: $WVP$, Scale Factor [S2, unofficial].
    *   Execute technique `RayCasting101FX_RenderPosition` [S2, unofficial].
    *   Flush the context [S2, unofficial].
4.  **Final Ray Casting and Compositing:**
    *   Bind `SampleRenderView` as the render target [S2, unofficial].
    *   Set viewport to the full window dimensions [S2, unofficial].
    *   Clear the render target to red $(1.0, 0.0, 0.0, 0.0)$ [S2, unofficial].
    *   Set shader resources: $WVP$ matrix, Scale Factor, `FrontTexture` SRV, `RearTexture` SRV, `VolumeTexture` SRV, Step Size vector, Maximum Iterations integer, Volume Width/Height/Depth integers [S2, unofficial].
    *   Execute technique `RayCasting101FX_RayCastSimple` [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_pass_gpu_ray_casting(world, view, proj, scale_factor, step_size, max_iterations, volume_width, volume_height, volume_depth, rear_texture, front_texture, volume_texture, sample_render_view):
    # 1. Calculate World-View-Projection Matrix
    wvp = world @ view @ proj

    # 2. Render Rear Positions (Exit Points)
    setup_blend(enable_blending=False)
    prepare_rtv(rear_texture)
    set_rasterizer_state(cull_mode='BACK')
    set_shader_constants(wvp=wvp, scale_factor=scale_factor)
    execute_technique("RayCasting101FX_RenderPosition")
    flush_context()

    # 3. Render Front Positions (Entry Points)
    setup_blend(enable_blending=False)
    prepare_rtv(front_texture)
    set_rasterizer_state(cull_mode='FRONT')
    set_shader_constants(wvp=wvp, scale_factor=scale_factor)
    execute_technique("RayCasting101FX_RenderPosition")
    flush_context()

    # 4. Final Ray Casting and Compositing
    set_render_target(sample_render_view)
    set_viewport(0, 0, volume_width, volume_height, 0.0, 1.0)
    clear_render_target(sample_render_view, color=(1.0, 0.0, 0.0, 0.0))
    set_shader_resources(wvp=wvp, scale_factor=scale_factor, front=front_texture, rear=rear_texture, volume=volume_texture, step_size=step_size, iterations=max_iterations, width=volume_width, height=volume_height, depth=volume_depth)
    execute_technique("RayCasting101FX_RayCastSimple")

# Helper definitions for self-contained execution
def setup_blend(enable_blending): pass
def prepare_rtv(texture): pass
def set_rasterizer_state(cull_mode): pass
def set_shader_constants(wvp, scale_factor): pass
def execute_technique(name): pass
def flush_context(): pass
def set_render_target(target): pass
def set_viewport(x, y, w, h, z_min, z_max): pass
def clear_render_target(target, color): pass
def set_shader_resources(**kwargs): pass
```

**Edge Cases and Pitfalls:**
*   **Precision:** The accuracy of entry/exit points depends on the rasterization precision of the bounding box geometry [G].
*   **Empty Volumes:** If the volume is empty or the camera is outside the volume, the front/rear passes may produce no output, requiring a clear or default color in the final pass [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.

## Background
Multi-pass GPU ray-casting is a traditional approach to hardware-accelerated volume rendering [S1]. The specific implementation details described here, including the `RayCasting101` technique names and the use of front/rear culling for position extraction, originate from DirectX 11 tutorial code and community discussions [S2, unofficial].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] 3D Texture Only interpolates on Y-Axis, https://gamedev.stackexchange.com/questions/166205, fetched 2026-10-29 (unofficial)
