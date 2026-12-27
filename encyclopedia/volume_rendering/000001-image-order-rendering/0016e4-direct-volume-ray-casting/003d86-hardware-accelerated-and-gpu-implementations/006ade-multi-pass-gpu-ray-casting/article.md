# Multi-pass GPU Ray-casting

Also called: Ray Casting Volume Rendering Pipeline, RayCasting101

## Overview
Multi-pass GPU ray-casting decomposes the volume rendering pipeline into distinct rendering passes to decouple ray intersection calculation from the final compositing step [S2, unofficial], building on [Hardware-Accelerated and GPU Implementations](9525-hardware-accelerated-and-gpu-implementation.md). Unlike single-pass approaches that compute all ray parameters within a single fragment shader invocation, this method uses intermediate textures to store geometric ray data (entry and exit positions) before performing the final ray-marching compositing [S2, unofficial].

## How it works
The method executes a sequence of three rendering passes [S2, unofficial]. It assumes a standard hardware-accelerated sampling setup where volume data resides in 3D texture memory [G].

**Inputs and Outputs:**
*   **Inputs:** Volume texture (3D), World-View-Projection matrix ($WVP$), Scale factor, Step size vector, Volume dimensions ($W, H, D$), and maximum iteration count [S2, unofficial].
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
    *   Bind `RearTextureView` as the render target view [S2, unofficial].
    *   Set rasterizer state to front culling (culls front-facing triangles to render the back face of the bounding box) [S2, unofficial].
    *   Set shader constants: $WVP$, Scale Factor [S2, unofficial].
    *   Execute technique `RayCasting101FX_RenderPosition` [S2, unofficial].
    *   Flush the context [S2, unofficial].
3.  **Render Front Positions (Entry Points):**
    *   Set blend state to disable blending [S2, unofficial].
    *   Bind `FrontTextureView` as the render target view [S2, unofficial].
    *   Set rasterizer state to back culling (culls back-facing triangles to render the front face of the bounding box) [S2, unofficial].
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
def multi_pass_gpu_ray_casting(world_matrix, view_matrix, proj_matrix, scale_factor, step_size, max_iterations, volume_dims, rear_texture, front_texture, volume_texture, output_target):
    # 1. Compute World-View-Projection matrix
    wvp = world_matrix @ view_matrix @ proj_matrix

    # 2. Render rear positions (exit points)
    bind_render_target(rear_texture)
    set_blend_state(enabled=False)
    set_rasterizer_cull_mode(mode='FRONT')
    set_shader_constants(wvp=wvp, scale_factor=scale_factor)
    render_bounding_box()
    flush_pipeline()

    # 3. Render front positions (entry points)
    bind_render_target(front_texture)
    set_blend_state(enabled=False)
    set_rasterizer_cull_mode(mode='BACK')
    set_shader_constants(wvp=wvp, scale_factor=scale_factor)
    render_bounding_box()
    flush_pipeline()

    # 4. Final ray casting and compositing
    bind_render_target(output_target)
    set_viewport(x=0, y=0, width=volume_dims.w, height=volume_dims.h, z_min=0.0, z_max=1.0)
    clear_render_target(output_target, color=(1.0, 0.0, 0.0, 0.0))
    bind_shader_resources(wvp=wvp, scale_factor=scale_factor, front=front_texture, rear=rear_texture, volume=volume_texture, step_size=step_size, iterations=max_iterations, width=volume_dims.w, height=volume_dims.h, depth=volume_dims.d)
    render_fullscreen_quad()

def render_fullscreen_quad():
    # For each pixel (u, v) in the output target
    for y in range(viewport.height):
        for x in range(viewport.width):
            # Read entry and exit positions from intermediate textures
            p_start = front_texture.sample(x, y)
            p_end = rear_texture.sample(x, y)

            # Handle degenerate rays (e.g., camera outside volume)
            if p_start is None or p_end is None or length(p_end - p_start) <= 0.0:
                output_target.write(x, y, clear_color)
                continue

            # Compute ray direction and step vector
            ray_dir = p_end - p_start
            step_vec = step_size if length(step_size) > 0.0 else ray_dir / iterations

            # Initialize compositing accumulators
            c_acc = (0.0, 0.0, 0.0)
            alpha_acc = 0.0

            # Ray marching loop
            for i in range(iterations):
                pos = p_start + i * step_vec
                # Convert to volume coordinates and sample
                vol_pos = pos * scale_factor
                val = volume_texture.sample_trilinear(vol_pos)
                c, a = transfer_function(val)

                # Front-to-back compositing
                c_acc = c_acc + (1.0 - alpha_acc) * c * a
                alpha_acc = alpha_acc + (1.0 - alpha_acc) * a

                # Early ray termination
                if alpha_acc >= 1.0:
                    break

            output_target.write(x, y, c_acc)
```

**Edge Cases and Pitfalls:**
*   **Precision:** The accuracy of entry/exit points depends on the rasterization precision of the bounding box geometry [G].
*   **Empty Volumes:** If the volume is empty or the camera is outside the volume, the front/rear passes may produce no output, requiring a clear or default color in the final pass [S2, unofficial].
*   **Zero-Length Rays:** Rays with $p_{start} = p_{end}$ must be detected to avoid division-by-zero or infinite loops during step calculation [G].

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
