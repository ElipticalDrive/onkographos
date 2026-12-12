# Screen Quad Rendering
Also called: FBO composition pass, Screen Render Pass, Two-pass rendering pipeline

## Overview
Screen Quad Rendering is a rendering pass that composites intermediate volumetric data (color and position textures) into the final display buffer by rasterizing a full-screen primitive [S1, S2, unofficial]. It operates as the second pass in a two-pass pipeline, where the first pass renders splatted data to off-screen render targets and this pass outputs to the default framebuffer [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Two textures bound to the fragment shader: `colorTexture` (unit 0) and `positionTexture` (unit 3) [S1, unofficial]. Uniforms include `viewportSize` (resolution), `upscale` (divides width/height for first pass texture resolution, default 1) [S1, unofficial], and `crossSection` (cross-section plane position) [S1, unofficial].
*   **Outputs:** A final image written to the default framebuffer (screen) [S1, unofficial].

**Data Structures:**
The intermediate rendering stage uses a Framebuffer Object (FBO) with specific attachments [S1, unofficial]:
*   `GL_COLOR_ATTACHMENT0`: `colorTexture`, format `GL_RGBA`, type `GL_UNSIGNED_BYTE` [S1, unofficial].
*   `GL_COLOR_ATTACHMENT3`: `positionTexture`, format `GL_RGBA32F`, type `GL_FLOAT` [S1, unofficial].
*   Draw buffers are configured as `drawBuffers[] = {GL_COLOR_ATTACHMENT0, GL_NONE, GL_NONE, GL_COLOR_ATTACHMENT3}` [S1, unofficial].

**Steps:**
1.  **Pass Initialization:** Begin a render pass labeled 'Screen Render Pass' with a color attachment from the current context texture, clear value `{r:0.0, g:0.0, b:0.0, a:1.0}`, `loadOp` 'clear', and `storeOp` 'store' [S2, unofficial].
2.  **Framebuffer Binding:** Bind the default framebuffer (target ID 0) [S1, unofficial].
3.  **Uniform Setup:** Set shader uniforms: `colorTexture` at unit 0, `positionTexture` at unit 3, `viewportSize`, and `upscale` [S1, unofficial].
4.  **Parameter Clamping:** Clamp the `crossSection` uniform to the range $[0, 1]$ [S1, unofficial]:
    ```python
    if crossSection < 0:
        crossSection = 0
    if crossSection > 1:
        crossSection = 1
    ```
5.  **Primitive Rasterization:** Render the screen primitive using the configured pipeline [S1, S2, unofficial].
6.  **Pass Completion:** End the screen render pass [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def screen_quad_render_pass(context, pipeline, color_texture, position_texture, viewport_width, viewport_height, upscale=1, cross_section=0.5):
    """
    Renders the final screen quad/triangle by compositing intermediate textures.
    """
    # 1. Begin render pass with clear value
    context.begin_render_pass(
        attachments=[context.current_texture().create_view()],
        clear_value=(0.0, 0.0, 0.0, 1.0),
        load_op='clear',
        store_op='store'
    )
    # 2. Bind default framebuffer
    context.bind_framebuffer(0)
    # 3. Set uniforms
    pipeline.set_uniform("colorTexture", 0)
    pipeline.set_uniform("positionTexture", 3)
    pipeline.set_uniform("viewportSize", (viewport_width, viewport_height))
    pipeline.set_uniform("upscale", upscale)
    # 4. Clamp crossSection to [0, 1]
    if cross_section < 0:
        cross_section = 0
    if cross_section > 1:
        cross_section = 1
    pipeline.set_uniform("crossSection", cross_section)
    # 5. Bind textures
    context.active_texture(0)
    context.bind_texture(color_texture)
    context.active_texture(3)
    context.bind_texture(position_texture)
    # 6. Render screen primitive
    pipeline.render()
    # 7. End pass
    context.end_render_pass()
```

**Edge Cases and Pitfalls:**
*   **Primitive Discrepancy:** Sources specify drawing either a full-screen quad [S2, unofficial] or triangle [S1, unofficial]; the rasterizer handles both, but diagonal pixel duplication may occur with quads .
*   **Resolution Scaling:** The `upscale` parameter divides the viewport width and height to determine the intermediate texture resolution [S1, unofficial]. Mismatched values cause incorrect sampling coordinates [G].

## Subtopics

### [Screen-space blit / Resample copy](2563-screen-space-blit-resample-copy.md)
Performs a screen-space copy with injected debug crosshair logic and forces output alpha to 1.0 to prevent windowing system artifacts.

### [Fullscreen Triangle Rendering](4230-fullscreen-triangle-rendering.md)
Replaces the standard fullscreen quad with a single oversized triangle to avoid redundant pixel shading along the diagonal edge.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the screen pixel count, as the fragment shader executes once per pixel [G].
*   **Memory Complexity:** $O(1)$ additional memory beyond the input textures, as no intermediate buffers are allocated during this pass [G].
*   **Performance:** Highly efficient on modern GPUs due to fixed-function rasterization and parallel fragment processing [G].
*   **Strengths:** Simple implementation, hardware-accelerated, low latency [G].
*   **Limitations:** Limited to post-processing/compositing; cannot perform complex volumetric integration logic that requires ray-marching [G].

## Background
Screen Quad Rendering is a standard component of two-pass GPU rendering pipelines where the first pass renders volumetric data to off-screen buffers and the second pass composites it to the screen [G].

## Sources
[S1] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
[S2] dongeronimo/webgpu_volume_renderer_demo, https://github.com/dongeronimo/webgpu_volume_renderer_demo, fetched 2026-10-29 (unofficial)
