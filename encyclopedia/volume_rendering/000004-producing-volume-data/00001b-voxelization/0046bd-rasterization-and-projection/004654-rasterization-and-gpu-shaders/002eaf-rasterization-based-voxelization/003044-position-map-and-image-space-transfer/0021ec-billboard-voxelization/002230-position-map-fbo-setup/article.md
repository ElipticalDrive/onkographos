# Position Map FBO Setup

Also called: initPositionFBO

## Overview
Position Map FBO Setup initializes the framebuffer targets required for the first pass of billboard voxelization [S1, unofficial]. It creates a Framebuffer Object (FBO) containing a high-precision color attachment (the position map) and a depth attachment, preparing the GPU to render scene geometry into a 3D voxel grid [S1, unofficial]. It differs from standard rendering setups by using `GL_RGBA32F` to store precise world-space coordinates rather than color values, enabling accurate nearest-voxel determination in subsequent passes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Window dimensions (width, height) [S1, unofficial].
*   **Output:** A configured OpenGL Framebuffer Object (FBO) with two attachments:
    1.  **Position Map:** A 2D texture storing 3D world coordinates [S1, unofficial].
    2.  **Depth Buffer:** A renderbuffer for depth testing [S1, unofficial].

**Data Structures and Layout:**
1.  **Position Map Texture:**
    *   **Type:** 2D Texture (`GL_TEXTURE_2D`) [S1, unofficial].
    *   **Internal Format:** `GL_RGBA32F` (32-bit floating point per channel, 4 channels) [S1, unofficial].
    *   **Dimensions:** Width and height matching the current window/viewport dimensions [S1, unofficial].
    *   **Wrapping:** `GL_CLAMP_TO_EDGE` [S1, unofficial].
    *   **Filtering:** `GL_NEAREST` [S1, unofficial].
2.  **Depth Attachment:**
    *   **Type:** Renderbuffer (`GL_RENDERBUFFER`) [S1, unofficial].
    *   **Format:** `GL_DEPTH_COMPONENT` [S1, unofficial].
    *   **Dimensions:** Width and height matching the current window/viewport dimensions [S1, unofficial].

**Steps:**
1.  Allocate a framebuffer object [G].
2.  Bind the framebuffer to draw and read targets [G].
3.  Allocate a 2D texture for the position map [G].
4.  Bind the texture to the 2D target [G].
5.  Allocate storage for the texture using `GL_RGBA32F` with dimensions matching the viewport [S1, unofficial].
6.  Configure texture parameters: set minification and magnification filters to `GL_NEAREST`, and set wrapping modes to `GL_CLAMP_TO_EDGE` [S1, unofficial].
7.  Allocate a renderbuffer for the depth attachment [G].
8.  Bind the renderbuffer [G].
9.  Allocate storage for the renderbuffer using `GL_DEPTH_COMPONENT` with dimensions matching the viewport [S1, unofficial].
10. Attach the position map texture to `GL_COLOR_ATTACHMENT0` [G].
11. Attach the depth renderbuffer to `GL_DEPTH_ATTACHMENT` [G].
12. Verify framebuffer completeness [G].
13. Unbind the framebuffer [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_position_map_fbo(window_width, window_height):
    # Standard OpenGL operations defined for self-containment:
    # create_fbo() -> allocates a new framebuffer object ID
    # bind_fbo(id) -> binds FBO to GL_DRAW_FRAMEBUFFER and GL_READ_FRAMEBUFFER
    # create_texture_2d() -> allocates a new 2D texture ID
    # bind_texture_2d(id) -> binds texture to GL_TEXTURE_2D target
    # allocate_texture_storage(id, format, width, height) -> calls glTexStorage2D
    # set_texture_parameter(id, target, value) -> calls glTexParameteri
    # create_renderbuffer() -> allocates a new renderbuffer ID
    # bind_renderbuffer(id) -> binds renderbuffer to GL_RENDERBUFFER target
    # allocate_renderbuffer_storage(id, format, width, height) -> calls glRenderbufferStorage
    # attach_texture_to_fbo(fbo_id, attachment, texture_id, level) -> calls glFramebufferTexture2D
    # attach_renderbuffer_to_fbo(fbo_id, attachment, rb_id) -> calls glFramebufferRenderbuffer
    # check_framebuffer_status(fbo_id) -> returns GL_FRAMEBUFFER_COMPLETE or error enum
    # unbind_fbo() -> binds 0 to draw/read targets

    fbo_id = create_fbo()
    bind_fbo(fbo_id)

    pos_map_tex_id = create_texture_2d()
    bind_texture_2d(pos_map_tex_id)
    allocate_texture_storage(pos_map_tex_id, GL_RGBA32F, window_width, window_height)
    set_texture_parameter(pos_map_tex_id, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    set_texture_parameter(pos_map_tex_id, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    set_texture_parameter(pos_map_tex_id, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    set_texture_parameter(pos_map_tex_id, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    attach_texture_to_fbo(fbo_id, GL_COLOR_ATTACHMENT0, pos_map_tex_id, 0)

    depth_rb_id = create_renderbuffer()
    bind_renderbuffer(depth_rb_id)
    allocate_renderbuffer_storage(depth_rb_id, GL_DEPTH_COMPONENT, window_width, window_height)
    attach_renderbuffer_to_fbo(fbo_id, GL_DEPTH_ATTACHMENT, depth_rb_id)

    status = check_framebuffer_status(fbo_id)
    if status != GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError(f"Framebuffer incomplete: {status}")

    unbind_fbo()
    return fbo_id, pos_map_tex_id, depth_rb_id
```

**Parameters:**
*   `window_width`, `window_height`: Integer dimensions of the viewport. Must be positive [G].
*   `GL_RGBA32F`: Requires OpenGL 3.0+ or `ARB_texture_float` extension [G].

**Edge Cases and Pitfalls:**
*   **Framebuffer Incompleteness:** If the GPU does not support `GL_RGBA32F` as a color attachment, `glCheckFramebufferStatus` will fail. Check for `GL_EXT_framebuffer_float` or core support [G].
*   **Depth Precision:** `GL_DEPTH_COMPONENT` may have limited precision. For high-resolution voxelization, ensure the depth range is set appropriately to avoid z-fighting in the position map pass [G].
*   **Viewport Resizing:** If the viewport dimensions change after setup, the FBO attachments must be reallocated or resized to match, otherwise rendering artifacts or crashes may occur [G].

## Subtopics

### [Voxelization Pass](13160-voxelization-pass.md)
Renders scene geometry into a 3D texture to produce a volumetric representation. It differs by writing to a 3D image buffer rather than a 2D color buffer. It builds on Position Map FBO Setup which prepares the framebuffer targets.

### [FBO Texture & Renderbuffer Generation](19015-fbo-texture-renderbuffer-generation.md)
Allocates and attaches 2D textures and depth renderbuffers to framebuffers, handling cleanup and dynamic viewport resizing. Unlike static allocation, this method dynamically adjusts texture and renderbuffer dimensions to match the current viewport.

## Operating characteristics
*   **Time Complexity:** O(1) setup time, proportional to the number of attachments (constant for this method) [G].
*   **Memory Complexity:** O(W * H) for the position map texture and depth buffer, where W and H are viewport dimensions. `GL_RGBA32F` consumes 16 bytes per pixel [G].
*   **Performance:** Setup is fast and occurs once per frame or viewport resize. The choice of `GL_RGBA32F` ensures high precision for world-space coordinates but increases memory bandwidth usage compared to 8-bit formats [G].
*   **Strengths:** High precision for voxel position mapping; standard OpenGL FBO workflow [G].
*   **Limitations:** Requires floating-point texture support; memory intensive for high-resolution viewports [G].
*   **When to use:** When implementing billboard voxelization where accurate world-space position storage is required for the first pass [G].
*   **When not to use:** When memory bandwidth is severely constrained and lower precision is acceptable (though this may affect voxelization accuracy) [G].

## Background
Not given in the sources.

## Sources
[S1] jaafersheriff/Cloud-Renderer, https://github.com/jaafersheriff/Cloud-Renderer, fetched 2026-10-27 (unofficial)
