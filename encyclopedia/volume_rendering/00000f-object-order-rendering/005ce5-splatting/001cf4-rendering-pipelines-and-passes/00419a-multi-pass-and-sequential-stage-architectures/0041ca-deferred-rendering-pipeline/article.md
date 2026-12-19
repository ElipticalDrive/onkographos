# Deferred Rendering Pipeline

Also called: 8-Pass Deferred Rendering Pipeline, G-Buffer Rendering, Lightmap Rendering

## Overview
The Deferred Rendering Pipeline is a multi-pass architecture that separates geometry shading from lighting calculations to optimize rendering performance [S1, S2, unofficial]. It first renders scene geometry into a set of texture buffers (G-buffers) containing depth, position, normals, and material properties, and subsequently computes lighting and effects in separate passes using these buffers [S1, S2, unofficial].

## How it works
The method executes a sequence of eight distinct rendering passes, utilizing multiple Framebuffer Objects (FBOs) and texture attachments to store intermediate state [S1, S2, unofficial].

### Inputs and Outputs
*   **Inputs:** Scene geometry (defined by `IRenderable` items or octree structures), camera matrices (`viewMat`, `projMat`, `viewMatInv`, `projMatInv`), light positions, material definitions, and configuration flags (`_useMaterials`, `_filterNormals`, `_doShadows`, `_doSSAO`) [S1, S2, unofficial].
*   **Outputs:** A final composited image rendered to the default framebuffer [S1, S2, unofficial].

### Data Structures and Layout
The pipeline relies on a specific set of Framebuffer Objects (FBOs) and attached textures [S1, S2, unofficial]. The exact layout varies slightly between implementations but generally follows this structure:

**Framebuffer Objects (FBOs):**
*   `_glFBO[0]` through `_glFBO[6]` are used sequentially [S1, unofficial].
*   In the MonoGame implementation, four primary render targets are defined [S2, unofficial]:
    *   `_depthTarget`: Format `Single` (Depth24).
    *   `_normalTarget`: Format `Color`, Depth24.
    *   `_lightTarget`: Format `Color`, Depth24.
    *   `_outputTarget`: Format `Color`, Depth24.

**Textures (SSVDAG Implementation):**
The following textures are bound to texture units `TEX_NUM_*` during `resetState()` [S1, unofficial]:
*   `_glTexDepth`: Stores depth information.
*   `_glTexHitPos`: Stores hit positions.
*   `_glTexHitNorm`: Stores surface normals.
*   `_glTexHitMaterial`: Stores material properties.
*   `_glTexHitNormFiltered`: Stores filtered normals.
*   `_glTexShadows`: Stores shadow map data.
*   `_glTexAO`: Stores Screen-Space Ambient Occlusion (SSAO) data.
*   `_glTexAOBlurred`: Stores blurred AO data.
*   `_glTexAONoise`: Stores noise for AO.
*   `_glTexTBOMaterials`: Stores TBO material data.

### Numbered Steps
The pipeline executes the following passes in order [S1, S2, unofficial]:

1.  **Depth Pass:** Bind `_glFBO[0]` (or `_depthTarget`), clear the buffer, set the renderer mode to `DEPTH`, and draw the geometry [S1, S2, unofficial].
2.  **Position/Normal Pass:** Bind `_glFBO[1]` (or `_normalTarget`), clear the buffer, activate the `_programPosNorm` (or `DepthNormal`) shader, set uniforms (`viewMatInv`, `projMatInv`, `useDif`), and draw a full-screen quad or geometry [S1, S2, unofficial].
3.  **Material Pass (Conditional):** If `_useMaterials` is true, bind `_glFBO[2]`, clear the buffer, activate `_programMaterial`, set uniforms, and draw a full-screen quad [S1, unofficial].
4.  **Normal Filtering Pass (Conditional):** If `_filterNormals` is true, bind `_glFBO[3]`, clear the buffer, activate `_programNormFilter`, set smoothing parameters (`sigma`, `bsigma`), and draw a full-screen quad [S1, unofficial].
5.  **Shadow Pass (Conditional):** If `_doShadows` is true, bind `_glFBO[4]`, clear the buffer, set `lightPos`, set the renderer mode to `SHADOW`, and draw the geometry [S1, unofficial]. If shadows are disabled, clear `_glFBO[4]` to white (1.0) to represent a fully lit state [S1, unofficial].
6.  **SSAO Pass (Conditional):** If `_doSSAO` is true, bind `_glFBO[5]`, clear the buffer, activate `_programSSAO`, set uniforms (`projMat`, `viewMat`, `camPos`, `radius`), and draw a full-screen quad [S1, unofficial].
7.  **AO Blur Pass:** Bind `_glFBO[6]`, clear the buffer, activate `_programBlur`, and draw a full-screen quad to blur the AO data [S1, unofficial].
8.  **Final Shading Pass:** Bind the default framebuffer, clear the buffer, activate `_programShading`, set uniforms (`isYUp`, `camPos`, `projMatInv`, `viewMatInv`, `lightPos`, `renderMode`, `useMaterials`), and draw a full-screen quad to composite the final image [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def execute_deferred_pipeline(scene, camera, lights, config):
    # Standard graphics API operations defined per [G]
    def create_fbo(width, height, format): pass
    def bind_fbo(fbo_id): pass
    def clear(color): pass
    def set_renderer_mode(mode): pass
    def draw_geometry(): pass
    def use_shader(name): pass
    def set_uniform(name, value): pass
    def draw_fullscreen_quad(): pass
    def bind_default_framebuffer(): pass
    
    # Pass 1: Depth
    bind_fbo(0)
    clear(color=1.0)
    set_renderer_mode("DEPTH")
    draw_geometry()
    
    # Pass 2: Position and Normal
    bind_fbo(1)
    clear(color=1.0)
    use_shader("_programPosNorm")
    set_uniform("viewMatInv", camera.inv_view_matrix)
    set_uniform("projMatInv", camera.inv_proj_matrix)
    set_uniform("useDif", True)
    draw_fullscreen_quad()
    
    # Pass 3: Material (Conditional)
    if config.use_materials:
        bind_fbo(2)
        clear(color=1.0)
        use_shader("_programMaterial")
        set_uniforms_from_materials(scene.materials)
        draw_fullscreen_quad()
        
    # Pass 4: Normal Filtering (Conditional)
    if config.filter_normals:
        bind_fbo(3)
        clear(color=1.0)
        use_shader("_programNormFilter")
        set_uniform("sigma", config.sigma)
        set_uniform("bsigma", config.bsigma)
        draw_fullscreen_quad()
        
    # Pass 5: Shadows (Conditional)
    if config.do_shadows:
        bind_fbo(4)
        clear(color=1.0)
        set_uniform("lightPos", lights.position)
        set_renderer_mode("SHADOW")
        draw_geometry()
    else:
        bind_fbo(4)
        clear(color=1.0)  # White (1.0) acts as fully lit state [S1, unofficial]
        
    # Pass 6: SSAO (Conditional)
    if config.do_ssao:
        bind_fbo(5)
        clear(color=1.0)
        use_shader("_programSSAO")
        set_uniform("projMat", camera.proj_matrix)
        set_uniform("viewMat", camera.view_matrix)
        set_uniform("camPos", camera.position)
        set_uniform("radius", config.ssao_radius)
        draw_fullscreen_quad()
        
    # Pass 7: AO Blur
    bind_fbo(6)
    clear(color=1.0)
    use_shader("_programBlur")
    draw_fullscreen_quad()
    
    # Pass 8: Final Shading
    bind_default_framebuffer()
    clear(color=1.0)
    use_shader("_programShading")
    set_uniform("isYUp", True)
    set_uniform("camPos", camera.position)
    set_uniform("projMatInv", camera.inv_proj_matrix)
    set_uniform("viewMatInv", camera.inv_view_matrix)
    set_uniform("lightPos", lights.position)
    set_uniform("renderMode", config.render_mode)
    set_uniform("useMaterials", config.use_materials)
    draw_fullscreen_quad()
```

### Parameters
*   `voidColour`: The clear color for the depth/normal pass. Typically set to `Color.LightBlue` or `WHITE` [S2, unofficial].
*   `TEMP_Ambient`: A constant ambient light value used in shading calculations, typically `0.4f` [S2, unofficial].
*   `sigma`, `bsigma`: Smoothing parameters for the normal filter pass [S1, unofficial].
*   `radius`: Radius parameter for the SSAO pass [S1, unofficial].

### Edge Cases and Pitfalls
*   **Shadow Pass Clear Value:** If shadows are disabled, the shadow buffer must be cleared to white (1.0) to ensure the final shading pass interprets the scene as fully lit [S1, unofficial].
*   **SSAO Implementation Switch:** The original octree-based AO path is often disabled (`#if 0`) in favor of the screen-space quad pass [S1, unofficial].
*   **Precision:** Depth buffers typically use `Depth24` format. Precision issues may arise in scenes with extreme depth ranges, though specific mitigation strategies are not detailed in the sources [S1, S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Decouples lighting from geometry, allowing for complex lighting effects (SSAO, shadows) without per-light geometry traversal [S1, S2, unofficial].
*   **Limitations:** High memory bandwidth usage due to multiple render targets. Transparency handling is complex and not explicitly detailed in the sources [S1, S2, unofficial].
*   **When to use:** Suitable for real-time applications with complex lighting and static or semi-static geometry [S1, S2, unofficial].
*   **When not to use:** Not suitable for highly transparent scenes or hardware with limited render target support [S1, S2, unofficial].

## Background
The Deferred Rendering Pipeline is a multi-pass deferred rendering sequence that computes depth, position/normal, materials, filtered normals, shadows, SSAO, blurred AO, and final shading in separate framebuffer objects [S1, unofficial]. It separates geometry shading from lighting calculation by first rendering depth and normals to textures, then calculating lighting into a lightmap texture, and finally compositing the result [S2, unofficial]. These implementations adapt deferred shading principles to the unique constraints of voxel rendering, using octrees for geometry traversal and specific shaders for depth and normal generation [S1, S2, unofficial].

## Sources
[S1] ssvdag, https://github.com/ajaspe/ssvdag, fetched 2026-10-24 (unofficial)
[S2] MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
