# Deferred Rendering Pipeline

Also called: 8-Pass Deferred Rendering Pipeline, G-Buffer Rendering, Lightmap Rendering

## Overview
The Deferred Rendering Pipeline is a multi-pass architecture that separates geometry shading from lighting calculations [S1, unofficial][S2, unofficial]. It first renders scene attributes (depth, position, normals, materials) into intermediate textures, then applies lighting and post-processing effects in screen-space passes [S1, unofficial][S2, unofficial]. It is distinguished from the [Volume Rendering Pipeline](1318-volume-rendering-pipeline.md) by its reliance on rasterized geometry buffers rather than ray-marched volume data, and from the [Fragment List-Based Rendering Pipeline](3488-fragment-list-based-rendering-pipeline.md) by its use of fixed-framebuffer objects for intermediate storage rather than dynamic fragment lists [S1, unofficial][S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- Camera parameters: View Matrix, Projection Matrix, Inverse View Matrix, Inverse Projection Matrix, Camera Position [S1, unofficial][S2, unofficial].
- Light parameters: Light Position [S1, unofficial][S2, unofficial].
- Configuration flags: `_useMaterials`, `_filterNormals`, `_doShadows`, `_doSSAO` [S1, unofficial].

**Outputs:**
- Final composited image rendered to the default framebuffer [S1, unofficial][S2, unofficial].

### Data Structures
The pipeline uses Framebuffer Objects (FBOs) and associated textures [S1, unofficial].
**FBO and Texture Layout (from [S1, unofficial]):**
- `_glFBO[0]`: Bound to `_glTexDepth`.
- `_glFBO[1]`: Bound to `_glTexHitPos`, `_glTexHitNorm`, `_glTexHitMaterial`.
- `_glFBO[2]`: Bound to `_glTexHitMaterial`.
- `_glFBO[3]`: Bound to `_glTexHitNormFiltered`.
- `_glFBO[4]`: Bound to `_glTexShadows`.
- `_glFBO[5]`: Bound to `_glTexAO`.
- `_glFBO[6]`: Bound to `_glTexAOBlurred`, `_glTexAONoise`.
- Default Framebuffer: Final output.

**Render Targets (from [S2, unofficial]):**
1. `_depthTarget`: Format `Single`, Depth `Depth24`.
2. `_normalTarget`: Format `Color`, Depth `Depth24`.
3. `_lightTarget`: Format `Color`, Depth `Depth24`.
4. `_outputTarget`: Format `Color`, Depth `Depth24`.

### Numbered Steps
The pipeline executes in a strict sequence of 8 passes [S1, unofficial].
1. **Depth Pass:** Bind `_glFBO[0]` [S1, unofficial]. Clear buffer. Set renderer mode to `DEPTH`. Draw geometry. Populates `_glTexDepth` [S1, unofficial].
2. **Position/Normal Pass:** Bind `_glFBO[1]` [S1, unofficial]. Clear buffer. Use shader `_programPosNorm`. Set uniforms `viewMatInv`, `projMatInv`, `useDif` [S1, unofficial]. Draw fullscreen quad to reconstruct world position and normal from depth [S1, unofficial].
3. **Material Pass (Optional):** If `_useMaterials` is true, bind `_glFBO[2]` [S1, unofficial]. Clear buffer. Use shader `_programMaterial`. Set uniforms. Draw fullscreen quad to store material properties in `_glTexHitMaterial` [S1, unofficial].
4. **Normal Filtering Pass (Optional):** If `_filterNormals` is true, bind `_glFBO[3]` [S1, unofficial]. Clear buffer. Use shader `_programNormFilter`. Set uniforms `sigma`, `bsigma`. Draw fullscreen quad to smooth normals in `_glTexHitNormFiltered` [S1, unofficial].
5. **Shadow Pass:** If `_doShadows` is true, bind `_glFBO[4]` [S1, unofficial]. Clear buffer. Set `lightPos`. Set renderer mode to `SHADOW`. Draw geometry to generate shadow map in `_glTexShadows` [S1, unofficial]. If shadows are disabled, clear `_glFBO[4]` to white (1.0) [S1, unofficial].
6. **SSAO Pass:** If `_doSSAO` is true, bind `_glFBO[5]` [S1, unofficial]. Clear buffer. Use shader `_programSSAO`. Set uniforms `projMat`, `viewMat`, `camPos`, `radius` [S1, unofficial]. Draw fullscreen quad to compute ambient occlusion in `_glTexAO` [S1, unofficial].
7. **AO Blur Pass:** Bind `_glFBO[6]`. Clear buffer. Use shader `_programBlur`. Draw fullscreen quad to blur the AO texture in `_glTexAOBlurred` [S1, unofficial].
8. **Final Shading Pass:** Bind default framebuffer [S1, unofficial]. Clear buffer. Use shader `_programShading`. Set uniforms `isYUp`, `camPos`, `projMatInv`, `viewMatInv`, `lightPos`, `renderMode`, `useMaterials` [S1, unofficial]. Draw fullscreen quad. Samples G-Buffer textures and computes final pixel color [S1, unofficial].

### Formulas
Not given in the sources. [S1, S2, unofficial]

### Parameters
- `TEMP_Ambient`: Constant ambient light value, set to `0.4f` [S2, unofficial].
- `voidColour`: Clear color for the depth/normal pass, set to `Color.LightBlue` [S2, unofficial].
- `sigma`, `bsigma`: Gaussian filter parameters for normal filtering [S1, unofficial].
- `radius`: SSAO sampling radius [S1, unofficial].

### Edge Cases and Pitfalls
- **Shadow Pass Clear Value:** When shadows are disabled, the shadow buffer is cleared to white (1.0), acting as a default fully lit state [S1, unofficial].
- **SSAO Implementation:** The original octree-based AO path is disabled (`#if 0`), and the screen-space quad pass is used instead [S1, unofficial].
- **Depth Precision:** The use of `Depth24` formats may introduce z-fighting in scenes with large depth ranges [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard graphics API equivalents:
# bind_framebuffer(fbo): glBindFramebuffer(GL_FRAMEBUFFER, fbo)
# clear_buffer(fbo, color): glClearBufferfv(GL_COLOR, 0, color) or glClear(GL_COLOR_BUFFER_BIT)
# set_renderer_mode(mode): Set rasterization/shader state for mode
# draw_geometry(geom): glDrawArrays/glDrawElements for geom
# draw_fullscreen_quad(): glDrawArrays(GL_TRIANGLES, 0, 6) for a full-screen triangle strip
# bind_shader(prog): glUseProgram(prog)
# set_uniform(name, val): glUniform*()
# unbind_framebuffer(): glBindFramebuffer(GL_FRAMEBUFFER, 0)

def execute_deferred_pipeline(geometry, camera, lights, config):
    """
    Executes the 8-pass deferred rendering pipeline.
    """
    # Pass 1: Depth
    bind_framebuffer(_glFBO[0])
    clear_buffer(_glFBO[0])
    set_renderer_mode("DEPTH")
    draw_geometry(geometry)
    unbind_framebuffer()

    # Pass 2: Position/Normal
    bind_framebuffer(_glFBO[1])
    clear_buffer(_glFBO[1])
    bind_shader(_programPosNorm)
    set_uniform("viewMatInv", camera.inverse_view_matrix)
    set_uniform("projMatInv", camera.inverse_projection_matrix)
    set_uniform("useDif", True)
    draw_fullscreen_quad()
    unbind_framebuffer()

    # Pass 3: Material (Optional)
    if config.use_materials:
        bind_framebuffer(_glFBO[2])
        clear_buffer(_glFBO[2])
        bind_shader(_programMaterial)
        set_uniform("materialUniform", materialData)
        draw_fullscreen_quad()
        unbind_framebuffer()

    # Pass 4: Normal Filtering (Optional)
    if config.filter_normals:
        bind_framebuffer(_glFBO[3])
        clear_buffer(_glFBO[3])
        bind_shader(_programNormFilter)
        set_uniform("sigma", 1.0)
        set_uniform("bsigma", 0.5)
        draw_fullscreen_quad()
        unbind_framebuffer()

    # Pass 5: Shadow
    if config.do_shadows:
        bind_framebuffer(_glFBO[4])
        clear_buffer(_glFBO[4])
        set_uniform("lightPos", lights[0].position)
        set_renderer_mode("SHADOW")
        draw_geometry(geometry)
    else:
        bind_framebuffer(_glFBO[4])
        clear_buffer(_glFBO[4], color=1.0)
    unbind_framebuffer()

    # Pass 6: SSAO
    if config.do_ssao:
        bind_framebuffer(_glFBO[5])
        clear_buffer(_glFBO[5])
        bind_shader(_programSSAO)
        set_uniform("projMat", camera.projection_matrix)
        set_uniform("viewMat", camera.view_matrix)
        set_uniform("camPos", camera.position)
        set_uniform("radius", 1.0)
        draw_fullscreen_quad()
        unbind_framebuffer()

    # Pass 7: AO Blur
    bind_framebuffer(_glFBO[6])
    clear_buffer(_glFBO[6])
    bind_shader(_programBlur)
    draw_fullscreen_quad()
    unbind_framebuffer()

    # Pass 8: Final Shading
    bind_framebuffer(None) # Default framebuffer
    clear_buffer(None)
    bind_shader(_programShading)
    set_uniform("isYUp", True)
    set_uniform("camPos", camera.position)
    set_uniform("projMatInv", camera.inverse_projection_matrix)
    set_uniform("viewMatInv", camera.inverse_view_matrix)
    set_uniform("lightPos", lights[0].position)
    set_uniform("renderMode", "DEFERRED")
    set_uniform("useMaterials", config.use_materials)
    draw_fullscreen_quad()
    unbind_framebuffer()
```

## Operating characteristics
- Time and memory complexity: Not given in the sources. [S1, S2, unofficial]
- Measured performance: Not given in the sources. [S1, S2, unofficial]
- Strengths and limitations: Not given in the sources. [S1, S2, unofficial]
- When to use: Not given in the sources. [S1, S2, unofficial]

## Background
Not given in the sources. [S1, S2, unofficial]

## Sources
[S1] ajaspe/ssvdag, https://github.com/ajaspe/ssvdag, fetched 2026-10-24 (unofficial)
[S2] TerryLyons16/MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
