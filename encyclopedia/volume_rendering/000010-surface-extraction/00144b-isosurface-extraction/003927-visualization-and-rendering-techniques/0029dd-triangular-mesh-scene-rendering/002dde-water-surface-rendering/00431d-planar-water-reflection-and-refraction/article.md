# Planar Water Reflection and Refraction

Also called: Dual-buffer water, FT-Minecraft Water, Reflection/Refraction Buffer Water Rendering, Reflection/Refraction blend water, WaterRenderer

## Overview
A technique to render transparent water without Order Independent Transparency (OIT) by rendering the scene twice into separate Framebuffer Objects (FBOs)—one for reflection and one for refraction—and blending them on the water surface using Fresnel equations [S1, S2, unofficial]. It avoids the heavy performance cost of OIT by using two render targets and a single draw call for water, trading off potential artifacts in the refraction buffer if the back buffer is not updated [S1, S2, unofficial]. It handles both planar ocean water and placed water blocks [S2, unofficial].

## How it works
**Inputs:**
- Main camera view and projection matrices [G].
- Water plane position (`sea_level`) [S2, unofficial].
- Water surface geometry (typically a triangle fan or mesh) [G].
- Normal map textures (e.g., dudv maps) for wave perturbation [S2, unofficial].
- Current frame's back buffer (for refraction source) [S1, unofficial].

**Outputs:**
- Final water pixel color blended from reflection, refraction, and water body color [S1, unofficial].

**Data Structures:**
1.  **Reflection FBO:** Color and depth buffers. Resolution is typically $1/4$ of the full screen resolution, maintaining the same aspect ratio [S1, unofficial].
2.  **Refraction FBO:** Color and depth buffers. Resolution scaled by `refractionResolutionScale` (clamped between 0.1 and 1.0) relative to the display [S2, unofficial].
3.  **Dudv Texture:** Normal map for wave distortion, configured with trilinear filtering (`GL_LINEAR_MIPMAP_LINEAR`) and anisotropy up to 8x [S2, unofficial].

**Steps:**

1.  **Initialize Buffers:** Create the reflection and refraction FBOs. Load dudv and normal map textures with appropriate filtering [S2, unofficial].

2.  **Refraction Pass:**
    -   Bind the refraction FBO. Clear color and depth buffers.
    -   Set the refraction clip plane to $(0, -1, 0, \text{sea\_level})$ to cull geometry above the water surface, keeping only underwater fragments [S2, unofficial].
    -   Disable shadows, SSAO, and caustics for this pass to prevent incorrect shadowing on terrain not reached by the sun [S2, unofficial].
    -   Render the scene geometry using the main camera's view and projection matrices [S2, unofficial].
    -   *Alternative:* Copy the current frame's back buffer directly to the refraction buffer to save draw calls, accepting potential latency artifacts [S1, unofficial].

3.  **Reflection Pass:**
    -   Bind the reflection FBO. Clear color and depth buffers.
    -   Compute the reflected camera:
        -   Reflect the eye position across the sea level plane: $Y_{\text{refl}} = Y_{\text{eye}} - 2.0 \cdot (Y_{\text{eye}} - \text{sea\_level})$ [S2, unofficial].
        -   Invert the camera's pitch while keeping the yaw unchanged [S2, unofficial].
        -   Construct the view matrix using `glm::lookAt` with the reflected eye position, reflected front vector, and world up $(0, 1, 0)$ [S2, unofficial].
    -   Set the reflection clip plane to $(0, 1, 0, -\text{sea\_level})$ to cull geometry below the water surface [S2, unofficial].
    -   Render the sky using a fixed view matrix of $-I$ (identity with inverted axes) and the projection matrix, passing the reflected camera position [S2, unofficial].
    -   Render the scene geometry using the reflected view matrix [S1, unofficial].
    -   *Note:* Cull mode may need to be flipped to account for the mirrored view matrix [S1, unofficial].

4.  **Water Surface Rendering:**
    -   Bind the water surface shader.
    -   **Wave Animation:** Advance wave time by $dt$, wrapping the value at $2\pi \cdot 1024$ to maintain float precision while preserving periodicity [S2, unofficial].
    -   **UV Anchoring:** Anchor dudv texture coordinates to the camera position snapped to the texture tiling period (`dudvTiling`) to prevent UV drift at large world coordinates [S2, unofficial].
    -   **Vertex Shader:** Compute world-view-projection matrices for the main camera, reflection camera, and refraction camera. Pass sampling positions for reflection and refraction buffers to the pixel shader [S1, unofficial].
    -   **Pixel Shader:**
        -   Sample the reflection and refraction buffers using projected texture coordinates.
        -   Project coordinates: $\text{ProjectedTexCoords} = \frac{\text{UV}}{W} \cdot 0.5 + 0.5$ [S1, unofficial].
        -   Apply wave perturbation using normal maps [S1, unofficial].
        -   Calculate Fresnel term: $F = \max(0, \min(1, (1 - \text{dot}(\mathbf{v}, \mathbf{n}) \cdot 1.3) \cdot \text{FresnelAdjust}))$ [S1, unofficial].
        -   Blend colors: $\mathbf{C}_{\text{out}} = \text{lerp}(\mathbf{C}_{\text{refr}}, \text{lerp}(\mathbf{C}_{\text{water}}, \mathbf{C}_{\text{refl}}, F), \alpha)$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Standard renderer helpers (defined for self-containment)
def bind_fbo(fbo): pass
def clear_buffers(): pass
def set_clip_plane(index, x, y, z, w): pass
def disable_shadows(): pass
def disable_ssao(): pass
def disable_caustics(): pass
def render_scene(view_matrix, projection_matrix): pass
def render_sky(view_matrix, projection_matrix): pass
def draw_water_geometry(): pass
def sample_texture(sampler, uv): pass
def sample_normal_map(sampler, uv): pass
def look_at(eye, center, up): pass
def reflect_vector(v, n): return v - 2.0 * math.dot(v, n) * n
def lerp(a, b, t): return a + (b - a) * t
def clamp(v, min_val, max_val): return max(min_val, min(max_val, v))

# Parameters from sources
dudv_tiling = 1.0
water_color = (0.0, 0.2, 0.4)
water_alpha = 0.8
fresnel_adjust = 1.0
wave_strength = 0.1
water_move_factor = 0.5
water_move_factor2 = 0.3
sea_level = 65.0
refraction_resolution_scale = 0.5
reflection_fbo = {"color_attachment": None, "depth_attachment": None}
refraction_fbo = {"color_attachment": None, "depth_attachment": None}
dudv_texture = {"sampler": None}
normal_map = {"sampler": None}
reflection_sampler = {"sampler": None}
refraction_sampler = {"sampler": None}

def render_water(camera, dt, time):
    # 1. Refraction Pass
    bind_fbo(refraction_fbo)
    clear_buffers()
    set_clip_plane(0, 0, -1, 0, sea_level)  # Cull above water [S2, unofficial]
    disable_shadows()
    disable_ssao()
    disable_caustics()
    render_scene(camera.view_matrix, camera.projection_matrix)
    # Alternative: Copy backbuffer to refraction_fbo instead of re-rendering [S1, unofficial]

    # 2. Reflection Pass
    bind_fbo(reflection_fbo)
    clear_buffers()
    
    # Calculate reflected camera [S2, unofficial]
    reflected_eye_y = camera.eye_y - 2.0 * (camera.eye_y - sea_level)
    reflected_front = reflect_vector(camera.front, (0, 1, 0))
    reflected_view_matrix = look_at((camera.eye_x, reflected_eye_y, camera.eye_z), 
                                    reflected_front, (0, 1, 0))
    # Invert pitch logic handled in look_at or matrix construction [S2, unofficial]
    
    set_clip_plane(0, 0, 1, 0, -sea_level)  # Cull below water [S2, unofficial]
    render_sky(reflected_view_matrix, camera.projection_matrix)
    render_scene(reflected_view_matrix, camera.projection_matrix)
    # Note: Cull mode may need to be flipped to account for the mirrored view matrix [S1, unofficial]

    # 3. Water Surface Draw
    bind_water_shader()
    
    # Update wave parameters [S2, unofficial]
    time_wrapped = time % (2 * math.pi * 1024)
    wave_offset = (time_wrapped * water_move_factor, time_wrapped * water_move_factor2)
    
    # Anchor UVs to camera to prevent drift [S2, unofficial]
    anchor_period = dudv_tiling
    camera_anchor_x = math.floor(camera.eye_x / anchor_period) * anchor_period
    camera_anchor_z = math.floor(camera.eye_z / anchor_period) * anchor_period
    camera_anchor = (camera_anchor_x, camera_anchor_z)
    
    set_uniform("uTime", time_wrapped)
    set_uniform("uWaveOffset", wave_offset)
    set_uniform("uCameraAnchor", camera_anchor)
    set_uniform("uReflectionTex", reflection_fbo.color_attachment)
    set_uniform("uRefractionTex", refraction_fbo.color_attachment)
    set_uniform("uDudvTex", dudv_texture.sampler)
    set_uniform("uNormalMap", normal_map.sampler)
    
    draw_water_geometry()

def water_pixel_shader(reflection_uv, refraction_uv, dudv_uv, eye_vector, normal_vector):
    # Project coordinates [S1, unofficial]
    refl_proj = (reflection_uv.x / reflection_uv.w) * 0.5 + 0.5, (reflection_uv.y / reflection_uv.w) * 0.5 + 0.5
    refr_proj = (refraction_uv.x / refraction_uv.w) * 0.5 + 0.5, (refraction_uv.y / refraction_uv.w) * 0.5 + 0.5
    
    # Perturb with waves [S1, unofficial]
    normal_data = sample_normal_map(normal_map.sampler, dudv_uv)
    perturbation = (wave_strength * normal_data.r, wave_strength * normal_data.g)
    refl_perturbed = (refl_proj[0] + perturbation[0], refl_proj[1] + perturbation[1])
    refr_perturbed = (refr_proj[0] + perturbation[0], refr_proj[1] + perturbation[1])
    
    # Sample buffers
    c_refl = sample_texture(reflection_sampler.sampler, refl_perturbed)
    c_refr = sample_texture(refraction_sampler.sampler, refr_perturbed)
    
    # Fresnel [S1, unofficial]
    fresnel_term = math.dot(eye_vector, normal_vector)
    fresnel_term = 1.0 - fresnel_term * 1.3
    fresnel_term = clamp(fresnel_term * fresnel_adjust, 0.0, 1.0)
    
    # Blend [S1, unofficial]
    c_combined = lerp(water_color, c_refl, fresnel_term)
    c_out = lerp(c_refr, c_combined, water_alpha)
    
    return c_out
```

## Subtopics

### Water Bucket Separation
Separates water faces into two rendering buckets based on Y-coordinate relative to sea level to optimize reflection/refraction passes [S2, unofficial]. If a face's Y equals `seaLevel` (default 65), it is routed to the ocean bucket for planar reflection/refraction FBOs [S2, unofficial]. All other water faces (side faces, placed/spread water, deeper top faces) are routed to a placed bucket using a sky-reflection shader independent of global planes [S2, unofficial]. Planar reflection/refraction passes only apply to ocean water; placed water does not require them [S2, unofficial].

### Water Shader (Refractive/Reflective)
Shader implementing refractive and reflective water effects using distortion maps and Fresnel calculations [S3, unofficial]. Uses compilation keywords `WATER_REFLECTIVE`, `WATER_REFRACTIVE`, `WATER_SIMPLE` to enable specific passes [S3, unofficial]. Uses `_WaveScale4` and `_WaveOffset` uniforms for wave animation [S3, unofficial]. Parameters include `_WaveScale` (0.02-0.15, default 0.063), `_ReflDistort` (0-1.5, default 0.44), `_RefrDistort` (0-1.5, default 0.40), and `WaveSpeed` vector (19,9,-16,-7) [S3, unofficial].

## Operating characteristics
-   **Time Complexity:** $O(N)$ where $N$ is the number of pixels, but with a constant factor of 3 (refraction pass, reflection pass, water draw call) plus the cost of the scene geometry rendering twice (or once if backbuffer copy is used) [G].
-   **Memory Complexity:** Requires two additional FBOs (reflection and refraction) [G]. Reflection FBO is typically $1/4$ screen resolution [S1, unofficial]. Refraction FBO resolution is scaled by `refractionResolutionScale` [S2, unofficial].
-   **Performance:** Avoids OIT overhead, making it suitable for real-time rendering in voxel games [S1, S2, unofficial]. Binding Cascade Shadow Map (CSM) depth textures immediately after writing causes driver sync stalls; avoided by skipping CSM uploads in water passes [S2, unofficial].
-   **Limitations:** Refraction buffer may show artifacts if the back buffer copy is used and the scene changes rapidly [S1, unofficial]. Floating-point precision loss at large world coordinates causes UV drift in dudv textures, mitigated by anchoring to camera position [S2, unofficial]. Reflection buffer resolution must match back buffer aspect ratio [S1, unofficial].

## Background
Originated in voxel game development (e.g., Minecraft-style games) to provide realistic water effects without the performance penalty of Order Independent Transparency (OIT) [S1, S2, unofficial]. Implemented in projects like `ft_minecraft` (42 school project) and discussed in community forums for OpenGL/voxel rendering [S1, S2, unofficial]. Variants exist in general procedural terrain rendering engines [S3, unofficial].

## Sources
[S1] Storing rendering data for voxel game 1 VAO and VBO or 1 for every chunk, https://gamedev.stackexchange.com/questions/135793/storing-rendering-data-for-voxel-game-1-vao-and-vbo-or-1-for-every-chunk, fetched 2026-10-26 (unofficial)
[S2] ldominiq/ft_minecraft, https://github.com/ldominiq/ft_minecraft, fetched 2026-10-27 (unofficial)
[S3] theSoenke/ProceduralTerrain, https://github.com/theSoenke/ProceduralTerrain, fetched 2026-10-27 (unofficial)
