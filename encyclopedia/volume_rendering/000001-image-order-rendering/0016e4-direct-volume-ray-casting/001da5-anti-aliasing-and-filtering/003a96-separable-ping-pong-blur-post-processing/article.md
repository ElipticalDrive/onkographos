# Separable Ping-Pong Blur Post-Processing

Also called: Horizontal-vertical blur, Ping-Pong Blur, Ping-Pong Gaussian Blur, PostProcessBlurShader, Separable Bloom Blur, Two-pass blur

## Overview
Separable Ping-Pong Blur Post-Processing is a screen-space post-processing technique that applies a 2D blur to a render target by decomposing the kernel into two 1D passes (horizontal and vertical) using two alternating framebuffers [S1, S2, unofficial]. It solves the problem of efficient spatial filtering for effects like bloom or ambient occlusion smoothing in direct volume ray casting, avoiding the $O(N^2)$ cost of a full 2D convolution [S1, unofficial]. It is distinguished from its siblings by its strict alternation between two fixed framebuffers for read/write operations, whereas [PseudoSeparable Cross Bilateral Filter](8374-pseudoseparable-cross-bilateral-filter.md) uses a single pass with complex weight calculations, and [Screen-Space Image Filtering](9037-screen-space-image-filtering.md) may employ multi-resolution or adaptive strategies [G].

## How it works
**Inputs and Outputs:**
- Input: A source texture (e.g., bright pass, ambient occlusion buffer) with dimensions $W \times H$.
- Output: A blurred texture of the same dimensions.
- Parameters: `passes` (integer, number of additional blur iterations after the initial pass), `bloomOffset` (float, controls kernel width), `fullTextureSize` (int, typically 512, used for normalization) [S1, S2, unofficial].

**Data Structures:**
- `pingpongFBO[2]`: An array of two Framebuffer Object (FBO) IDs [S1, unofficial].
- `pingpongTextures[2]`: An array of two 2D texture IDs attached to the FBOs [S1, unofficial].
- Texture Format: `GL_RGB` with `GL_UNSIGNED_SHORT_5_6_5` internal format, `GL_LINEAR` filtering, and `GL_CLAMP_TO_EDGE` wrapping [S2, unofficial].

**Formulas:**
1. Base texel offset:
   $$ m\_fTexelOffset = \frac{1.0}{fullTextureSize} $$
2. Intra-texel offset adjustment (using altered kernel weights $w1, w2$):
   $$ intraTexelOffset = \frac{w2}{w1 + w2} \times m\_fTexelOffset $$
3. Final shader offset:
   $$ m\_fTexelOffset_{final} = m\_fTexelOffset + intraTexelOffset $$
   Where $w1 = 0.0555555$ and $w2 = 0.2777777$ [S2, unofficial].

**Steps:**
1. **Initialization**:
   - Allocate two textures `_fbTexture[0]` and `_fbTexture[1]` of size $512 \times 512$ (or target resolution) with the format specified above [S2, unofficial].
   - Create two FBOs: `_framebuffer[0]` attaches `_fbTexture[0]` and a `GL_DEPTH_COMPONENT16` renderbuffer; `_framebuffer[1]` attaches only `_fbTexture[1]` [S2, unofficial].
   - Render the scene into `_framebuffer[0]` [S2, unofficial].
2. **First Pass (Horizontal)**:
   - Bind `_framebuffer[1]` as the draw target [S2, unofficial].
   - Set shader uniform `_SHADER_UNIFORM_TEXEL_OFFSET_X` to $m\_fTexelOffset$ and `_SHADER_UNIFORM_TEXEL_OFFSET_Y` to $0.0$ [S2, unofficial].
   - Bind the source texture (from `_framebuffer[0]`) to the shader's texture sampler [S2, unofficial].
   - Draw a fullscreen quad (6 triangles) [S1, S2, unofficial].
3. **Second Pass (Vertical)**:
   - Bind the final target color buffer (or `_framebuffer[0]` if ping-ponging further) [S2, unofficial].
   - Set shader uniform `_SHADER_UNIFORM_TEXEL_OFFSET_X` to $0.0$ and `_SHADER_UNIFORM_TEXEL_OFFSET_Y` to $m\_fTexelOffset$ [S2, unofficial].
   - Bind the texture resulting from the horizontal pass (from `_framebuffer[1]`) to the shader [S2, unofficial].
   - Draw a fullscreen quad [S2, unofficial].
4. **Additional Iterations (if `passes > 1`)**:
   - Loop $i$ from $0$ to $passes - 2$:
     - Set shader uniform `u_TexOffsetCoeff` to `bloomOffset` [S1, unofficial].
     - Bind `pingpongFBO[0]`, set `u_Horizontal = 0`, bind `pingpongTextures[1]` as input, draw 6 triangles [S1, unofficial].
     - Bind `pingpongFBO[1]`, set `u_Horizontal = 1`, bind `pingpongTextures[0]` as input, draw 6 triangles [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_ping_pong_blur(width=512, height=512):
    # Allocate two textures with specified format and wrapping
    fb_texture_0 = allocate_texture(width, height, format="GL_RGB", internal_format="GL_UNSIGNED_SHORT_5_6_5", filter="GL_LINEAR", wrap="GL_CLAMP_TO_EDGE")
    fb_texture_1 = allocate_texture(width, height, format="GL_RGB", internal_format="GL_UNSIGNED_SHORT_5_6_5", filter="GL_LINEAR", wrap="GL_CLAMP_TO_EDGE")
    
    # Create FBOs
    fb_0 = create_framebuffer()
    fb_0.attach_color_attachment(fb_texture_0)
    fb_0.attach_depth_attachment(format="GL_DEPTH_COMPONENT16")
    
    fb_1 = create_framebuffer()
    fb_1.attach_color_attachment(fb_texture_1)
    
    return fb_0, fb_1, fb_texture_0, fb_texture_1

def apply_separable_blur(fb_0, fb_1, fb_texture_0, fb_texture_1, shader, full_texture_size=512, passes=1, bloom_offset=0.0):
    w1 = 0.0555555
    w2 = 0.2777777
    base_offset = 1.0 / full_texture_size
    intra_offset = (w2 / (w1 + w2)) * base_offset
    final_offset = base_offset + intra_offset
    
    # Pass 1: Horizontal
    bind_framebuffer(fb_1)
    clear_color_buffer()
    bind_shader(shader)
    set_uniform_float(shader, "texel_offset_x", final_offset)
    set_uniform_float(shader, "texel_offset_y", 0.0)
    bind_texture_unit(shader, "input_texture", fb_texture_0, unit=0)
    draw_fullscreen_quad()
    
    # Pass 2: Vertical
    bind_framebuffer(fb_0) # Or final target
    clear_color_buffer()
    bind_shader(shader)
    set_uniform_float(shader, "texel_offset_x", 0.0)
    set_uniform_float(shader, "texel_offset_y", final_offset)
    bind_texture_unit(shader, "input_texture", fb_texture_1, unit=0)
    draw_fullscreen_quad()
    
    # Additional passes
    for i in range(passes - 1):
        # Horizontal sub-pass
        bind_framebuffer(fb_1)
        clear_color_buffer()
        bind_shader(shader)
        set_uniform_float(shader, "u_TexOffsetCoeff", bloom_offset)
        set_uniform_int(shader, "u_Horizontal", 0)
        bind_texture_unit(shader, "input_texture", fb_texture_0, unit=0)
        draw_fullscreen_quad()
        
        # Vertical sub-pass
        bind_framebuffer(fb_0)
        clear_color_buffer()
        bind_shader(shader)
        set_uniform_float(shader, "u_TexOffsetCoeff", bloom_offset)
        set_uniform_int(shader, "u_Horizontal", 1)
        bind_texture_unit(shader, "input_texture", fb_texture_1, unit=0)
        draw_fullscreen_quad()

def setup_shadow_blur(volume_color_texture, shadow_map, blur_shader):
    # Shadow Map Post-Processing variant
    invert_shadow_map(shadow_map)
    apply_separable_blur(shadow_map, shadow_map, shadow_map, shadow_map, blur_shader)
    multiply_shadow_with_volume(volume_color_texture, shadow_map)
    apply_tone_mapping(volume_color_texture)

# Standard helper definitions
def allocate_texture(width, height, format, internal_format, filter, wrap):
    # Creates a 2D texture object with specified dimensions, format, filtering, and wrapping mode
    return TextureObject(width, height, format, internal_format, filter, wrap)

def create_framebuffer():
    # Creates a new framebuffer object ID
    return FramebufferObject()

def bind_framebuffer(fb):
    # Sets the active framebuffer for rendering operations
    active_framebuffer = fb

def clear_color_buffer():
    # Clears the color attachment of the active framebuffer to zero
    active_framebuffer.color_attachment.fill(0.0)

def bind_shader(shader):
    # Activates the shader program for subsequent draw calls
    active_shader = shader

def set_uniform_float(shader, name, value):
    # Sets a float uniform variable in the active shader program
    shader.uniforms[name] = value

def set_uniform_int(shader, name, value):
    # Sets an integer uniform variable in the active shader program
    shader.uniforms[name] = value

def bind_texture_unit(shader, name, texture, unit):
    # Binds a texture to a specific sampler unit and links it to a shader uniform
    active_texture_unit = unit
    active_texture_unit.texture = texture
    shader.samplers[name] = unit

def draw_fullscreen_quad():
    # Renders a fullscreen triangle strip/quad using 6 vertices (2 triangles)
    render_primitives(mode="TRIANGLES", count=6)

def invert_shadow_map(shadow_map):
    # Inverts the color values of the shadow map texture so shadowed areas become black
    shadow_map.data = 1.0 - shadow_map.data

def multiply_shadow_with_volume(volume_color_texture, shadow_map):
    # Multiplies the volume color texture by the shadow map for final shadowing
    volume_color_texture.data = volume_color_texture.data * shadow_map.data

def apply_tone_mapping(volume_color_texture):
    # Applies a tone mapping curve to the post-process texture
    volume_color_texture.data = tone_map(volume_color_texture.data)
```

**Edge Cases and Pitfalls:**
- Texture filtering must be set to Bilinear because blur taps land between texels [S3, unofficial].
- Texture wrap mode must be Clamp (e.g., `GL_CLAMP_TO_EDGE`) because default wrapping (Repeat) causes the blur at the top edge to pull in pixels from the bottom of the frame [S3, unofficial].

## Subtopics

### [Exponential Decay Blur Filter](11279-exponential-decay-blur-filter.md)
A simple linear blur filter that applies exponential decay smoothing along the outermost two dimensions of an input tensor. It serves as a separable post-processing step in direct volume ray casting, distinct from fixed-kernel blurs by its infinite impulse response (IIR) nature, where the effective memory window is determined by the smoothing parameter $\alpha$ rather than a fixed spatial radius [G].

### [Two-pass Weighted Gaussian Blur](12468-two-pass-weighted-gaussian-blur.md)
A post-processing blending technique used to improve visualization quality for moving objects or during camera navigation in stroke-based splatting. It differs from its sibling [Exponential Decay Blur Filter](11279-exponential-decay-blur-filter.md) by using a weighted Gaussian kernel rather than exponential decay, and from [Standard Gaussian Blur](21025-standard-gaussian-blur.md) by integrating Z-buffer occlusion checks during the blending process to handle depth-aware transparency. It serves as an alternative to standard alpha blending by simulating tint blending through continuous Gaussian falloff.

### [3D Box Blur](19548-3d-box-blur.md)
A post-processing blur filter that samples a 3D volume at the 8 corners of a small box centered on the current coordinate and averages them.

### [Separable Weighted Blur (DoF)](21017-separable-weighted-blur-dof.md)
A 2D post-processing blur that weights neighboring samples by their alpha values to preserve sharp edges in depth-of-field rendering. It differs from its parent, [Separable Ping-Pong Blur Post-Processing](8804-separable-ping-pong-blur-post-processing.md), by using a predefined non-separable kernel (typically 11-tap) where weights are dynamically modulated by pixel alpha, rather than applying independent 1D horizontal and vertical passes.

### [HQ Upsample Combine Blur](21020-hq-upsample-combine-blur.md)
HQ Upsample Combine Blur combines a high-resolution small-scale blur with a low-resolution large-scale blur using alpha-based blending to achieve depth of field effects. It distinguishes itself from its siblings by using a larger disc kernel and specific blending thresholds compared to the Medium Quality (MQ) variant, while providing higher fidelity than the Cheap variant.

### [Post-Processing Filtering](21964-post-processing-filtering.md)
Post-processing filtering applies spatial filters to accumulated buffers to smooth residual aliasing after ray intersection and shading. It also refers to a cleanup step after region growing to remove noise-induced erroneous connections between features or fill gaps in segmented data. It is distinguished from pre-filtering or supersampling by operating on the final rendered image or extracted feature set rather than modifying the ray casting process itself [G].

### Shadow Map Post-Processing
If shadows are enabled, invert the shadow color map so shadowed areas are black [S4, unofficial]. Blur the inverted shadow map horizontally and then vertically to avoid aliasing [S4, unofficial]. Multiply the blurred shadow map with the volume color texture for final shadowing [S4, unofficial]. Apply tone mapping to the resulting post-process texture [S4, unofficial].

### Multi-Resolution Tap Mixing
Blends medium and low resolution defocus buffers based on alpha to mix bluriness levels before final compositing [S5, unofficial]. Sample medium and low resolution buffers at current UV [S5, unofficial]. Square medium alpha: $tapMedium.a = tapMedium.a^2$ [S5, unofficial]. Lerp medium RGB into low RGB using squared alpha as factor: $tapLow.rgb = lerp(tapMedium.rgb, tapLow.rgb, tapMedium.a^2)$ [S5, unofficial]. Inputs are `_TapMedium` (sampler2D) and `_TapLow` (sampler2D), output is `SV_Target` [S5, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: $O(W \cdot H)$ for the two ping-pong textures [S2, unofficial].
- **Measured Performance**: Uses a fixed resolution of $512 \times 512$ for post-processing textures in some implementations [S2, unofficial].
- **Scaling**: Not given in the sources.
- **Strengths**: Efficient separation of 2D kernel; simple implementation; effective for bloom and AO smoothing [S1, S2, unofficial].
- **Limitations**: Fixed kernel shape; edge artifacts if wrap mode is not clamped; requires two full-screen passes per iteration [S2, S3, unofficial].
- **When to use**: When real-time performance is critical and a separable blur is sufficient (e.g., bloom, simple AO smoothing) [G].
- **When not to use**: When non-separable kernels or anisotropic blurs are required [G].

## Background
Originated in OpenGL ES implementations for mobile devices, specifically in the MiniSG scenegraph rendering system [S2, unofficial]. It is widely used in voxel engine post-processing pipelines for bloom and shadow map filtering [S1, S4, unofficial].

## Sources
[S1] IVSOP/VoxelEngine, https://github.com/IVSOP/VoxelEngine, fetched 2026-10-26 (unofficial)
[S2] larsxschneider/iVoxel, https://github.com/larsxschneider/iVoxel, fetched 2026-10-27 (unofficial)
[S3] GhostlyActive/VoxelTerraformer, https://github.com/GhostlyActive/VoxelTerraformer, fetched 2026-10-27 (unofficial)
[S4] jose-villegas/StyleTransferFunction, https://github.com/jose-villegas/StyleTransferFunction, fetched 2026-10-27 (unofficial)
[S5] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
