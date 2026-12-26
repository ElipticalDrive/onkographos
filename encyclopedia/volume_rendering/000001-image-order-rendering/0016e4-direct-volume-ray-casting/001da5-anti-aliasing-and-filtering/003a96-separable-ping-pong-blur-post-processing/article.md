# Separable Ping-Pong Blur Post-Processing

Also called: Horizontal-vertical blur, Ping-Pong Blur, Ping-Pong Gaussian Blur, PostProcessBlurShader, Separable Bloom Blur, Two-pass blur

## Overview
Separable Ping-Pong Blur is a post-processing technique that applies a 2D blur effect to a render target by decomposing the kernel into two 1D passes (horizontal and vertical) executed in alternating framebuffers [S1, S3, unofficial]. It is distinguished from its siblings by its use of a ping-pong framebuffer structure to alternate read/write targets, enabling efficient iterative blurring without requiring a single large kernel application [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A source texture (e.g., bright pass, scene buffer, or shadow map) and blur parameters [S1, S3, unofficial].
- Output: A blurred texture stored in the final ping-pong buffer or a target color buffer [S1, S2, unofficial].

**Data Structures:**
- `pingpongFBO[2]`: An array of two Framebuffer Object (FBO) IDs used to alternate read/write targets between passes [S1, unofficial].
- `pingpongTextures[2]`: An array of two 2D texture IDs attached to the ping-pong FBOs, alternating as source and destination [S1, unofficial].
- `fullTextureSize`: The resolution of the textures (e.g., 512) [S2, unofficial].
- Shader Uniforms:
  - `u_Horizontal`: Integer (0 for horizontal, 1 for vertical) [S1, unofficial].
  - `u_TexOffsetCoeff` (or `bloomOffset`): Float controlling the blur kernel width/step size [S1, S3, unofficial].
  - `u_BlurBuffer`: Sampler index for the source texture [S1, unofficial].
  - `blurStep`: Vec2 uniform controlling the blur step size [S3, unofficial].
  - `focus`, `halfBand`, `maxRadius`, `saturation`: Float uniforms controlling specific aspects of the blur effect [S3, unofficial].

**Numbered Steps:**
1. **Initialization**: Allocate two textures (`_fbTexture[0]`, `_fbTexture[1]`) with format `GL_RGB` (or `GL_UNSIGNED_SHORT_5_6_5` [S2, unofficial]), size `fullTextureSize` × `fullTextureSize`, filtering `GL_LINEAR`, and wrapping `GL_CLAMP_TO_EDGE` [S2, unofficial]. Create two FBOs (`_framebuffer[0]`, `_framebuffer[1]`) and attach the respective textures; `_framebuffer[0]` may also attach a `GL_DEPTH_COMPONENT16` renderbuffer if depth is required, while `_framebuffer[1]` typically does not [S2, unofficial].
2. **First Pass (Horizontal)**: Bind `_framebuffer[1]`, clear color and depth buffers, set shader uniform `u_Horizontal = 0` (or set X offset to `m_fTexelOffset` and Y offset to `0.0f` [S2, unofficial]), bind the source texture (e.g., `brightTexture` or `pingpongTextures[1]`) to `BRIGHT_TEXTURE_SLOT`, and draw a fullscreen quad (6 triangles) [S1, S2, unofficial].
3. **Second Pass (Vertical)**: Bind the target color buffer (or `pingpongFBO[1]` [S2, unofficial]), clear color and depth buffers, set shader uniform `u_Horizontal = 1` (or set X offset to `0.0f` and Y offset to `m_fTexelOffset` [S2, unofficial]), bind the result from the previous pass (`pingpongTextures[0]`) to `BRIGHT_TEXTURE_SLOT`, and draw a fullscreen quad (6 triangles) [S1, S2, unofficial].
4. **Iterative Passes**: Loop `i` from 0 to `passes - 2` [S1, unofficial]. In each iteration, alternate binding `pingpongFBO[0]` and `pingpongFBO[1]` [S1, unofficial]. For the horizontal pass, set `u_Horizontal = 0`, bind the texture from the *other* FBO, set `u_TexOffsetCoeff` to `bloomOffset`, and draw [S1, unofficial]. For the vertical pass, set `u_Horizontal = 1`, bind the texture from the *other* FBO, set `u_TexOffsetCoeff` to `bloomOffset`, and draw [S1, unofficial].

**Formulas:**
- Base texel offset:
  $$m\_fTexelOffset = \frac{1.0f}{fullTextureSize}$$
  [S2, unofficial]
- Intra-texel offset adjustment (for specific kernel weights):
  $$intraTexelOffset = \frac{w2}{w1 + w2} \times m\_fTexelOffset$$
  [S2, unofficial]
- Final offset:
  $$m\_fTexelOffset_{final} = m\_fTexelOffset + intraTexelOffset$$
  [S2, unofficial]
- Where $w1 = 0.0555555f$ and $w2 = 0.2777777f$ are altered weights for a faster filter kernel [S2, unofficial].

**Parameters:**
- `passes`: Integer controlling the number of blur iterations applied after the initial horizontal/vertical pass [S1, unofficial].
- `bloomOffset`: Float uniform controlling the blur kernel width, passed to the shader as `u_TexOffsetCoeff` [S1, S3, unofficial].
- `fullTextureSize`: Fixed resolution for post-processing textures (e.g., 512) [S2, unofficial].
- `blurStep`: Vec2 uniform controlling the blur step size [S3, unofficial].
- `focus`, `halfBand`, `maxRadius`, `saturation`: Float uniforms controlling specific aspects of the blur effect [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Texture Filtering**: Must be set to Bilinear because blur taps land between texels [S3, unofficial].
- **Texture Wrapping**: Must be set to Clamp (e.g., `GL_CLAMP_TO_EDGE`) because default wrapping (Repeat) causes the blur at the top edge to pull in the bottom of the frame [S3, unofficial].
- **Precision**: The use of `GL_UNSIGNED_SHORT_5_6_5` format may introduce quantization artifacts; higher precision formats should be used for critical applications [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper definitions (explicit OpenGL-equivalent operations)
def allocate_fbo():
    return {"id": 0, "attached_textures": [], "attached_renderbuffers": []}

def allocate_texture(width, height, internal_format, filter_mode, wrap_mode):
    return {"width": width, "height": height, "format": internal_format, "filter": filter_mode, "wrap": wrap_mode}

def attach_texture_to_fbo(fbo, texture):
    fbo["attached_textures"].append(texture)

def bind_framebuffer(fbo):
    # Simulates glBindFramebuffer(GL_FRAMEBUFFER, fbo["id"])
    pass

def clear_buffers():
    # Simulates glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    pass

def set_shader_uniform(name, value):
    # Simulates shader program uniform update
    pass

def bind_texture(texture, slot):
    # Simulates glActiveTexture(GL_TEXTURE0 + slot) and glBindTexture(GL_TEXTURE_2D, texture)
    pass

def draw_fullscreen_quad():
    # Simulates glDrawArrays(GL_TRIANGLES, 0, 6)
    pass

# Initialization
pingpongFBO = [allocate_fbo(), allocate_fbo()]
pingpongTextures = [
    allocate_texture(width, height, "GL_RGB", "GL_LINEAR", "GL_CLAMP_TO_EDGE"),
    allocate_texture(width, height, "GL_RGB", "GL_LINEAR", "GL_CLAMP_TO_EDGE")
]
attach_texture_to_fbo(pingpongFBO[0], pingpongTextures[0])
attach_texture_to_fbo(pingpongFBO[1], pingpongTextures[1])
# Optionally attach depth buffer to pingpongFBO[0] if needed

# First Pass: Horizontal
bind_framebuffer(pingpongFBO[0])
clear_buffers()
set_shader_uniform("u_Horizontal", 0)
set_shader_uniform("u_TexOffsetCoeff", bloomOffset)
bind_texture(source_texture, slot=BRIGHT_TEXTURE_SLOT)
draw_fullscreen_quad()

# Second Pass: Vertical
bind_framebuffer(pingpongFBO[1])
clear_buffers()
set_shader_uniform("u_Horizontal", 1)
set_shader_uniform("u_TexOffsetCoeff", bloomOffset)
bind_texture(pingpongTextures[0], slot=BRIGHT_TEXTURE_SLOT)
draw_fullscreen_quad()

# Iterative Passes
for i in range(passes - 2):
    # Horizontal Pass
    bind_framebuffer(pingpongFBO[0])
    clear_buffers()
    set_shader_uniform("u_Horizontal", 0)
    set_shader_uniform("u_TexOffsetCoeff", bloomOffset)
    bind_texture(pingpongTextures[1], slot=BRIGHT_TEXTURE_SLOT)
    draw_fullscreen_quad()

    # Vertical Pass
    bind_framebuffer(pingpongFBO[1])
    clear_buffers()
    set_shader_uniform("u_Horizontal", 1)
    set_shader_uniform("u_TexOffsetCoeff", bloomOffset)
    bind_texture(pingpongTextures[0], slot=BRIGHT_TEXTURE_SLOT)
    draw_fullscreen_quad()

# Final result is in pingpongTextures[1] (or pingpongTextures[0] depending on pass count parity)
```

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
Blends medium and low resolution defocus buffers based on alpha to mix bluriness levels before final compositing [S5, unofficial]. Sample medium and low resolution buffers at current UV [S5, unofficial]. Square medium alpha: $tapMedium.a = tapMedium.a^2$ [S5, unofficial]. Lerp medium RGB into low RGB using squared alpha as factor: $tapLow.rgb = lerp(tapMedium.rgb, tapLow.rgb, tapMedium.a^2)$ [S5, unofficial]. Inputs: _TapMedium (sampler2D), _TapLow (sampler2D). Output: SV_Target [S5, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources. [G]
- **Memory Complexity**: Not given in the sources. [G]
- **Measured Performance**: Not given in the sources. [G]
- **Scaling**: Not given in the sources. [G]
- **Strengths**: Not given in the sources. [G]
- **Limitations**: Not given in the sources. [G]
- **When to use**: Not given in the sources. [G]
- **When not to use**: Not given in the sources. [G]

## Background
The technique is implemented in various voxel engine and volume rendering projects, such as IVSOP/VoxelEngine [S1, unofficial], larsxschneider/iVoxel [S2, unofficial], GhostlyActive/VoxelTerraformer [S3, unofficial], and jose-villegas/StyleTransferFunction [S4, unofficial]. It is commonly used in direct volume ray casting to smooth the final image or intermediate buffers, such as shadow maps, to improve visual quality [S1, S4, unofficial].

## Sources
[S1] IVSOP/VoxelEngine, https://github.com/IVSOP/VoxelEngine, fetched 2026-10-26 (unofficial)
[S2] larsxschneider/iVoxel, https://github.com/larsxschneider/iVoxel, fetched 2026-10-27 (unofficial)
[S3] GhostlyActive/VoxelTerraformer, https://github.com/GhostlyActive/VoxelTerraformer, fetched 2026-10-27 (unofficial)
[S4] jose-villegas/StyleTransferFunction, https://github.com/jose-villegas/StyleTransferFunction, fetched 2026-10-27 (unofficial)
[S5] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
