# Illustrative Volume Rendering with Style Transfer

Also called: Style Transfer Function (STF) Volume Rendering, Style Transfer Function Raycasting

## Overview
Illustrative Volume Rendering with Style Transfer applies artistic styles to volumetric data by combining standard direct volume ray casting with a **Style Transfer Function** (STF) [S1, S2, unofficial]. Unlike standard transfer functions that map density directly to color and opacity, the STF maps density to a style index, which selects from a set of 2D style textures indexed by surface normals and view direction via **Litsphere Mapping** [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   **Volume Data:** 3D scalar field read from 8-bit or 16-bit raw files, normalized to $[0,1]$ floats [S1, unofficial].
*   **Gradients:** 3D vector field of smoothed surface normals (3x3x3 average filter) [S2, unofficial].
*   **Style Textures:** A 2D texture array (`styleFunction`) containing multiple 2D style maps [S2, unofficial].
*   **Transfer Functions:** `colorMappingFunction` (1D texture mapping density to base color/opacity), `transferFunction` (1D texture mapping density to a float style index), and `indexFunction` (1D texture mapping the float style index to integer texture array indices) [S2, unofficial].
*   **Lighting:** Light direction, ambient, and diffuse coefficients [S2, unofficial].
*   **Parameters:** `stepSize`, `threshold` (density range), `iterations`, `stepScale`, and `shadowStepSize` [S1, S2, unofficial].

**Outputs:**
*   **Color Buffer:** Final rendered image with style applied [S2, unofficial].
*   **Auxiliary Buffers:** Normal, Shadow, and Position buffers for post-processing (e.g., SSAO, blurring) [S2, unofficial].

### Data Structures
*   `volumeTexture`: `GL_TEXTURE_3D`, dimensions $W \times H \times D$, internal format `GL_INTENSITY`, wrap `GL_CLAMP`, filter `GL_LINEAR` [S1, unofficial].
*   `gradientTexture`: `GL_TEXTURE_3D`, stores encoded normals, wrap `GL_CLAMP`, filter `GL_LINEAR` [S2, unofficial].
*   `transferFunctionTexture`: `GL_TEXTURE_1D`, size 256, internal format `GL_RG16F`, wrap `GL_REPEAT`, filter `GL_LINEAR` [S2, unofficial].
*   `indexFunctionTexture`: `GL_TEXTURE_1D`, size 256, internal format `GL_R32I` (signed integer indices), wrap `GL_REPEAT`, filter `GL_NEAREST` [S2, unofficial].
*   `styleFunctionTexture`: `GL_TEXTURE_2D_ARRAY`, internal format `GL_RGBA8` or `GL_RGBA16F`, wrap `GL_CLAMP_TO_EDGE`, filter `GL_LINEAR` [S2, unofficial].
*   `colorMappingFunction`: `GL_TEXTURE_1D`, size 256, internal format `GL_RGBA8` or `GL_RGBA16F`, wrap `GL_REPEAT`, filter `GL_LINEAR` [S2, unofficial].
*   `backFaceTexture`: `GL_TEXTURE_2D`, internal format `GL_RGBA32F`, wrap `GL_REPEAT`, filter `GL_NEAREST`, used to store exit points [S1, unofficial].
*   `volumeAO`: `GL_TEXTURE_2D`, stores pre-computed ambient occlusion [S2, unofficial].
*   **Bounding Cube:** 8 vertices of a unit cube $[0,1]^3$, 36 unsigned int indices defining 12 triangles (2 per face, counter-clockwise), bound via VBO/VAO with attributes 0 (position) and 1 (color) [S1, unofficial].
*   **Transfer Function Control Points:** `TransferFunctionPoint` base class stores `isoValue` (int); `TransferFunctionColorPoint` adds `color` (vec3); `TransferFunctionAlphaPoint` adds `alpha` (float); points are inserted into sorted lists using `upper_bound` logic [S1, S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume(volume, gradients, style_function, index_function, transfer_function, color_mapping, light, params):
    # Initialization
    dst = vec4(0.0)
    pos = front
    dir = normalize(back - front)
    step = params.stepSize
    threshold = params.threshold  # vec2 [min, max]
    iterations = params.iterations
    step_scale = params.stepScale

    for i in range(iterations):
        # Sample density
        density = texture(volume, pos).x
        if not (threshold.x <= density <= threshold.y):
            pos += step
            continue

        # Base color
        src = texture(color_mapping, density)

        # Decode normal
        enc = texture(gradients, pos).xy
        n_z = dot(enc, enc) * 2.0 - 1.0
        n_xy = normalize(enc.xy) * sqrt(1.0 - n_z**2)
        vs_normal = normalize(vec3(n_xy, n_z))
        ws_normal = normalize(inverse_transpose(model_matrix) * vec4(vs_normal, 0.0)).xyz

        # View vector
        eye = normalize((model_view * vec4(pos, 1.0)).xyz)

        # Style mapping
        float_idx = texture(transfer_function, density).x
        idx0 = floor(float_idx)
        idx1 = ceil(float_idx)
        weight = fract(float_idx)
        style_idx0 = texel_fetch(index_function, idx0, 0).x
        style_idx1 = texel_fetch(index_function, idx1, 0).x

        if style_idx0 < 0 and style_idx1 < 0:
            style_color = vec4(1.0)
        else:
            uv = litsphere_mapping(eye, vs_normal)
            style0 = texture(style_function, vec3(uv, style_idx0))
            style1 = texture(style_function, vec3(uv, style_idx1))
            style_color = mix(style0, style1, weight)

        src.rgb *= style_color.rgb

        # Shading & AO
        a_occlusion = texel_fetch(volume_ao, ivec2(gl_FragCoord.xy), 0).x if ambient_occlusion else 1.0
        if diffuse_shading:
            light_dir = normalize(-light.direction)
            lambert = max(dot(ws_normal, light_dir), 0.0)
            diffuse = light.diffuse * lambert * src.rgb
            ambient = light.ambient * src.rgb
            src.rgb = a_occlusion * ambient + diffuse
        else:
            src.rgb *= a_occlusion

        # Opacity correction
        src.a = 1.0 - (1.0 - src.a) ** (step_scale / 0.5)

        # Front-to-back blending
        dst = (1.0 - dst.a) * src + dst

        if dst.a >= 0.95:
            break

        pos += step
        if pos.x > 1.0 or pos.y > 1.0 or pos.z > 1.0:
            break

    return dst

def cast_shadow_ray(volume, color_mapping, threshold, ray_start, ray_dir, shadow_step_size, iterations):
    pos = ray_start + ray_dir * shadow_step_size
    for i in range(iterations):
        opacity = texture(volume, pos).x
        if threshold.x <= opacity <= threshold.y:
            src = texture(color_mapping, opacity)
            if src.a >= 0.2:
                return 1.0  # Occluded
        pos += ray_dir * shadow_step_size
        if pos.x >= 1.0:  # Note: >= used here, > used in main ray
            return 0.0  # Not occluded
    return 0.0  # Loop completed
```

### Formulas
**Litsphere Mapping (Spheremap Transform):**
Maps view direction $\mathbf{v}$ and normal $\mathbf{n}$ to 2D texture coordinates $\mathbf{uv} \in [0,1]^2$ [S2, unofficial].
$$ \mathbf{reflected} = \text{reflect}(\mathbf{v}, \mathbf{n}) $$
$$ m = 2.0 \sqrt{\mathbf{reflected}_x^2 + \mathbf{reflected}_y^2 + (\mathbf{reflected}_z + 1.0)^2} $$
$$ \mathbf{uv} = \frac{\mathbf{reflected}_{xy}}{m} + 0.5 $$
[S2, unofficial]

**Normal Decoding:**
Reconstructs 3D normal from 2D encoded vector $\mathbf{enc}$ [S2, unofficial].
$$ n_z = \|\mathbf{enc}\|^2 \cdot 2.0 - 1.0 $$
$$ \mathbf{n}_{xy} = \text{normalize}(\mathbf{enc}_{xy}) \sqrt{1.0 - n_z^2} $$
[S2, unofficial]

**Opacity Correction:**
Adjusts alpha for variable step size [S2, unofficial].
$$ src.a = 1.0 - (1.0 - src.a)^{\frac{stepScale}{0.5}} $$
[S2, unofficial]

### Parameters
*   `stepSize`: Ray step vector in texture coordinates. Default: `0.001` (scalar) or `vec3` [S1, S2, unofficial].
*   `threshold`: Density range `[min, max]` for rendering. Default: `0.15` (scalar, implies `min=0.15, max=1.0` or similar) [S1, S2, unofficial].
*   `iterations`: Max steps for main and shadow rays [S2, unofficial].
*   `stepScale`: Exponent scaling factor for opacity correction. Default: Not specified, used in formula [S2, unofficial].
*   `shadowStepSize`: Ray step vector for shadow rays [S2, unofficial].

### Edge Cases and Pitfalls
*   **Bounds Checking Inconsistency:** The main ray uses `pos.x > 1.0` for bounds checking, while the shadow ray uses `pos.x >= 1.0`. This may cause off-by-one errors at the volume boundary [S2, unofficial].
*   **Negative Style Indices:** If `indexFunction` returns negative indices, the style lookup should default to a neutral color (e.g., white `vec4(1)`) to avoid sampling invalid array layers [S2, unofficial].
*   **Precision:** Litsphere mapping involves square roots and divisions; ensure sufficient precision in fragment shaders to avoid artifacts in style interpolation [S2, unofficial].
*   **Empty Styles:** If `styleFunction` is not loaded or empty, the method should fallback to standard transfer function coloring [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method requires $O(N \cdot I)$ operations per pixel, where $N$ is the number of pixels and $I$ is the number of ray steps [S2, unofficial]. Shadow rays add a secondary sampling loop, increasing computational cost [S2, unofficial].
*   **Memory Complexity:** Memory usage scales with volume size, the number of style textures, and their resolution [S2, unofficial].
*   **Performance:** Interactive rotation and zoom are supported [S1, unofficial]. Performance depends heavily on the number of style textures and the resolution of the style maps [S2, unofficial].
*   **Strengths:** Allows for artistic, view-dependent rendering styles; integrates with standard ray casting pipeline [S1, S2, unofficial].
*   **Limitations:** Requires pre-computed style textures; complex transfer function setup; potential for visual artifacts if style mapping is not smooth [S2, unofficial].

## Background
The method is based on the Style Transfer Function (STF) concept introduced by Bruckner et al. in 2007 [S1, unofficial]. It extends direct volume ray casting by decoupling the density-to-color mapping from the density-to-style mapping, allowing for illustrative effects [S1, unofficial]. The reference implementation is a college homework project hosted on GitHub that extends direct volume ray casting with view-dependent style lookup [S1, S2, unofficial].

## Sources
[S1] IllustrativeVolumeRendering, https://github.com/jose-villegas/IllustrativeVolumeRendering, fetched 2026-10-26 (unofficial)
[S2] StyleTransferFunction, https://github.com/jose-villegas/StyleTransferFunction, fetched 2026-10-27 (unofficial)
