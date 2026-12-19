# WebGL2 Volume Raycasting

Also called: VolRen, Volume Raycasting Fragment Shader (Colormap/Segmentation/Scalar), Web-based volumetric data explorer

## Overview
WebGL2 Volume Raycasting is a lightweight, web-based volumetric data explorer that renders 3D scalar fields using WebGL2 raymarching within a fragment shader [S1, unofficial]. It supports 8-bit, 16-bit, and float data types, with optional segmentation masks and clipping planes [S1, unofficial]. Unlike general-purpose renderers, this method is implemented as a single-pass fragment shader that samples a 3D texture, applies a colormap, segmentation lookup, or scalar alpha blending, and handles an optional inversion mode [S1, unofficial]. It builds on the standard front-to-back compositing principles of [Volumetric and Atmospheric Rendering](4968-volumetric-and-atmospheric-rendering.md) [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `volume`: `highp usampler3D` (unsigned integer 3D texture) at `gl.TEXTURE0` [S1, unofficial].
    *   `colormap`: `highp sampler2D` at `gl.TEXTURE1` [S1, unofficial].
    *   `seg`: `highp sampler3D` (unsigned integer 3D texture) at `gl.TEXTURE2` (optional) [S1, unofficial].
    *   Uniforms: `volume_dims` (vec3), `volume_scale` (vec3), `volume_translation` (vec3), `dt_scale` (float), `use_colormap` (bool), `use_seg` (bool), `comp` (ivec2), `invert` (bool) [S1, unofficial].
    *   Varyings/Attributes: `eye_pos` (vec3, world space), `pos` (vec3, vertex position on the rendering quad) [S1, unofficial].
*   **Outputs:**
    *   `color`: `out vec4` (RGBA8) [S1, unofficial].

**Data Structures:**
*   **Volume Texture:** 3D texture of dimensions `volDims[0]`, `volDims[1]`, `volDims[2]` [S1, unofficial].
    *   8-bit: Format `R8`, Type `UNSIGNED_BYTE`, Filter `LINEAR` [S1, unofficial].
    *   16-bit: Format `R16UI`, Type `UNSIGNED_SHORT`, Filter `NEAREST` [S1, unofficial].
    *   Float: Format `R32F`, Type `FLOAT`, Filter `LINEAR` [S1, unofficial].
*   **Colormap Texture:** 2D texture, size 180x1 pixels, Format `RGBA8`, stored in `gl.TEXTURE1` [S1, unofficial].
*   **Segmentation Texture (Optional):** 3D texture, dimensions `volDims`, Format `R8`, Type `UNSIGNED_BYTE`, Filter `NEAREST`, stored in `gl.TEXTURE2` [S1, unofficial].

**Numbered Steps:**

1.  **Vertex Transformation:**
    *   Compute volume translation: `volume_translation = vec3(0.5) - volume_scale * 0.5` [S1, unofficial].
    *   Transform vertex position: `gl_Position = proj_view * vec4(pos * volume_scale + volume_translation, 1.0)` [S1, unofficial].
    *   Compute transformed eye position: `transformed_eye = (eye_pos - volume_translation) / volume_scale` [S1, unofficial].
    *   Compute ray direction in local space: `vray_dir = pos - transformed_eye` [S1, unofficial].

2.  **Ray-Box Intersection:**
    *   Normalize ray direction: `ray_dir = normalize(vray_dir)` [S1, unofficial].
    *   Intersect ray with the unit box defined by `box_min = vec3(0.0)` and `box_max = vec3(1.0)` using the slab method to get `t_hit` (a `vec2` representing `t0` and `t1`) [S1, unofficial].
    *   If `t_hit.x > t_hit.y`, discard the fragment (ray misses the volume) [S1, unofficial].
    *   Clamp start t to 0.0: `t_hit.x = max(t_hit.x, 0.0)` [S1, unofficial].

3.  **Step Size Calculation:**
    *   Compute step vector: `dt_vec = 1.0 / (vec3(volume_dims) * abs(ray_dir))` [S1, unofficial].
    *   Compute step size: `dt = dt_scale * min(dt_vec.x, min(dt_vec.y, dt_vec.z))` [S1, unofficial].

4.  **Ray Marching Loop:**
    *   Initialize `color = vec4(0.0, 0.0, 0.0, 0.0)` [S1, unofficial].
    *   Initialize `p` (current position in volume space) to `transformed_eye + ray_dir * t_hit.x` [S1, unofficial].
    *   Loop for `t` from `t_hit.x` to `t_hit.y` with step `dt`:
        *   **Sample Volume:**
            *   Sample volume value: `val_raw = texture(volume, p).r` [S1, unofficial].
            *   Convert to float and normalize:
                *   If 8-bit: `val = float(val_raw) / 255.0` [S1, unofficial].
                *   If 16-bit: `val = float(val_raw) / 65536.0` [S1, unofficial].
                *   If Float: `val = val_raw` [S1, unofficial].
            *   If `p` is outside `[0.0, 1.0]` in any dimension, set `val = 0.0` [S1, unofficial].
        *   **Transfer Function:**
            *   Initialize `val_color = vec4(0.0, 0.0, 0.0, 0.0)` [S1, unofficial].
            *   If `use_colormap` is true:
                *   Sample colormap: `trans_sample = texture(colormap, vec2(val, 0.5))` [S1, unofficial].
                *   Set `val_color.rgb = trans_sample.rgb` [S1, unofficial].
                *   Set `val_color.a = val * trans_sample.a` [S1, unofficial].
            *   Else if `use_seg` is true:
                *   Sample segmentation: `seg_val = texture(seg, p).r` [S1, unofficial].
                *   Convert to int: `seg_id = int(seg_val * 255.0)` [S1, unofficial].
                *   Loop `k` from 0 to `min(seg_count, 24)`:
                    *   If `k == seg_id`, set `val_color = colors[k]` (alpha 1.0) [S1, unofficial].
            *   Else (Scalar mode):
                *   Set `val_color.rgb = vec3(1.0)` [S1, unofficial].
                *   Set `val_color.a = val` [S1, unofficial].
            *   Apply Inversion:
                *   If `invert` is true:
                    *   If `use_colormap` or `use_seg`: `val_color = vec4(1.0, 1.0, 1.0, 1.0)` [S1, unofficial].
                    *   Else: `val_color.a = 1.0 - val` [S1, unofficial].
        *   **Opacity Correction:**
            *   Apply opacity correction for step size: `val_color.a = 1.0 - pow(1.0 - val_color.a, dt_scale)` [S1, unofficial].
        *   **Compositing:**
            *   Accumulate color: `color.rgb += (1.0 - color.a) * val_color.a * val_color.rgb` [S1, unofficial].
            *   Accumulate alpha: `color.a += (1.0 - color.a) * val_color.a` [S1, unofficial].
            *   **Early Termination:**
                *   If `color.a >= 0.95`, break loop [S1, unofficial].
        *   **Advance Position:**
            *   `p += ray_dir * dt` [S1, unofficial].

5.  **Final Output:**
    *   Output `color` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raycast_volume(eye_pos, ray_dir, volume_dims, volume_scale, volume_translation, dt_scale, volume_type, colormap, seg, use_colormap, use_seg, invert, colors):
    # Vertex transformation (computed per-vertex, passed to fragment)
    trans_eye = [(eye_pos[i] - volume_translation[i]) / volume_scale[i] for i in range(3)]
    
    # Ray-box intersection (slab method)
    # Guard against division by zero for axis-aligned rays [G]
    safe_dir = [max(abs(ray_dir[i]), 1e-6) for i in range(3)]
    t0 = max((0.0 - trans_eye[i]) / ray_dir[i] for i in range(3))
    t1 = min((1.0 - trans_eye[i]) / ray_dir[i] for i in range(3))
    if t0 > t1:
        return [0.0, 0.0, 0.0, 0.0]  # Discard fragment
    t0 = max(t0, 0.0)

    # Step size calculation
    dt_vec = [1.0 / (volume_dims[i] * safe_dir[i]) for i in range(3)]
    dt = dt_scale * min(dt_vec)

    # Initialization
    color_rgb = [0.0, 0.0, 0.0]
    color_a = 0.0
    p = [trans_eye[i] + ray_dir[i] * t0 for i in range(3)]
    t = t0

    # Ray marching loop
    while t < t1:
        # Sample volume (returns normalized float in [0, 1])
        val_raw = sample_volume(p, volume_type)
        
        # Normalize based on data type
        if volume_type == '8bit':
            val = val_raw / 255.0
        elif volume_type == '16bit':
            val = val_raw / 65536.0
        else:  # float
            val = val_raw

        # Boundary check
        if any(v < 0.0 or v > 1.0 for v in p):
            val = 0.0

        # Transfer function
        if use_colormap:
            trans_sample = sample_colormap(val)
            sample_rgb = trans_sample[:3]
            sample_a = val * trans_sample[3]
        elif use_seg:
            seg_val = sample_segmentation(p)
            seg_id = int(seg_val * 255.0)
            # colors must be provided as a uniform array of vec4 [S1, unofficial]
            if 0 <= seg_id < len(colors):
                sample_rgb = colors[seg_id][:3]
                sample_a = 1.0
            else:
                sample_rgb = [0.0, 0.0, 0.0]
                sample_a = 1.0
        else:  # Scalar mode
            sample_rgb = [1.0, 1.0, 1.0]
            sample_a = val

        # Inversion
        if invert:
            if use_colormap or use_seg:
                sample_rgb = [1.0, 1.0, 1.0]
                sample_a = 1.0
            else:
                sample_a = 1.0 - val

        # Opacity correction
        sample_a = 1.0 - (1.0 - sample_a) ** dt_scale

        # Compositing
        factor = (1.0 - color_a) * sample_a
        color_rgb = [color_rgb[i] + factor * sample_rgb[i] for i in range(3)]
        color_a += factor

        # Early termination
        if color_a >= 0.95:
            break

        # Advance
        p = [p[i] + ray_dir[i] * dt for i in range(3)]
        t += dt

    return color_rgb + [color_a]

def sample_volume(p, volume_type):
    # Fetches from 3D texture and returns red channel as float [S1, unofficial]
    pass

def sample_colormap(val):
    # Fetches from 2D colormap texture at vec2(val, 0.5) [S1, unofficial]
    pass

def sample_segmentation(p):
    # Fetches red channel from segmentation texture [S1, unofficial]
    pass
```

**Parameters:**
*   `dt_scale`: Uniform float controlling step size scaling factor. Default: 1.0. Used to adjust sampling density for performance or quality [S1, unofficial].
*   `targetFrameTime`: JavaScript variable set to 32 milliseconds, used to manage frame rate in the rendering loop [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-uniform Volumes:** Non-uniform size volumes require different transformation to center properly, as noted in vertex shader TODO comments [S1, unofficial].
*   **Offset Initialization:** Offset initialization affects visual quality; 'with offset is bad for flat surfaces, without has wood grain' [S1, unofficial].
*   **Missing Dependencies:** The variable `colors` is used in the segmentation branch but is not declared as a uniform or varying in the provided shader code. It must be defined as a global constant or passed as a uniform array for implementation [S1, unofficial].
*   **Filtering:** Uses `LINEAR` filtering for 8-bit and float volumes, but `NEAREST` filtering for 16-bit volumes, likely due to integer texture limitations or precision requirements [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of steps along the ray, which depends on the volume dimensions, ray direction, and `dt_scale` [G].
*   **Memory Complexity:** Dominated by the 3D texture storage for the volume and optional segmentation mask [G].
*   **Performance:** Performance is heavily dependent on the WebGL2 implementation and hardware. The use of `usampler3D` for 16-bit data may offer performance benefits on some hardware compared to floating-point samplers [S1, unofficial].
*   **Strengths:** Lightweight, web-based, supports multiple data types (8-bit, 16-bit, float), supports segmentation, and allows for real-time interaction via WebGL2 [S1, unofficial].
*   **Limitations:** Limited to scalar field visualization (no complex lighting models like in [Volumetric Rendering with Spherical Harmonics](4962-volumetric-rendering-with-spherical-harmonics.md)), relies on fragment shader performance, and has limited support for advanced transfer functions compared to desktop applications [S1, unofficial].
*   **When to Use:** For web-based visualization of 3D scalar fields where interactivity is required and complex lighting is not necessary [G].
*   **When Not to Use:** For high-fidelity scientific visualization requiring complex lighting, anisotropic scattering, or large-scale volumes that exceed WebGL2 texture limits [G].

## Background
WebGL2 Volume Raycasting is a lightweight web-based volumetric data explorer that leverages WebGL2 capabilities to perform volume rendering directly in the fragment shader, supporting various data types and optional segmentation masks [S1, unofficial]. The project aims to provide an accessible tool for exploring 3D scalar fields in a web browser [S1, unofficial].

## Sources
[S1] johanna-b/VisWeb, https://github.com/johanna-b/VisWeb, fetched 2026-10-27 (unofficial)
