# Composite Shader Pipeline

Also called: post-processing composite

## Overview
The Composite Shader Pipeline is a fragment shader function that composites a base render buffer with volumetric godray effects, bloom, saturation compensation, and filmic tonemapping to produce the final Low Dynamic Range (LDR) output [S1, unofficial]. It integrates spatially-aware godray blending and distance-dependent saturation compensation directly into the compositing stage [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- `color_tex`: A texture containing the base render buffer (HDR) [S1, unofficial].
- `depth_full`: A texture containing the full-resolution depth buffer [S1, unofficial].
- `godray_tex`: A texture containing pre-computed godray effects [S1, unofficial].
- `frame_index`: An integer representing the current frame number, used for dithering [S1, unofficial].
- `ENABLE_GODRAYS`: Boolean flag controlling godray inclusion [S1, unofficial].
- `ENABLE_BLOOM`: Boolean flag controlling bloom inclusion [S1, unofficial].
- Constants: `COMPOSITE_SHARPEN`, `GODRAY_BLACK_LEVEL`, `GODRAY_KNEE_COMPOSITE`, `GODRAY_FADE_NEAR`, `GODRAY_FADE_FAR`, `GODRAY_COMPOSITE_SCALE`, `SUN_COLOR`, `POST_EXPOSURE` [S1, unofficial].

**Outputs:**
- `final_color`: A `vec3<f32>` representing the final LDR sRGB color [S1, unofficial].

### Data Structures
- `color_tex`: Sampled at render resolution [S1, unofficial].
- `depth_full`: Sampled at full screen resolution [S1, unofficial].
- `godray_tex`: Sampled at full screen resolution [S1, unofficial].

### Steps
1. **Coordinate Mapping**: Calculate render dimensions `rd_f` from `color_tex` [S1, unofficial]. Clamp the input pixel index `ip_render` to `ip_r` within `[0, rd_i - 1]` [S1, unofficial]. Load the base color from `color_tex` at `ip_r`: `base = textureLoad(color_tex, ip_r, 0).xyz` [S1, unofficial].
2. **Full-Res Mapping**: Calculate full screen dimensions `fd_f` from `depth_full` [S1, unofficial]. Map the render pixel coordinates `px_render` to full pixel coordinates: `px_full = px_render * (fd_f / rd_f)` [S1, unofficial]. Compute the full-res integer pixel index `ip_f` by flooring `px_full` and clamping to `[0, fd_i - 1]` [S1, unofficial].
3. **Godray Sampling Setup**: Compute UV for godray sampling in full-res space: `uv_full = (px_full + vec2<f32>(0.5)) / fd_f` [S1, unofficial]. Load the center depth `d0` from `depth_full` at `ip_f` [S1, unofficial].
4. **Godray Blending (if `ENABLE_GODRAYS` is true)**:
   a. Sample `godray_tex` at `uv_full` offset by texel steps `du`, `dv` for the center (`gC`) and 4 neighbors (East, West, North, South: `gE`, `gW`, `gN`, `gS`) using linear sampling [S1, unofficial].
   b. Load depth values for the 4 neighbors (`dE`, `dW`, `dN`, `dS`) from `depth_full` at corresponding clamped integer indices [S1, unofficial].
   c. Calculate tolerance: `tol = 0.02 + 0.06 * smoothstep(10.0, 80.0, d0)` [S1, unofficial].
   d. Calculate edge weights for each neighbor: `wX = 1.0 - smoothstep(0.0, tol, abs(dX - d0))` for X in {E, W, N, S} [S1, unofficial].
   e. Compute blurred godray color: `blur = (gE*wE + gW*wW + gN*wN + gS*wS) / max(wsum, 1e-4)` where `wsum = wE + wW + wN + wS` [S1, unofficial].
   f. Sharpen and clamp godray linear color: `god_lin = max(gC + COMPOSITE_SHARPEN * (gC - blur), 0.0)` [S1, unofficial].
   g. Apply knee compression: `god_lin = god_lin / (god_lin + GODRAY_KNEE_COMPOSITE)` [S1, unofficial].
   h. Calculate far fade factor: `god_far = smoothstep(GODRAY_FADE_NEAR, GODRAY_FADE_FAR, d0)` [S1, unofficial].
   i. Calculate godray scale: `god_scale = GODRAY_COMPOSITE_SCALE * mix(1.0, 0.25, god_far)` [S1, unofficial].
   j. Enforce sun hue: Normalize `SUN_COLOR` to `sun_hue` [S1, unofficial]. Compute luminance `g_lum` of `god_lin` [S1, unofficial]. Create `god_sun = sun_hue * g_lum` [S1, unofficial]. Mix: `god_lin = mix(god_lin, god_sun, 0.55 * god_far)` [S1, unofficial].
   k. Apply warmth factor based on distance: `god_lin *= mix(vec3(1.0), vec3(1.08, 1.03, 0.92), god_far)` [S1, unofficial].
   l. Add scaled godrays to base: `hdr = max(base + god_scale * god_lin, 0.0)` [S1, unofficial].
5. **Bloom (if `ENABLE_BLOOM` is true)**: Extract bright hues from `hdr` and 4 neighbors (offset by 2 pixels) using `bright_extract_hue(hdr, 1.4)` [S1, unofficial]. Average them [S1, unofficial]. Add to `hdr` scaled by `bloom_k_eff` and clamped by `0.35 * max(hdr, 0.0)` [S1, unofficial].
6. **Saturation Compensation**: Calculate luminance `l_hdr` of `hdr` [S1, unofficial]. Compute `t_sat = smoothstep(30.0, 100.0, d0)` [S1, unofficial]. Compute `sat_boost = 1.0 + 0.55 * t_sat` [S1, unofficial]. Reduce boost for very bright pixels using `hi = smoothstep(1.6, 6.0, l_hdr)` [S1, unofficial]. Mix: `hdr = mix(gray_h, hdr, sat_boost)` [S1, unofficial].
7. **Exposure and Temperature**: Apply exposure: `hdr *= 1.10` [S1, unofficial]. Apply temperature: `hdr *= vec3(1.0 + 0.03, 1.0, 1.0 - 0.03)` [S1, unofficial].
8. **Contrast**: Apply contrast around mid-gray 0.18: `hdr = (hdr - 0.18) * 1.05 + 0.18` [S1, unofficial]. Clamp to `>= 0.0` [S1, unofficial].
9. **Tonemapping**: Apply filmic tonemapping with white point 6.0: `c = tonemap_filmic_white_scale(hdr * POST_EXPOSURE, 6.0)` [S1, unofficial].
10. **Final Output**: Clamp tonemapped color `c` to `[0, 1]` [S1, unofficial]. Apply slight print bias: `pow(c, 0.98)` [S1, unofficial]. Add dither noise based on `frame_index` [S1, unofficial]. Gamma encode with `pow(x, 1/2.2)` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mix(a, b, t):
    return a + t * (b - a)

def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)

def clamp(x, min_val, max_val):
    return max(min_val, min(max_val, x))

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def normalize(v):
    l = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/l, v[1]/l, v[2]/l)

def composite_shader_pipeline(color_tex, depth_full, godray_tex, frame_index, ENABLE_GODRAYS, ENABLE_BLOOM, COMPOSITE_SHARPEN, GODRAY_BLACK_LEVEL, GODRAY_KNEE_COMPOSITE, GODRAY_FADE_NEAR, GODRAY_FADE_FAR, GODRAY_COMPOSITE_SCALE, SUN_COLOR, POST_EXPOSURE, bloom_k_eff):
    # 1. Coordinate Mapping
    rd_f = color_tex.size()
    ip_render = get_pixel_index()
    ip_r = clamp(ip_render, 0, rd_f[0] * rd_f[1] - 1)
    base = color_tex.sample(ip_r, 0)[:3]

    # 2. Full-Res Mapping
    fd_f = depth_full.size()
    px_render = get_pixel_coordinates()
    px_full = px_render * (fd_f / rd_f)
    ip_f = clamp(int(px_full), 0, fd_f[0] * fd_f[1] - 1)
    uv_full = (px_full + 0.5) / fd_f
    d0 = depth_full.sample(ip_f)[0]

    hdr = base

    if ENABLE_GODRAYS:
        # 4a. Sample Godrays
        gC = godray_tex.sample(uv_full)[:3]
        gE = godray_tex.sample(uv_full + (1.0, 0.0) / fd_f)[:3]
        gW = godray_tex.sample(uv_full + (-1.0, 0.0) / fd_f)[:3]
        gN = godray_tex.sample(uv_full + (0.0, 1.0) / fd_f)[:3]
        gS = godray_tex.sample(uv_full + (0.0, -1.0) / fd_f)[:3]

        # 4b. Load Neighbor Depths
        dE = depth_full.sample(clamp(int(uv_full[0] * fd_f[0]) + 1, 0, fd_f[0] - 1))[0]
        dW = depth_full.sample(clamp(int(uv_full[0] * fd_f[0]) - 1, 0, fd_f[0] - 1))[0]
        dN = depth_full.sample(clamp(int(uv_full[1] * fd_f[1]) + 1, 0, fd_f[1] - 1))[0]
        dS = depth_full.sample(clamp(int(uv_full[1] * fd_f[1]) - 1, 0, fd_f[1] - 1))[0]

        # 4c. Tolerance
        tol = 0.02 + 0.06 * smoothstep(10.0, 80.0, d0)

        # 4d. Edge Weights
        wE = 1.0 - smoothstep(0.0, tol, abs(dE - d0))
        wW = 1.0 - smoothstep(0.0, tol, abs(dW - d0))
        wN = 1.0 - smoothstep(0.0, tol, abs(dN - d0))
        wS = 1.0 - smoothstep(0.0, tol, abs(dS - d0))

        # 4e. Blurred Godray
        wsum = wE + wW + wN + wS
        blur = (gE*wE + gW*wW + gN*wN + gS*wS) / max(wsum, 1e-4)

        # 4f. Sharpen
        god_lin = max(gC + COMPOSITE_SHARPEN * (gC - blur), 0.0)

        # 4g. Knee Compression
        god_lin = god_lin / (god_lin + GODRAY_KNEE_COMPOSITE)

        # 4h. Far Fade
        god_far = smoothstep(GODRAY_FADE_NEAR, GODRAY_FADE_FAR, d0)

        # 4i. Scale
        god_scale = GODRAY_COMPOSITE_SCALE * mix(1.0, 0.25, god_far)

        # 4j. Sun Hue
        sun_hue = normalize(SUN_COLOR)
        g_lum = dot(god_lin, (0.299, 0.587, 0.114))
        god_sun = sun_hue * g_lum
        god_lin = mix(god_lin, god_sun, 0.55 * god_far)

        # 4k. Warmth
        god_lin = god_lin * mix((1.0, 1.0, 1.0), (1.08, 1.03, 0.92), god_far)

        # 4l. Add to Base
        hdr = max(base + god_scale * god_lin, 0.0)

    if ENABLE_BLOOM:
        # 5. Bloom
        bC = bright_extract_hue(hdr, 1.4)
        bE = bright_extract_hue(hdr + (2.0, 0.0) / rd_f, 1.4)
        bW = bright_extract_hue(hdr + (-2.0, 0.0) / rd_f, 1.4)
        bN = bright_extract_hue(hdr + (0.0, 2.0) / rd_f, 1.4)
        bS = bright_extract_hue(hdr + (0.0, -2.0) / rd_f, 1.4)
        avg_bloom = (bC + bE + bW + bN + bS) / 5.0
        hdr = hdr + avg_bloom * bloom_k_eff
        hdr = min(hdr, 0.35 * max(hdr, 0.0))

    # 6. Saturation Compensation
    l_hdr = dot(hdr, (0.299, 0.587, 0.114))
    t_sat = smoothstep(30.0, 100.0, d0)
    sat_boost = 1.0 + 0.55 * t_sat
    hi = smoothstep(1.6, 6.0, l_hdr)
    gray_h = (l_hdr, l_hdr, l_hdr)
    hdr = mix(gray_h, hdr, sat_boost)

    # 7. Exposure and Temperature
    hdr = hdr * 1.10
    hdr = hdr * (1.03, 1.0, 0.97)

    # 8. Contrast
    hdr = (hdr - 0.18) * 1.05 + 0.18
    hdr = max(hdr, 0.0)

    # 9. Tonemapping
    c = tonemap_filmic_white_scale(hdr * POST_EXPOSURE, 6.0)

    # 10. Final Output
    c = clamp(c, 0.0, 1.0)
    c = pow(c, 0.98)
    # Dither noise added based on frame_index [G]
    c = pow(c, 1.0 / 2.2)
    return c

def tonemap_filmic_white_scale(x, white_point):
    A, B, C, D, E, F = 0.22, 0.30, 0.10, 0.20, 0.01, 0.30
    num = x * (A * x + C * B) + D * E
    den = x * (A * x + B) + D * F
    return (num / max(den, 1e-6)) - (E / F)
```

### Parameters
- `ENABLE_GODRAYS`: Boolean flag controlling godray inclusion [S1, unofficial].
- `COMPOSITE_SHARPEN`: Constant for godray sharpening strength [S1, unofficial].
- `GODRAY_BLACK_LEVEL`: Constant subtracted from godray linear color [S1, unofficial].
- `GODRAY_KNEE_COMPOSITE`: Constant for godray knee compression [S1, unofficial].
- `GODRAY_FADE_NEAR/FAR`: Constants for smoothstep distance fade [S1, unofficial].
- `GODRAY_COMPOSITE_SCALE`: Constant for godray intensity scaling [S1, unofficial].
- `SUN_COLOR`: Constant vector defining the sun hue [S1, unofficial].
- `ENABLE_BLOOM`: Boolean flag controlling bloom inclusion [S1, unofficial].
- `POST_EXPOSURE`: Constant multiplier applied before tonemapping [S1, unofficial].

### Edge Cases and Pitfalls
- **Depth Discontinuities**: The edge weight calculation `wX = 1.0 - smoothstep(0.0, tol, abs(dX - d0))` handles depth discontinuities by weighting neighbors based on depth similarity [S1, unofficial].
- **Division by Zero**: The blurred godray calculation uses `max(wsum, 1e-4)` to prevent division by zero when all weights are zero [S1, unofficial].
- **Precision**: The use of `f32` for depth and color calculations may lead to precision issues in very large scenes or with very small/large depth values [S1, unofficial].
- **Boundary Conditions**: Pixel indices are clamped to valid ranges to prevent out-of-bounds texture sampling [S1, unofficial].

## Operating characteristics
- **Time Complexity**: O(1) per pixel, as it involves a fixed number of texture samples and arithmetic operations [S1, unofficial].
- **Memory Complexity**: O(1) per pixel, as it only requires storing a few intermediate values [S1, unofficial].
- **Measured Performance**: Not given in the sources.
- **Scaling**: Scales linearly with the number of pixels [S1, unofficial].
- **Strengths**: Integrates multiple post-processing effects (godrays, bloom, saturation, tonemapping) into a single pass, reducing overhead [S1, unofficial]. Uses depth-aware blending for godrays, improving visual quality [S1, unofficial].
- **Limitations**: Relies on pre-computed godray and bloom textures, which may require additional rendering passes [S1, unofficial]. The complexity of the shader may impact performance on low-end hardware [S1, unofficial].
- **When to Use**: When real-time performance is critical and multiple post-processing effects are needed [S1, unofficial].
- **When Not to Use**: When higher quality pre-computed effects are required, or when the hardware cannot handle the complexity of the shader [S1, unofficial].

## Background
The Composite Shader Pipeline is implemented in the `aleksanderhan/voxel-engine-v0` repository [S1, unofficial]. It is designed to handle the final compositing of rendered frames, including volumetric effects like godrays, and apply tone mapping to produce the final output [S1, unofficial]. The method is tailored for real-time rendering in a voxel-based environment [S1, unofficial].

## Sources
[S1] aleksanderhan/voxel-engine-v0, https://github.com/aleksanderhan/voxel-engine-v0, fetched 2026-11-06 (unofficial)
