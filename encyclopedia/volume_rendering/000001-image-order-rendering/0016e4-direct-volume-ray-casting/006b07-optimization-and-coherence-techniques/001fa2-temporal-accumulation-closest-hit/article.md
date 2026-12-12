# Temporal Accumulation (Closest Hit)
## Overview
Temporal Accumulation (Closest Hit) stabilizes stochastic ray tracing results by blending the current frame with previous frames, specifically selecting the geometrically closest hit between the current sample and the accumulated history to maintain surface coherence [S3, S5, unofficial]. It reduces flicker and increases effective resolution without the memory overhead of storing multiple full-resolution history buffers [S2, S3, unofficial]. It builds on [Optimization and Coherence Techniques](20767-optimization-and-coherence-techniques.md) by leveraging temporal coherence for noise reduction in direct volume ray casting [G].

## How it works
**Inputs and Outputs:**
- **Inputs:** Current frame color/depth (from ray casting pass), previous frame's accumulated closest hit (from history buffer), camera matrices (current and previous), and scene depth [S1, S3, S4, unofficial].
- **Outputs:** Accumulated frame color written to the history buffer (for next frame) and final surface view [S1, unofficial].

**Data Structures:**
1. **`history_frames`**: A 2D texture array with dimensions `{width, height, depth_or_array_layers: N_HISTORY_ACC}` [S1, unofficial]. Format matches the surface configuration [S1, unofficial]. Usage flags: `RENDER_ATTACHMENT | TEXTURE_BINDING` [S1, unofficial]. It stores the accumulated closest hit for the last `N_HISTORY_ACC` frames [S1, unofficial].
2. **`normal_depth_texture`**: A 2D texture with dimensions `{width, height, 1}` [S1, unofficial]. Format: `Rgba32Float` [S1, unofficial]. Usage: `RENDER_ATTACHMENT | TEXTURE_BINDING` [S1, unofficial]. Stores depth information for reprojection [S1, unofficial].
3. **`smooth_temp_texture`**: A 2D texture with dimensions `{width, height, 1}` [S1, unofficial]. Format matches surface configuration [S1, unofficial]. Usage: `RENDER_ATTACHMENT | TEXTURE_BINDING` [S1, unofficial]. Temporary storage for horizontal smoothing [S1, unofficial].
4. **Uniforms/Constants**:
   - `N_HISTORY_ACC`: Integer constant defining the number of history layers [S1, unofficial].
   - `uInvFrameNumber`: Float, inverse of the current frame number (1.0 / frame_count) [S3, S5, unofficial].
   - `uBlend`: Float, blending weight between clamped history and current frame [S4, unofficial].
   - `uHistoryValid`: Integer flag (0 or 1) indicating if history is valid [S4, unofficial].
   - `uInvViewProj`, `uPrevViewProj`: 4x4 matrices for current and previous view-projection inverses [S4, unofficial].
   - `uCamPos`: Camera position in world space [S4, unofficial].

**Numbered Steps:**
1. **Ray Pass (Current Frame Generation):** Clear color attachments to BLACK [S1, unofficial]. Bind ray bind group and ray pipeline [S1, unofficial]. Draw a full-screen quad (vertices covering NDC -1 to 1) [S1, unofficial]. Output writes to `history_frames` at layer `(frame_count % N_HISTORY_ACC)` and `normal_depth_texture` [S1, unofficial]. The ray shader computes the current closest hit [S3, unofficial]. If no hit occurs, depth is typically set to a large value or 0 depending on convention, but S4 implies depth <= 0 indicates no cloud [S4, unofficial].
2. **Horizontal Smoothing Pass:** Clear color attachment to BLACK [S1, unofficial]. Bind `history_frames` (layer `frame_count % N_HISTORY_ACC`) at binding 0 and `normal_depth_texture` at binding 1 [S1, unofficial]. Bind `smooth_h_pipeline` [S1, unofficial]. Draw full-screen quad [S1, unofficial]. Output writes to `smooth_temp_texture` [S1, unofficial]. This pass typically performs spatial filtering (e.g., box blur) on the current frame to reduce high-frequency noise before accumulation [S1, unofficial].
3. **Vertical Smoothing Pass:** Clear color attachment to BLACK [S1, unofficial]. Bind `smooth_temp_texture` at binding 0 and `normal_depth_texture` at binding 1 [S1, unofficial]. Bind `smooth_v_pipeline` [S1, unofficial]. Draw full-screen quad [S1, unofficial]. Output writes to `history_frames` at layer `(frame_count % N_HISTORY_ACC)` [S1, unofficial]. Completes the 2D spatial smoothing [S1, unofficial].
4. **Temporal Accumulation Pass (Closest Hit Selection):** Clear color attachment to BLACK [S1, unofficial]. Bind temporal bind group (containing `history_frames` as a 2D array texture) and temporal pipeline [S1, unofficial]. Draw full-screen quad [S1, unofficial]. Output writes to `surface_view` [S1, unofficial]. Submit encoder and present surface [S1, unofficial]. The accumulation logic described in S3/S5 is the core algorithm [S3, S5, unofficial]. The "Closest Hit" variant specifically selects the min-depth sample [S3, S5, unofficial].

**Algorithm Details (Fragment Shader Logic):**
The core accumulation logic is performed in the temporal pass (or a dedicated accumulation shader) [S3, S5, unofficial]. The following pseudocode combines the "Closest Hit" selection logic from [S3, S5, unofficial] with the reprojection and clamping logic from [S4, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec2(x, y): return (x, y)
def vec4(x, y, z, w): return (x, y, z, w)
def mat4_mul_vec4(m, v):
    return (m[0]*v[0] + m[4]*v[1] + m[8]*v[2] + m[12]*v[3],
            m[1]*v[0] + m[5]*v[1] + m[9]*v[2] + m[13]*v[3],
            m[2]*v[0] + m[6]*v[1] + m[10]*v[2] + m[14]*v[3],
            m[3]*v[0] + m[7]*v[1] + m[11]*v[2] + m[15]*v[3])
def texture(tex, uv): return tex.sample(uv)
def clamp_vec(v, lo, hi): return tuple(max(l, min(h, c)) for c, l, h in zip(v, lo, hi))
def mix_vec(a, b, t): return tuple(a[i] + (b[i] - a[i]) * t for i in range(len(a)))
def normalize(v):
    l = math.sqrt(sum(c*c for c in v))
    return tuple(c/l for c in v) if l > 0 else v
def min_vec(a, b): return tuple(min(x, y) for x, y in zip(a, b))
def max_vec(a, b): return tuple(max(x, y) for x, y in zip(a, b))
def all_bool(v): return all(v)
def greaterThanEqual(v, threshold): return tuple(x >= threshold for x in v)
def lessThanEqual(v, threshold): return tuple(x <= threshold for x in v)

def temporal_accumulate_closest_hit(vUv, uCurrent, uAccumulator, uCurrentDepth, uHistory,
                                    uInvViewProj, uPrevViewProj, uCamPos,
                                    uBlend, uHistoryValid, texel):
    cur = texture(uCurrent, vUv)
    if uHistoryValid == 0:
        return cur
    acc = texture(uAccumulator, vUv)
    if cur[3] > 0 and acc[3] > 0:
        oClosest = cur if cur[3] < acc[3] else acc
    elif cur[3] > 0:
        oClosest = cur
    else:
        oClosest = acc
    depth = texture(uCurrentDepth, vUv)[0]
    if depth <= 0.0:
        depth = 200000.0
    ndc = vec2(vUv[0] * 2.0 - 1.0, vUv[1] * 2.0 - 1.0)
    pNear = mat4_mul_vec4(uInvViewProj, vec4(ndc[0], ndc[1], -1.0, 1.0))
    pFar = mat4_mul_vec4(uInvViewProj, vec4(ndc[0], ndc[1], 1.0, 1.0))
    rd = normalize(vec4(pFar[0]/pFar[3], pFar[1]/pFar[3], pFar[2]/pFar[3], 0.0)[:3] - vec4(pNear[0]/pNear[3], pNear[1]/pNear[3], pNear[2]/pNear[3], 0.0)[:3])
    worldPos = (uCamPos[0] + rd[0] * depth, uCamPos[1] + rd[1] * depth, uCamPos[2] + rd[2] * depth)
    prevClip = mat4_mul_vec4(uPrevViewProj, vec4(worldPos[0], worldPos[1], worldPos[2], 1.0))
    prevUv = vec2((prevClip[0] / prevClip[3]) * 0.5 + 0.5, (prevClip[1] / prevClip[3]) * 0.5 + 0.5)
    onScreen = (prevClip[3] > 0.0 and all_bool(greaterThanEqual(prevUv, 0.0)) and all_bool(lessThanEqual(prevUv, 1.0)))
    if not onScreen:
        return cur
    lo = cur
    hi = cur
    for y in range(-1, 2):
        for x in range(-1, 2):
            s = texture(uCurrent, vec2(vUv[0] + x * texel[0], vUv[1] + y * texel[1]))
            lo = min_vec(lo, s)
            hi = max_vec(hi, s)
    pad = vec4((hi[0] - lo[0]) * 0.25 + 0.002, (hi[1] - lo[1]) * 0.25 + 0.002, (hi[2] - lo[2]) * 0.25 + 0.002, (hi[3] - lo[3]) * 0.25 + 0.002)
    lo = vec4(lo[0] - pad[0], lo[1] - pad[1], lo[2] - pad[2], lo[3] - pad[3])
    hi = vec4(hi[0] + pad[0], hi[1] + pad[1], hi[2] + pad[2], hi[3] + pad[3])
    hist = clamp_vec(texture(uHistory, prevUv), lo, hi)
    outColor = mix_vec(hist, cur, uBlend)
    return outColor
```

**Parameters with Typical Values:**
- `N_HISTORY_ACC`: Constant defining the number of history frames stored in the history texture array. Used to cycle through layers via modulo arithmetic on frame_count [S1, unofficial].
- `uBlend`: Float weight controlling the interpolation factor between the clamped history sample and the current frame sample [S4, unofficial].
- `uHistoryValid`: Integer flag (0 or 1) indicating whether a valid history buffer exists; skips reprojection when false [S4, unofficial].
- `uInvFrameNumber`: Inverse of the current frame number, used as the blending weight [S3, unofficial].

**Edge Cases and Pitfalls:**
- **History frame cycling:** Uses modulo arithmetic on frame_count. If frame_count overflows or N_HISTORY_ACC is 0, layer indexing will fail. The code assumes N_HISTORY_ACC > 0 and handles wrapping via `frame_count % N_HISTORY_ACC` [S1, unofficial].
- **Scene changes:** Using a multi-frame buffer requires dynamic memory modification which is not possible for fixed buffers, limiting the number of stored images. The single-buffer overwrite avoids this but requires careful handling of scene changes. Clear the accumulation history (reset n or buffer) when scene conditions change (camera/object transformations) [S2, unofficial].
- **Disocclusion and lighting changes:** Cause ghosting artifacts; handled by clamping the history sample to the padded min/max neighborhood of the current frame's sample [S4, unofficial].
- **Pixels with no cloud:** Depth <= 0 causes large parallax errors during reprojection; handled by substituting a far distance (200000.0) for the depth value [S4, unofficial].

## Subtopics

### Closest Hit Texture Initialization
A fragment shader pass that initializes the closest hit texture to a value indicating no hit (vec4(-1)) [S3, unofficial]. Output vec4(-1) for all pixels to reset the accumulation buffer [S3, unofficial].

### Accumulation Integration
A rendering pass that blends an accumulated buffer with a new frame using a mixing factor [S5, unofficial]. A technique to blend the current frame with the accumulator for temporal integration [S5, unofficial]. A pass that selects the closest depth/position between the current frame's result and the accumulated history to maintain a stable isosurface view [S5, unofficial]. Step: Sample `uAccumulator` and `uFrame` at `vPosition`. Output `mix(accumulator, frame, uMix)` [S5, unofficial]. Sample accumulator and current frame textures at vPosition [S5, unofficial]. Blend using uMix factor [S5, unofficial]. Sample current frame and accumulator: `vec4 frame = texture(uFrame, vPosition);` and `vec4 acc = texture(uAccumulator, vPosition);` [S5, unofficial]. If both have valid depth (`w > 0`), select the one with smaller `w` (closer to camera): `oClosest = frame.w < acc.w ? frame : acc;` [S5, unofficial]. If only frame is valid, use frame. If only accumulator is valid, use accumulator [S5, unofficial]. Parameter: `uMix`: The blending factor between accumulator and frame [S5, unofficial].

### Running Average Integration
A technique to compute a running average of frames using the inverse frame number [S5, unofficial]. Step: Sample accumulator and current frame. Update accumulator: acc + (frame - acc) * uInvFrameNumber [S5, unofficial]. Parameter: `uInvFrameNumber`: float, inverse of the current frame number [S5, unofficial].

### Temporal Layer Averaging
A fragment shader pass that averages color values across multiple layers of a 2D texture array, typically used for temporal accumulation or history blending in rendering pipelines [S1, unofficial]. Step: Initialize `result = vec4f(0.0)`. Get `n_layers = textureNumLayers(history_frames)` [S1, unofficial]. Loop `i` from 0 to `n_layers - 1`: load `textureLoad(history_frames, vec2<u32>(frac_pos.xy), i, 0)` and add to `result` [S1, unofficial]. Finally, multiply `result` by `1.0 / f32(n_layers)` [S1, unofficial]. Layout: Input: `history_frames: texture_2d_array<f32>` (group 0, binding 0). Output: `vec4f` at location 0 [S1, unofficial].

## Operating characteristics
- **Time Complexity:** O(1) per pixel per frame, assuming fixed-size history buffer and constant neighborhood size for clamping. The reprojection and clamping add a constant number of texture fetches (typically 9-10 for 3x3 neighborhood) [S4, unofficial].
- **Memory Complexity:** O(W * H * N_HISTORY_ACC) for the history texture array. S1 uses a single buffer overwrite with modulo indexing, reducing memory to O(W * H) if only one layer is active at a time, but S1's descriptor suggests an array of size `N_HISTORY_ACC`. S2 notes that single-buffer overwrite avoids dynamic memory modification limits [S1, S2, unofficial].
- **Measured Performance:** Not given in the sources [S1-S5, unofficial].
- **Scaling:** Scales linearly with resolution. The temporal aspect allows for lower sampling rates (fewer rays per pixel) while maintaining image quality, effectively increasing resolution [S4, unofficial].
- **Strengths:** Reduces noise significantly; stabilizes stochastic results; memory efficient compared to multi-frame buffers; preserves sharp edges better than simple averaging via closest hit selection [S2, S3, S4, unofficial].
- **Limitations:** Ghosting artifacts on disocclusion or rapid camera movement; requires valid depth information for reprojection; sensitive to scene changes requiring buffer reset [S4, unofficial].
- **When to use:** When rendering stochastic volume ray casting with noise, and camera movement is moderate. Ideal for real-time applications where memory is constrained [S2, S4, unofficial].
- **When not to use:** In scenes with rapid, unpredictable camera movements or large disocclusions where ghosting is unacceptable without additional heuristics [S4, unofficial].

## Background
Temporal accumulation techniques originated in the context of stabilizing stochastic ray tracing results [S2, unofficial]. The specific "Closest Hit" variant for volume rendering leverages the coherence of the volume's isosurface over time [S3, S5, unofficial]. The implementation details provided in the sources are from recent unofficial projects demonstrating voxel ray casting and volumetric cloud rendering [S1, S3, S4, S5, unofficial]. The concept of averaging frames to reduce noise is well-established in real-time rendering (e.g., TAA), but the closest hit selection is a specific adaptation for maintaining geometric accuracy in volume rendering [S2, S3, unofficial].

## Sources
[S1] newDINO/voxel_ray_demo, https://github.com/newDINO/voxel_ray_demo, fetched 2026-10-24 (unofficial)
[S2] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S3] rokcej/volumetric-ray-casting, https://github.com/rokcej/volumetric-ray-casting, fetched 2026-10-26 (unofficial)
[S4] harkawataryan/Volumetric-Cloud-Renderer, https://github.com/harkawataryan/Volumetric-Cloud-Renderer, fetched 2026-10-27 (unofficial)
[S5] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
