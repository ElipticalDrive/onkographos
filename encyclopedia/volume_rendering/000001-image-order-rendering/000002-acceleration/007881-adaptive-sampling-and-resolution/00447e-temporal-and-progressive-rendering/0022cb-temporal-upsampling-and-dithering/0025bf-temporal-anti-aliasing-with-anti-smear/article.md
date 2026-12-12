# Temporal Anti-Aliasing with Anti-Smear

Also called: Anti-Smear TAA, Temporal Anti-Aliasing (TAA) for Clouds, Temporal Upscaling

## Overview
Temporal Anti-Aliasing with Anti-Smear is a post-processing technique that blends the current frame's color with an accumulated history buffer using pixel velocity for reprojection to remove dither patterns and temporal aliasing [S1, unofficial]. It distinguishes itself from standard TAA by including an anti-smear feature that discards accumulated pixels when large depth differences are detected, preventing ghosting artifacts [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current frame color, current frame velocity, current frame depth, previous frame depth, accumulated history buffer, and scene parameters (screen dimensions, anti-smear toggle) [S1, unofficial].
*   **Outputs:** Blended color for the current frame [S1, unofficial].

**Data Structures:**
The method relies on specific texture bindings and uniform data structures [S1, unofficial].
*   **SceneData Uniform:** `screenWidth` (u32), `screenHeight` (u32), `antiSmearEnabled` (u32, 1 if enabled) [S1, unofficial].
*   **CameraData Uniform:** `position` (vec3f), `fov` (f32), `rotation` (vec3f), `aspectRatio` (f32), `prevPosition` (vec3f), `padding1` (f32), `prevRotation` (vec3f), `padding2` (f32) [S1, unofficial].
*   **Textures:** `velocityTexture` (texture_2d<f32>), `currentDepthTexture` (texture_2d<f32>), `previousDepthTexture` (texture_2d<f32>), `accumBuffer` (texture_2d<f32>), `dstColorTexture` (texture_storage_2d<rgba8unorm, write>), `textureSampler` (sampler) [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** For each pixel at integer coordinates `pixelPos = (x, y)`, check if it is within screen bounds (`x < screenWidth`, `y < screenHeight`) [S1, unofficial].
2.  **Reprojection:** Load current pixel velocity `v = velocityTexture[pixelPos]` [S1, unofficial]. Calculate adjusted pixel position: `adjustedPixelPos = pixelPos - v.xy` [S1, unofficial].
3.  **Boundary Check:** Check if `adjustedPixelPos` is within valid bounds [S1, unofficial]. The source uses a threshold of `2.0` to avoid artifacts near edges: `if (adjustedPixelPos.x <= 2.0 or adjustedPixelPos.y <= 2.0 or adjustedPixelPos.x >= screenWidth or adjustedPixelPos.y >= screenHeight)` [S1, unofficial]. If true, store `pixelColor` directly to destination and return [S1, unofficial].
4.  **UV Calculation:** Convert coordinates to normalized UV: `uv = pixelPos / (screenWidth - 1, screenHeight - 1)` and `adjustedUV = adjustedPixelPos / (screenWidth - 1, screenHeight - 1)` [S1, unofficial]. Clamp `adjustedUV` to `[0, 1]` [S1, unofficial].
5.  **History Sampling:** Sample accumulated color: `accumCol = textureSampleLevel(accumBuffer, textureSampler, adjustedUV, 0.0)` [S1, unofficial].
6.  **Anti-Smear Check:** If `antiSmearEnabled == 1`, sample current depth at `uv` ($d_{curr}$) and previous depth at `adjustedUV` ($d_{prev}$) [S1, unofficial]. Calculate depth difference $\Delta d = |d_{prev} - d_{curr}|$ [S1, unofficial]. If $\Delta d > 4.0$, calculate brightness bias $b = \text{dot}(\text{pixelColor}.rgb, (0.299, 0.587, 0.114))$ and output $\text{mix}(\text{pixelColor}, \text{accumCol}, b)$ [S1, unofficial].
7.  **Output:** Store result to `dstColorTexture` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def mix(a, b, t):
    return tuple(ai * (1.0 - t) + bi * t for ai, bi in zip(a, b))

def compute_taa_antismear(pixel_pos, scene_data, velocity_tex, current_depth_tex,
                          prev_depth_tex, accum_tex, current_color, sampler):
    # 1. Bounds check
    if pixel_pos[0] >= scene_data.screen_width or pixel_pos[1] >= scene_data.screen_height:
        return current_color

    # 2. Reprojection
    velocity = velocity_tex.load(pixel_pos)
    adjusted_pixel_pos = (float(pixel_pos[0]) - velocity[0], float(pixel_pos[1]) - velocity[1])

    # 3. Boundary Check with 2.0 threshold
    if (adjusted_pixel_pos[0] <= 2.0 or adjusted_pixel_pos[1] <= 2.0 or
        adjusted_pixel_pos[0] >= float(scene_data.screen_width) or
        adjusted_pixel_pos[1] >= float(scene_data.screen_height)):
        return current_color

    # 4. UV Calculation
    uv = (float(pixel_pos[0]) / (scene_data.screen_width - 1),
          float(pixel_pos[1]) / (scene_data.screen_height - 1))
    adjusted_uv = (adjusted_pixel_pos[0] / (scene_data.screen_width - 1),
                   adjusted_pixel_pos[1] / (scene_data.screen_height - 1))
    adjusted_uv = (max(0.0, min(1.0, adjusted_uv[0])),
                   max(0.0, min(1.0, adjusted_uv[1])))

    # 5. History Sampling
    accum_col = accum_tex.sample_level(adjusted_uv, 0.0)

    # 6. Anti-Smear Check
    if scene_data.anti_smear_enabled == 1:
        current_depth = current_depth_tex.load(uv)
        prev_depth = prev_depth_tex.sample(adjusted_uv)
        depth_diff = abs(prev_depth - current_depth)

        if depth_diff > 4.0:
            brightness = dot(current_color, (0.299, 0.587, 0.114))
            return mix(current_color, accum_col, brightness)
        else:
            # [G] Standard TAA accumulation weight not provided in sources; implementation requires a default or adaptive weight.
            return mix(current_color, accum_col, 0.5)
    else:
        # [G] Standard TAA accumulation weight not provided in sources; implementation requires a default or adaptive weight.
        return mix(current_color, accum_col, 0.5)
```

## Subtopics

### [TAA with Depth and Color Rejection](4473-taa-with-depth-and-color-rejection.md)
A variant that eliminates ghosting by discarding history when motion or depth consistency fails, setting the mixing weight to 1.0. It uses explicit depth consistency checks combined with implicit color rejection. Choose this when strict ghosting elimination is required over smooth blending.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Requires storage for the velocity buffer, current/previous depth buffers, and the accumulated history buffer [S1, unofficial].
*   **Performance:** Not given in the sources [S1, unofficial].
*   **Strengths:** Effective at removing dither patterns and temporal aliasing when the camera and scene are static or moving smoothly [S2, unofficial].
*   **Limitations:** Difficult to apply effectively to clouds because cloud surfaces are inherently fuzzy, making velocity computation and depth consistency challenging [S2, unofficial]. Requires accurate velocity vectors for reprojection [S2, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
The technique is implemented in WebGPU voxel raymarching projects [S1, unofficial]. It was discussed in the context of efficient volumetric cloud rendering as an alternative to Kawase blur for removing dither patterns, though its application to clouds was noted as difficult due to their fuzzy nature [S2, unofficial].

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] Efficient volumetric clouds - Resources - three.js forum, https://discourse.threejs.org/t/efficient-volumetric-clouds/66067, fetched 2026-10-29 (unofficial)
