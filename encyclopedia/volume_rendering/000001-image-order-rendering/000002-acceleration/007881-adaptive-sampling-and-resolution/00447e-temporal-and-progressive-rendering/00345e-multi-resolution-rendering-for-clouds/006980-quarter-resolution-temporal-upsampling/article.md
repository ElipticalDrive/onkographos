# Quarter-Resolution Temporal Upsampling

Also called: Quarter-Resolution Temporal Upsampling for Volumetric Clouds, Temporal Reprojection Anti-Aliasing for Clouds, Upsampling to Improve Volumetric Cloud Render Performance

## Overview
Quarter-Resolution Temporal Upsampling is an optimization technique for real-time volumetric cloud rendering that reduces computational load by rendering to a buffer at one-quarter resolution (1/16th of total pixels) and upscaling to full resolution using temporal reprojection and pixel jittering to maintain visual fidelity [S1, unofficial]. Unlike selective fragment rendering which stalls GPU waves by drawing sparse pixels, this method renders a full quarter-resolution image, utilizing all threads efficiently while avoiding wave stalls [S1, unofficial]. It sets itself apart from standard bilinear upsampling by using jitter and temporal blending to fill missing gaps, preserving detail over 16 frames rather than simply stretching the low-res image [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Full-resolution render target dimensions (e.g., 2048x2048), previous frame's upsampled color and depth buffers, current frame's quarter-resolution color and depth buffers, and a pre-computed 16-frame jitter sequence [S1, unofficial].
*   **Output:** Full-resolution upsampled and blended color and depth buffers [S1, unofficial].

**Data Structures:**
1.  **Quarter Resolution Buffers:** Two render targets (Color and Depth) with dimensions $W/4 \times H/4$ [S1, unofficial].
2.  **Double Buffer:** Two full-resolution render targets (Color and Depth) acting as Front (previous frame result) and Back (current frame result) [S1, unofficial].
3.  **Jitter Array:** A static array of 16 `Vector2` offsets, each containing integer coordinates $(x, y)$ where $x, y \in [0, 3]$ [S1, unofficial].

**Numbered Steps:**
1.  **Render Quarter-Resolution Clouds:**
    *   Clear the quarter-resolution color and depth buffers [S1, unofficial].
    *   Execute the volumetric cloud raymarching fragment shader [S1, unofficial].
    *   The jitter is applied to the UV coordinates before converting to spherical coordinates for ray direction [S1, unofficial].
    *   Write the resulting color and depth to the quarter-resolution buffers [S1, unofficial].
2.  **Upsample and Mix:**
    *   Set the upsample shader parameters: reference to the quarter-resolution current buffer, the full-resolution previous buffer, the current jitter offset, and the full resolution width/height [S1, unofficial].
    *   Perform a full-screen blit from the previous full-resolution buffer to the current full-resolution back buffer using the upsample shader [S1, unofficial].
    *   The shader calculates a jitter correction weight for each pixel to determine how much to blend between the current quarter-res sample (upsampled) and the previous full-res sample [S1, unofficial].
    *   Apply a convergence speed factor based on the pixel's distance from the zenith to blend the jitter-corrected color with the previous frame's color [S1, unofficial].
3.  **Swap Buffers:**
    *   Swap the Front and Back double buffers for the next frame [S1, unofficial].
    *   **Crucial:** Do **not** clear the new Back buffer before the swap. The texture may be sampled by other passes (shadows, reflections, hemisphere mesh) within the same frame. Clearing it would cause those passes to read cleared data instead of the current render due to timing issues [S1, unofficial].

**Formulas:**

*   **Ray Direction Calculation with Jitter:**
    The jitter is applied to the UV coordinates before converting to spherical coordinates for ray direction [S1, unofficial].
    $$ uv_{jitter} = \frac{FrameJitter}{Resolution} $$
    $$ longitude = (uv + uv_{jitter}) - 0.5 $$
    $$ l = \text{length}(longitude) $$
    $$ a = l \times \pi $$
    $$ sin1 = \sin(a) $$
    $$ sin2 = \frac{longitude.y}{l} $$
    $$ cos1 = \cos(a) $$
    $$ cos2 = \frac{longitude.x}{l} $$
    $$ SphericalRayDirectionFromUV(uv) = \text{normalize}(\text{float3}(sin1 \times cos2, cos1, sin1 \times sin2)) $$
    Where $FrameJitter$ is the current frame's 2D offset vector, and $Resolution$ is the full-size render target dimension (e.g., 2048), not the quarter buffer dimension [S1, unofficial].

*   **Jitter Correction Weight:**
    Determines if the current full-resolution pixel "matches" the low-resolution one rendered this frame [S1, unofficial].
    $$ localIndex = \text{floor}(\text{fmod}(uv \times Resolution, 4.0)) $$
    $$ localIndex = |localIndex - FrameJitter| $$
    $$ w = \text{saturate}(localIndex.x + localIndex.y) $$
    Where $w=0$ indicates the pixel matches the current quarter-res render (take from current), and $w=1$ indicates it should take from the previous frame [S1, unofficial].

*   **Final Color Blend:**
    $$ C_{jittered} = \text{lerp}(C_{curr}, C_{prev}, w) $$
    $$ normalizedUV = (uv \times 2.0) - 1.0 $$
    $$ distanceFromZenith = \text{saturate}(\text{length}(normalizedUV)) $$
    $$ C_{speed} = \text{lerp}(S_{zenith}, S_{horizon}, distanceFromZenith) $$
    $$ C_{final} = \text{lerp}(C_{prev}, C_{jittered}, C_{speed}) $$
    Where $S_{zenith}=0.75$ and $S_{horizon}=0.5$ are arbitrary convergence speeds [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Pre-computed jitter array (16 frames)
FRAME_JITTERS = [
    (0, 2), (0, 1), (3, 1), (1, 2),
    (0, 3), (1, 0), (1, 3), (1, 1),
    (2, 0), (2, 1), (3, 2), (0, 0),
    (2, 3), (3, 0), (2, 2), (3, 3)
]

def saturate(x):
    return max(0.0, min(1.0, x))

def render_quarter_resolution(quarter_color_buf, quarter_depth_buf, frame_jitter, resolution):
    # Clear only the quarter buffers
    quarter_color_buf.clear()
    quarter_depth_buf.clear()

    # For each pixel in the quarter buffer:
    for y in range(quarter_color_buf.height):
        for x in range(quarter_color_buf.width):
            uv = (x / quarter_color_buf.width, y / quarter_color_buf.height)
            # Calculate ray direction with jitter
            ray_dir = spherical_ray_direction_from_uv(uv, frame_jitter, resolution)
            # Perform volumetric raymarching (implementation specific to cloud shader)
            color, depth = raymarch_clouds(ray_dir)
            quarter_color_buf.set_pixel(x, y, color)
            quarter_depth_buf.set_pixel(x, y, depth)

def spherical_ray_direction_from_uv(uv, frame_jitter, resolution):
    uv_jitter = (frame_jitter[0] / resolution, frame_jitter[1] / resolution)
    longitude = (uv[0] + uv_jitter[0] - 0.5, uv[1] + uv_jitter[1] - 0.5)
    l = math.sqrt(longitude[0]**2 + longitude[1]**2)
    a = l * math.pi
    sin1 = math.sin(a)
    sin2 = longitude[1] / l if l != 0 else 0.0
    cos1 = math.cos(a)
    cos2 = longitude[0] / l if l != 0 else 0.0
    return normalize((sin1 * cos2, cos1, sin1 * sin2))

def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l) if l != 0 else (0, 0, 1)

def upsample_and_mix(prev_color_buf, prev_depth_buf, curr_color_buf, curr_depth_buf, next_color_buf, next_depth_buf, frame_jitter, resolution):
    # Do NOT clear next_color_buf or next_depth_buf before this pass
    for y in range(next_color_buf.height):
        for x in range(next_color_buf.width):
            uv = (x / next_color_buf.width, y / next_color_buf.height)

            # Sample current quarter-res (bilinear upsampled by hardware or shader)
            curr_color = curr_color_buf.sample(uv)
            curr_depth = curr_depth_buf.sample(uv)

            # Sample previous full-res
            prev_color = prev_color_buf.sample(uv)
            prev_depth = prev_depth_buf.sample(uv)

            # Calculate jitter correction weight
            local_index_x = math.floor(math.fmod(uv[0] * resolution, 4.0))
            local_index_y = math.floor(math.fmod(uv[1] * resolution, 4.0))
            local_index = (abs(local_index_x - frame_jitter[0]), abs(local_index_y - frame_jitter[1]))
            w = saturate(local_index[0] + local_index[1])

            # Blend current and previous based on jitter match
            jittered_color = lerp_vectors(curr_color, prev_color, w)
            jittered_depth = lerp_scalars(curr_depth, prev_depth, w)

            # Calculate convergence speed based on distance from zenith
            normalized_uv = (uv[0] * 2.0 - 1.0, uv[1] * 2.0 - 1.0)
            distance_from_zenith = saturate(math.sqrt(normalized_uv[0]**2 + normalized_uv[1]**2))
            convergence_speed = lerp_scalars(0.75, 0.5, distance_from_zenith)

            # Final blend
            final_color = lerp_vectors(prev_color, jittered_color, convergence_speed)
            final_depth = lerp_scalars(prev_depth, jittered_depth, convergence_speed)

            next_color_buf.set_pixel(x, y, final_color)
            next_depth_buf.set_pixel(x, y, final_depth)

def lerp_vectors(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)

def lerp_scalars(a, b, t):
    return a + (b - a) * t

def main_loop():
    resolution = 2048
    prev_color_buf = allocate_texture(resolution, resolution)
    prev_depth_buf = allocate_texture(resolution, resolution)
    next_color_buf = allocate_texture(resolution, resolution)
    next_depth_buf = allocate_texture(resolution, resolution)
    quarter_color_buf = allocate_texture(resolution // 4, resolution // 4)
    quarter_depth_buf = allocate_texture(resolution // 4, resolution // 4)
    frame_count = 0

    while True:
        jitter = FRAME_JITTERS[frame_count % 16]

        render_quarter_resolution(quarter_color_buf, quarter_depth_buf, jitter, resolution)
        upsample_and_mix(prev_color_buf, prev_depth_buf, quarter_color_buf, quarter_depth_buf, next_color_buf, next_depth_buf, jitter, resolution)

        # Swap buffers
        prev_color_buf, next_color_buf = next_color_buf, prev_color_buf
        prev_depth_buf, next_depth_buf = next_depth_buf, prev_depth_buf

        frame_count += 1
```

**Parameters:**
*   **FrameJitter:** A pre-computed array of 16 `Vector2` offsets that visit each pixel in a 4x4 block. Example values: `(0,2), (0,1), (3,1), (1,2), (0,3), (1,0), (1,3), (1,1), (2,0), (2,1), (3,2), (0,0), (2,3), (3,0), (2,2), (3,3)` [S1, unofficial].
*   **Resolution:** The full-size render target resolution (e.g., 2048), used to normalize the jitter offset. It is NOT the quarter buffer resolution [S1, unofficial].
*   **Convergence Speeds:** $S_{zenith}=0.75$, $S_{horizon}=0.5$. These are arbitrary values that control how quickly the temporal blend converges to the new data [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Buffer Clearing:** Do not clear the back double buffer before swapping. Clearing it can cause other rendering passes (hemisphere mesh, shadow maps, reflection probes) that sample the texture within the same frame to read cleared data instead of the current render due to timing issues [S1, unofficial].
*   **Wave Stalls:** Avoid selective fragment rendering (drawing 1 pixel per 4x4 group per frame) as it stalls GPU waves/warps because threads execute in batches (16, 32, 64). This method renders a full quarter-resolution image, utilizing all threads efficiently [S1, unofficial].
*   **Jitter Resolution:** The resolution parameter in the jitter calculation must be the full-size target resolution, not the quarter buffer resolution, to correctly counteract the movement in the upsample [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering time is proportional to $1/16$ of the full resolution, plus the cost of a full-resolution upsample pass [S1, unofficial].
*   **Memory Complexity:** Requires three render targets: one quarter-resolution color/depth pair, and one full-resolution double buffer (color/depth) [S1, unofficial].
*   **Measured Performance:** For a 2048x2048 target, rendering to a 512x512 buffer reduces pixel count from 4,194,304 to 262,144 [S1, unofficial].
*   **Scaling:** Performance scales linearly with the reduction in resolution. The visual quality scales with the number of frames accumulated (16 frames for full detail) [S1, unofficial].
*   **Strengths:** Efficient GPU utilization (no wave stalls), significant performance gain, maintains visual fidelity over time through temporal accumulation [S1, unofficial].
*   **Limitations:** Requires 16 frames to fully converge and eliminate artifacts, which can cause ghosting or smearing in fast-moving scenes or during rapid camera movements. Requires careful handling of buffer swapping to avoid sampling cleared data [S1, unofficial].
*   **When to use:** Real-time volumetric cloud rendering where performance is critical and motion is moderate [S1, unofficial].
*   **When not to use:** Scenes with extremely fast camera movement or rapid changes in cloud appearance, where temporal ghosting would be noticeable [S1, unofficial].

## Background
This technique was popularized in the context of real-time volumetric cloud rendering, specifically referenced in "Optimizations for Real-Time Volumetric Cloudscapes" and discussed in detail by Vertex Fragment in "Upsampling to Improve Volumetric Cloud Render Performance" [S1, unofficial]. It addresses the high cost of raymarching clouds by reducing the number of rays cast per frame while maintaining image quality through temporal reprojection and jittering. It is an alternative to selective fragment rendering, which suffers from GPU warp stalls [S1, unofficial].

## Sources
[S1] Upsampling to Improve Volumetric Cloud Render Performance · Vertex Fragment, https://www.vertexfragment.com/ramblings/volumetric-cloud-upsampling/, fetched 2026-10-30 (unofficial)
