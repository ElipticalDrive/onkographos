# Optimization Strategies for Volumetric Lighting

Also called: God Rays Optimization Techniques, Real-time Volumetric Lighting Optimizations

## Overview
Optimization strategies for volumetric lighting reduce the computational cost of rendering soft, low-frequency light shafts (god rays) in real-time [S1, unofficial]. Half-resolution or quarter-resolution rendering provides a 4x or greater performance gain with minimal quality loss [S1, unofficial]. These techniques prioritize rendering efficiency through resolution reduction, temporal accumulation, and noise management [S1, unofficial].

## How it works
The optimization pipeline modifies the standard ray marching loop to reduce per-frame computational load while maintaining visual continuity across frames [S1, unofficial].

**Inputs and Outputs**
- **Input:** Screen dimensions, depth buffer, light source position, previous frame's volumetric lighting buffer, frame index, scattering coefficients, light color, step size, maximum steps, blending factor, blue noise texture [S1, unofficial].
- **Output:** Optimized volumetric lighting buffer at reduced resolution, composited onto the final scene [S1, unofficial].

**Data Structures**
- **Reduced Resolution Buffer:** A 2D array with dimensions $W/2 \times H/2$ or $W/4 \times H/4$ relative to the screen [S1, unofficial].
- **Previous Frame Buffer:** A 2D array storing the volumetric contribution from the prior frame, used for temporal blending [S1, unofficial].
- **Blue Noise Texture:** A 2D array containing pre-generated blue noise values for dithering [S1, unofficial].

**Numbered Steps**

1.  **Resolution Reduction:**
    Initialize the ray marching loop to compute volumetric lighting at half or quarter screen resolution [S1, unofficial]. The effect is inherently soft and low-frequency, allowing this reduction with minimal quality loss while achieving a 4x or greater performance gain [S1, unofficial].

2.  **Blue Noise Dithering:**
    To mitigate banding artifacts caused by fewer samples, offset the ray march starting positions using blue noise instead of regular spacing [S1, unofficial]. This converts visible banding artifacts into imperceptible noise [S1, unofficial].
    $$
    \text{start\_offset} = \text{blue\_noise}(uv \times \text{scale}) \times \text{step\_size}
    $$
    Where $uv$ is the texture coordinate, $\text{scale}$ adjusts noise frequency, and $\text{step\_size}$ is the ray march step length [S1, unofficial].

3.  **Temporal Reprojection:**
    Use different sample offsets each frame and blend the current frame's computed result with the previous frame's result to effectively multiply the sample count across frames [S1, unofficial].
    $$
    C_{final} = \alpha C_{current} + (1 - \alpha) C_{previous}
    $$
    Where $\alpha$ is the blending factor [S1, unofficial].

4.  **Early Termination:**
    During the ray marching loop, calculate the accumulated transmittance $T$ [S1, unofficial]. If $T$ drops below a threshold (e.g., 0.01), terminate the march early [S1, unofficial]. Samples beyond this point contribute negligibly to the final color, especially in dense media [S1, unofficial].
    $$
    \text{if } T < 0.01: \text{break}
    $$

5.  **Bilateral Upsampling:**
    When compositing the reduced-resolution result onto the full-resolution scene, apply a depth-aware bilateral filter [S1, unofficial]. This prevents halos and artifacts at depth discontinuities (object edges) by weighting samples based on both spatial proximity and depth similarity [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_volumetric_lighting(screen_w, screen_h, depth_buffer, light_pos, prev_volumetric_buffer, frame_idx, sigma_s, sigma_t, light_color, step_size, max_steps, alpha_blend, blue_noise_tex):
    res_w = screen_w // 2
    res_h = screen_h // 2
    reduced_volumetric = [[vec3(0.0)] * res_w for _ in range(res_h)]

    for y in range(res_h):
        for x in range(res_w):
            uv = vec2(x / res_w, y / res_h)
            # Blue noise dithering with frame-dependent offset
            noise_val = blue_noise_tex[int((uv.y + frame_idx * 0.1) * blue_noise_tex_h) % blue_noise_tex_h][int(uv.x * blue_noise_tex_w) % blue_noise_tex_w]
            start_offset = noise_val * step_size

            ray_origin = vec3(uv.x, uv.y, 0.0)
            ray_direction = normalize(light_pos - ray_origin)
            ray_origin += ray_direction * start_offset

            transmittance = 1.0
            accumulated_light = vec3(0.0)
            t = 0.0

            for _ in range(max_steps):
                pos = ray_origin + ray_direction * t
                scatter = light_color * sigma_s * exp(-sigma_t * t)
                accumulated_light += scatter * step_size
                transmittance *= exp(-sigma_t * step_size)
                t += step_size

                if transmittance < 0.01:
                    break

            reduced_volumetric[y][x] = accumulated_light

    # Temporal reprojection: blend current result with previous frame's buffer
    blended_volumetric = [[vec3(0.0)] * res_w for _ in range(res_h)]
    for y in range(res_h):
        for x in range(res_w):
            curr = reduced_volumetric[y][x]
            prev = prev_volumetric_buffer[y][x]
            blended_volumetric[y][x] = curr * alpha_blend + prev * (1.0 - alpha_blend)

    # Bilateral upsampling to full resolution
    full_volumetric = [[vec3(0.0)] * screen_w for _ in range(screen_h)]
    for y in range(screen_h):
        for x in range(screen_w):
            uv = vec2(x / screen_w, y / screen_h)
            full_volumetric[y][x] = bilateral_upsample_filter(blended_volumetric, uv, depth_buffer, res_w, res_h)

    return full_volumetric

def bilateral_upsample_filter(buffer, uv, depth_buffer, buf_w, buf_h):
    src_uv = uv * vec2(buf_w, buf_h)
    center_depth = depth_buffer[int(uv.y * screen_h) % screen_h][int(uv.x * screen_w) % screen_w]
    result = vec3(0.0)
    weight_sum = 0.0
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            neighbor_uv = vec2((src_uv.x + dx) / buf_w, (src_uv.y + dy) / buf_h)
            neighbor_depth = depth_buffer[int(neighbor_uv.y * screen_h) % screen_h][int(neighbor_uv.x * screen_w) % screen_w]
            spatial_weight = exp(-((dx*dx + dy*dy) / 2.0))
            depth_weight = exp(-((center_depth - neighbor_depth)**2) / 0.01)
            w = spatial_weight * depth_weight
            result += buffer[int(src_uv.y + dy)][int(src_uv.x + dx)] * w
            weight_sum += w
    return result / weight_sum
```

## Subtopics

### [Light Optimization via Light Volumes](14450-light-optimization-via-light-volumes.md)
Light Optimization via Light Volumes optimizes light source coefficients by storing light transport residuals in dedicated volumetric structures rather than directly updating the coefficient vector. It solves the atomic contention and serialization that occur when multiple GPU threads write to the same memory locations during ray traversal. Unlike direct residual accumulation, it uses a gather-based approach via mipmapping to aggregate contributions, trading increased memory consumption for higher performance.

## Operating characteristics
- **Time Complexity:** Reduced by a factor of 4x to 16x due to half/quarter resolution rendering [S1, unofficial]. Temporal reprojection further reduces per-frame cost by allowing fewer spatial samples [S1, unofficial].
- **Memory Complexity:** Requires storage for the reduced-resolution buffer, the previous frame's buffer, and blue noise texture [S1, unofficial]. Bilateral upsampling may require additional temporary buffers for depth-aware filtering [S1, unofficial].
- **Performance:** Significant performance gain on GPU-bound scenarios [S1, unofficial]. The trade-off is potential temporal instability if reprojection fails (e.g., at camera motion boundaries) and slight blurring due to resolution reduction [S1, unofficial].
- **Strengths:** Effective for soft, low-frequency effects like god rays [S1, unofficial]. Minimal quality loss for the performance gain [S1, unofficial].
- **Limitations:** Not suitable for high-frequency volumetric details [S1, unofficial]. Requires stable depth for effective temporal reprojection [S1, unofficial].

## Background
These optimization strategies are standard practices in real-time graphics, particularly in high-end PC games and engines like Unreal Engine 5, which uses froxel grids with temporal reprojection for volumetric fog by default [S1, unofficial]. The techniques address the inherent expense of volumetric lighting as a post-processing effect [S1, unofficial].

## Sources
[S1] Volumetric Lighting (God Rays) — How It Works, https://moonjump.com/game-dev-mechanics-volumetric-lighting-god-rays-how-it-works/, fetched 2026-10-28 (unofficial)
