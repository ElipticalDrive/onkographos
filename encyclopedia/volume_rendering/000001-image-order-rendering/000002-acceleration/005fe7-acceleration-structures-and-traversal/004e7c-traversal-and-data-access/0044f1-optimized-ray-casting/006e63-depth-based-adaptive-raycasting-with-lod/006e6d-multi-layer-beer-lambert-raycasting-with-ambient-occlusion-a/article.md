# Multi-layer Beer-Lambert Raycasting with Ambient Occlusion and Shadowing

Also called: EA-raycasting, Unified Raycasting

## Overview
Multi-layer Beer-Lambert raycasting is a GPU-based volume rendering technique that splits a ray into discrete segments (layers) based on accumulated opacity thresholds, computing color and alpha using Beer-Lambert law parameters (emission/absorption) for each segment [S1, unofficial]. It distinguishes itself from standard front-to-back alpha blending by decoupling the compositing into layers that can be stored in separate buffers, while simultaneously applying ambient occlusion (AO) from neighboring samples and shadow sampling along a specific direction [S1, unofficial]. This method builds on [Depth-based Adaptive Raycasting with LOD](21575-depth-based-adaptive-raycasting-with-lod.md) by utilizing its LOD and variable step size capabilities to optimize the sampling density within each layer [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   `volume_texture`: 3D texture containing volume data [S1, unofficial].
*   `front_uvw_map`, `back_uvw_map`: Textures providing start and end UVW coordinates for rays per pixel [S1, unofficial].
*   `uStepSize`: Base step size for ray traversal [S1, unofficial].
*   `uShadowRayDirection`: Direction vector for shadow rays [S1, unofficial].
*   Uniforms: `ALPHA_SCALE`, `AMBIENT_OCCLUSION_SCALE`, `AMBIENT_OCCLUSION_RADIUS`, `ABSORPTION_SCALE`, `SHADOW_SCALE`, `CUBEMAP_STRENGTH`, `ERT_THRESHOLD` [S1, unofficial].

**Outputs:**
*   `fragColor1..4`: Four `vec4` buffers storing `layerColor[0..3]` [S1, unofficial].
*   `fragDepth.x..w`: Four components storing `layerDepth[0..3]` [S1, unofficial].
*   `result.color`: Final accumulated color [S1, unofficial].
*   Optional: `fragColorDebug`, `fragFirstHit` (if `FIRST_HIT` is defined) [S1, unofficial].

### Data Structures
*   **RaycastResult**:
    *   `color`: `vec4` (end color) [S1, unofficial].
    *   `firstHit`: `vec4` (position of first non-zero alpha hit) [S1, unofficial].
    *   `lastHit`: `vec4` (position of last non-zero alpha hit) [S1, unofficial].
*   **Layer State**:
    *   `layerColor[4]`: Array of `vec4` storing color per layer [S1, unofficial].
    *   `layerDepth[4]`: Array of `float` storing depth per layer [S1, unofficial].
    *   `segmentColor`: `vec4` (accumulated color for current layer) [S1, unofficial].
    *   `segmentAlpha`: `float` (accumulated alpha for current layer) [S1, unofficial].

### Parameters
*   `ALPHA_SCALE`: Default 20.0. Used in transfer function scaling [S1, unofficial].
*   `AMBIENT_OCCLUSION_SCALE`: Default 2.0. Scales the accumulated ambient occlusion value [S1, unofficial].
*   `AMBIENT_OCCLUSION_RADIUS`: Default 2.0. Defines the radius in steps for AO neighbor sampling [S1, unofficial].
*   `ABSORPTION_SCALE`: Default 10.0. Used in `EMISSION_ABSORPTION_RAW` mode to scale absorption [S1, unofficial].
*   `SHADOW_SCALE`: Default 1.0. Scales the shadow factor applied to color [S1, unofficial].
*   `ERT_THRESHOLD`: Default 0.99. Threshold for early ray termination (mentioned in defines, though logic relies on `currentLayerThreshold`) [S1, unofficial].

### Algorithm Steps
1.  **Ray Initialization**: Get `uvwStart` from `front_uvw_map` and `uvwEnd` from `back_uvw_map` [S1, unofficial]. If `uvwEnd.a == 0.0`, discard the pixel (back face not visible) [S1, unofficial]. If `uvwStart.a == 0.0` (camera inside volume), clamp `uvwStart` to the near plane using `uViewToTexture` and `getViewCoord` [S1, unofficial]. Calculate `startDistance` and `endDistance` as the length of view-space coordinates corresponding to UVW depths [S1, unofficial].
2.  **Ray Traversal Loop**: Initialize `curUVW = uvwStart`, `curDistance = startDistance`, `curAlpha = 0.0`, `segmentColor = vec4(0.0)`, `currentLayer = 1`, `currentLayerThreshold = 1.0 / 4.0` [S1, unofficial]. Iterate along the ray from start to end with step size `uStepSize` [S1, unofficial]. For each step, sample `volume_texture` at `curUVW` to get `sampleColor` [S1, unofficial]. If `AMBIENT_OCCLUSION` is defined, compute occlusion by sampling neighbors in X, Y, Z directions within a radius defined by `AMBIENT_OCCLUSION_RADIUS * curStepSize` [S1, unofficial]. For each neighbor offset, sample `volume_texture` (using `textureLod` if `LEVEL_OF_DETAIL` is defined) to get `ao_value` [S1, unofficial]. Accumulate occlusion using either `EMISSION_ABSORPTION_RAW` formula or standard transfer function [S1, unofficial]. Subtract self-occlusion (`sampleColor.a`) from accumulated occlusion, then scale by `AMBIENT_OCCLUSION_SCALE` [S1, unofficial]. Modulate `sampleColor.rgb` by `max(0.0, min(1.0, 1.0 - (occlusion / numSamples)))` [S1, unofficial]. If `CUBEMAP_SAMPLING` is defined, sample a cubemap for indirect lighting [S1, unofficial]. Generate `num_opacity_samples` random directions using a hash function `rand()` based on `curUVW` and seed [S1, unofficial]. For each direction, cast shadow rays by sampling `volume_texture` at increasing distances (`pow(2.0, float(j)) * curStepSize`) [S1, unofficial]. Calculate shadow accumulation: `shadow = (1.0 - shadow) * shadow_alpha + shadow` [S1, unofficial]. Scale cubemap color by `(1.0 - shadow)` and mix with `sampleColor` using `CUBEMAP_STRENGTH` [S1, unofficial]. If `SHADOW_SAMPLING` is defined, cast shadow rays along `uShadowRayDirection` for `uShadowRayNumSteps` [S1, unofficial]. Calculate `shadow_stepSize` using LoD if `LEVEL_OF_DETAIL` is active, otherwise `curStepSize * 2.5` [S1, unofficial]. Sample `volume_texture` at `shadow_sampleUVW` [S1, unofficial]. Calculate `shadow_alpha` using `EMISSION_ABSORPTION_RAW` formula or standard transfer function [S1, unofficial]. Accumulate shadow: `shadow = (1.0 - shadow) * shadow_alpha + shadow` [S1, unofficial]. Scale shadow by `SHADOW_SCALE` and modulate `sampleColor.rgb` by `max(0.25, min(1.0, 1.0 - shadow))` [S1, unofficial]. Update `segmentColor` using front-to-back compositing: `segmentColor.rgb = (1.0 - segmentColor.a) * sampleColor.rgb + segmentColor.rgb; segmentColor.a = (1.0 - segmentColor.a) * sampleColor.a + segmentColor.a` [S1, unofficial]. Update `curAlpha` similarly [S1, unofficial]. Check if current layer threshold is reached: `(curAlpha / maxAlpha) >= currentLayerThreshold && currentLayer != 4` [S1, unofficial]. If so, convert `segmentColor` to Beer-Lambert emission/absorption parameters using `beerLambertColorTransmissionToEmissionAbsorption(segmentColor.rgb, 1.0 - segmentColor.a, distance)` [S1, unofficial]. Convert back to color transmission using `beerLambertEmissionAbsorptionToColorTransmission` [S1, unofficial]. Update `curColor` and write `layerColor[currentLayer-1]` and `layerDepth[currentLayer-1]` [S1, unofficial]. Reset `segmentColor`, increment `currentLayer`, update `currentLayerThreshold = float(currentLayer)/float(numLayers)`, and set `lastDistance = curDistance` [S1, unofficial].
3.  **Finalization**: After the ray loop, fill the last layer (index 3) using the remaining `segmentColor` and `layerDepth[3] - layerDepth[2]` [S1, unofficial]. Write `layerColor[0..3]` to `fragColor1..4` and `layerDepth[0..3]` to `fragDepth.x..w` [S1, unofficial]. Output final `curColor` to `result.color` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_layer_beer_lambert_raycasting(uvw_start, uvw_end, u_step_size, volume_texture, view_direction,
                                        alpha_scale=20.0, ao_scale=2.0, ao_radius=2.0, absorption_scale=10.0,
                                        shadow_scale=1.0, cubemap_strength=0.5, num_layers=4,
                                        enable_ao=True, enable_shadow=True, enable_cubemap=True,
                                        shadow_ray_dir=vec3(0,0,1), shadow_ray_num_steps=8,
                                        num_opacity_samples=4, num_shadow_steps=4):
    # 1. Initialization
    if uvw_end.a == 0.0:
        return None  # discard_pixel

    if uvw_start.a == 0.0:
        uvw_start = clamp_to_near_plane(uvw_start)

    start_distance = length(uvw_start.xyz)
    end_distance = length(uvw_end.xyz)

    cur_uvw = uvw_start
    cur_distance = start_distance
    segment_color = vec4(0.0)
    current_layer = 1
    current_layer_threshold = 1.0 / num_layers
    layer_color = [vec4(0.0)] * num_layers
    layer_depth = [0.0] * num_layers
    last_distance = start_distance

    # 2. Ray Loop
    while cur_distance < end_distance:
        sample_val = sample_volume(cur_uvw, volume_texture)
        sample_color = transfer_function(sample_val, u_step_size)

        # Ambient Occlusion
        if enable_ao:
            ao_accum = 0.0
            ao_num_samples = 6  # X, Y, Z positive and negative neighbors
            for i in range(ao_num_samples):
                offset = get_ao_offset(i, ao_radius * u_step_size)
                ao_sample = sample_volume(cur_uvw + offset, volume_texture)
                ao_val = transfer_function(ao_sample, u_step_size).a
                if enable_raw_mode:
                    ao_contrib = 1.0 - exp(-(pow(ao_val * absorption_scale, 2.0)) * u_step_size)
                else:
                    ao_contrib = ao_val
                ao_accum += ao_contrib

            self_occlusion = sample_color.a
            ao_accum = max(0.0, ao_accum - self_occlusion) * ao_scale
            sample_color.rgb *= max(0.0, min(1.0, 1.0 - (ao_accum / ao_num_samples)))

        # Cubemap Indirect Lighting
        if enable_cubemap:
            shadow = 0.0
            for j in range(num_opacity_samples):
                rand_dir = get_random_direction(cur_uvw, j)
                for m in range(num_shadow_steps):
                    dist = pow(2.0, float(m)) * u_step_size
                    shadow_uvw = cur_uvw + dist * rand_dir
                    shadow_sample = sample_volume(shadow_uvw, volume_texture)
                    shadow_alpha = transfer_function(shadow_sample, dist).a
                    shadow = (1.0 - shadow) * shadow_alpha + shadow
            cubemap_color = sample_cubemap(rand_dir) * (1.0 - shadow)
            sample_color.rgb = mix(sample_color.rgb, cubemap_color, cubemap_strength)

        # Shadow Sampling
        if enable_shadow:
            shadow = 0.0
            for k in range(shadow_ray_num_steps):
                shadow_step = u_step_size * 2.5
                shadow_uvw = cur_uvw + k * shadow_step * shadow_ray_dir
                shadow_sample = sample_volume(shadow_uvw, volume_texture)
                shadow_alpha = transfer_function(shadow_sample, shadow_step).a
                shadow = (1.0 - shadow) * shadow_alpha + shadow
            sample_color.rgb *= max(0.25, min(1.0, 1.0 - shadow * shadow_scale))

        # Layer Compositing
        segment_color.rgb = (1.0 - segment_color.a) * sample_color.rgb + segment_color.rgb
        segment_color.a = (1.0 - segment_color.a) * sample_color.a + segment_color.a
        cur_alpha = segment_color.a

        cur_distance += u_step_size
        cur_uvw += u_step_size * view_direction

        # Layer Threshold Check
        if cur_alpha >= current_layer_threshold and current_layer < num_layers:
            dist_segment = cur_distance - last_distance
            emission, absorption = beer_lambert_color_to_emission_absorption(segment_color.rgb, 1.0 - segment_color.a, dist_segment)
            segment_color = beer_lambert_emission_absorption_to_color(emission, absorption, dist_segment)

            layer_color[current_layer - 1] = segment_color
            layer_depth[current_layer - 1] = cur_distance

            segment_color = vec4(0.0)
            current_layer += 1
            current_layer_threshold = float(current_layer) / num_layers
            last_distance = cur_distance

    # 3. Finalization
    layer_color[3] = segment_color
    layer_depth[3] = end_distance

    # Output
    write_fbo(fragColor1, layer_color[0])
    write_fbo(fragColor2, layer_color[1])
    write_fbo(fragColor3, layer_color[2])
    write_fbo(fragColor4, layer_color[3])
    write_fbo(fragDepth, layer_depth)
    return segment_color

# Helper definitions
def discard_pixel(): return None
def clamp_to_near_plane(uvw): uvw.z = max(uvw.z, 0.1); return uvw
def view_space(uvw): return uvw.xyz
def sample_volume(uvw, tex): return tex.sample(uvw)
def transfer_function(value, step_size): return vec4(value.rgb * alpha_scale, value.a)
def get_ao_offset(i, radius): return vec3([1,0,0, -1,0,0, 0,1,0, 0,-1,0, 0,0,1, 0,0,-1][i*3:i*3+3]) * radius
def get_random_direction(uvw, seed): return normalize(vec3(hash(uvw.x+seed), hash(uvw.y+seed), hash(uvw.z+seed)))
def sample_cubemap(dir): return vec4(0.5, 0.5, 0.5, 1.0)
def mix(c1, c2, w): return c1 * (1.0 - w) + c2 * w
def write_fbo(buf, data): buf.append(data)
def beer_lambert_color_to_emission_absorption(color, transmission, distance):
    sigma_a = -log(max(transmission, 1e-6)) / max(distance, 1e-6)
    emission = 1.0 - transmission
    return emission, sigma_a
def beer_lambert_emission_absorption_to_color(emission, absorption, distance):
    transmission = exp(-absorption * distance)
    return vec4(emission * (1.0 - transmission), transmission)
```

## Operating characteristics
*   **Time Complexity**: $O(N \cdot L)$, where $N$ is the number of steps per ray and $L$ is the number of layers (4) [S1, unofficial]. Shadow and AO sampling add constant factors per step [S1, unofficial].
*   **Memory Complexity**: $O(1)$ per pixel for layer buffers (4 layers) [S1, unofficial].
*   **Performance**: Optimized for GPU execution due to parallel ray casting [S1, unofficial]. LOD reduces sampling density in distant layers [S1, unofficial].
*   **Strengths**: Real-time capable with AO and shadows; Beer-Lambert model provides physically plausible light transport; layer separation allows for post-processing or further compositing [S1, unofficial].
*   **Limitations**: Discrete layers may introduce banding if thresholds are not chosen carefully; AO and shadow sampling increase computational cost significantly [S1, unofficial].

## Background
This method is described in the context of VR volume rendering, specifically in the GitHub repository [Secumfex/VRVRVive](https://github.com/Secumfex/VRVRVive) [S1, unofficial]. It is an implementation of a unified raycasting approach that integrates Beer-Lambert law, ambient occlusion, and shadowing into a multi-layer framework [S1, unofficial].

## Sources
[S1] Secumfex/VRVRVive, https://github.com/Secumfex/VRVRVive, fetched 2026-10-28 (unofficial)
