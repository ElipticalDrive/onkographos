# VRVRVive Raycasting

Also called: VRVRVive, Virtual Reality Volume Rendering with the HTC Vive

## Overview
VRVRVive is a two-pass, image-order direct volume raycasting algorithm implemented in a fragment shader, designed specifically for Virtual Reality (VR) rendering on the HTC Vive platform [S1, unofficial]. It solves the performance constraints of real-time VR by integrating Level of Detail (LoD) management, Early Ray Termination (ERT), and Ambient Occlusion (AO) into a single rendering pipeline [S1, unofficial]. Unlike standard raycasting methods, it decouples the ray traversal logic into a normalization pass and a compositing pass, allowing for dynamic step-size adjustment based on depth and explicit culling planes to optimize fragment shader execution [S1, unofficial].

## How it works
The method operates as a two-pass fragment shader program [S1, unofficial]. It requires a 3D volume texture, a 1D transfer function texture, and 2D UVW map textures for the front and back faces of the volume bounding box [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   `volume_texture`: `sampler3D`, the scalar volume data [S1, unofficial].
*   `transferFunctionTex`: `sampler1D`, maps scalar values to RGBA [S1, unofficial].
*   `back_uvw_map`: `sampler2D`, stores the UVW coordinates of the ray entry point on the back face of the volume [S1, unofficial].
*   `front_uvw_map`: `sampler2D`, stores the UVW coordinates of the ray exit point on the front face of the volume [S1, unofficial].
*   Uniforms: `uWindowingMinVal`, `uWindowingRange`, `uStepSize`, `uLodMaxLevel`, `uLodBegin`, `uLodRange`, `ALPHA_SCALE`, `EMISSION_SCALE`, `ABSORPTION_SCALE`, `AMBIENT_OCCLUSION_SCALE`, `AMBIENT_OCCLUSION_RADIUS`, `ERT_THRESHOLD` [S1, unofficial].

**Outputs (FBO Attachments):**
*   `fragDepth` (location 0): Depth buffer [S1, unofficial].
*   `fragColor1` to `fragColor4` (locations 1-4): Layered color/depth buffers for compositing [S1, unofficial].
*   `fragColorDebug` (location 5): Debug visualization [S1, unofficial].

### Data Structures
The method uses a layered compositing structure in Pass 2 [S1, unofficial]. It maintains a fixed-size array of 4 layers:
*   `layerColor[4]`: Stores the accumulated color for each layer [S1, unofficial].
*   `layerDepth[4]`: Stores the depth threshold for each layer [S1, unofficial].

### Parameters
*   `ALPHA_SCALE`: Default 20.0. Multiplies the alpha output from the transfer function [S1, unofficial].
*   `ERT_THRESHOLD`: Default 0.99. Accumulated opacity threshold to terminate ray marching early [S1, unofficial].
*   `EMISSION_SCALE`: Default 1.0. Scales the emission component of the transfer function [S1, unofficial].
*   `ABSORPTION_SCALE`: Default 10.0. Scales the absorption coefficient [S1, unofficial].
*   `AMBIENT_OCCLUSION_SCALE`: Default 2.0 [S1, unofficial].
*   `AMBIENT_OCCLUSION_RADIUS`: Default 2.0. Radius for AO sampling in texture space units [S1, unofficial].
*   `uWindowingMinVal`: Lower bound for transfer function windowing [S1, unofficial].
*   `uWindowingRange`: Range for transfer function windowing [S1, unofficial].
*   `uStepSize`: Base ray sampling step size [S1, unofficial].
*   `uLodMaxLevel`: Factor controlling LoD degradation intensity [S1, unofficial].
*   `uLodBegin`: Depth at which LoD begins [S1, unofficial].
*   `uLodRange`: Depth range over which LoD degrades [S1, unofficial].

### Steps

#### Pass 1: Normalization and UVW Map Generation
This pass computes the normalized ray parameters and prepares the UVW coordinates for the volume [S1, unofficial].
1.  Initialize `t = 0.0` [S1, unofficial].
2.  If `RANDOM_OFFSET` is defined, add `0.002 * 2.0 * rand(passUV)` to `t` [S1, unofficial].
3.  Loop while `t < 1.0 + (0.5 * parameterStepSize)` [S1, unofficial]:
    a.  Calculate current UVW: `curUVW = mix(startUVW, endUVW, t)` [S1, unofficial].
    b.  Calculate current distance: `curDistance = mix(startDistance, endDistance, t)` [S1, unofficial].
    c.  **Level of Detail (LoD)**: If `LEVEL_OF_DETAIL` is defined:
        i.  Calculate `curLod = max(0.0, min(1.0, ((curDistance - uLodBegin) / uLodRange))) * uLodMaxLevel` [S1, unofficial].
        ii. Update `parameterStepSize` and `distanceStepSize` based on `curLod` [S1, unofficial].
        iii. Sample volume: `curSample = textureLod(volume_texture, curUVW, curLod).r` [S1, unofficial].
    d.  Else:
        i.  Sample volume: `curSample = texture(volume_texture, curUVW).r` [S1, unofficial].
    e.  Store results for Pass 2 [S1, unofficial].

#### Pass 2: Compositing with LoD, ERT, and AO
This pass performs the actual ray marching, transfer function application, and compositing [S1, unofficial].
1.  Initialize `segmentColor = (0,0,0,0)`, `curAlpha = 0.0`, `curColor = (0,0,0,0)` [S1, unofficial].
2.  Declare `layerColor[4]` and `layerDepth[4]` [S1, unofficial].
3.  Set `layerDepth[0..3]` based on `endDistance` and `parameterStepSize` [S1, unofficial].
4.  Initialize state variables:
    *   `lastDistance = result.firstHit.a` [S1, unofficial].
    *   `lastAlpha = 0.0` [S1, unofficial].
    *   `lastNonZero = 0.0` [S1, unofficial].
    *   `currentLayer = 1` [S1, unofficial].
    *   `numLayers = 4` [S1, unofficial].
    *   `currentLayerThreshold = float(currentLayer) / float(numLayers)` [S1, unofficial].
5.  Initialize `t = 0.0` [S1, unofficial].
6.  If `RANDOM_OFFSET` is defined, add offset to `t` [S1, unofficial].
7.  Loop while `t < 1.0 + (0.5 * parameterStepSize)` [S1, unofficial]:
    a.  Calculate `curUVW = mix(startUVW, endUVW, t)` and `curDistance` [S1, unofficial].
    b.  **Cull Planes**: If `CULL_PLANES` is defined, skip if `curUVW` is outside `uCullMin`/`uCullMax` [S1, unofficial].
    c.  **Sampling**:
        i.  If `LEVEL_OF_DETAIL` is defined, calculate `curLod` and sample using `textureLod`. Else, sample using `texture` [S1, unofficial].
        ii. Let `curSample` be the sampled scalar value [S1, unofficial].
    d.  **Transfer Function & Color Calculation**:
        i.  If `EMISSION_ABSORPTION_RAW` is defined:
            1.  `sampleEmissionAbsorption = transferFunctionRaw(curSample)` [S1, unofficial].
            2.  Scale RGB by `EMISSION_SCALE` [S1, unofficial].
            3.  Scale A by `pow(sampleEmissionAbsorption.a * ABSORPTION_SCALE, 2.0)` [S1, unofficial].
            4.  Calculate `sampleAlpha = 1.0 - exp(-sampleEmissionAbsorption.a * distanceStepSize)` [S1, unofficial].
            5.  `sampleColor = vec4(sampleEmissionAbsorption.rgb * sampleAlpha, sampleAlpha)` [S1, unofficial].
        ii. Else:
            1.  Calculate relative value: $rel = (value - uWindowingMinVal) / uWindowingRange$ [S1, unofficial].
            2.  Clamp: $clamped = \max(0.0, \min(1.0, rel))$ [S1, unofficial].
            3.  Get color from 1D texture: $color = texture(transferFunctionTex, clamped)$ [S1, unofficial].
            4.  Adjust Alpha: $color.a *= ALPHA\_SCALE \cdot stepSize$ [S1, unofficial].
            5.  Adjust RGB: $color.rgb *= color.a$ [S1, unofficial].
            6.  `sampleColor = color` [S1, unofficial].
    e.  **Ambient Occlusion (AO)**: If `AMBIENT_OCCLUSION` is defined:
        i.  Sample 8 neighbors (±1 in x, y, z) using radius `AMBIENT_OCCLUSION_RADIUS/1.414 * curStepSize`. Sum occlusion [S1, unofficial].
        ii. Sample 6 face neighbors (±1 in x, y, z) using radius `AMBIENT_OCCLUSION_RADIUS * curStepSize`. Sum occlusion [S1, unofficial].
        iii. Apply occlusion to `sampleColor` (implementation detail implied: modulate alpha or color by occlusion factor) [S1, unofficial].
    f.  Increment `t += parameterStepSize` [S1, unofficial].
    g.  **Early Ray Termination (ERT)**: If `sampleColor.a < 0.00001`, continue to next iteration [S1, unofficial].
    h.  **Compositing**:
        i.  Update accumulated color and alpha using front-to-back blending [S1, unofficial]:
            $$ \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c}_i \cdot \alpha_i $$
            $$ \alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_i $$
        ii. If `alpha_acc >= ERT_THRESHOLD`, break loop [S1, unofficial].
    i.  **Layer Management**: Update `layerColor` and `layerDepth` arrays based on `curDistance` and `currentLayerThreshold` [S1, unofficial].

### Formulas
*   **Transfer Function Mapping**:
    $$ rel = \frac{value - uWindowingMinVal}{uWindowingRange} $$
    $$ clamped = \max(0.0, \min(1.0, rel)) $$
    $$ color = texture(transferFunctionTex, clamped) $$
    $$ color.a = color.a \cdot ALPHA\_SCALE \cdot stepSize $$
    $$ color.rgb = color.rgb \cdot color.a $$
    [S1, unofficial]

*   **Beer-Lambert Inversion (for EMISSION_ABSORPTION_RAW mode)**:
    $$ T = \exp(-A \cdot z) $$
    $$ C = E \cdot (1.0 - T) $$
    Where $A$ is the absorption coefficient, $z$ is the distance, $T$ is transmission, $E$ is emission, and $C$ is the resulting color contribution [S1, unofficial].

*   **Alpha Correction**:
    $$ sampleAlpha = 1.0 - \exp(-sampleEmissionAbsorption.a \cdot distanceStepSize) $$
    [S1, unofficial]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vr_vive_ray_casting(pass_uv, start_uvw, end_uvw, start_distance, end_distance,
                        volume_texture, transfer_function_tex,
                        u_windowing_min_val, u_windowing_range, u_step_size,
                        u_lod_max_level, u_lod_begin, u_lod_range,
                        alpha_scale, emission_scale, absorption_scale,
                        ambient_occlusion_scale, ambient_occlusion_radius,
                        ert_threshold, random_offset,
                        level_of_detail_enabled, emission_absorption_raw_enabled,
                        ambient_occlusion_enabled, cull_planes_enabled,
                        u_cull_min, u_cull_max):
    # Initialize step sizes
    parameter_step_size = u_step_size
    distance_step_size = u_step_size

    # Pass 2: Compositing
    cur_color = [0.0, 0.0, 0.0]
    cur_alpha = 0.0

    layer_color = [[0.0, 0.0, 0.0, 0.0] for _ in range(4)]
    layer_depth = [0.0] * 4
    # Initialize layer depths based on endDistance and parameterStepSize [G]
    for i in range(4):
        layer_depth[i] = end_distance - (i * parameter_step_size)

    last_distance = 0.0
    last_alpha = 0.0
    last_non_zero = 0.0
    current_layer = 1
    num_layers = 4
    current_layer_threshold = current_layer / num_layers

    t = 0.0
    if random_offset:
        t += 0.002 * 2.0 * ((pass_uv[0] + pass_uv[1]) / 2.0)

    while t < 1.0 + (0.5 * parameter_step_size):
        cur_uvw = [start_uvw[i] + t * (end_uvw[i] - start_uvw[i]) for i in range(3)]
        cur_distance = start_distance + t * (end_distance - start_distance)

        # Cull Planes Check
        if cull_planes_enabled:
            if any(cur_uvw[i] < u_cull_min[i] for i in range(3)) or any(cur_uvw[i] > u_cull_max[i] for i in range(3)):
                t += parameter_step_size
                continue

        # Sampling
        if level_of_detail_enabled:
            cur_lod = max(0.0, min(1.0, (cur_distance - u_lod_begin) / u_lod_range)) * u_lod_max_level
            # Update parameterStepSize and distanceStepSize based on curLod [G]
            parameter_step_size = u_step_size * (1.0 + cur_lod * 0.5)
            distance_step_size = parameter_step_size
            cur_sample = volume_texture.sample_level(cur_uvw, cur_lod)
        else:
            cur_sample = volume_texture.sample(cur_uvw)

        # Transfer Function & Color Calculation
        if emission_absorption_raw_enabled:
            # transferFunctionRaw is not fully specified in the source [S1, unofficial]
            sample_em_abs = [cur_sample, cur_sample, cur_sample, cur_sample]
            sample_em_abs[0] *= emission_scale
            sample_em_abs[1] *= emission_scale
            sample_em_abs[2] *= emission_scale
            sample_em_abs[3] = pow(sample_em_abs[3] * absorption_scale, 2.0)
            sample_alpha = 1.0 - exp(-sample_em_abs[3] * distance_step_size)
            sample_color_rgb = [sample_em_abs[i] * sample_alpha for i in range(3)]
            sample_color_a = sample_alpha
        else:
            rel = (cur_sample - u_windowing_min_val) / u_windowing_range
            clamped = max(0.0, min(1.0, rel))
            color = transfer_function_tex.sample(clamped)
            color[3] *= alpha_scale * parameter_step_size
            color[0] *= color[3]
            color[1] *= color[3]
            color[2] *= color[3]
            sample_color_rgb = color[:3]
            sample_color_a = color[3]

        # Ambient Occlusion
        if ambient_occlusion_enabled:
            ao_sum = 0.0
            radius_small = ambient_occlusion_radius / 1.414 * parameter_step_size
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        if dx == 0 and dy == 0 and dz == 0: continue
                        neighbor_uvw = [cur_uvw[i] + [dx, dy, dz][i] * radius_small for i in range(3)]
                        ao_sum += volume_texture.sample(neighbor_uvw)
            radius_large = ambient_occlusion_radius * parameter_step_size
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        if abs(dx) + abs(dy) + abs(dz) != 1: continue
                        neighbor_uvw = [cur_uvw[i] + [dx, dy, dz][i] * radius_large for i in range(3)]
                        ao_sum += volume_texture.sample(neighbor_uvw)
            # Apply occlusion to sampleColor [G]
            sample_color_a *= max(0.0, 1.0 - ao_sum * ambient_occlusion_scale)

        t += parameter_step_size

        # Early Ray Termination
        if sample_color_a < 0.00001:
            continue

        # Compositing
        for i in range(3):
            cur_color[i] += (1.0 - cur_alpha) * sample_color_rgb[i] * sample_color_a
        cur_alpha += (1.0 - cur_alpha) * sample_color_a

        if cur_alpha >= ert_threshold:
            break

        # Layer Management
        # Update layer_color and layer_depth based on cur_distance and current_layer_threshold [G]
        if cur_distance < layer_depth[current_layer - 1]:
            layer_color[current_layer - 1] = cur_color + [cur_alpha]
            current_layer += 1
            if current_layer > num_layers:
                current_layer = num_layers
            current_layer_threshold = current_layer / num_layers

    return cur_color, cur_alpha, layer_color, layer_depth
```

### Edge Cases and Pitfalls
*   **LoD Approximation**: The Level of Detail calculation is noted as a "bad approximation" in the source comments, potentially leading to visual artifacts or inconsistent sampling rates [S1, unofficial].
*   **Cull Planes Performance**: The cull planes check uses `any(lessThan(...))`, which is described as "lazy" and may have performance implications or logic quirks depending on vectorization [S1, unofficial].
*   **AO Sampling**: The source code for Ambient Occlusion cuts off, leaving the exact application of the occlusion sum to `sampleColor` implied but not explicitly defined [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Linear with respect to the number of samples per ray, which is determined by the volume depth and the step size [S1, unofficial]. The step size is dynamically adjusted by LoD, potentially reducing complexity for distant samples [S1, unofficial].
*   **Memory Complexity**: Low. Requires storage for the volume texture, transfer function, and a small fixed-size array for layer compositing (4 layers) [S1, unofficial].
*   **Performance**: Optimized for VR hardware (HTC Vive) using fragment shaders [S1, unofficial]. The two-pass approach allows for efficient UVW map generation and compositing [S1, unofficial].
*   **Strengths**: Integrates LoD, ERT, and AO directly into the raycasting loop [S1, unofficial]. Supports culling planes [S1, unofficial].
*   **Limitations**: LoD is a "bad approximation" [S1, unofficial]. AO implementation details are incomplete in the source [S1, unofficial]. Relies on specific texture maps (front/back UVW) [S1, unofficial].

## Background
VRVRVive is an unofficial implementation of virtual reality volume rendering for the HTC Vive headset [S1, unofficial]. The project depends on libraries such as Assimp, OpenVR, SDL2, GLFW3, GLEW, and GLM [S1, unofficial]. It is designed to render volumetric data (e.g., from .pvm or binary slice formats) in real-time within a VR environment [S1, unofficial].

## Sources
[S1] Secumfex/VRVRVive, https://github.com/Secumfex/VRVRVive, fetched 2026-10-28 (unofficial)
