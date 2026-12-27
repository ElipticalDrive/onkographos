# Local Ambient Occlusion (LAO) with Soft Shadows

Also called: Volumetric LAO with Soft Shadows, Stochastic Volumetric LAO

## Overview
A volumetric rendering method that accumulates color and opacity along a ray, applying local ambient occlusion and soft shadows computed via stochastic sampling within the volume [S1, unofficial]. It differs from standard ray marching by integrating directional occlusion factors directly into the color accumulation loop, allowing for interactive computation when combined with incremental update techniques [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Ray origin, ray direction, volume texture, transfer function texture, light position, and parameters.
*   **Output:** Final accumulated color `oColor` (vec4).

**Data Structures**
*   `uVolume`: `sampler3D`. Scalar value accessed via `texture(uVolume, position).r` [S1, unofficial].
*   `uTransferFunction`: `sampler2D`. Indexed by `vec2(value, gradientMagnitude)` [S1, unofficial].
*   **Voxel Size:** Hardcoded to `1.0 / vec3(32.0)` in the source implementation [S1, unofficial].

**Parameters**
*   `uStepSize`: Step size for ray marching.
*   `uOffset`: Offset for initial `t` (used in random offset calculation).
*   `uExtinction`: Extinction coefficient divisor (divided by 100.0 in opacity update).
*   `uLocalAmbientOcclusion`: Boolean flag to enable LAO.
*   `uNumLAOSamples`: Number of samples for LAO.
*   `uLAOStepSize`: Step size for LAO inner loop.
*   `uLAOWeight`: Weight for LAO darkening mix.
*   `uSoftShadows`: Boolean flag to enable soft shadows.
*   `uNumShadowSamples`: Number of samples for soft shadows.
*   `uShadowsWeight`: Weight for shadow darkening mix.
*   `uLightRadious`: Radius for shadow/LAO sampling.
*   `uLightCoeficient`: Coefficient for LAO accumulation normalization.
*   `seed`: Random seed for noise generation.

**Algorithm Steps**

1.  **Ray-Volume Intersection:** Intersect the ray with the volume bounding box (cube). If no intersection, output `vec4(0, 0, 0, 1)` [S1, unofficial].
2.  **Ray Segment Definition:** Define ray segment `from` and `to`. Calculate `rayStepLength = distance(from, to) * uStepSize` [S1, unofficial].
3.  **Initialization:**
    *   Initialize accumulators: `color = vec4(0.0)`, `accumulator = vec4(0.0)` [S1, unofficial].
    *   Compute initial random offset: `t = rand(vPosition * seed).r * uStepSize * 1.5; t = clamp(t, 0.0, 1.0)` [S1, unofficial].
4.  **Ray Marching Loop:** Iterate while `t < 1.0` and `accumulator.a < 0.99`. Break early if `accumulator.a > 0.98` [S1, unofficial].
    *   **Sample Position:** `pos = mix(from, to, t)` [S1, unofficial].
    *   **Increment:** `t += uStepSize` [S1, unofficial].
    *   **Gradient and Normal:**
        *   Compute gradient using backward differences (negative first):
            `grad.x = sampleVolume(position - vec3(voxelSize.x, 0, 0)) - sampleVolume(position + vec3(voxelSize.x, 0, 0))`
            (Similarly for y and z) [S1, unofficial].
        *   Compute normal: `n = normalize(grad)` [S1, unofficial].
    *   **Volume Value:** `value = sampleVolume(position)` [S1, unofficial].
    *   **Light Vector:** `halfVector = normalize(vLight - position)` [S1, unofficial].
    *   **Local Ambient Occlusion (LAO):** If `uLocalAmbientOcclusion` is true:
        *   Initialize `accumuLAOContribution = 0.0` [S1, unofficial].
        *   Loop `samp` from 0 to `uNumLAOSamples`:
            *   Loop `t_lao` from 0.001 to 1.0 with step `uLAOStepSize`:
                *   Generate random direction: `randomDirection = normalize(-1.0 + 2.0 * vec3(rand(...))) * rand(...)` [S1, unofficial].
                *   Compute LAO half vector: `laoHalfVector = normalize(vLight + randomDirection * mix(0.0, uLightRadious, t_lao) - position)` [S1, unofficial].
                *   Sample volume: `laoSample = sampleVolume(position + laoHalfVector * t_lao)` [S1, unofficial].
                *   Accumulate: `accumuLAOContribution += laoSample * pow(1.0 - t_lao, 2.0)` [S1, unofficial].
    *   **Soft Shadows:** If `uSoftShadows` is true:
        *   Initialize `accumulatedShadowContribution = 0.0` [S1, unofficial].
        *   Loop `samp` from 0 to `uNumShadowSamples`:
            *   Generate `randomDirection` [S1, unofficial].
            *   Compute shadow sample: `volumeShadowSample = sampleVolume(position + randomDirection * uLightRadious) * 0.2` [S1, unofficial].
            *   Accumulate: `accumulatedShadowContribution += sampleVolume(position + randomDirection * uLightRadious) * volumeShadowSample * pow(length(randomDirection), 1.0)` [S1, unofficial].
        *   **Process Shadow Contribution:**
            *   `accumulatedShadowContribution = pow(accumulatedShadowContribution, vec4(1.0))` [S1, unofficial].
            *   `accumulatedShadowContribution /= float(uNumShadowSamples)` [S1, unofficial].
            *   `accumulatedShadowContribution *= 20.0` [S1, unofficial].
            *   `accumulatedShadowContribution = clamp(accumulatedShadowContribution, 0.0, 1.0)` [S1, unofficial].
        *   **Mix Shadow Result:**
            *   `uSoftShadowsContribution = mix(1.0 - uSoftShadowsContribution, accumulatedShadowContribution, 1.2)` [S1, unofficial].
            *   `uSoftShadowsContribution /= 1.3` [S1, unofficial].
            *   `uSoftShadowsContribution = clamp(uSoftShadowsContribution, 0.0, 1.0)` [S1, unofficial].
    *   **Lighting Calculation:**
        *   `nDotL = max(dot(n, halfVector), 0.0)` [S1, unofficial].
        *   Get base color: `color = getColor(value, gradientMagnitude(grad))` [S1, unofficial].
    *   **Apply Occlusion Darkening:**
        *   Apply LAO: `color = mix(color, color * vec4(0.15, 0.18, 0.32, 1.0), LAOContribution.r * uLAOWeight)` [S1, unofficial].
        *   Apply Shadows: `color = mix(color, color * vec4(0.15, 0.18, 0.22, 1.0), uSoftShadowsContribution.r * uShadowsWeight)` [S1, unofficial].
    *   **Accumulate Color and Opacity:**
        *   `accumulator.rgb += (1.0 - accumulator.a) * color.rgb * value` [S1, unofficial].
        *   `accumulator.a += (1.0 - accumulator.a) * value * uExtinction / 100.0` [S1, unofficial].
        *   If `accumulator.a > 0.9`, break loop [S1, unofficial].
5.  **Final Output:**
    *   If `accumulator.a > 1.0`, divide RGB by A: `accumulator.rgb /= accumulator.a` [S1, unofficial].
    *   Output `oColor = vec4(accumulator.rgb, 1)` [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_lao_soft_shadow(ray_origin, ray_direction, volume_tex, tf_tex, light_pos, params):
    # 1. Intersect ray with cube
    hit, from_pt, to_pt = intersect_cube(ray_origin, ray_direction)
    if not hit:
        return vec4(0.0, 0.0, 0.0, 1.0)

    # 2. Define ray segment
    ray_step_length = distance(from_pt, to_pt) * params.uStepSize

    # 3. Initialize accumulators
    color = vec4(0.0)
    accumulator = vec4(0.0)
    
    # Initial random offset
    # Note: rand() implementation depends on specific noise function; 
    # source uses rand(vPosition * seed).r
    t = rand(ray_origin * params.seed).r * params.uStepSize * 1.5
    t = clamp(t, 0.0, 1.0)

    # 4. Ray marching loop
    while t < 1.0 and accumulator.a < 0.99:
        if accumulator.a > 0.98:
            break

        # Sample position
        pos = mix(from_pt, to_pt, t)
        t += params.uStepSize

        # Gradient and Normal
        # Voxel size is hardcoded to 1.0 / vec3(32.0) in source
        voxel_size = vec3(1.0 / 32.0)
        grad = compute_gradient_backward(pos, volume_tex, voxel_size)
        n = normalize(grad)

        # Volume Value
        value = sample_volume(pos, volume_tex)

        # Light Vector
        half_vector = normalize(light_pos - pos)

        # Local Ambient Occlusion
        lao_contribution = 0.0
        if params.uLocalAmbientOcclusion:
            for samp in range(params.uNumLAOSamples):
                t_lao = 0.001
                while t_lao <= 1.0:
                    random_dir = normalize(-1.0 + 2.0 * vec3(rand(samp))) * rand(samp)
                    lao_half_vec = normalize(light_pos + random_dir * mix(0.0, params.uLightRadious, t_lao) - pos)
                    lao_sample = sample_volume(pos + lao_half_vec * t_lao, volume_tex)
                    lao_contribution += lao_sample * pow(1.0 - t_lao, 2.0)
                    t_lao += params.uLAOStepSize

        # Soft Shadows
        shadow_contribution = 0.0
        if params.uSoftShadows:
            for samp in range(params.uNumShadowSamples):
                random_dir = normalize(-1.0 + 2.0 * vec3(rand(samp))) # Simplified random direction generation
                vol_shadow_sample = sample_volume(pos + random_dir * params.uLightRadious, volume_tex) * 0.2
                shadow_contribution += sample_volume(pos + random_dir * params.uLightRadious, volume_tex) * vol_shadow_sample * pow(length(random_dir), 1.0)
            
            shadow_contribution = pow(shadow_contribution, vec4(1.0))
            shadow_contribution /= float(params.uNumShadowSamples)
            shadow_contribution *= 20.0
            shadow_contribution = clamp(shadow_contribution, 0.0, 1.0)
            
            u_soft_shadows_contribution = mix(1.0 - params.uSoftShadowsContribution, shadow_contribution, 1.2)
            u_soft_shadows_contribution /= 1.3
            u_soft_shadows_contribution = clamp(u_soft_shadows_contribution, 0.0, 1.0)
        else:
            u_soft_shadows_contribution = 1.0 # Default if disabled? Source implies mixing with 1.0 - contribution

        # Lighting
        n_dot_l = max(dot(n, half_vector), 0.0)
        
        # Get base color from transfer function
        # getColor(value, gradientMagnitude(grad))
        grad_mag = length(grad)
        color = sample_transfer_function(vec2(value, grad_mag), tf_tex)

        # Apply LAO darkening
        color = mix(color, color * vec4(0.15, 0.18, 0.32, 1.0), lao_contribution.r * params.uLAOWeight)

        # Apply Shadow darkening
        color = mix(color, color * vec4(0.15, 0.18, 0.22, 1.0), u_soft_shadows_contribution.r * params.uShadowsWeight)

        # Accumulate
        accumulator.rgb += (1.0 - accumulator.a) * color.rgb * value
        accumulator.a += (1.0 - accumulator.a) * value * params.uExtinction / 100.0

        if accumulator.a > 0.9:
            break

    # Final Output
    if accumulator.a > 1.0:
        accumulator.rgb /= accumulator.a
    
    return vec4(accumulator.rgb, 1.0)

def compute_gradient_backward(pos, volume_tex, voxel_size):
    # Backward differences (negative first) as per source
    grad = vec3(0.0)
    grad.x = sample_volume(pos - vec3(voxel_size.x, 0, 0), volume_tex) - sample_volume(pos + vec3(voxel_size.x, 0, 0), volume_tex)
    grad.y = sample_volume(pos - vec3(0, voxel_size.y, 0), volume_tex) - sample_volume(pos + vec3(0, voxel_size.y, 0), volume_tex)
    grad.z = sample_volume(pos - vec3(0, 0, voxel_size.z), volume_tex) - sample_volume(pos + vec3(0, 0, voxel_size.z), volume_tex)
    return grad

def sample_volume(pos, volume_tex):
    return texture(volume_tex, pos).r

def sample_transfer_function(coord, tf_tex):
    return texture(tf_tex, coord)

def rand(val):
    # Placeholder for specific random number generator used in source
    # Source: rand(vPosition * seed).r
    return vec4(hash(val), 0, 0, 0) # Implementation detail not fully specified, assumed to return vec4 with r component used
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of ray steps and the number of LAO/Shadow samples. The nested loops for LAO and Shadows make it significantly more expensive than standard ray marching.
*   **Memory Complexity:** Low, primarily storing the volume texture and transfer function.
*   **Strengths:** Provides visually plausible local occlusion and soft shadows within participating media without requiring complex global illumination passes. Suitable for interactive applications when combined with incremental updates.
*   **Limitations:** Stochastic sampling introduces noise. The hardcoded voxel size and backward difference gradient calculation are implementation-specific quirks that may affect accuracy. Performance degrades rapidly with high sample counts.
*   **When to use:** Real-time or interactive volumetric rendering where approximate local lighting effects are needed.
*   **When not to use:** Offline rendering requiring high accuracy, or scenes with large-scale light transport effects.

## Background
This method is described in the context of continuous spectral volume rendering, specifically within the GitHub repository `UL-FRI-LGM/continuous-spectral-volume-rendering` [S1, unofficial]. It appears to be a custom implementation or extension for integrating local lighting effects into spectral volume rendering pipelines.

## Sources
[S1] UL-FRI-LGM/continuous-spectral-volume-rendering, https://github.com/UL-FRI-LGM/continuous-spectral-volume-rendering, fetched 2026-11-02 (unofficial)
