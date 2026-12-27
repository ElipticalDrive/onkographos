# Volumetric Fog Raymarching with Adaptive Stepping and Stylized Accumulation

Also called: Adaptive Stepping Fog Raymarching, Stylized Accumulation Fog

## Overview
A real-time volumetric fog rendering technique that raymarches through a spherical volume using adaptive stepping to prioritize near-field detail and a stylized accumulation function to ensure visually consistent fog density regardless of camera position [S1, unofficial]. It sets itself apart from standard volumetric approaches by mapping accumulation to a normalized [0,1] range relative to distance marched, avoiding the density hotspots and visibility failures that occur with realistic accumulators when the camera is positioned above the volume [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Ray origin (`rayOrigin`), ray direction (`rayDirection`), world depth buffer value (`worldDepth`) at the current pixel, main light direction (`light.direction`), and a 3D noise texture (`_NoiseTexture`).
*   **Outputs:** A `float4` color representing the fog contribution (RGB) and alpha (A).

**Data Structures**
*   `RaySphereHit`:
    *   `FrontHitPoint`: `float3` (entry point into the sphere).
    *   `FrontHitDistance`: `float` (distance from ray origin to entry point).
    *   `BackHitPoint`: `float3` (exit point from the sphere).
    *   `Thickness`: `float` (distance between entry and exit points).
    *   `Thickness01`: `float` (normalized thickness, range [0, 1]).
*   `_NoiseTexture`: A 3D texture packed with 4 noise channels:
    *   `.r`: Simplex noise.
    *   `.g`: Low-scale Worley noise.
    *   `.b`: Medium-scale Worley noise.
    *   `.a`: High-scale Worley noise.

**Parameters**
*   `stepCount`: Integer, typically 50 [S1, unofficial].
*   `nearestCutoff`: Float, calculated as `min(occludedDistance * 5.0f, rayHit.Thickness)` [S1, unofficial].
*   `_FogFadeEdge`: Float, width of the radial edge fade gradient [S1, unofficial].
*   `_FogMaxY`: Float, vertical height where Y-axis fade begins [S1, unofficial].
*   `_FogFadeY`: Float, height of the Y-axis fade gradient [S1, unofficial].
*   `_FogProximityFade`: Float, controls fade based on distance from camera [S1, unofficial].
*   `_FogExponent`: Float, power function for base noise density thresholding [S1, unofficial].
*   `_FogCutOff`: Float, threshold value to remove low-density noise [S1, unofficial].
*   `_FogDetailStrength`: Float [0, 1], blend factor for detail noise [S1, unofficial].
*   `_DetailFogExponent`: Float, power function for detail noise [S1, unofficial].
*   `_DirectionalFallExponent`: Float, controls angle-based tinting [S1, unofficial].
*   `_ShadowStrength`: Float, intensity of shadow contribution [S1, unofficial].
*   `_ShadowReverseStrength`: Float, shadow strength when aligned with light [S1, unofficial].

**Algorithm Steps**

1.  **Ray-Sphere Intersection:**
    Calculate the intersection of the ray with the spherical volume. Determine `FrontHitPoint`, `FrontHitDistance`, `BackHitPoint`, and `Thickness`. If the ray misses the sphere, return `(float4)0` [S1, unofficial].

2.  **Occlusion Check:**
    Compute the occlusion flag using the HLSL `step` function: `hitOcclusionFlag = step(rayHit.FrontHitDistance, worldDepth)`. Note that HLSL `step(y, x)` returns `1` if `x >= y`, else `0` [S1, unofficial]. If `hitOcclusionFlag <= 0.0f`, the volume is occluded by geometry closer than the entry point; return `(float4)0` [S1, unofficial].

3.  **March Bounds Calculation:**
    Calculate `occludedDistance = worldDepth - rayHit.FrontHitDistance`.
    Determine `nearestCutoff = min(occludedDistance * 5.0f, rayHit.Thickness)`. The multiplier `5.0f` ensures marching past potential occluders [S1, unofficial].

4.  **Initialization:**
    *   `stepSize = nearestCutoff / stepCount`.
    *   `currPosition = (float3)0`.
    *   `distanceMarched = Hash13(rayOrigin * 1337.0f * sin(_Time.y)) * -stepSize * 0.1f`. This random offset reduces banding artifacts [S1, unofficial].
    *   `totalDistance = rayHit.FrontHitDistance`.
    *   `accumulation = 0.0f`.
    *   `shadowAccumulation = 0.0f`.
    *   `currStepSize = stepSize`.
    *   `takingSmallSteps = 0`.

5.  **Lighting Tint Calculation:**
    *   `dotRaySun = pow(saturate(dot(rayDirection, light.direction)), _DirectionalFallExponent)`.
    *   Calculate `lightColor` and `fogColor` based on `dotRaySun` and light parameters [S1, unofficial].

6.  **Fade Parameters:**
    *   `edgeFadeStart = sphereRadius - _FogFadeEdge`.
    *   `yFadeStart = _FogMaxY - _FogFadeY` [S1, unofficial].

7.  **Raymarch Loop:**
    Iterate `i` from `0` to `stepCount - 1` (using `UNITY_LOOP` to prevent unrolling) [S1, unofficial]:

    *   **Step 1: Advance Ray:**
        `totalDistance += currStepSize`.
        `distanceMarched += currStepSize`.
        `currPosition = rayHit.FrontHitPoint + (rayDirection * distanceMarched)` [S1, unofficial].

    *   **Step 2: Calculate Fade Factors:**
        `distToOrigin = distance(currPosition, sphereOrigin)`.
        `edgeFade = 1.0f - saturate((distToOrigin - edgeFadeStart) / _FogFadeEdge)`.
        `yFade = 1.0f - saturate((currPosition.y - yFadeStart) / _FogFadeY)`.
        `proximityFade = saturate(totalDistance / _FogProximityFade)` [S1, unofficial].

    *   **Step 3: Sample Fog Density:**
        *   **Base Fog:**
            `fogUVW = (currPosition.xyz + (_FogSpeed.xyz * _Time.y)) * _FogTiling.xyz`.
            `fog = pow(SAMPLE_TEXTURE3D(_NoiseTexture, sampler_NoiseTexture, fogUVW).r, _FogExponent)`.
            `fog = saturate((fog - _FogCutOff) / (1.0f - fog))` [S1, unofficial].
        *   **Detail Fog:**
            `detailFogUVW = (currPosition.xyz + (_FogSpeed.xyz * _DetailFogSpeedModifier * _Time.y)) * _DetailFogTiling.xyz`.
            `fogDetail = pow(SAMPLE_TEXTURE3D(_NoiseTexture, sampler_NoiseTexture, detailFogUVW), _DetailFogExponent)`.
            `fog = (fog * (1.0f - _FogDetailStrength)) + (_FogDetailStrength * ((fogDetail.r * 0.6f) + (fogDetail.b * 0.25f) + (fogDetail.a * 0.15f)))` [S1, unofficial].

    *   **Step 4: Adaptive Stepping:**
        If `fog > 0.1f` and `takingSmallSteps < 1`:
        `currStepSize = stepSize * 0.2f`.
        `distanceMarched -= currStepSize * 4.0f`.
        `takingSmallSteps = 1`.
        `continue` to next iteration.
        *Note: The step size is reduced but never returns to full size, prioritizing near-field detail [S1, unofficial].*

    *   **Step 5: Sample Shadow:**
        `shadow = MainLightShadow(TransformWorldToShadowCoord(currPosition), currPosition, 1.0f, _MainLightOcclusionProbes)` [S1, unofficial].

    *   **Step 6: Accumulate:**
        Apply fades: `fog *= yFade * edgeFade * proximityFade`.
        `accumulation += fog * currStepSize`.
        `shadowAccumulation += currStepSize - (shadow * currStepSize)` [S1, unofficial].

8.  **Finalize Accumulation:**
    `totalAccumulation = saturate(accumulation / distanceMarched) * _FogDensity`.
    This normalizes accumulated density by distance marched, creating a stylized even distribution [S1, unofficial].

9.  **Finalize Shadow:**
    `totalShadow = 1.0f - (saturate(shadowAccumulation / distanceMarched) * lerp(_ShadowStrength * _ShadowReverseStrength, _ShadowStrength, dotRaySun))` [S1, unofficial].

10. **Output:**
    `totalLighting = lightColor * totalShadow`.
    `ambientLighting = lightColor * 0.1f`.
    Return `float4(fogColor.rgb * max(totalLighting, ambientLighting), fogColor.a * saturate(accumulation))` [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volumetric_fog(ray_origin, ray_direction, world_depth, sphere_origin, sphere_radius, light_direction, noise_texture, time_y):
    # 1. Ray-Sphere Intersection
    hit = ray_sphere_intersect(ray_origin, ray_direction, sphere_origin, sphere_radius)
    if hit is None or hit.thickness == 0:
        return (0.0, 0.0, 0.0, 0.0)

    # 2. Occlusion Check
    # HLSL step(y, x) returns 1 if x >= y else 0
    hit_occlusion_flag = 1.0 if hit.front_hit_distance <= world_depth else 0.0
    if hit_occlusion_flag <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)

    # 3. March Bounds
    occluded_distance = world_depth - hit.front_hit_distance
    nearest_cutoff = min(occluded_distance * 5.0, hit.thickness)
    step_count = 50
    step_size = nearest_cutoff / step_count

    # 4. Initialization
    curr_position = (0.0, 0.0, 0.0)
    total_distance = hit.front_hit_distance
    distance_marched = hash_13(ray_origin * 1337.0 * sin(time_y)) * -step_size * 0.1
    accumulation = 0.0
    shadow_accumulation = 0.0
    curr_step_size = step_size
    taking_small_steps = 0

    # 5. Lighting Tint
    dot_ray_sun = pow(max(0.0, dot(ray_direction, light_direction)), _DirectionalFallExponent)
    light_color = lerp(lerp((1.0, 1.0, 1.0), light.color, _LightContribution), lerp((1.0, 1.0, 1.0), light.color, _DirectionalLightContribution), dot_ray_sun)
    fog_color = lerp(_FogColor, _DirectionalFogColor, dot_ray_sun)

    # Fade Parameters
    edge_fade_start = sphere_radius - _FogFadeEdge
    y_fade_start = _FogMaxY - _FogFadeY

    # 7. Raymarch Loop
    for i in range(step_count):
        # Step 1: Advance Ray
        total_distance += curr_step_size
        distance_marched += curr_step_size
        curr_position = hit.front_hit_point + (ray_direction * distance_marched)

        # Step 2: Fade Factors
        dist_to_origin = distance(curr_position, sphere_origin)
        edge_fade = 1.0 - saturate((dist_to_origin - edge_fade_start) / _FogFadeEdge)
        y_fade = 1.0 - saturate((curr_position.y - y_fade_start) / _FogFadeY)
        proximity_fade = saturate(total_distance / _FogProximityFade)

        # Step 3: Sample Fog
        fog_uvw = (curr_position + (_FogSpeed * time_y)) * _FogTiling
        fog = pow(sample_3d(noise_texture, fog_uvw).r, _FogExponent)
        fog = saturate((fog - _FogCutOff) / (1.0 - fog))

        detail_fog_uvw = (curr_position + (_FogSpeed * _DetailFogSpeedModifier * time_y)) * _DetailFogTiling
        fog_detail = pow(sample_3d(noise_texture, detail_fog_uvw), _DetailFogExponent)
        fog = (fog * (1.0 - _FogDetailStrength)) + (_FogDetailStrength * ((fog_detail.r * 0.6) + (fog_detail.b * 0.25) + (fog_detail.a * 0.15)))

        # Step 4: Adaptive Stepping
        if fog > 0.1 and taking_small_steps < 1:
            curr_step_size = step_size * 0.2
            distance_marched -= curr_step_size * 4.0
            taking_small_steps = 1
            continue

        # Step 5: Shadow
        shadow = sample_shadow(curr_position)

        # Step 6: Accumulate
        fog *= y_fade * edge_fade * proximity_fade
        accumulation += fog * curr_step_size
        shadow_accumulation += curr_step_size - (shadow * curr_step_size)

    # 8. Finalize Accumulation
    total_accumulation = saturate(accumulation / distance_marched) * _FogDensity

    # 9. Finalize Shadow
    total_shadow = 1.0 - (saturate(shadow_accumulation / distance_marched) * lerp(_ShadowStrength * _ShadowReverseStrength, _ShadowStrength, dot_ray_sun))

    # 10. Output
    total_lighting = light_color * total_shadow
    ambient_lighting = light_color * 0.1
    final_color = fog_color.rgb * max(total_lighting, ambient_lighting)
    final_alpha = fog_color.a * saturate(accumulation)

    return (final_color.r, final_color.g, final_color.b, final_alpha)
```

## Subtopics

### [Stylized Volumetric Fog Accumulator](25037-stylized-volumetric-fog-accumulator.md)
A fog rendering technique that uses a stylized accumulator to maintain even density distribution across the scene, avoiding density hotspots in the distance that occur with realistic accumulators when mapping fog below the camera. It sets itself apart from standard volumetric approaches by prioritizing visual consistency over physical accuracy in density falloff, specifically addressing the issue where increasing particulate density to fill space below the camera creates unnatural bright spots far away.

## Operating characteristics
*   **Time Complexity:** Linear with respect to `stepCount` (typically 50). The adaptive stepping logic may increase the number of steps taken in high-density regions due to the "step back" mechanism, but `stepCount` remains the upper bound [S1, unofficial].
*   **Memory Complexity:** Constant. Requires storage for the 3D noise texture and a few scalar accumulators per pixel [S1, unofficial].
*   **Performance:** Reported to have no performance issues on 10-year-old hardware [S1, unofficial].
*   **Strengths:** Ensures consistent visual fog density regardless of camera height relative to the volume; avoids the "empty sky" problem when looking down from above the fog layer; reduces banding via random offset and adaptive stepping [S1, unofficial].
*   **Limitations:** Not physically accurate; the adaptive stepping never returns to full step size, potentially sacrificing far-field performance for near-field detail; relies on specific HLSL functions (`step`, `UNITY_LOOP`) and Unity-specific APIs (`MainLightShadow`, `TransformWorldToShadowCoord`) [S1, unofficial].
*   **When to use:** Real-time stylized fog where visual consistency and performance are prioritized over physical accuracy, especially in scenes with varying camera heights relative to the fog volume [S1, unofficial].
*   **When not to use:** Physically based rendering pipelines requiring accurate light transport; scenes where far-field fog detail is critical and near-field detail is less important [S1, unofficial].

## Background
Originated from a blog post by Vertex Fragment describing a custom URP render pass for volumetric fog [S1, unofficial]. The method draws inspiration from techniques described in "Volumetric Fog and Lighting" in GPU Pro 6 and "The Real-Time Volumetric Cloudscapes of Horizon Zero Dawn" presentation, particularly regarding adaptive stepping [S1, unofficial]. The specific parameters and "stylized" accumulation approach were refined through experimentation to address visual artifacts in standard accumulators [S1, unofficial].

## Sources
[S1] Rendering Volumetric Fog Using Custom URP Render Pass · Vertex Fragment, https://www.vertexfragment.com/ramblings/urp-volumetric-fog/, fetched 2026-10-31 (unofficial)
