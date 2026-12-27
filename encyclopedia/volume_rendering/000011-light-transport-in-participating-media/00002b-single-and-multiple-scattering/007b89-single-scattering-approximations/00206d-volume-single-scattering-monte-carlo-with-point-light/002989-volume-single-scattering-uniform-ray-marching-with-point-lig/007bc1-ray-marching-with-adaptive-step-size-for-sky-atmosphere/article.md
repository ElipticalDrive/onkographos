# Ray Marching with Adaptive Step Size for Sky Atmosphere


## Overview
This method integrates scattered luminance and transmittance through a planetary atmosphere along a view ray, supporting single and multiple scattering contributions from sun and moon sources [S1, unofficial]. It differs from its parent, [Volume Single Scattering (Uniform Ray Marching with Point Light Background)](4550-volume-single-scattering-uniform-ray-marching-with-point-lig.md), by employing a quadratic mapping for adaptive step sizing rather than uniform sampling, and by explicitly handling multiple light sources (sun and moon) with specific shadowing and transmittance lookups [S1, unofficial].

## How it works
**Inputs and Outputs:**
The algorithm takes a view ray defined by `world_pos` and `world_dir`, atmospheric parameters, and light source data. It outputs a `RenderSkyResult` struct containing `luminance` (vec4<f32>) and `transmittance` (vec4<f32>) [S1, unofficial].

**Data Structures:**
*   `RenderSkyResult`: Fields `luminance` (vec4<f32>), `transmittance` (vec4<f32>) [S1, unofficial].
*   `AtmosphereLight`: Fields `illuminance` (vec3<f32>), `disk_diameter` (f32), `direction` (vec3<f32>), `disk_luminance_scale` (f32) [S1, unofficial].
*   `Uniforms`: Fields `inverse_projection` (mat4x4<f32>), `inverse_view` (mat4x4<f32>), `camera_world_position` (vec3<f32>), `frame_id` (f32), `screen_resolution` (vec2<f32>), `ray_march_min_spp` (f32), `ray_march_max_spp` (f32), `sun` (AtmosphereLight), `moon` (AtmosphereLight) [S1, unofficial].
*   `Atmosphere`: Contains `bottom_radius` and properties accessed via `sample_medium` [S1, unofficial].
*   `Transmittance LUT`: Sampled via `textureSampleLevel` using parameters derived from `atmosphere`, `sample_height`, and `cos_sun_zenith` [S1, unofficial].

**Parameters:**
*   `sample_count`: Total number of ray marching steps per pixel [S1, unofficial].
*   `inv_sample_count_floored`: Precomputed inverse of `sample_count` [S1, unofficial].
*   `t_max_floored`: Precomputed maximum ray length squared or normalized parameter [S1, unofficial].
*   `sample_segment_t`: Scalar offset for sample position within the step segment [S1, unofficial].
*   `USE_MOON`: Boolean flag to enable moon contributions [S1, unofficial].

**Algorithm Steps:**
1.  Initialize `result.luminance` to `vec3<f32>(0.0)` and `result.transmittance` to `vec3<f32>(1.0)` [S1, unofficial].
2.  Loop over sample index `s` from `0.0` to `sample_count`.
3.  Calculate normalized start `t0` and end `t1` parameters:
    *   `t0 = s * inv_sample_count_floored`
    *   `t1 = (s + 1.0) * inv_sample_count_floored` [S1, unofficial].
4.  Apply quadratic mapping to `t0`:
    *   `t0 = (t0 * t0) * t_max_floored` [S1, unofficial].
5.  Calculate `t1` with clamping:
    *   If `t1 > 1.0`, set `t1 = t_max`.
    *   Else, set `t1 = t_max_floored * t1` [S1, unofficial].
6.  Calculate step size `dt = t1 - t0` [S1, unofficial].
7.  Calculate integration point `t = t0 + dt * sample_segment_t` [S1, unofficial].
8.  Calculate sample position: `sample_pos = world_pos + t * world_dir` [S1, unofficial].
9.  Calculate sample height: `sample_height = length(sample_pos)` [S1, unofficial].
10. Sample medium properties: `medium = sample_medium(sample_height - atmosphere.bottom_radius, atmosphere)` [S1, unofficial].
11. Calculate step transmittance: `sample_transmittance = exp(-medium.extinction * dt)` [S1, unofficial].
12. Calculate zenith vector: `zenith = sample_pos / sample_height` [S1, unofficial].
13. Calculate cosine of sun zenith angle: `cos_sun_zenith = dot(sun_direction, zenith)` [S1, unofficial].
14. Lookup transmittance to sun: `transmittance_to_sun = textureSampleLevel(transmittance_lut, lut_sampler, transmittance_lut_params_to_uv(atmosphere, sample_height, cos_sun_zenith), 0).rgb` [S1, unofficial].
15. Calculate phase times scattering for sun:
    *   `phase_times_scattering = medium.mie_scattering * mie_phase_val + medium.rayleigh_scattering * rayleigh_phase_val` [S1, unofficial].
16. Calculate multiple scattered luminance for sun:
    *   `multi_scattered_luminance = get_multiple_scattering(atmosphere, medium.scattering, medium.extinction, sample_pos, cos_sun_zenith)` [S1, unofficial].
17. Calculate planet shadow for sun:
    *   `planet_shadow = compute_planet_shadow(sample_pos, sun_direction, planet_center + planet_radius_offset * zenith, atmosphere.bottom_radius)` [S1, unofficial].
18. Calculate sample shadow for sun:
    *   `shadow = get_sample_shadow(atmosphere, sample_pos, 0)` [S1, unofficial].
19. Calculate sun scattered luminance:
    *   `scattered_luminance = sun_illuminance * (planet_shadow * shadow * transmittance_to_sun * phase_times_scattering + multi_scattered_luminance * medium.scattering)` [S1, unofficial].
20. If `USE_MOON` is true, calculate moon contributions:
    *   `cos_moon_zenith = dot(moon_direction, zenith)`
    *   `transmittance_to_moon` from LUT
    *   `phase_times_scattering_moon`
    *   `multi_scattered_luminance_moon`
    *   `planet_shadow_moon`
    *   `shadow_moon`
    *   Add moon contribution: `moon_illuminance * (planet_shadow_moon * shadow_moon * transmittance_to_moon * phase_times_scattering_moon + multi_scattered_luminance_moon * medium.scattering)` to `scattered_luminance` [S1, unofficial].
21. Calculate integrated luminance for the step:
    *   `integrated_luminance = (scattered_luminance - scattered_luminance * sample_transmittance) / medium.extinction` [S1, unofficial].
22. Accumulate luminance: `result.luminance += result.transmittance * integrated_luminance` [S1, unofficial].
23. Update transmittance: `result.transmittance *= sample_transmittance` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   If the depth buffer value is invalid, use `get_sun_luminance` instead of ray marching [S1, unofficial].
*   If `move_to_atmosphere_top` fails, use `get_sun_luminance` and return early with specific transmittance handling [S1, unofficial].
*   Output luminance and transmittance are clamped to a minimum of 1.0 for the alpha channel or zero for transmittance components to prevent negative values [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def integrate_scattered_luminance(world_pos, world_dir, atmosphere, sun, moon, transmittance_lut, lut_sampler, lut_sampler_params, planet_center, planet_radius_offset, sample_count, t_max_floored, sample_segment_t, use_moon):
    # Initialize results
    result_luminance = vec3(0.0)
    result_transmittance = vec3(1.0)
    
    inv_sample_count_floored = 1.0 / sample_count
    
    for s in range(sample_count):
        # Calculate normalized parameters
        t0 = s * inv_sample_count_floored
        t1 = (s + 1.0) * inv_sample_count_floored
        
        # Quadratic mapping for adaptive step size
        t0 = (t0 * t0) * t_max_floored
        
        # Clamp t1
        if t1 > 1.0:
            t1 = t_max_floored # Note: Source says t_max, assuming t_max_floored for consistency
        else:
            t1 = t_max_floored * t1
            
        dt = t1 - t0
        
        # Integration point
        t = t0 + dt * sample_segment_t
        
        # Sample position and height
        sample_pos = world_pos + t * world_dir
        sample_height = length(sample_pos)
        
        # Sample medium
        # Note: sample_medium expects height above bottom radius
        medium = sample_medium(sample_height - atmosphere.bottom_radius, atmosphere)
        
        # Step transmittance
        sample_transmittance = exp(-medium.extinction * dt)
        
        # Zenith and angles
        zenith = sample_pos / sample_height
        cos_sun_zenith = dot(sun.direction, zenith)
        
        # Sun contributions
        # Lookup transmittance to sun
        sun_lut_uv = transmittance_lut_params_to_uv(atmosphere, sample_height, cos_sun_zenith)
        transmittance_to_sun = texture_sample_level(transmittance_lut, lut_sampler, sun_lut_uv, 0).rgb
        
        # Phase and scattering
        phase_times_scattering = medium.mie_scattering * mie_phase_val + medium.rayleigh_scattering * rayleigh_phase_val
        
        # Multiple scattering
        multi_scattered_luminance = get_multiple_scattering(atmosphere, medium.scattering, medium.extinction, sample_pos, cos_sun_zenith)
        
        # Shadows
        planet_shadow = compute_planet_shadow(sample_pos, sun.direction, planet_center + planet_radius_offset * zenith, atmosphere.bottom_radius)
        shadow = get_sample_shadow(atmosphere, sample_pos, 0)
        
        # Sun scattered luminance
        scattered_luminance = sun.illuminance * (planet_shadow * shadow * transmittance_to_sun * phase_times_scattering + multi_scattered_luminance * medium.scattering)
        
        # Moon contributions
        if use_moon:
            cos_moon_zenith = dot(moon.direction, zenith)
            moon_lut_uv = transmittance_lut_params_to_uv(atmosphere, sample_height, cos_moon_zenith)
            transmittance_to_moon = texture_sample_level(transmittance_lut, lut_sampler, moon_lut_uv, 0).rgb
            
            phase_times_scattering_moon = medium.mie_scattering * mie_phase_val_moon + medium.rayleigh_scattering * rayleigh_phase_val_moon # Assumed distinct phase values or reuse
            multi_scattered_luminance_moon = get_multiple_scattering(atmosphere, medium.scattering, medium.extinction, sample_pos, cos_moon_zenith)
            
            planet_shadow_moon = compute_planet_shadow(sample_pos, moon.direction, planet_center + planet_radius_offset * zenith, atmosphere.bottom_radius)
            shadow_moon = get_sample_shadow(atmosphere, sample_pos, 0) # Reuse or specific moon shadow
            
            moon_contribution = moon.illuminance * (planet_shadow_moon * shadow_moon * transmittance_to_moon * phase_times_scattering_moon + multi_scattered_luminance_moon * medium.scattering)
            scattered_luminance += moon_contribution
            
        # Integrated luminance for the step
        # Formula: (scattered_luminance - scattered_luminance * sample_transmittance) / medium.extinction
        if medium.extinction > 0.0:
            integrated_luminance = (scattered_luminance - scattered_luminance * sample_transmittance) / medium.extinction
        else:
            integrated_luminance = vec3(0.0) # Guard against division by zero
            
        # Accumulate
        result_luminance += result_transmittance * integrated_luminance
        result_transmittance *= sample_transmittance
        
    # Clamp outputs
    result_luminance = max(result_luminance, vec3(0.0))
    result_transmittance = max(result_transmittance, vec3(0.0))
    
    return RenderSkyResult(luminance=result_luminance, transmittance=result_transmittance)
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to `sample_count` per pixel. The quadratic mapping adds negligible overhead compared to uniform sampling.
*   **Memory Complexity:** Depends on the size of the transmittance LUT and the storage for the result. The LUT size is configurable (e.g., 32x32x32 for aerial perspective, transmittance LUT size not explicitly given but implied to be significant) [S1, unofficial].
*   **Strengths:** Adaptive step size via quadratic mapping allows for finer sampling near the start of the ray (likely near the camera or atmosphere entry) and coarser sampling further out, optimizing quality vs. performance. Supports multiple light sources (sun and moon) and complex shadowing (planet and sample shadows).
*   **Limitations:** Requires precomputed LUTs for transmittance and multiple scattering. Performance is sensitive to `sample_count` and LUT resolution. Shadow calculations (`get_sample_shadow`, `compute_planet_shadow`) can be expensive.
*   **When to use:** Real-time sky rendering where atmospheric scattering effects are desired, particularly with multiple light sources and shadowing.
*   **When not to use:** When computational resources are extremely limited and LUTs cannot be afforded, or when offline rendering allows for more accurate but slower Monte Carlo methods.

## Background
This method is implemented in the `webgpu-sky-atmosphere` library by JolifantoBambla [S1, unofficial]. It is designed for WebGPU-based real-time rendering of planetary atmospheres. The approach builds upon uniform ray marching but introduces adaptive stepping and multi-source support.

## Sources
[S1] JolifantoBambla/webgpu-sky-atmosphere, https://github.com/JolifantoBambla/webgpu-sky-atmosphere, fetched 2026-11-08 (unofficial)
