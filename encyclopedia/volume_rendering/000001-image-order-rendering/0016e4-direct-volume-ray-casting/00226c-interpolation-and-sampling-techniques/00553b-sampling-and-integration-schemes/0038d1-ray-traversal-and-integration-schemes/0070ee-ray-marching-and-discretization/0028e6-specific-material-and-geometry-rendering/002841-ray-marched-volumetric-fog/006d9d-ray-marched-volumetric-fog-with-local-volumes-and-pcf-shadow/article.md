# Ray-marched Volumetric Fog with Local Volumes and PCF Shadows

Also called: HDR height fog, Volumetric Lighting and Height Fog, volumetric direct-light scattering

## Overview
This method renders HDR height fog and volumetric direct-light scattering by integrating exponential height density and up to 16 transformed box volumes along depth-bounded rays [S1, unofficial]. It distinguishes itself from surface-biased approaches by performing volume shadow lookups using hardware PCF at the actual sample point, eliminating light leakage through nearby blockers and removing the cost of repeating raster surface soft-shadow filters at every march step [S1, unofficial]. It operates as a full-resolution, fixed-step, single-scattering pass executed before TAA, bloom, and tone mapping [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Camera parameters (perspective, orthographic, or infinite-far), up to 16 local volume definitions (transformed boxes), scene light list (directional, point, spot), and HDR color buffer [S1, unofficial].
*   **Outputs:** Accumulated fog color and opacity per pixel, integrated into the HDR buffer [G].

**Data Structures**
*   **Local Volume:** A transformed box defined by a $4 \times 4$ affine transformation matrix and volume properties (extinction coefficient, albedo, scattering phase function parameters) [G]. The implementation rejects invalid volume transforms [S1, unofficial].
*   **Light List:** Contains directional, point, and spot lights sharing the scene’s attenuation and shadow maps [S1, unofficial].

**Algorithm Steps**
1.  **Ray Generation:** For each pixel, generate a ray based on the camera type (perspective, orthographic, or infinite-far) [S1, unofficial]. Determine the ray's near and far bounds using depth-bounded integration [S1, unofficial].
2.  **Ray Marching:** Discretize the ray into fixed steps [S1, unofficial].
3.  **Sample Point Calculation:** For each step, calculate the sample position at the segment midpoint between the current and next step boundary [S1, unofficial].
4.  **Height Density Integration:** Evaluate the exponential height density at the sample point [S1, unofficial].
5.  **Local Volume Intersection:** Check the sample point against all active local volumes (up to 16) [S1, unofficial]. Use ray–box interval tests to determine if the sample lies within a volume [S1, unofficial]. Preserve thin-volume extinction between march samples by integrating over the ray segment length inside the volume [S1, unofficial]. If the sample is inside a volume, compute the additive extinction and scattering contribution using the volume's properties [S1, unofficial].
6.  **Lighting Evaluation:** For each light in the scene, calculate the light direction and distance to the sample point [S1, unofficial]. Apply light attenuation [S1, unofficial]. Perform a hardware PCF shadow lookup using the shadow map associated with the light [S1, unofficial]. Sample the shadow map at the actual 3D sample point projected into light space, without applying surface-normal or depth offsets [S1, unofficial]. This prevents light leakage through nearby blockers [S1, unofficial]. Apply the Henyey–Greenstein phase function for scattering towards the camera [S1, unofficial].
7.  **Sanitization:** Ensure all color and albedo values are finite; sanitize non-finite values [S1, unofficial].
8.  **Accumulation:** Integrate the scattered light and accumulated extinction along the ray [S1, unofficial].

**Formulas**
*   **Exponential Height Density:** $\rho(h) = \rho_0 e^{-h/H}$, where $h$ is height, $\rho_0$ is sea-level density, and $H$ is scale height [S1, unofficial].
*   **Beer-Lambert Attenuation:** $T = e^{-\int \sigma_t(s) ds}$, where $\sigma_t$ is the extinction coefficient [S1, unofficial].
*   **Henyey-Greenstein Phase Function:** $p(\theta) = \frac{1-g^2}{4\pi (1+g^2-2g\cos\theta)^{3/2}}$, where $g$ is the anisotropy factor and $\theta$ is the scattering angle [S1, unofficial].

**Parameters**
*   **Max Local Volumes:** 16 [S1, unofficial].
*   **Steps:** Fixed number (e.g., 48) [S1, unofficial].
*   **Sample Position:** Segment midpoint [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Light Leakage:** Surface-biased shadow lookups cause light leakage through nearby blockers [S1, unofficial].
*   **Invalid Transforms:** Invalid volume transforms must be rejected to prevent artifacts [S1, unofficial].
*   **Non-Finite Values:** Non-finite colors or albedos must be sanitized [S1, unofficial].
*   **TAA History:** Fog has no dedicated history buffer for TAA [S1, unofficial].
*   **Blended Surfaces:** Blended surfaces use opaque depth rather than separate per-layer fog distances [S1, unofficial].
*   **Soft Shadows:** Wide raster soft-shadow filtering does not apply to the fog pass [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_fog_pass(camera, local_volumes, lights, hdr_buffer):
    # Initialize output buffer
    output = [[vec3(0.0), 0.0] for _ in range(hdr_buffer.width * hdr_buffer.height)]
    
    for y in range(hdr_buffer.height):
        for x in range(hdr_buffer.width):
            ray = camera.generate_ray(x, y)
            near_t = camera.near_plane
            far_t = camera.far_plane
            num_steps = 48
            step_size = (far_t - near_t) / num_steps
            
            acc_color = vec3(0.0)
            acc_opacity = 0.0
            
            for step in range(num_steps):
                t_start = near_t + step * step_size
                t_end = near_t + (step + 1) * step_size
                t_mid = (t_start + t_end) / 2.0
                sample_pos = ray.origin + ray.direction * t_mid
                
                if t_mid > far_t:
                    break
                    
                extinction = 0.0
                
                # 1. Height Fog Extinction
                height_density = exp(-sample_pos.y / 10.0) # [G] standard exponential height falloff
                segment_length = step_size
                extinction += height_density * segment_length
                
                # 2. Local Volume Extinction
                for volume in local_volumes:
                    t_min, t_max = ray_box_interval(ray, t_start, t_end, volume.transform)
                    if t_min < t_max:
                        interval_length = t_max - t_min
                        extinction += volume.extinction_coefficient * interval_length
                
                transmission = exp(-extinction)
                
                scattered_light = vec3(0.0)
                for light in lights:
                    light_dir = normalize(light.position - sample_pos)
                    light_dist = length(light.position - sample_pos)
                    attenuation = light.attenuation(light_dist)
                    
                    light_space_pos = light.view_matrix * sample_pos
                    shadow = hardware_pcf_shadow_lookup(light.shadow_map, light_space_pos)
                    
                    phase = heney_greenstein_phase(ray.direction, light_dir, light.anisotropy)
                    
                    scattered_light += light.color * attenuation * shadow * phase * volume.albedo
                    
                acc_color += scattered_light * transmission * (1.0 - acc_opacity)
                acc_opacity += (1.0 - transmission) * (1.0 - acc_opacity)
                
            output[y * hdr_buffer.width + x] = [acc_color, acc_opacity]
    return output

def ray_box_interval(ray, t_min, t_max, transform):
    # [G] Standard slab method for ray-box intersection
    inv_dir = vec3(1.0) / ray.direction
    box_min = transform[0:3, 3]
    box_max = transform[0:3, 3] + transform[0:3, 0:3]
    t1 = (box_min.x - ray.origin.x) * inv_dir.x
    t2 = (box_max.x - ray.origin.x) * inv_dir.x
    tmin = min(t1, t2); tmax = max(t1, t2)
    t1 = (box_min.y - ray.origin.y) * inv_dir.y
    t2 = (box_max.y - ray.origin.y) * inv_dir.y
    tmin = max(tmin, min(t1, t2)); tmax = min(tmax, max(t1, t2))
    t1 = (box_min.z - ray.origin.z) * inv_dir.z
    t2 = (box_max.z - ray.origin.z) * inv_dir.z
    tmin = max(tmin, min(t1, t2)); tmax = min(tmax, max(t1, t2))
    if tmax < tmin or tmax < t_min or tmin > t_max:
        return -1.0, -1.0
    return max(t_min, tmin), min(t_max, tmax)

def hardware_pcf_shadow_lookup(shadow_map, light_space_pos):
    # [G] Standard hardware PCF sampling
    return shadow_map.sample_pcf(light_space_pos.xy / light_space_pos.w, light_space_pos.z)

def heney_greenstein_phase(view_dir, light_dir, g):
    cos_theta = dot(view_dir, light_dir)
    return (1.0 - g**2) / (4.0 * 3.14159 * (1.0 + g**2 - 2.0 * g * cos_theta)**1.5)
```

## Subtopics

### Ray-marched Volumetric Fog
The parent technique that traces rays through a participating medium to simulate light absorption and scattering. Choose this when you need general volumetric effects like fog, smoke, or clouds. [Ray-marched Volumetric Fog](4248-ray-marched-volumetric-fog.md)

### Ray-marched Volumetric Fog with Local Volumes and PCF Shadows
This specific implementation adds support for discrete, transformed box volumes and uses hardware PCF for shadows at the sample point. Choose this when you need efficient, artifact-free shadows for local volumetric objects like fog planes or light shafts. [Ray-marched Volumetric Fog with Local Volumes and PCF Shadows](4249-ray-marched-volumetric-fog-with-local-volumes-and-pcf-shadows.md)

## Operating characteristics
*   **Time Complexity:** Scales with pixels, steps, lights, and volumes. Direct-light evaluation visits every uploaded scene light at each occupied march step without clustered culling [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** On Apple M3 Max, 640×480 resolution, 48 steps, 60 timed frames: 4.18 ms/frame with fog, 2.68 ms disabled [S1, unofficial]. The previous surface-shadow lookup measured 8.36 ms with fog, showing a significant performance improvement [S1, unofficial].
*   **Strengths:** Eliminates light leakage from nearby blockers; removes the cost of repeating raster soft-shadow filters; supports various camera types and HDR post-processing [S1, unofficial].
*   **Limitations:** Single scattering only; no dedicated TAA history for fog; scaling with lights and volumes can be expensive without culling; wide raster soft-shadow filtering is not applicable [S1, unofficial].
*   **When to Use:** When high-quality, artifact-free volumetric shadows are needed for local fog volumes and height fog, and performance is acceptable for the target resolution and light count [S1, unofficial].

## Background
This method was implemented in ParadiseEngine, as documented in `src/Paradise.Rendering.Pbr/FOG.md` [S1, unofficial]. It was introduced in pull request #278, authored by `quabug` and reviewed by `opencara` in September 2026 [S1, unofficial]. The implementation was validated with 110 passed tests in the full PBR suite and 15 focused fog tests, covering Beer-Lambert attenuation, height falloff, depth clipping, and various volume types [S1, unofficial]. It is enabled via scene settings and the `rendering.fog` engine switch [S1, unofficial].

## Sources
[S1] Add volumetric lighting and height fog, https://github.com/ParadiseEngine/ParadiseEngine/pull/278, fetched 2026-10-29 (unofficial)
