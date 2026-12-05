# GsplatVolumeLighting

Also called: Gaussian Splat Volume Ray Marching, Volume Occlusion for 3DGS

## Overview
GsplatVolumeLighting is a volume lighting and occlusion technique for 3D Gaussian Splatting that ray-marches through a 3D density texture to compute transmittance for shadow and volume occlusion, combined with per-light attenuation and diffuse shading [S1, unofficial]. It differs from standard 3DGS rendering by replacing view-dependent color with a physically-based lighting model that accounts for volumetric shadows, allowing splats to cast and receive shadows from a defined density volume [S1, unofficial]. It builds on [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) but diverges in its attribute representation, using view-independent scalar density attributes for occlusion rather than just opacity [G].

## How it works

### Inputs and Outputs
**Inputs:**
*   **Splat Data:** Per-splat center position, normal, and view direction [S1, unofficial].
*   **Light Data:** Up to 4 lights, each with type (directional, point, spot), position/direction, color, and attenuation parameters [S1, unofficial].
*   **Volume Data:** A 3D texture (`_GsplatVolumeDensity`) storing density information [S1, unofficial].
*   **Parameters:**
    *   `_GsplatVolumeOcclusionParams`: `float4` packing `(x)` optical-depth scale, `(y)` sample steps, `(z)` start distance [S1, unofficial].
    *   `_GsplatVolumeBoundsMin/Max`: `float4` defining axis-aligned volume bounds in local space [S1, unofficial].
    *   `_GsplatVolumeBoundsInvSize`: `float4` containing inverse dimensions of the volume bounds [S1, unofficial].
    *   `_GsplatVolumeAmbientColor`: `float3` ambient color [S1, unofficial].
    *   `_GsplatVolumeLightingParams`: `float4` packing `(y)` ambient multiplier, `(z)` direct lighting multiplier [S1, unofficial].
    *   `_GsplatVolumeLightColors`: Array of `float3` light colors [S1, unofficial].
    *   `_GsplatVolumeEnabled`: Integer flag (0 or 1) to enable/disable the feature [S1, unofficial].

**Outputs:**
*   Final lit color for the splat, computed as `max(ambient + direct, 0.0)` [S1, unofficial].

### Data Structures
*   **_GsplatVolumeDensity:** A `sampler3D` texture. The R8 channel encodes $\sqrt{\text{normalized optical depth}}$ [S1, unofficial].
*   **_GsplatVolumeOcclusionParams:** `float4` where:
    *   `x`: Optical-depth scale (0 disables occlusion) [S1, unofficial].
    *   `y`: Number of sample steps (clamped to [1, 24]) [S1, unofficial].
    *   `z`: Start distance for the ray march [S1, unofficial].
*   **_GsplatVolumeBoundsMin/Max:** `float4` defining the AABB of the volume in local space [S1, unofficial].
*   **_GsplatVolumeBoundsInvSize:** `float4` containing $1 / (\text{BoundsMax} - \text{BoundsMin})$ for each axis [S1, unofficial].

### Algorithm Steps

1.  **Enable Check:** If `_GsplatVolumeEnabled == 0`, return 1.0 [S1, unofficial].
2.  **Light Direction Transformation:** Transform the light direction to local space using `_GsplatVolumeWorldToLocal`, normalize it, and return 1.0 if length $\le 10^{-6}$ [S1, unofficial].
3.  **Ray-Box Intersection:** Compute `directionSign` via `lerp(-1.0, 1.0, step(0.0, direction))`, clamp direction magnitude to $10^{-5}$ to prevent division by zero, compute entry (`t0`) and exit (`t1`) distances against `BoundsMin` and `BoundsMax`, and return `max(0.0, min(farDistance.x, min(farDistance.y, farDistance.z)))` as the ray length limit [S1, unofficial].
4.  **Light Type Adjustment:** For point lights (`lightPosition.w > 0.5`), clamp the ray length to the Euclidean distance from `localCenter` to the light position [S1, unofficial].
5.  **Usable Length Calculation:** `usableLength = rayLength - startDistance`. If `usableLength <= 10^{-5}`, return transmittance 1.0 [S1, unofficial].
6.  **Sampling Configuration:** `sampleCount = clamp((int)round(_GsplatVolumeOcclusionParams.y), 1, 24)`. Compute `stepLength = usableLength / sampleCount` [S1, unofficial].
7.  **Initialization:** Initialize UVW coordinates at the midpoint of the first step:
    $$ \text{uvw} = (\text{localCenter} + \text{localDirection} \cdot (\text{startDistance} + 0.5 \cdot \text{stepLength}) - \text{boundsMin}) \cdot \text{invSize} $$
    Compute step delta:
    $$ \text{uvwStep} = \text{localDirection} \cdot \text{stepLength} \cdot \text{invSize} $$
    Initialize `opticalDepth = 0.0` [S1, unofficial].
8.  **Ray Marching Loop:** Loop `sampleIndex` from 0 to `sampleCount - 1`. Break if `sampleIndex >= sampleCount` or `accumulated opticalDepth >= GSPLAT_VOLUME_OPAQUE_DEPTH`. Skip samples where UVW coordinates are outside $[0, 1]$ bounds. Sample the R8 channel of `_GsplatVolumeDensity` at `uvw`. Let $d_i$ be the sampled value. Add $d_i^2$ to `opticalDepth`. Advance `uvw += uvwStep` [S1, unofficial].
9.  **Transmittance Calculation:** Compute transmittance $T$:
    $$ T = \exp(-\text{strength} \cdot \text{opticalDepth}) $$
    where `strength` is `_GsplatVolumeOcclusionParams.x` and `opticalDepth` is the sum of squared samples [S1, unofficial]. If $T < \exp(-8.0)$, treat as fully opaque (transmittance 0.0) [S1, unofficial].
10. **Lighting Evaluation:** Transform splat center to world space. Transform and normalize the normal. Flip the normal if $\text{dot}(\text{worldNormal}, \text{viewDirection}) < 0.0$. Compute ambient:
    $$ \text{ambient} = \text{_GsplatVolumeAmbientColor.rgb} \cdot \text{_GsplatVolumeLightingParams.y} $$
    Initialize `direct = 0.0`. For each light (max 4): compute vector to light (`toLight`) and distance. Compute attenuation: for directional lights (`lightType < 0.5`), `attenuation = 1.0`; for point/spot lights, compute `distanceSquared`, `normalizedDistanceSquared = distanceSquared * lightDirection.w`, `rangeFade = saturate(1.0 - normalizedDistanceSquared^2)`, `attenuation = rangeFade^2 / distanceSquared`. Apply spot cone falloff if `lightType > 1.5`: `spotCosine = dot(lightDirection.xyz, -toLight)`, `spot = saturate((spotCosine - spotParams.x) * spotParams.y)`, `attenuation *= spot^2`. Compute visibility using the transmittance $T$ calculated in step 9. Add to direct:
    $$ \text{direct} += \text{_GsplatVolumeLightColors[lightIndex].rgb} \cdot (\text{irradiance} \cdot \text{visibility}) $$
    where `irradiance` includes the attenuation and normal dot product (diffuse shading) [S1, unofficial].
11. **Final Output:** Scale `direct` by `_GsplatVolumeLightingParams.z`. Return `max(ambient + direct, 0.0)` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gsplat_volume_lighting(splat_center, splat_normal, view_direction, lights, volume_texture, params):
    """
    Computes volume lighting and occlusion for a single 3D Gaussian splat.
    
    Args:
        splat_center: float3, center of the splat in local space.
        splat_normal: float3, normal of the splat in local space.
        view_direction: float3, view direction vector.
        lights: list of dicts, each containing 'type', 'position', 'direction', 'color', 'attenuation_params'.
        volume_texture: sampler3D, the density texture.
        params: dict containing _GsplatVolumeOcclusionParams, _GsplatVolumeBoundsMin, 
                _GsplatVolumeBoundsMax, _GsplatVolumeBoundsInvSize, _GsplatVolumeAmbientColor,
                _GsplatVolumeLightingParams, _GsplatVolumeEnabled, inv_view_matrix.
                
    Returns:
        float3, the final lit color.
    """
    if params['_GsplatVolumeEnabled'] == 0:
        return 1.0

    ambient = params['_GsplatVolumeAmbientColor'].rgb * params['_GsplatVolumeLightingParams'].y
    direct = 0.0
    
    # Transform splat center to world space [G]
    world_center = local_to_world(splat_center, params['view_matrix'])
    world_normal = normalize(local_to_world_normal(splat_normal, params['inv_transpose_view_matrix']))
    
    if dot(world_normal, view_direction) < 0.0:
        world_normal = -world_normal
        
    for light in lights:
        # Transform light direction to local space [G]
        local_dir = world_to_local(light['direction'], params['inv_view_matrix'])
        local_dir = normalize(local_dir)
        
        if length(local_dir) <= 1e-6:
            continue

        # Ray-Box Intersection
        direction_sign = lerp(-1.0, 1.0, step(0.0, local_dir))
        direction = local_dir * direction_sign
        direction = clamp(direction, 1e-5, 1e5) # Clamp magnitude to prevent div by zero [G]
        
        t0 = (params['_GsplatVolumeBoundsMin'] - splat_center) / direction
        t1 = (params['_GsplatVolumeBoundsMax'] - splat_center) / direction
        
        t_near = max(min(t0.x, t1.x), min(t0.y, t1.y), min(t0.z, t1.z))
        t_far = min(max(t0.x, t1.x), max(t0.y, t1.y), max(t0.z, t1.z))
        
        ray_length = max(0.0, min(t_far.x, min(t_far.y, t_far.z)))
        
        # Point light adjustment
        if light['position'].w > 0.5:
            dist_to_light = length(light['position'] - splat_center)
            ray_length = min(ray_length, dist_to_light)
            
        usable_length = ray_length - params['_GsplatVolumeOcclusionParams'].z
        if usable_length <= 1e-5:
            continue
            
        sample_count = clamp(round(params['_GsplatVolumeOcclusionParams'].y), 1, 24)
        step_length = usable_length / sample_count
        
        # Initialize UVW
        start_pos = splat_center + local_dir * (params['_GsplatVolumeOcclusionParams'].z + 0.5 * step_length)
        uvw = (start_pos - params['_GsplatVolumeBoundsMin']) * params['_GsplatVolumeBoundsInvSize']
        uvw_step = local_dir * step_length * params['_GsplatVolumeBoundsInvSize']
        
        optical_depth = 0.0
        for i in range(sample_count):
            if optical_depth >= 8.0: # GSPLAT_VOLUME_OPAQUE_DEPTH
                break
                
            if 0.0 <= uvw.x <= 1.0 and 0.0 <= uvw.y <= 1.0 and 0.0 <= uvw.z <= 1.0:
                d_i = texture(volume_texture, uvw).r
                optical_depth += d_i * d_i
                
            uvw += uvw_step
            
        strength = params['_GsplatVolumeOcclusionParams'].x
        transmittance = exp(-strength * optical_depth)
        
        # Lighting Evaluation
        to_light = light['position'] - world_center
        distance = length(to_light)
        
        # Attenuation
        if light['type'] == 'directional':
            attenuation = 1.0
        else:
            distance_squared = distance * distance
            normalized_distance_squared = distance_squared * light['attenuation_params'].w
            range_fade = saturate(1.0 - normalized_distance_squared * normalized_distance_squared)
            attenuation = (range_fade * range_fade) / distance_squared
            
        # Spot falloff
        if light['type'] == 'spot':
            spot_cosine = dot(light['direction'], -normalize(to_light))
            spot = saturate((spot_cosine - light['spot_params'].x) * light['spot_params'].y)
            attenuation *= spot * spot
            
        # Visibility
        visibility = transmittance
        
        # Irradiance (simplified diffuse)
        irradiance = max(dot(world_normal, normalize(to_light)), 0.0) * attenuation
        
        direct += light['color'].rgb * irradiance * visibility
        
    direct *= params['_GsplatVolumeLightingParams'].z
    return max(ambient + direct, 0.0)

def world_to_local(dir, inv_view_mat):
    """Transform direction from world to local space [G]."""
    return normalize(inv_view_mat @ dir)

def local_to_world(pos, view_mat):
    """Transform position from local to world space [G]."""
    return view_mat @ pos

def local_to_world_normal(norm, inv_transpose_view_mat):
    """Transform normal from local to world space [G]."""
    return normalize(inv_transpose_view_mat @ norm)
```

### Parameters and Typical Values
*   **_GsplatVolumeOcclusionParams.y (sample steps):** Clamped to [1, 24]. Typical value not specified, but 24 is the max [S1, unofficial].
*   **GSPLAT_VOLUME_OPAQUE_DEPTH:** Constant 8.0 [S1, unofficial].
*   **_GsplatVolumeOcclusionParams.x (optical-depth scale):** 0 disables occlusion [S1, unofficial].

### Edge Cases and Pitfalls
*   **Division by Zero:** Ray-box intersection can divide by zero if ray direction is zero. Mitigated by clamping direction magnitude to $10^{-5}$ [S1, unofficial].
*   **Over-marching:** Marching into fully opaque regions wastes compute. Mitigated by early exit when `opticalDepth >= GSPLAT_VOLUME_OPAQUE_DEPTH / strength` [S1, unofficial].
*   **Back-facing Lights:** Out-of-range or back-facing lights can trigger expensive shadow marches. Mitigated by skipping transmittance calculation when irradiance $\le 0.0$ [S1, unofficial].
*   **UVW Bounds:** Samples outside $[0, 1]$ UVW bounds are skipped to prevent texture fetch errors [S1, unofficial].

## Subtopics

### Duplex-GS
A method that uses two sets of Gaussians for different purposes, diverging from the single-set approach of standard 3DGS and GsplatVolumeLighting. Choose when you need to separate geometry and appearance details. [Duplex-GS](1988-duplex-gs.md)

### LinPrim Differentiable Rendering Pipeline
Uses linear primitives instead of Gaussians, offering a different trade-off between memory and rendering quality. Choose for simpler geometric representations. [LinPrim Differentiable Rendering Pipeline](2195-linprim-differentiable-rendering-pipeline.md)

### NeILF Rendering and Loss Calculation
Focuses on neural implicit fields and specific loss functions for training, rather than explicit splatting with volume occlusion. Choose for neural rendering approaches. [NeILF Rendering and Loss Calculation](2920-neilf-rendering-and-loss-calculation.md)

### 4DGS-Volume-Cloud Two-Stage Relighting
A two-stage approach for relighting 4D Gaussians, potentially offering different performance characteristics for dynamic scenes. Choose for temporal consistency in 4DGS. [4DGS-Volume-Cloud Two-Stage Relighting](4101-4dgs-volume-cloud-two-stage-relighting.md)

## Operating characteristics

*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of splats and $S$ is the number of samples per splat (up to 24). The ray-box intersection and lighting calculations are $O(1)$ per splat per light [S1, unofficial].
*   **Memory Complexity:** $O(V)$, where $V$ is the size of the 3D density texture. The texture is typically R8, so memory usage is relatively low [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Performance scales linearly with the number of splats and lights. The fixed maximum sample count (24) bounds the per-splat cost [S1, unofficial].
*   **Strengths:** Provides physically-based volumetric shadows and occlusion for 3DGS, enhancing realism. Efficient early-exit optimization prevents unnecessary computation in opaque regions [S1, unofficial].
*   **Limitations:** Requires a 3D density texture, which adds memory overhead. Limited to 4 lights. Performance may degrade with high sample counts or large volumes [S1, unofficial].
*   **When to Use:** When volumetric shadows and occlusion are desired for 3DGS content, particularly in Unity 6 environments [S1, unofficial].
*   **When Not to Use:** When performance is critical and volumetric shadows are not needed, or when the scene does not have a defined density volume [S1, unofficial].

## Background

GsplatVolumeLighting is part of the UnitySplats package, a cross-platform Unity 6 package for importing, loading, and rendering 3D Gaussian Splatting content [S1, unofficial]. It is a modified and substantially extended fork of [wuyize25/gsplat-unity](https://github.com/wuyize25/gsplat-unity) [S1, unofficial]. The technique was developed to provide volume occlusion and lighting for 3DGS in Unity, addressing the lack of native volumetric shadow support in standard 3DGS rendering [S1, unofficial]. It is used in the UnitySplats package for rendering 3DGS content in Unity 6 [S1, unofficial].

## Sources

[S1] UnitySplats, https://github.com/arloopa/UnitySplats, fetched 2026-10-27 (unofficial)
