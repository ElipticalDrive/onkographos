# Shadow Receiving for Volumes

Also called: Hard shadows, Receiving shadows, Volume shadow receiving

## Overview
Shadow Receiving for Volumes is a technique that allows volumetric data to receive shadows cast by polygonal actors without requiring the volume to be rendered twice [S1]. It solves the performance bottleneck associated with traditional shadow pipelines, where rendering a volume as a shadow receiver typically incurs significant overhead due to double traversal [S1]. Unlike methods that compute self-shadowing or light-space transmittance buffers, this approach integrates shadow occlusion checks directly into the view-space ray traversal against a pre-computed shadow map [S1].

## How it works
The method operates within a GPU-based volume ray casting pipeline, specifically implemented in `vtkGPUVolumeRayCastMapper2` [S1]. It utilizes a shadow map generated during the shadow pass to determine occlusion [S1]. During the volume rendering pass, the ray caster samples this shadow map to determine if the current ray segment is occluded by any polygon [S1].

**Inputs and Outputs:**
*   **Inputs:** Volume dataset, transfer function, light source parameters, shadow map (depth texture), and volume actor metadata [S1].
*   **Outputs:** Final color buffer with volume shaded by direct illumination modulated by shadow occlusion [G].

**Data Structures:**
*   **Shadow Map:** A 2D texture storing depth values from the light's perspective [G].
*   **Property Keys:** A metadata structure attached to the volume actor to configure shadow behavior [G]. Key fields include:
    *   `RECEIVER`: Integer flag (0 or 1) enabling the volume to receive shadows [S1].
    *   `SoftShadows`: Boolean flag enabling soft shadow calculation [S1].
    *   `SoftShadowsOffset`: Float value controlling the offset for soft shadow filtering in pixels [S1].
    *   `NoiseTextureSize` and `MaxNoiseFactor`: Parameters for stochastic jittering to reduce banding artifacts [S1].

**Steps:**
1.  **Pipeline Setup:** Initialize a rendering pipeline including `vtkShadowMapPass` and `vtkShadowMapBakerPass` [S1].
2.  **Polygon Rendering:** Render polygonal actors as usual to generate the shadow map [S1].
3.  **Volume Configuration:** Set the volume's property keys with `vtkShadowMapBakerPass::RECEIVER()` to 0 or 1 to enable shadow receiving [S1].
4.  **Soft Shadow Configuration:** If soft shadows are desired, enable them via `SoftShadows` and set `SoftShadowsOffset` (e.g., 1.0) on the mapper [S1].
5.  **Ray Traversal with Shadow Check:** During the volume ray casting loop, for each sample point along the view ray, transform the point into the light's clip space, sample the shadow map, and compare depths to determine occlusion [S1]. If soft shadows are enabled, use linear interpolation on the shadow texture with the offset parameter to compute partial occlusion [S1].
6.  **Shading:** Modulate the direct illumination contribution at the sample point by the computed shadow factor (1.0 if lit, 0.0 if fully shadowed, or an intermediate value for soft shadows) [S1].

**Formulas:**
Not given in the sources. Direct illumination is modulated by a shadow factor determined during ray traversal [S1].

**Parameters:**
*   `SoftShadowsOffset`: Typical value `1.0`. Controls the pixel offset for soft shadow calculation [S1].
*   `NoiseTextureSize`: Typical value `64`. Controls the size of the noise texture for stochastic jittering [S1].
*   `MaxNoiseFactor`: Typical value `0.75`. Controls the maximum inserted stochastic jittering [S1].

**Edge Cases and Pitfalls:**
*   **Performance Loss:** Using the standard shadow pipeline requires rendering the volume twice, causing significant performance loss [S1]. This method avoids that by integrating the check into the traversal [S1].
*   **Precision:** Linear interpolation is used for the shadow texture, so `SoftShadowsOffset` does not need to be an integer [S1].
*   **Blending Modes:** If `BlendModeIsosurface` is set to `true`, the blending mode is forced to isosurface rendering, and other blending modes have no effect [S1].

**Pseudocode:**
```python
def render_volume(ray_origin, ray_direction, step_size, max_distance, shadow_map, soft_shadows, soft_shadows_offset):
    t = 0.0
    transmittance = 1.0
    color = [0.0, 0.0, 0.0, 0.0]
    light_color = [1.0, 1.0, 1.0, 1.0]  # [G]

    while t < max_distance and transmittance > 0.001:
        pos = ray_origin + ray_direction * t
        density = sample_volume_density(pos)  # [G]
        alpha = 1.0 - math.exp(-density * step_size)

        shadow_factor = compute_shadow_factor(pos, shadow_map, soft_shadows, soft_shadows_offset)

        color[0] += transmittance * alpha * light_color[0] * shadow_factor
        color[1] += transmittance * alpha * light_color[1] * shadow_factor
        color[2] += transmittance * alpha * light_color[2] * shadow_factor
        color[3] += transmittance * alpha
        transmittance *= (1.0 - alpha)
        t += step_size

    return color

def compute_shadow_factor(pos, shadow_map, soft_shadows, soft_shadows_offset):
    light_clip = transform_to_light_clip_space(pos)  # [G]
    uv = [light_clip[0] / light_clip[3], light_clip[1] / light_clip[3]]
    if uv[0] < 0.0 or uv[0] > 1.0 or uv[1] < 0.0 or uv[1] > 1.0:
        return 1.0  # Outside shadow map bounds, assume lit [G]

    depth = sample_shadow_map(uv)  # [G]
    bias = 0.001  # [G]
    if light_clip[2] < depth + bias:
        return 1.0

    if soft_shadows:
        # Linear interpolation on shadow texture with pixel offset [S1]
        return linear_interpolate_shadow(uv, soft_shadows_offset)
    return 0.0

def sample_shadow_map(uv):
    # Bilinear texture lookup [G]
    return shadow_map.sample_linear(uv)

def linear_interpolate_shadow(uv, offset):
    # Standard linear interpolation scaled by pixel offset [S1]
    return max(0.0, 1.0 - offset * (1.0 - sample_shadow_map(uv)))  # [G]
```

## Subtopics

### [Ray Marching with Shadow Mapping](1415-ray-marching-with-shadow-mapping.md)
Ray Marching with Shadow Mapping is a technique for efficient self-shadowing in volume rendering that uses an opacity shadow map to determine occlusion by the volume itself, avoiding the fill-rate intensive cost of sampling light rays for each view-ray sample.

## Operating characteristics
*   **Time Complexity:** Linear in the number of view-ray samples, with constant-time shadow map lookups per sample [G].
*   **Memory Complexity:** $O(W \times H)$ for the shadow map, where $W$ and $H$ are the shadow map dimensions [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Efficient integration of shadows from polygons into volume rendering; supports soft shadows via offset and interpolation [S1].
*   **Limitations:** Only handles shadows cast by polygons; does not compute self-shadowing or shadows cast by other volumes [S1].
*   **When to Use:** When polygonal actors cast shadows onto volumetric data and performance is a concern compared to double-rendering approaches [S1].
*   **When Not to Use:** When self-shadowing or volume-to-volume shadowing is required [S1].

## Background
This method was introduced in the context of the Visualization Toolkit (VTK) to enhance realism and depth perception in volume visualizations, particularly in simulators where locating tools or objects is critical [S1]. It was implemented in `vtkGPUVolumeRayCastMapper2` to allow shadow receiving without the computational penalty of rendering the volume twice [S1]. The approach leverages existing shadow map infrastructure and extends it to volumetric ray casting by adding a receiver flag and shadow lookup during traversal [S1].

## Sources
[S1] Adding Refined Isosurface Rendering and Shadow Mapping to vtkGPUVolumeRayCastMapper, https://insight-journal.org/pdfs/880.pdf, fetched 2026-10-27
