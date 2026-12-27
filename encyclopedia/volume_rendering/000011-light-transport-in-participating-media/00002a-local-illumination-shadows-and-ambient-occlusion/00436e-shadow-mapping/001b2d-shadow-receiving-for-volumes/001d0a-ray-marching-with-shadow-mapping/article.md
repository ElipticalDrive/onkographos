# Ray Marching with Shadow Mapping

Also called: Deep Opacity Maps, OSM, Opacity Shadow Map Volume Rendering, Scene Object Integration with Shadow Mapping, Volumetric Shadowing via Shadow Map Ray Marching

## Overview
Ray Marching with Shadow Mapping is a technique for efficient self-shadowing in volume rendering that uses an opacity shadow map to determine occlusion by the volume itself, avoiding the fill-rate intensive cost of sampling light rays for each view-ray sample [S2, S3, unofficial]. It differs from [Shadow Volume Rendering](1556-shadow-volume-rendering.md) by using precomputed texture lookups (deep opacity maps) instead of geometric volumes [S3, unofficial], and from [Volume Shadow Calculation via Light Strength Buffer](1914-volume-shadow-calculation-via-light-strength-buffer.md) by storing discrete transmittance layers rather than continuous light strength values [S2, S3, unofficial].

## How it works
### Inputs and Outputs
*   **Inputs**: Volume density field $D(x)$, extinction coefficient $\sigma_t = \sigma_a + \sigma_s$ (absorption + scattering), scattering coefficient $\sigma_s$, phase function $p(v, l)$, light direction $l$, light position (for point lights), camera view ray origin and direction, shadow volume range $[z_{min}, z_{max}]$, number of layers $N$ [S2, unofficial].
*   **Outputs**: Final pixel color (accumulated illumination) and transmittance [S2, unofficial].

### Data Structures
1.  **Opacity Shadow Map**: A 3D texture storing transmittance values to allow bilinear/trilinear interpolation and avoid aliasing [S2, unofficial].
    *   **Layout**: Dimensions $W \times H \times N$, where $W, H$ are the shadow map resolution and $N$ is the number of depth layers [S2, unofficial].
    *   **Content**: Each texel $(u, v, z)$ stores the accumulated transmittance from the light source to depth $z$ along the view ray in light space [S2, unofficial].
    *   **Storage Constraint**: All layer values must be stored in a single channel across multiple render targets or passes, as storing different layers in different color channels (e.g., Red, Green, Blue, Alpha) prevents correct bilinear/trilinear interpolation during sampling [S2, unofficial].
2.  **Shadow Volume Range**: Defined by $z_{min}$ and $z_{max}$ in light camera space, determining the depth interval sampled [S2, unofficial].

### Steps
1.  **Generate Opacity Shadow Map**: Render the scene from the light source's perspective. For directional lights, use an orthographic camera; for point lights, use a perspective camera [S2, unofficial]. Ray march with even steps of $\Delta z$ through an encapsulating volume from $z_{min}$ to $z_{max}$, recording transmittance values at different depths (layers) [S2, unofficial]. Use Multiple Render Targets (MRT) to write several transmittance values at once; the minimum count of MRTs is 8, so for more samples (e.g., 16), perform multiple passes [S2, unofficial].
2.  **Ray Marching with Shadow Lookup**: For each pixel in the main rendering pass, march along the view ray [S2, unofficial]. Transform the current sample position to shadow map space and sample the 3D texture to get transmittance [S2, unofficial]. Compute in-scattering as the sum of ambient light and direct light modulated by the phase function and sampled transmittance [S2, unofficial]. Compute out-scattering as the scattering coefficient times current density [S2, unofficial]. Accumulate illumination by adding transmittance times current light times step size [S2, unofficial]. Update transmittance using Beer's Law [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_opacity_shadow_map(light_cam_matrix, model_matrix, shadow_volume_range, slice_count, extinction_coef, density_func):
    """Generates the 3D opacity shadow map using MRT."""
    z_min, z_max = shadow_volume_range
    step_size = (z_max - z_min) / slice_count
    layers = [0.0] * slice_count
    total_density = 0.0
    
    # Render pass: iterate through depth slices
    for i in range(slice_count):
        # Position in light space for current slice
        local_pos = light_cam_matrix * model_matrix * vec4(0.0, 0.0, -1.0, 1.0) # Simplified for grid traversal
        sample_pos = local_pos - vec3(0.0, 0.0, float(i) * step_size)
        current_density = density_func(sample_pos)
        total_density += current_density
        layers[i] = exp(-total_density * step_size * extinction_coef)
        
    # Write to MRT (min 8 targets)
    write_mrt(layers)
    return layers

def sample_opacity_shadow_map(light_cam_matrix, model_matrix, shadow_volume_range, light_cam_size, opacity_shadow_map_3d, sample_position):
    """Samples the 3D opacity shadow map for a given view-ray sample."""
    shadow_map_pos = light_cam_matrix * model_matrix * vec4(sample_position, 1.0)
    z = (-shadow_map_pos.z - shadow_volume_range.x) / (shadow_volume_range.y - shadow_volume_range.x)
    uv = shadow_map_pos.xy / light_cam_size / 2.0 + vec2(0.5)
    return texture(opacity_shadow_map_3d, vec3(uv, z)).r

def raymarch_with_shadow_mapping(sample_position, march_direction, step_count, step_size, ambient_light, direct_light, 
                                 extinction_coef, scattering_coef, phase_func, light_cam_matrix, model_matrix, 
                                 shadow_volume_range, light_cam_size, opacity_shadow_map_3d):
    """Main rendering pass: marches ray and accumulates illumination using shadow map."""
    transmittance = 1.0
    illumination = vec3(0.0)
    
    for i in range(step_count):
        sample_position += march_direction * step_size
        current_density = density_func(sample_position)
        
        # Shadow lookup
        transmittance_light = sample_opacity_shadow_map(light_cam_matrix, model_matrix, shadow_volume_range, 
                                                        light_cam_size, opacity_shadow_map_3d, sample_position)
        
        # Lighting calculation
        in_scattering = ambient_light + direct_light * phase_func(vec3(0.0), -vec3(0.0)) * transmittance_light
        out_scattering = scattering_coef * current_density
        current_light = in_scattering * out_scattering
        
        # Accumulate
        illumination += transmittance * current_light * step_size
        
        # Update view-ray transmittance
        transmittance *= exp(-current_density * extinction_coef * step_size)
        
    return vec4(illumination, transmittance)
```

### Formulas
*   **Depth Normalization**: $z = \frac{-p_{light}.z - z_{min}}{z_{max} - z_{min}}$ [S2, unofficial].
*   **UV Coordinates**: $uv = \frac{p_{light}.xy}{\text{lightCamSize}} / 2.0 + \text{vec2}(0.5)$ [S2, unofficial].
*   **Transmittance Update (Beer's Law)**: $\text{transmittance} \leftarrow \text{transmittance} \cdot \exp(-\text{currentDensity} \cdot \sigma_t \cdot \text{stepSize})$ [S2, unofficial].
*   **Out-Scattering**: $\sigma_s \cdot D$ [S2, unofficial].
*   **Illumination Accumulation**: $\text{illumination} \leftarrow \text{illumination} + \text{transmittance} \cdot L_{current} \cdot \text{stepSize}$ [S2, unofficial].
*   **Schlick's Phase Function**: $p(v, l) = \frac{3(1-g^2)(1+\cos^2\theta)}{8\pi(2+g^2)(1+g^2-2g\cos\theta)^{1.5}}$, where $g$ is the anisotropy parameter $k_{Schlick}$ [S2, unofficial].

### Parameters
*   $z_{min}, z_{max}$: Depth range of the shadow volume. If $z_{min}$ is too large, the shadow map slice starts inside the volume, causing the side facing the light to be incorrectly dark [S2, unofficial].
*   $N$: Number of layers. Low $N$ causes visible banding [S2, unofficial].
*   $\alpha, \beta$: Azimuth and elevation angles defining the directional light direction ($0^\circ$ is center-right, $90^\circ$ is behind/top) [S2, unofficial].
*   $k_{Schlick}$: Anisotropy parameter for Schlick's approximation phase function [S2, unofficial].

### Edge Cases and Pitfalls
*   **Banding**: Low number of layers in the opacity shadow map causes visible bands. Solution: Add a small random offset to the step size in the ray marcher to create visual noise, which can be blurred if too noticeable [S2, unofficial].
*   **Interpolation Artifacts**: Storing different layer values in different color channels (e.g., Layer 1 in Red, Layer 2 in Green) prevents correct bilinear/trilinear interpolation during sampling. Store all layers in a single channel or use separate passes [S2, unofficial].
*   **Depth Precision**: When ray marching in light projection space, attributes like distance along the ray cannot be directly interpolated. They must be divided by the light view space $z$, interpolated, and then divided by the interpolated light view space $z$ [S4, unofficial].
*   **Scene Objects**: To handle shadows cast by opaque scene objects onto the volume, draw scene objects before ray marching to leverage GPU depth culling, correctly attenuating reflected radiance $L_p$ and excluding slices behind the object [S1]. Use variance shadow mapping to reduce aliasing for scene object shadows [S1].

## Subtopics

### [Shadow Volume Rendering](1556-shadow-volume-rendering.md)
Precomputes shadow data in a 3D volume rather than using an opacity shadow map. Choose when geometric volumes are preferred or when 3D texture interpolation is not desired.

### [Volume Shadow Calculation via Light Strength Buffer](1914-volume-shadow-calculation-via-light-strength-buffer.md)
Stores continuous light strength values instead of discrete transmittance layers. Choose when penumbras and semi-transparent object shadows require higher fidelity than discrete layers provide.

### [Deep Shadow Maps](2166-deep-shadow-maps.md)
Stores a curve of volume density as a function of distance, approximating the shadow function with linear segments. Choose when a more compact representation is needed for semi-transparent occluders, though it typically supports only a single light source.

### [Light Injection Pass](2759-light-injection-pass.md)
A post-processing pass that marches rays from the eye to the depth buffer to add light scattered by air. Choose for effects like sun shafts and lamp glow, building on this method by precomputing in-scattered radiance.

## Operating characteristics
*   **Time Complexity**: $O(N \cdot W \cdot H)$ for shadow map generation, where $N$ is layers, $W, H$ are resolution. $O(M)$ for ray marching, where $M$ is steps per pixel.
*   **Memory Complexity**: $O(N \cdot W \cdot H)$ for the opacity shadow map. Minimum 8 MRTs required for efficient generation [S2, unofficial].
*   **Performance**: On an AMD Ryzen 7 4700U at 640x480 resolution, 3 deep opacity maps (7x512x512 transmittance arrays) achieved 28.5 FPS [S3, unofficial].
*   **Strengths**: Efficient self-shadowing without per-sample light ray sampling [S3, unofficial]. Supports bilinear/trilinear interpolation for smooth shadows [S2, unofficial].
*   **Limitations**: Limited by the number of layers $N$ (banding). Requires uniform grid for 3D texture storage (Deep Opacity Maps relax this but lose interpolation benefits) [S2, unofficial].

## Background
Originated as a method for efficient self-shadowing in volumetric rendering, specifically for clouds and participating media [S2, S3, unofficial]. It extends standard shadow mapping by recording transmittance along depth rather than just depth. Developed in the context of real-time volumetric rendering, with implementations in tools like Blender (Light Injection Pass) and academic research on deep opacity maps [S1][S3, unofficial].

## Sources
[S1] Gradient‐based Interpolation and Sampling for Real‐time Rendering of Inhomogeneous, Single‐scattering Media, https://doi.org/10.1111/j.1467-8659.2008.01343.x, fetched 2026-10-27
[S2] Volumetric Rendering - Computer Graphics Learning, https://cglearn.eu/pub/advanced-computer-graphics/volumetric-rendering, fetched 2026-10-28 (unofficial)
[S3] Procedural Volumetric Clouds · Jan Wedekind, https://www.wedesoft.de/software/2023/05/03/volumetric-clouds/, fetched 2026-10-28 (unofficial)
[S4] High-Performance Light Scattering Rendering, https://www.scribd.com/document/748135031/822368Yusov-Egor-Practical-Implementation-of-Light, fetched 2026-10-29 (unofficial)
