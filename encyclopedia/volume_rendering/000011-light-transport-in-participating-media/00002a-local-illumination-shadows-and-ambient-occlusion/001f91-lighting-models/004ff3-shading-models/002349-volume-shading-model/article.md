# Volume Shading Model

Also called: Lighting Model in CR, directLight, indirectDiffuseLight, indirectSpecularLight

## Overview
A complex lighting model used in Cinematic Rendering (CR) that calculates final fragment color by combining indirect diffuse, indirect specular, emissivity, transparency/refraction, and direct light contributions, with shadow blending and gamma correction [S2, unofficial]. It differs from standard Volume Rendering (VR) by accounting for the effect of lighting on other voxels, subsequent reflections, and shadowing caused by body parts blocking the trace from the artificial light source, resulting in a more photo-realistic depiction of human anatomy and disease [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Material properties (`diffuseColor`, `specularColor`, `specularReflectivity`, `diffuseReflectivity`, `emissivity`, `specularDiffusion`, `transparency`, `refractiveIndex`), lighting settings (`indirectSpecularLight`, `indirectDiffuseLight`, `directLight`, `shadows`), point light sources, camera matrices (`V`, `P`), camera position, voxel texture size, and application state [S2, unofficial].
*   **Output:** Final fragment color (`vec4`).

**Data Structures:**
The material properties are packed into a `Material` struct [S2, unofficial]:
*   `diffuseColor`: `packed_float3`
*   `specularColor`: `packed_float3`
*   `specularReflectivity`: `float`
*   `diffuseReflectivity`: `float`
*   `emissivity`: `float`
*   `specularDiffusion`: `float`
*   `transparency`: `float`
*   `refractiveIndex`: `float`

The application state is held in an `AppState` struct [S2, unofficial]:
*   `settings`: `Settings` struct containing boolean flags: `indirectSpecularLight`, `indirectDiffuseLight`, `directLight`, `shadows`.
*   `pointLights`: Array of `PointLight` (maximum `MAX_LIGHTS`).
*   `numberOfLights`: `int`.
*   `V`, `P`: `float4x4` (View and Projection matrices).
*   `cameraPosition`: `packed_float3`.
*   `voxelTextureSize`: `uint`.
*   `state`: `int`.

**Steps:**
1.  Initialize the output color `color` to `vec4(0, 0, 0, 1)` [S2, unofficial].
2.  Compute the `viewDirection` vector from the camera to the current voxel [G].
3.  **Indirect Diffuse:** If `settings.indirectDiffuseLight` is enabled AND the material is opaque enough (defined as `material.diffuseReflectivity * (1.0 - material.transparency) > 0.01f`), add the result of `indirectDiffuseLight()` to `color.rgb` [S2, unofficial].
4.  **Indirect Specular:** If `settings.indirectSpecularLight` is enabled AND the material is opaque enough (same threshold), add the result of `indirectSpecularLight(viewDirection)` to `color.rgb` [S2, unofficial].
5.  **Emissivity:** Add emissive contribution: `material.emissivity * material.diffuseColor` to `color.rgb` [S2, unofficial].
6.  **Refraction:** If `material.transparency > 0.01f`, mix the current `color.rgb` with `indirectRefractiveLight(viewDirection)` using `material.transparency` as the blend factor [S2, unofficial].
7.  **Direct Light:** If `settings.directLight` is enabled, add the result of `directLight(viewDirection)` to `color.rgb` [S2, unofficial].
8.  **Gamma Correction:** If `GAMMA_CORRECTION == 1`, apply gamma correction to the final color [S2, unofficial].

**Formulas:**
The specular and diffuse contributions within the lighting functions are calculated as follows [S2, unofficial]:
$$
specular = SPECULAR\_FACTOR \times specularAngle^{df \times SPECULAR\_POWER}
$$
$$
df = \frac{1.0}{1.0 + 0.25 \times material.specularDiffusion}
$$
$$
diffuse = diffuseAngle \times (1.0 - material.transparency)
$$
$$
total = light.color \times (diff + spec)
$$
where $SPECULAR\_FACTOR$ and $SPECULAR\_POWER$ are constants controlling specular intensity and exponent, $df$ is a diffusion factor, $specularAngle$ and $diffuseAngle$ are angular terms, and $light.color$ is the light source color [S2, unofficial].

**Parameters:**
*   `DIRECT_LIGHT_INTENSITY`: Multiplier for the direct light sum [S2, unofficial].
*   `SPECULAR_FACTOR`: Constant for specular intensity [S2, unofficial].
*   `SPECULAR_POWER`: Constant for specular exponent [S2, unofficial].

**Pitfalls:**
*   **Shadow Blending:** Shadow blending clamps both diffuse and specular angles to prevent artifacts. Specifically: `diffuseAngle = min(shadowBlend, diffuseAngle)` and `specularAngle = min(shadowBlend, max(specularAngle, refractiveAngle))` [S2, unofficial].
*   **Precision:** The threshold `0.01f` is used to determine opacity/transparency significance. Using a lower precision or different threshold may cause incorrect lighting application on semi-transparent materials [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants from sources
GAMMA_CORRECTION = 1
SPECULAR_FACTOR = 1.0
SPECULAR_POWER = 10.0
DIRECT_LIGHT_INTENSITY = 1.0

def volume_shading_model(material, settings, camera_position, voxel_position, point_lights, num_lights):
    # 1. Initialize color
    color = vec4(0.0, 0.0, 0.0, 1.0)
    
    # 2. Compute view direction [G]
    view_direction = normalize(voxel_position - camera_position)
    
    # Check opacity threshold for indirect lighting
    is_opaque = material.diffuseReflectivity * (1.0 - material.transparency) > 0.01
    
    # 3. Indirect Diffuse
    if settings.indirectDiffuseLight and is_opaque:
        # Sources do not specify the internal calculation for indirect diffuse [Comment]
        color.rgb += vec3(0.0)
        
    # 4. Indirect Specular
    if settings.indirectSpecularLight and is_opaque:
        # Sources do not specify the internal calculation for indirect specular [Comment]
        color.rgb += vec3(0.0)
        
    # 5. Emissivity
    color.rgb += material.emissivity * material.diffuseColor
    
    # 6. Refraction
    if material.transparency > 0.01:
        # Sources do not specify the internal calculation for refractive light [Comment]
        refractive_color = vec3(0.0)
        color.rgb = mix(color.rgb, refractive_color, material.transparency)
        
    # 7. Direct Light
    if settings.directLight:
        color.rgb += direct_light(material, view_direction, voxel_position, point_lights, num_lights)
        
    # 8. Gamma Correction
    if GAMMA_CORRECTION == 1:
        color.rgb = pow(color.rgb, vec3(1.0 / 2.2))
        
    return color

def direct_light(material, view_direction, voxel_position, point_lights, num_lights):
    total_direct = vec3(0.0)
    for i in range(num_lights):
        light = point_lights[i]
        light_dir = normalize(light.position - voxel_position) # [G]
        normal = compute_normal(material) # [G]
        
        # Standard angular terms
        diffuse_angle = max(0.0, dot(normal, light_dir))
        specular_angle = max(0.0, dot(reflect(-light_dir, normal), view_direction))
        refractive_angle = max(0.0, dot(normal, light_dir))
        
        # Shadow blending
        shadow_blend = 1.0 # [G] Assume full illumination if not shadowed
        diffuse_angle = min(shadow_blend, diffuse_angle)
        specular_angle = min(shadow_blend, max(specular_angle, refractive_angle))
        
        # Calculate specular component
        df = 1.0 / (1.0 + 0.25 * material.specularDiffusion)
        spec = SPECULAR_FACTOR * pow(specular_angle, df * SPECULAR_POWER)
        
        # Calculate diffuse component
        diff = diffuse_angle * (1.0 - material.transparency)
        
        # Total contribution
        light_contrib = light.color * (diff + spec)
        total_direct += light_contrib * DIRECT_LIGHT_INTENSITY
        
    return total_direct
```

## Subtopics

### Luminous Gas Shading Model
A shading component based on the traditional 'luminous gas' model used in direct volume rendering, applied to both ambient and reflecting materials [S3, unofficial]. It interprets each plane as the center of a slab of thickness $A$ [S3, unofficial]. The color per primary $p$ is $C(p) = E(p) \frac{1 - e^{-\bar{\rho} A}}{\bar{\rho}}$ and opacity is $\alpha = 1 - e^{-\bar{\rho} A}$, where $E(p)$ is color emission per unit distance, $\bar{\rho}$ is opacity per unit distance, and $A$ is slab thickness [S3, unofficial]. The formula is well-defined as opacity per unit distance approaches 0 by taking a power series expansion [S3, unofficial].

### VolumePro Shading Model
A shading model where the output color is calculated as $C_{out} = (k_e + (I_d \cdot G_d \cdot k_d)) C_{sample} + (I_s \cdot G_s \cdot k_s)$, where $k_e$, $k_d$, $k_s$ are emissive, diffuse, and specular coefficients; $I_d$, $I_s$ are diffuse and specular illumination values; $C_{sample}$ is the sample color from the color classification lookup table; and $C_{specular}$ is the specular light color [S4, unofficial].

### Split Diffuse/Specular Lighting Model
Approximates the rendering equation by dividing lighting calculations into diffuse and specular components, each considering direct and indirect lighting for a specified number of bounces [S5, unofficial]. It calculates diffuse reflections using a Lambertian model for both direct and indirect diffuse reflections, and specular reflections using Voxel Cone Tracing for indirect specular and a Phong model for direct specular [S5, unofficial]. The final output color is the sum of diffuse reflections and specular reflections [S5, unofficial].

## Operating characteristics
*   **Complexity:** The model is computationally more expensive than standard Volume Rendering (VR) due to the calculation of indirect lighting, reflections, and shadowing [S1].
*   **Performance:** Real-time display of rotating Cinematic Rendering (CR) images is currently interrupted by repetitive recalculation, indicating high computational power demand [S1].
*   **Strengths:** Provides a more natural image impression and better perception of depth and soft tissue structures compared to conventional VR [S1].
*   **Limitations:** High computational cost makes real-time rotation difficult without optimization [S1].

## Background
Cinematic Rendering (CR) was developed as an alternative to volume rendering for 3D computed tomography imaging, aiming to provide photo-realistic depiction of human anatomy and disease [S1]. It builds upon the principles of volume rendering but introduces a more complex lighting model that accounts for light transport within the volume, including shadows and reflections [S1].

## Sources
[S1] Cinematic rendering – an alternative to volume rendering for 3D computed tomography imaging, https://doi.org/10.1007/s13244-016-0518-1, fetched 2026-10-26
[S2] kakashidinho/VoxelConeTracingMetal, https://github.com/kakashidinho/VoxelConeTracingMetal, fetched 2026-10-26 (unofficial)
[S3] NASA Technical Reports Server (NTRS) 19970022121: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970022121, fetched 2026-10-26 (unofficial)
[S4] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
[S5] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
