# Primary Shading
## Overview
Primary Shading evaluates the final color of traced voxel materials by combining direct lighting, indirect lighting (global illumination/ambient), environment lighting, and subsurface translucency [S1, unofficial]. It differs from sibling methods like [Ray Casting and Fragment Shading](12415-ray-casting-and-fragment-shading.md) by providing the comprehensive shading logic pipeline that fragment shading builds upon, and from [Basic Gas Rendering Algorithm](12423-basic-gas-rendering-algorithm.md) by supporting a wide range of material models (clear coat, foliage, subsurface) rather than focusing solely on self-shadowing gas visualization [S1, unofficial].
## How it works
**Inputs and Outputs:**
The method operates on per-pixel data derived from primary ray tracing [S1, unofficial].
*   **Inputs:**
    *   `gPrimaryResults`: `StructuredBuffer<TraceResult>` (t5) containing hit status, material ID, normal, voxel position [S1, unofficial].
    *   `gPrimaryRays`: `StructuredBuffer<TraceRay>` (t8) containing origin and direction [S1, unofficial].
    *   `gAmbientOcclusion`: `StructuredBuffer<float>` (t9) with precomputed AO values [S1, unofficial].
    *   `gShadowVisibility`: `StructuredBuffer<float>` (t10) with shadow test results [S1, unofficial].
    *   `gIndirectDiffuse`: `StructuredBuffer<float4>` (t11) with precomputed indirect diffuse radiance [S1, unofficial].
    *   `gDiffuseIrradiance`: `TextureCube<float4>` (t18) for environment irradiance [S1, unofficial].
    *   `gSpecularPrefilter`: `TextureCube<float4>` (t19) for environment prefiltered radiance [S1, unofficial].
    *   `gEnvironmentBrdfLut`: `Texture2D<float2>` (t20) for BRDF lookup [S1, unofficial].
    *   `gEnvironmentSampler`: Sampler state (s1) [S1, unofficial].
    *   Constants in `cbuffer EnvironmentLightingConstants` (b8): `gEnvironmentLightingEnabled`, `gEnvironmentMaximumSpecularLod`, `gEnvironmentIntensity`, `gEnvironmentRotationRadians` [S1, unofficial]. Additional global constants used in shading include `gSunColor`, `gSunIntensity`, `gSunDirection`, `gShadowMode`, `gShadowStrength`, `gShadowBiasMeters`, `gShadowMaxDistanceMeters`, `gGlobalIlluminationMode`, `gGlobalIlluminationIntensity`, `gSubsurfaceMaxDistanceMeters`, `gGroundColor`, `gSkyColor`, `kMpcTimeOfDayTint`, `kMpcWetness`, `kShadowOff`, `kShadingModelUnlit`, `kShadingModelEmissive`, `kShadingModelTwoSidedFoliage`, `kShadingModelClearCoat`, `kGlobalIlluminationAmbientHemisphere`, `kGlobalIlluminationVoxelOneBounce` [S1, unofficial].
*   **Output:**
    *   `gRadiance`: `RWStructuredBuffer<float4>` (u4) storing final radiance with alpha [S1, unofficial].

**Data Structures:**
*   `TraceResult`: fields `hit` (uint, 0 if miss), `material` (uint), `normal` (float3), `voxel` (float3) [S1, unofficial].
*   `TraceRay`: fields `direction` (float3) [S1, unofficial].
*   `MaterialRecord`: fields `shadingModel` (enum), `baseColor` (float3), `baseColorA` (float), `roughness` (float), `metallic` (float), `specular` (float), `emissive` (float3), `subsurfaceScatterDistanceMeters` (float), `subsurfaceColor` (float3) [S1, unofficial].

**Steps:**

1.  **Miss Handling:** If `hit.hit == 0`, compute sky color based on ray direction `y` component: `upness = 0.5 + 0.5 * normalize(rayDirection).y` [S1, unofficial]. Set `gRadiance[pixelIndex] = float4(lerp(gGroundColor, gSkyColor, upness), 0.0)` and return [S1, unofficial].
2.  **Material Loading:** Load `material` from `hit.material` [S1, unofficial]. Compute `timeOfDayTint = max(MaterialGlobalVector(kMpcTimeOfDayTint).rgb, 0.0)` [S1, unofficial]. Compute `wetness = saturate(MaterialGlobalScalar(kMpcWetness))` [S1, unofficial]. Compute `baseColor = MaterialBaseColorRGB(material) * timeOfDayTint * lerp(1.0, 0.76, wetness)` [S1, unofficial]. Compute `roughness = lerp(material.roughness, 0.08, wetness)` [S1, unofficial]. Get `emissive = MaterialEmissiveRGB(material)` [S1, unofficial].
3.  **Unlit/Emissive Check:** If `material.shadingModel == kShadingModelUnlit`, set `gRadiance[pixelIndex] = float4(baseColor, material.baseColorA)` and return [S1, unofficial]. If `material.shadingModel == kShadingModelEmissive`, set `gRadiance[pixelIndex] = float4(emissive, material.baseColorA)` and return [S1, unofficial].
4.  **Normal Computation:** Compute `geometricNormal = normalize(float3(hit.normal))` [S1, unofficial]. Compute `viewDirection = normalize(-gPrimaryRays[pixelIndex].direction)` [S1, unofficial]. If `material.shadingModel == kShadingModelTwoSidedFoliage`, compute `normal = ApplyFoliageWindNormal(geometricNormal, float3(hit.voxel) + 0.5)`; else `normal = geometricNormal` [S1, unofficial].
5.  **Lighting Factors:** Compute `ao = gAmbientOcclusion[pixelIndex]` [S1, unofficial]. Compute `shadowVisibility = (gShadowMode == kShadowOff) ? 1.0 : saturate(gShadowVisibility[pixelIndex])` [S1, unofficial]. Compute `sunRadiance = gSunColor * gSunIntensity * shadowVisibility` [S1, unofficial].
6.  **Direct Lighting:** Compute `direct` based on `shadingModel`: `kShadingModelClearCoat` calls `ShadeClearCoatDirect` with `normal`, `viewDirection`, `gSunDirection`, `sunRadiance`, `baseColor`, `material.metallic`, `roughness`, `material.specular`, and model-specific parameters [S1, unofficial]. `kShadingModelTwoSidedFoliage` calls `ShadeTwoSidedFoliageDirect` with `normal`, `viewDirection`, `gSunDirection`, `sunRadiance`, `baseColor`, and model-specific parameters [S1, unofficial]. Otherwise, calls `ShadeDirectLight` with `normal`, `viewDirection`, `gSunDirection`, `sunRadiance`, `baseColor`, `material.metallic`, `roughness`, `material.specular`, and model-specific parameters [S1, unofficial].
7.  **Indirect Lighting:** If `gGlobalIlluminationMode == kGlobalIlluminationAmbientHemisphere` and `gEnvironmentLightingEnabled == 0`, `indirect = ShadeAmbient(ambientNormal, gSkyColor, gGroundColor, ao) * baseColor * (1.0 - material.metallic) * gGlobalIlluminationIntensity` [S1, unofficial]. If `gGlobalIlluminationMode == kGlobalIlluminationVoxelOneBounce`, `indirect = gIndirectDiffuse[pixelIndex].rgb * baseColor * (1.0 - material.metallic)` [S1, unofficial]. If `gEnvironmentLightingEnabled != 0`, add environment lighting: `indirect += EvaluateImageBasedLighting(irradiance=gDiffuseIrradiance, prefilter=gSpecularPrefilter, brdfLut=gEnvironmentBrdfLut, sampler=gEnvironmentSampler, ambientNormal, viewDirection, baseColor, material.metallic, roughness, material.specular, ao, gEnvironmentMaximumSpecularLod, gEnvironmentRotationRadians) * max(gEnvironmentIntensity, 0.0)` [S1, unofficial].
8.  **Composite Radiance:** Compute `radiance = direct + indirect + emissive` [S1, unofficial].
9.  **Subsurface Scattering (Optional):** If `material.shadingModel == kShadingModelSubsurface` and `material.subsurfaceScatterDistanceMeters > 0.0` and `gSubsurfaceMaxDistanceMeters > 0.0` and `dot(geometricNormal, gSunDirection) < 0.0`: Compute `interiorBiasVoxels = max(1.0e-3, MetersToVoxelUnits(0.001))` [S1, unofficial]. Compute `hitPoint = TraceHitPosition(gPrimaryRays[pixelIndex], hit) - geometricNormal * interiorBiasVoxels` [S1, unofficial]. March subsurface thickness: `march = MarchSubsurfaceThicknessVoxels(hitPoint, gSunDirection, hit.material, MetersToVoxelUnits(gSubsurfaceMaxDistanceMeters), 64)` [S1, unofficial]. If `march.exited`, compute `farVisibility` [S1, unofficial]. If `gShadowMode != kShadowOff`, trace a far ray from `march.exitPoint + march.exitNormal * max(1.0e-3, MetersToVoxelUnits(gShadowBiasMeters))` with direction `gSunDirection` and max distance `MetersToVoxelUnits(gShadowMaxDistanceMeters)` [S1, unofficial]. If hit, `farVisibility = saturate(1.0 - gShadowStrength)`; else `farVisibility = 1.0` [S1, unofficial]. Add subsurface transmission: `radiance += ShadeSubsurfaceTransmission(march.thicknessMeters, material.subsurfaceScatterDistanceMeters, MaterialSubsurfaceColorRGB(material), march.exitNormal, gSunDirection, gSunColor * gSunIntensity * farVisibility)` [S1, unofficial].
10. **Write Output:** Set `gRadiance[pixelIndex] = float4(radiance, material.baseColorA)` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global buffers and constants from the engine
gPrimaryResults = None  # StructuredBuffer<TraceResult>
gPrimaryRays = None     # StructuredBuffer<TraceRay>
gAmbientOcclusion = None # StructuredBuffer<float>
gShadowVisibility = None # StructuredBuffer<float>
gIndirectDiffuse = None   # StructuredBuffer<float4>
gDiffuseIrradiance = None # TextureCube<float4>
gSpecularPrefilter = None # TextureCube<float4>
gEnvironmentBrdfLut = None # Texture2D<float2>
gEnvironmentSampler = None # SamplerState
gRadiance = None          # RWStructuredBuffer<float4>

# Constants
gEnvironmentLightingEnabled = 0
gEnvironmentMaximumSpecularLod = 0.0
gEnvironmentIntensity = 0.0
gEnvironmentRotationRadians = 0.0
gSunColor = (1.0, 1.0, 1.0)
gSunIntensity = 1.0
gSunDirection = (0.0, 1.0, 0.0)
gShadowMode = 0
gShadowStrength = 0.5
gShadowBiasMeters = 0.01
gShadowMaxDistanceMeters = 100.0
gGlobalIlluminationMode = 0
gGlobalIlluminationIntensity = 0.5
gSubsurfaceMaxDistanceMeters = 0.5
gGroundColor = (0.2, 0.2, 0.2)
gSkyColor = (0.5, 0.7, 1.0)
kMpcTimeOfDayTint = (1.0, 1.0, 1.0)
kMpcWetness = 0.0
kShadowOff = 0
kShadingModelUnlit = 0
kShadingModelEmissive = 1
kShadingModelTwoSidedFoliage = 2
kShadingModelClearCoat = 3
kGlobalIlluminationAmbientHemisphere = 0
kGlobalIlluminationVoxelOneBounce = 1

def shade_primary(pixel_index: int) -> float4:
    hit = gPrimaryResults[pixel_index]
    
    # 1. Miss Handling
    if hit.hit == 0:
        ray_dir = normalize(gPrimaryRays[pixel_index].direction)
        upness = 0.5 + 0.5 * ray_dir.y
        return float4(lerp(gGroundColor, gSkyColor, upness), 0.0)

    # 2. Material Loading
    material = LoadMaterialRecord(hit.material)
    time_of_day_tint = max(MaterialGlobalVector(kMpcTimeOfDayTint).rgb, 0.0)
    wetness = saturate(MaterialGlobalScalar(kMpcWetness))
    base_color = MaterialBaseColorRGB(material) * time_of_day_tint * lerp(1.0, 0.76, wetness)
    roughness = lerp(material.roughness, 0.08, wetness)
    emissive = MaterialEmissiveRGB(material)

    # 3. Unlit/Emissive Check
    if material.shading_model == kShadingModelUnlit:
        return float4(base_color, material.base_color_a)
    if material.shading_model == kShadingModelEmissive:
        return float4(emissive, material.base_color_a)

    # 4. Normal Computation
    geometric_normal = normalize(float3(hit.normal))
    view_direction = normalize(-gPrimaryRays[pixel_index].direction)
    if material.shading_model == kShadingModelTwoSidedFoliage:
        normal = ApplyFoliageWindNormal(geometric_normal, float3(hit.voxel) + 0.5)
    else:
        normal = geometric_normal

    # 5. Lighting Factors
    ao = gAmbientOcclusion[pixel_index]
    shadow_visibility = 1.0 if gShadowMode == kShadowOff else saturate(gShadowVisibility[pixel_index])
    sun_radiance = gSunColor * gSunIntensity * shadow_visibility

    # 6. Direct Lighting
    direct = float3(0.0)
    if material.shading_model == kShadingModelClearCoat:
        direct = ShadeClearCoatDirect(normal, view_direction, gSunDirection, sun_radiance, base_color, material.metallic, roughness, material.specular)
    elif material.shading_model == kShadingModelTwoSidedFoliage:
        direct = ShadeTwoSidedFoliageDirect(normal, view_direction, gSunDirection, sun_radiance, base_color)
    else:
        direct = ShadeDirectLight(normal, view_direction, gSunDirection, sun_radiance, base_color, material.metallic, roughness, material.specular)

    # 7. Indirect Lighting
    indirect = float3(0.0)
    if gGlobalIlluminationMode == kGlobalIlluminationAmbientHemisphere and gEnvironmentLightingEnabled == 0:
        indirect = ShadeAmbient(normal, gSkyColor, gGroundColor, ao) * base_color * (1.0 - material.metallic) * gGlobalIlluminationIntensity
    elif gGlobalIlluminationMode == kGlobalIlluminationVoxelOneBounce:
        indirect = gIndirectDiffuse[pixel_index].rgb * base_color * (1.0 - material.metallic)
    
    if gEnvironmentLightingEnabled != 0:
        env_light = EvaluateImageBasedLighting(
            irradiance=gDiffuseIrradiance,
            prefilter=gSpecularPrefilter,
            brdf_lut=gEnvironmentBrdfLut,
            sampler=gEnvironmentSampler,
            ambient_normal=normal,
            view_direction=view_direction,
            base_color=base_color,
            metallic=material.metallic,
            roughness=roughness,
            specular=material.specular,
            ao=ao,
            max_specular_lod=gEnvironmentMaximumSpecularLod,
            rotation_radians=gEnvironmentRotationRadians
        )
        indirect += env_light * max(gEnvironmentIntensity, 0.0)

    # 8. Composite Radiance
    radiance = direct + indirect + emissive

    # 9. Subsurface Scattering
    if (material.shading_model == kShadingModelSubsurface and 
        material.subsurface_scatter_distance_meters > 0.0 and 
        gSubsurfaceMaxDistanceMeters > 0.0 and 
        dot(geometric_normal, gSunDirection) < 0.0):
        
        interior_bias_voxels = max(1.0e-3, MetersToVoxelUnits(0.001))
        hit_point = TraceHitPosition(gPrimaryRays[pixel_index], hit) - geometric_normal * interior_bias_voxels
        march = MarchSubsurfaceThicknessVoxels(hit_point, gSunDirection, hit.material, MetersToVoxelUnits(gSubsurfaceMaxDistanceMeters), 64)
        
        far_visibility = 1.0
        if march.exited:
            if gShadowMode != kShadowOff:
                far_hit = TraceRay(
                    origin=march.exit_point + march.exit_normal * max(1.0e-3, MetersToVoxelUnits(gShadowBiasMeters)),
                    direction=gSunDirection,
                    max_distance=MetersToVoxelUnits(gShadowMaxDistanceMeters)
                )
                far_visibility = saturate(1.0 - gShadowStrength) if far_hit.hit else 1.0
            else:
                far_visibility = 1.0
        
        radiance += ShadeSubsurfaceTransmission(
            march.thickness_meters,
            material.subsurface_scatter_distance_meters,
            MaterialSubsurfaceColorRGB(material),
            march.exit_normal,
            gSunDirection,
            gSunColor * gSunIntensity * far_visibility
        )

    # 10. Write Output
    return float4(radiance, material.base_color_a)
```
## Subtopics

### [Ray Casting and Fragment Shading](12415-ray-casting-and-fragment-shading.md)
Evaluates shading for traced voxel materials by casting primary rays per fragment to determine surface interaction, then computing direct lighting, ambient occlusion (AO), and indirect lighting contributions. It differs from [Basic Gas Rendering Algorithm](12423-basic-gas-rendering-algorithm.md) by focusing on discrete surface hits and fragment-based shading rather than volumetric integration along the ray [G], and builds on [Primary Shading](12386-primary-shading.md) by handling the specific ray-casting-to-fragment pipeline for voxel environments [G].

### [Basic Gas Rendering Algorithm](12423-basic-gas-rendering-algorithm.md)
The Basic Gas Rendering Algorithm is a volume rendering method designed for visualizing Computational Fluid Dynamics (CFD) data, specifically gaseous flows and atmospheric phenomena. It solves the problem of revealing internal flow details, shock waves, and pressure changes that are often obscured by traditional surface-based rendering techniques. Unlike methods that rely on gradient-based surface implication and Phong illumination, this approach uses self-shadowing and volume transparency to provide a deeper understanding of three-dimensional flow structures.

### [Voxel Outgoing Radiance](21259-voxel-outgoing-radiance.md)
Voxel Outgoing Radiance evaluates the diffuse outgoing radiance of a voxel `v` as seen from the side of a face normal `n`, using cached irradiance and material properties. It solves the problem of shading voxel-based participating media by combining pre-computed irradiance with material albedo and emission. It builds on [Primary Shading](12386-primary-shading.md) and differs from [Ray Casting and Fragment Shading](12415-ray-casting-and-fragment-shading.md) by using a cached irradiance texture lookup instead of real-time ray integration, and from [Basic Gas Rendering Algorithm](12423-basic-gas-rendering-algorithm.md) by explicitly evaluating face-dependent radiance.

### [Shading Hyperparameters](23381-shading-hyperparameters.md)
Shading Hyperparameters are configuration values used to control the appearance of volumetric materials during the shading phase of volume rendering [G]. They primarily govern the balance between ambient and diffuse lighting, as well as the intensity of gradient-based shading [G]. This method is a sub-component of [Primary Shading](12386-primary-shading.md), which handles the evaluation of direct and indirect lighting for traced voxel materials [G]. It differs from [Ray Casting and Fragment Shading](12415-ray-casting-and-fragment-shading.md) by focusing specifically on the lighting coefficients rather than the traversal or rasterization logic, and from [Basic Gas Rendering Algorithm](12423-basic-gas-rendering-algorithm.md) by providing tunable parameters for visual fidelity rather than a fixed physical model [G].

### Pixelated Illumination (PX)
A lighting mode that computes illumination in a pixelated or discrete manner, likely matching the voxel grid resolution [S2].

### Indirect Diffuse Pass
Samples the camera depth texture at the current UV coordinates using a point clamp sampler and extracts the red channel. Converts the sampled depth to linear 0-1 range using Linear01Depth and discards the fragment if the value is greater than or equal to 1.0. Constructs lighting data from the input UV and depth, computes the indirect diffuse pixel radiance, and multiplies by IndirectDiffuseModifier. The IndirectDiffuseModifier is a scalar multiplier applied to the indirect diffuse pixel radiance [S3, unofficial].

## Operating characteristics
Not given in the sources.
## Background
Primary Shading is a component of voxel-based rendering engines, specifically implemented in the Destructible Voxel Engine [S1, unofficial]. It is designed to handle complex material interactions in voxel environments, including subsurface scattering and environment lighting [S1, unofficial].
## Sources
[S1] HiroSakuraba/destructible-voxel-engine, https://github.com/HiroSakuraba/destructible-voxel-engine, fetched 2026-10-28 (unofficial)
[S2] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
[S3] Looooong/Unity-SRP-VXGI, https://github.com/Looooong/Unity-SRP-VXGI, fetched 2026-10-28 (unofficial)
