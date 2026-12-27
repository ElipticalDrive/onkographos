# Precomputed Volume Rendering of Atmospheric Scattering

Also called: Multi-scattering Texture Lookup, vsgAtmosphere

## Overview
A technique that precomputes single and multiple scattering of light in the atmosphere into 3D textures (scattering_texture, single_mie_scattering_texture) and a 2D transmittance texture, then renders the sky by sampling these textures during ray traversal to compute radiance [S1, unofficial]. It uses precomputed 3D textures for scattering instead of real-time ray marching for multiple bounces, trading memory for runtime performance [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position, view direction, sun direction, sun angular radius, atmospheric parameters (scale heights, scattering coefficients, albedos), and precomputed texture data [S1, unofficial].
*   **Outputs:** Final sky color (radiance) per pixel [S1, unofficial].

**Data Structures:**
*   **AtmosphereModelSettings:** Contains configuration parameters for the atmosphere model [S1, unofficial].
    *   `transmittanceWidth`: 256 [S1, unofficial].
    *   `transmittanceHeight`: 64 [S1, unofficial].
    *   `scatteringR`: 32 [S1, unofficial].
    *   `scatteringMU`: 128 [S1, unofficial].
    *   `scatteringMU_S`: 32 [S1, unofficial].
    *   `scatteringNU`: 8 [S1, unofficial].
    *   `irradianceWidth`: 64 [S1, unofficial].
    *   `irradianceHeight`: 16 [S1, unofficial].
    *   `precomputedWavelenghts`: 15 [S1, unofficial].
    *   `sunAngularRadius`: 0.0193f [S1, unofficial].
    *   `miePhaseFunction_g`: 0.8f [S1, unofficial].
    *   `maxSunZenithAngle`: 120.0 degrees (converted to radians) [S1, unofficial].
    *   `kRayleigh`: 1.24062e-6 [S1, unofficial].
    *   `kRayleighScaleHeight`: 8000.0 m [S1, unofficial].
    *   `kMieScaleHeight`: 1200.0 m [S1, unofficial].
    *   `kMieAngstromAlpha`: 0.0 [S1, unofficial].
    *   `kMieAngstromBeta`: 5.328e-3 [S1, unofficial].
    *   `kMieSingleScatteringAlbedo`: 0.9 [S1, unofficial].
    *   `kGroundAlbedo`: 0.1 [S1, unofficial].
    *   `kAtmoshpereHeight`: 60000.0 m [S1, unofficial].
    *   `kDobsonUnit`: 2.687e20 molecules.m^-2 [S1, unofficial].
    *   `kMaxOzoneNumberDensity`: 300.0 * kDobsonUnit / 15000.0 m^-3 [S1, unofficial].
*   **DensityProfileLayer:** Struct used for density profiles [S1, unofficial].
    *   `width`: float [S1, unofficial].
    *   `exp_term`: float [S1, unofficial].
    *   `exp_scale`: float [S1, unofficial].
    *   `linear_term`: float [S1, unofficial].
    *   `constant_term`: float [S1, unofficial].
    *   Constructor normalizes `width` by `lengthUnitInMeters` and scales `exp_scale` by `lengthUnitInMeters` [S1, unofficial].
*   **Uniform Buffers (GLSL):**
    *   `Settings`: `vec4 whitePoint`, `vec2 sunSize` [S1, unofficial].
    *   `Positional`: `vec4 sunDirectionExp` (xyz is direction, w is a scaling factor or exponent component), `vec4 cameraPos` [S1, unofficial].
*   **Push Constants:** `mat4 projection`, `mat4 modelView` (commented as inverse) [S1, unofficial].

**Precomputation Steps:**
The precomputation is performed using compute shaders in a Vulkan pipeline [S1, unofficial]. The process involves several sequential passes [S1, unofficial]:
1.  **Transmittance Computation:** Dispatch `compute_transmittance_cs.glsl` with dimensions `ceil(transmittanceWidth / numThreads)` × `ceil(transmittanceHeight / numThreads)` × 1 [S1, unofficial].
2.  **Irradiance Computation:** Dispatch `compute_irradiance_cs.glsl` with dimensions `ceil(irradianceWidth / numThreads)` × `ceil(irradianceHeight / numThreads)` × 1 [S1, unofficial].
3.  **Single Scattering Computation:** Dispatch `compute_single_scattering_cs.glsl` with dimensions `scatteringWidth / numThreads` × `scatteringHeight / numThreads` × `scatteringDepth / numThreads` [S1, unofficial].
4.  **Scattering Density Computation:** Dispatch `compute_scattering_density_cs.glsl` with dimensions `ceil(scatteringWidth() / numThreads)` × `ceil(scatteringHeight() / numThreads)` × `ceil(scatteringDepth() / numThreads)` [S1, unofficial].
5.  **Indirect Irradiance Computation:** Dispatch `compute_indirect_irradiance_cs.glsl` with dimensions `ceil(irradianceWidth / numThreads)` × `ceil(irradianceHeight / numThreads)` × 1 [S1, unofficial].
6.  **Multiple Scattering Computation:** Dispatch `compute_multiple_scattering_cs.glsl` with dimensions `ceil(scatteringWidth() / numThreads)` × `ceil(scatteringHeight() / numThreads)` × `ceil(scatteringDepth() / numThreads)` [S1, unofficial].

**Wavelength Sampling:**
The precomputation is done for multiple wavelengths [S1, unofficial]. The number of iterations is `(precomputedWavelenghts + 2) / 3` [S1, unofficial]. The wavelength step is `dlambda = (kLambdaMax - kLambdaMin) / (3 * num_iterations)` [S1, unofficial]. For each iteration `i`, three wavelengths are sampled:
*   `lambda_0 = kLambdaMin + (3 * i + 0.5) * dlambda` [S1, unofficial]
*   `lambda_1 = kLambdaMin + (3 * i + 1.5) * dlambda` [S1, unofficial]
*   `lambda_2 = kLambdaMin + (3 * i + 2.5) * dlambda` [S1, unofficial]
A luminance conversion matrix is computed using CIE color matching functions and an XYZ to SRGB conversion matrix [S1, unofficial]. The coefficient for a component `c` and wavelength `lambda` is: `coeff(lambda, c) = (XYZ_TO_SRGB[c*3] * x + XYZ_TO_SRGB[c*3+1] * y + XYZ_TO_SRGB[c*3+2] * z) * dlambda` [S1, unofficial], where `x, y, z` are the CIE color matching function values for `lambda` [S1, unofficial].

**Rendering Steps (Pseudocode):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_sky(camera_pos, view_direction, sun_direction, sun_size_y, white_point, sun_direction_exp_a):
    view_dir = normalize(view_direction)
    transmittance = vec3(0.0)
    # Sample precomputed 3D scattering textures and 2D transmittance texture
    # to compute radiance and transmittance based on camera position and view direction [S1, unofficial].
    radiance, transmittance = compute_sky_radiance(camera_pos, view_dir, 4.0, sun_direction)
    if dot(view_dir, sun_direction) > sun_size_y:
        radiance = radiance + transmittance * compute_solar_radiance()
    scale = white_point.rgb * sun_direction_exp_a
    out_color = vec4(pow(vec3(1.0) - exp(-radiance / scale), vec3(1.0 / 2.2)), 1.0)
    return out_color
```

**Formulas:**
*   **Solar Radiance:** $L_{sun} = \frac{I_{solar}}{\pi r_{sun}^2} \times C_{luminance}$, where $I_{solar}$ is solar irradiance, $r_{sun}$ is sun angular radius, and $C_{luminance}$ is the spectral radiance to luminance conversion factor [S1, unofficial].
*   **Tone Mapping:** $C_{out} = (1 - e^{-L / (W \cdot S)})^{1/2.2}$, where $L$ is radiance, $W$ is white point, and $S$ is a scaling factor from `sunDirectionExp.a` [S1, unofficial].

**Parameters:**
*   `AtmosphereModelSettings::transmittanceWidth = 256` [S1, unofficial].
*   `AtmosphereModelSettings::transmittanceHeight = 64` [S1, unofficial].
*   `AtmosphereModelSettings::scatteringR = 32` [S1, unofficial].
*   `AtmosphereModelSettings::scatteringMU = 128` [S1, unofficial].
*   `AtmosphereModelSettings::scatteringMU_S = 32` [S1, unofficial].
*   `AtmosphereModelSettings::scatteringNU = 8` [S1, unofficial].
*   `AtmosphereModelSettings::irradianceWidth = 64` [S1, unofficial].
*   `AtmosphereModelSettings::irradianceHeight = 16` [S1, unofficial].
*   `AtmosphereModelSettings::precomputedWavelenghts = 15` [S1, unofficial].
*   `AtmosphereModelSettings::sunAngularRadius = 0.0193f` [S1, unofficial].
*   `AtmosphereModelSettings::miePhaseFunction_g = 0.8f` [S1, unofficial].
*   `AtmosphereModelSettings::maxSunZenithAngle = 120.0 degrees` [S1, unofficial].
*   `AtmosphereModelSettings::kRayleigh = 1.24062e-6` [S1, unofficial].
*   `AtmosphereModelSettings::kRayleighScaleHeight = 8000.0 m` [S1, unofficial].
*   `AtmosphereModelSettings::kMieScaleHeight = 1200.0 m` [S1, unofficial].
*   `AtmosphereModelSettings::kMieAngstromAlpha = 0.0` [S1, unofficial].
*   `AtmosphereModelSettings::kMieAngstromBeta = 5.328e-3` [S1, unofficial].
*   `AtmosphereModelSettings::kMieSingleScatteringAlbedo = 0.9` [S1, unofficial].
*   `AtmosphereModelSettings::kGroundAlbedo = 0.1` [S1, unofficial].
*   `AtmosphereModelSettings::kAtmoshpereHeight = 60000.0 m` [S1, unofficial].
*   `AtmosphereModelSettings::kDobsonUnit = 2.687e20 molecules.m^-2` [S1, unofficial].
*   `AtmosphereModelSettings::kMaxOzoneNumberDensity = 300.0 * kDobsonUnit / 15000.0 m^-3` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Precision issues may arise when using half precision on the GPU, particularly for large values in the luminance conversion [S1, unofficial]. The implementation avoids including `MAX_LUMINOUS_EFFICACY` in the precomputation and adds it back in the shader via `SKY_SPECTRAL_RADIANCE_TO_LUMINANCE` [S1, unofficial].
*   The sun intersection check uses a dot product threshold based on `settings.sunSize.y` [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering is fast as it involves texture lookups and simple arithmetic [S1, unofficial]. Precomputation is expensive and done offline or at startup [S1, unofficial].
*   **Memory Complexity:** High memory usage due to 3D textures for scattering and 2D textures for transmittance and irradiance [S1, unofficial]. The size of these textures is defined by the `AtmosphereModelSettings` [S1, unofficial].
*   **Strengths:** Real-time performance for sky rendering [S1, unofficial]. Supports multiple scattering effects [S1, unofficial].
*   **Limitations:** High memory consumption [S1, unofficial]. Precomputation time [S1, unofficial]. Limited flexibility for dynamic atmospheric changes (requires re-precomputation) [S1, unofficial].
*   **When to use:** When real-time sky rendering with multiple scattering is required and memory is not a constraint [S1, unofficial].
*   **When not to use:** When memory is limited or the atmosphere needs to change dynamically in a way that requires frequent re-precomputation [S1, unofficial].

## Background
This technique is part of the Vulkan Scene Graph (vsg) ecosystem [S1, unofficial]. The implementation uses Vulkan compute shaders for precomputation and rendering [S1, unofficial].

## Sources
[S1] asafran/vsgAtmosphere, https://github.com/asafran/vsgAtmosphere, fetched 2026-11-08 (unofficial)
