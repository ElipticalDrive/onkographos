# Procedural Volume Cloud Modeling

Also called: Cloud Density Field Generation, Density Sampling and Weather

## Overview
Procedural Volume Cloud Modeling constructs the volumetric density field of clouds by evaluating physical and visual parameters at arbitrary world-space coordinates, primarily using 3D noise textures and weather maps [S1, S2, unofficial]. It solves the problem of generating realistic, time-evolving cloud shapes and densities in real-time rendering by replacing pre-baked data with on-the-fly procedural evaluation [S1, S2, unofficial]. It differs from [Volumetric Cloud Raymarching](1248-volumetric-cloud-raymarching.md) by focusing on the *generation* of the density field rather than the integration of light through it, and from [Baked Cloud Density and AO Sampling](16026-baked-cloud-density-and-ao-sampling.md) by computing density procedurally via noise functions rather than sampling pre-computed 3D textures [S1, S2, unofficial].

## How it works
**Inputs:**
*   World-space position $P_{world}$ (typically Earth-curved coordinates) [S3, unofficial].
*   Time $t$ for advection.
*   `Weather` structure containing global physical parameters (cloud type, layer bounds, wind, lighting, scattering, density modulation) as defined in [Weather & Cloud Parameterization](3617-weather-cloud-parameterization.md).
*   `CloudMap`: A 2D texture (RGBA) storing Cloud Coverage (R), Cloud Type (G), Cloud Erosion (B), and Cloud Wetness (A) [S2, unofficial].
*   `CloudLut`: A texture defining distribution of cloud types and heights, where RGB channels store Density, Erosion, and Ambient Occlusion [S2, unofficial].
*   `ShapeNoise`: A tileable 3D texture containing fractal Perlin-Worley noise for base cloud shape [S2, unofficial].
*   `DetailNoise`: A tileable 3D texture containing fractal Perlin noise for edge erosion and detail [S2, unofficial].

**Outputs:**
*   Volumetric density value $\rho$ (often replicated to RGB for rendering) [S1, unofficial].

**Data Structures:**
*   `Weather`: Struct defined in parent article [3617-weather-cloud-parameterization.md].
*   `CloudMap`: 2D texture, 4 channels (RGBA).
*   `CloudLut`: Texture, 3 channels (RGB).
*   `ShapeNoise`: 3D texture, tileable.
*   `DetailNoise`: 3D texture, tileable.

**Steps:**

1.  **Height Gradient Attenuation**:
    Calculate the vertical position relative to the cloud layer [S1, unofficial]. Let $h$ be the altitude of $P_{world}$, $H_{base}$ be `baseHeight`, and $H_{thick}$ be `thickness` [G]. Define the normalized height $y \in [0, 1]$ within the layer:
    $$ y = \text{clamp}\left(\frac{h - H_{base}}{H_{thick}}, 0.0, 1.0\right) $$
    Apply a vertical remap function to enforce flat bases and rounded tops [S1, unofficial]. A common approach is a smoothstep or polynomial curve that attenuates density near the base and top [G]. For example, using a rounded top profile:
    $$ \text{heightFactor} = \text{smoothstep}(0.0, 0.1, y) \times (1.0 - \text{smoothstep}(0.8, 1.0, y)) $$

2.  **Weather Map Sampling**:
    Sample the `CloudMap` at the horizontal projection of $P_{world}$ (e.g., using XZ coordinates scaled to the map's resolution) [S2, unofficial].
    $$ \text{coverage} = \text{sample}(\text{CloudMap}, P_{xz}).R $$
    $$ \text{cloudType} = \text{sample}(\text{CloudMap}, P_{xz}).G $$
    $$ \text{erosionMap} = \text{sample}(\text{CloudMap}, P_{xz}).B $$
    $$ \text{wetness} = \text{sample}(\text{CloudMap}, P_{xz}).A $$

3.  **Cloud Type Mapping and Layer Selection**:
    Map `cloudType` to specific cloud layers to determine vertical distribution characteristics [S2, unofficial].
    *   $0.0 \le \text{cloudType} < 0.125$: Cirrus (High altitude, low coverage, high erosion) [S2, unofficial].
    *   $0.125 \le \text{cloudType} < 0.25$: Cirrus + Cumulus (Mixed layers) [S2, unofficial].
    *   $0.25 \le \text{cloudType} < 0.5$: Cumulus [S2, unofficial].
    *   $0.5 \le \text{cloudType} \le 1.0$: Cumulonimbus (Low altitude, high coverage, low erosion) [S2, unofficial].
    
    For complex shapes like Cumulonimbus, adjust noise coverage and erosion based on height: high altitude has low coverage and high erosion; low altitude has high coverage and low erosion [S2, unofficial].

4.  **Base Noise Sampling (Shape)**:
    Sample the `ShapeNoise` texture using low-frequency coordinates to generate the basic cloud shape [S2, unofficial]. The coordinates are tiled across kilometers [S1, unofficial].
    $$ P_{shape} = P_{world} \times \text{shape\_scale} + \text{wind} \times t $$
    $$ \text{noiseShape} = \text{sample}(\text{ShapeNoise}, P_{shape}) $$

5.  **Detail Noise Sampling (Erosion)**:
    Sample the `DetailNoise` texture using higher-frequency coordinates to erode the edges of the base shape [S2, unofficial].
    $$ P_{detail} = P_{world} \times \text{detail\_scale} + \text{wind} \times t $$
    $$ \text{noiseDetail} = \text{sample}(\text{DetailNoise}, P_{detail}) $$

6.  **Density Combination and Erosion**:
    Combine the base shape and detail noise. The `CloudLut` G channel (Erosion) affects both detail noise and shape noise calculations [S2, unofficial].
    $$ \text{density} = \text{noiseShape} \times (1.0 - \text{noiseDetail} \times \text{erosionMap} \times \text{cloudLutErosion}) $$
    Apply the height factor and coverage:
    $$ \rho = \text{density} \times \text{heightFactor} \times \text{coverage} $$

7.  **Final Modulation**:
    Apply global density multipliers from the `Weather` structure [S1, unofficial].
    $$ \rho_{final} = \rho \times \text{density} \times \text{extinction} $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def SampleCloudDensity(P_world, t, weather, cloud_map, cloud_lut, shape_noise, detail_noise):
    # Constants for noise scaling
    shape_scale = 0.001  # Low frequency, tiling across kilometers [S1, unofficial]
    detail_scale = 0.01  # High frequency, scaled up [S1, unofficial]
    
    # 1. Height Gradient
    h = P_world.y
    y = clamp((h - weather.baseHeight) / weather.thickness, 0.0, 1.0)
    height_factor = smoothstep(0.0, 0.1, y) * (1.0 - smoothstep(0.8, 1.0, y))
    
    # 2. Weather Map Sampling
    P_xz = vec2(P_world.x, P_world.z)
    coverage = sample(cloud_map, P_xz).r
    cloud_type = sample(cloud_map, P_xz).g
    erosion_map = sample(cloud_map, P_xz).b
    
    # 3. Cloud Type Mapping (for height-based adjustments if needed)
    # For Cumulonimbus (cloud_type >= 0.5), adjust coverage/erosion based on height [S2, unofficial]
    if cloud_type >= 0.5:
        # High altitude: low coverage, high erosion
        # Low altitude: high coverage, low erosion
        pass 
    
    # 4. Base Noise Sampling
    P_shape = P_world * shape_scale + weather.wind * t
    noise_shape = sample(shape_noise, P_shape)
    
    # 5. Detail Noise Sampling
    P_detail = P_world * detail_scale + weather.wind * t
    noise_detail = sample(detail_noise, P_detail)
    
    # 6. Density Combination
    # CloudLut G channel (Erosion) affects both detail and shape noise [S2, unofficial]
    lut_erosion = sample(cloud_lut, vec2(cloud_type, 0.0)).g
    density = noise_shape * (1.0 - noise_detail * erosion_map * lut_erosion)
    
    rho = density * height_factor * coverage
    
    # 7. Final Modulation
    rho_final = rho * weather.density * weather.extinction
    
    return rho_final
```

**Parameters:**
*   `shape_scale`: Frequency of shape noise (low, tiling across kilometers) [S1, unofficial].
*   `detail_scale`: Frequency of detail noise (high, scaled up) [S1, unofficial].
*   `resolution`: Must be exactly 64, 128, or 256 for volume masks [G].
*   `shape_strength`, `detail_strength`, `disturbance_strength`: Must be within $[0.0, 2.0]$ [G].
*   Volume box height multiplier: Standard 4.0 relative to weather height layer [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision**: World-space coordinates for 3D noise sampling can suffer from precision loss at large scales. Use Earth-curved world-space coordinates [S3, unofficial].
*   **Erosion Channel**: The `CloudLut` G channel (Erosion) affects both detail noise and shape noise calculations, which can lead to unexpected results if not tuned carefully [S2, unofficial].
*   **Tiling**: Noise textures must be tileable to avoid seams when sampling across large areas [S2, unofficial].

## Subtopics

### [Cumulus Cloud Rendering Configuration](2897-cumulus-cloud-rendering-configuration.md)
Procedural technique for generating volumetric cloud layers using 2D noise-based textures projected onto geometric primitives, solving real-time simulation efficiency by managing layer ordering and transparency blending.

### [IsimCloudTexture density evaluation](3530-isimcloudtexture-density-evaluation.md)
Computes volumetric density by combining geometric primitives, FBM noise, and depth-based fading via CUDA kernels, differing from general procedural gas modeling by focusing on specific cloud structures.

### [Procedural Gas Modeling via Turbulence](3551-procedural-gas-modeling-via-turbulence.md)
Generates gas density by evaluating turbulence and mapping through a precomputed power table, solving performance bottlenecks of per-sample power function calls.

### [Cloud Density Sampling](4806-cloud-density-sampling.md)
Generates base volumetric density using weighted sum of low-frequency 3D noise (FBM) and remapping, explicitly separating low-frequency base shape from high-frequency detail erosion.

### [Physical Cloud Model (Cumulus Convection)](6212-physical-cloud-model-cumulus-convection.md)
Simulates dynamic evolution of cumulus clouds by solving simplified atmospheric physics equations on a 3D grid, coupling fluid advection with thermodynamic phase transitions.

### [Finite Layer Cloud Shape Generation](8292-finite-layer-cloud-shape-generation.md)
Constructs 3D volume shapes of layer clouds by assembling connected 3D ellipsoidal lobes, solving geometric artifacts of extruding 2D contours.

### [Baked Cloud Density and AO Sampling](16026-baked-cloud-density-and-ao-sampling.md)
Replaces procedural noise with precomputed 3D volume textures containing analytical cloud density and SDFs, solving real-time performance bottlenecks by baking physical density and AO.

### 3D Volume Bake Shader for Volumetric Clouds
A compute shader that computes physical evaluated cloud density at each voxel's Earth-curved world-space coordinate and stores it in a 3D texture [S3, unofficial]. It computes density using full weather map, advection, advection offset, and noise detailing [S3, unofficial]. The 3D texture uses RGBA channels, where A is baseDensity and B is baseAlbedo [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per sample, but depends on the number of noise octaves and texture lookups [G]. Real-time performance is achievable on modern GPUs [S1, S2, unofficial].
*   **Memory Complexity**: Depends on the resolution of the 3D noise textures and the CloudMap/CloudLut. 3D textures can be memory-intensive [S2, unofficial].
*   **Measured Performance**: Varies by hardware and resolution. Using baked textures (as in [Baked Cloud Density and AO Sampling](16026-baked-cloud-density-and-ao-sampling.md)) offers massive performance gains over procedural evaluation [S3, unofficial].
*   **Scaling**: Scales with resolution and number of noise octaves. Advection requires updating noise coordinates over time [S2, unofficial].
*   **Strengths**: Flexible, controllable by artists via CloudMap and CloudLut, supports dynamic weather changes [S2, unofficial].
*   **Limitations**: Computationally expensive for high-resolution procedural evaluation, potential precision issues at large scales [S3, unofficial].
*   **When to Use**: Real-time rendering where dynamic cloud shapes are required and hardware supports 3D texture sampling [S1, S2, unofficial].

## Background
Procedural volume cloud modeling has evolved from simple 2D heightmaps to complex 3D noise-based systems [S2, unofficial]. Unity HDRP 12.0 introduced a widely adopted method using 3D Perlin-Worley noise for shape and Perlin noise for detail [S2, unofficial]. The technique is used in modern PC and console games to create realistic volumetric clouds [S2, unofficial].

## Sources
[S1] Volumetric Clouds with 3D Perlin-Worley Noise in OpenGL, https://salivity.github.io/opengl/article/volumetric-clouds-with-3-d-perlin-worley-noise-in-open-gl, fetched 2026-10-29 (unofficial)
[S2] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
[S3] Enhance volumetric clouds system with precomputed density, 3D AO and shadow transmittance, https://github.com/ricecake/boidsish/pull/708, fetched 2026-10-27 (unofficial)
