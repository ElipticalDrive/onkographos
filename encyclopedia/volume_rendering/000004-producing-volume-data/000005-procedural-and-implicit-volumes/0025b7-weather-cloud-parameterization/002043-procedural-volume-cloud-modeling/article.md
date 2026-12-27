# Procedural Volume Cloud Modeling

Also called: Cloud Density Field Generation, Density Sampling and Weather

## Overview
Procedural Volume Cloud Modeling constructs the volumetric density field of a cloud layer by evaluating physical and visual parameters at arbitrary world-space coordinates [S1, S2, unofficial]. It solves the problem of generating realistic, time-evolving cloud shapes without pre-baked geometry by combining low-frequency base noise with high-frequency erosion, modulated by a 2D weather map and vertical height gradients [S1, S2, unofficial]. It differs from [Volumetric Cloud Raymarching](1248-volumetric-cloud-raymarching.md) by focusing on the *generation* of the density field rather than the integration of light through it, and from [Baked Cloud Density and AO Sampling](16026-baked-cloud-density-and-ao-sampling.md) by computing density on-the-fly via noise functions rather than sampling pre-computed textures [S1, S2, unofficial].

## How it works
**Inputs:**
*   World-space position $P = (x, y, z)$ [S1, unofficial].
*   Time $t$ [S1, unofficial].
*   `Weather` configuration structure (see [Weather & Cloud Parameterization](3617-weather-cloud-parameterization.md)) [S1, unofficial].
*   `CloudMap`: A 2D texture storing spatial attributes [S2, unofficial].
*   `ShapeNoise`: A tileable 3D texture (Fractal Perlin-Worley) [S2, unofficial].
*   `DetailNoise`: A tileable 3D texture (Fractal Perlin) [S2, unofficial].

**Outputs:**
*   Scalar density value $\rho \in [0, 1]$ [S1, unofficial].

**Data Structures:**
1.  **CloudMap** (2D Texture, RGBA):
    *   R: Cloud Coverage (float) [S2, unofficial].
    *   G: Cloud Type (float, $[0, 1]$) [S2, unofficial].
    *   B: Cloud Erosion (float) [S2, unofficial].
    *   A: Cloud Wetness (float) [S2, unofficial].
2.  **CloudLut** (2D Texture, RGB):
    *   R: Density distribution [S2, unofficial].
    *   G: Erosion distribution [S2, unofficial].
    *   B: Ambient Occlusion [S2, unofficial].
3.  **Noise Textures**:
    *   Must be tileable to support kilometer-scale tiling [S2, unofficial].

**Steps:**

1.  **Sample Weather Map**:
    Project the world-space horizontal coordinates $(x, z)$ onto the `CloudMap` using the configured resolution and offset [S1, S2, unofficial]. Sample the texture to retrieve `coverage`, `cloudType`, `erosion`, and `wetness` [S1, S2, unofficial].

2.  **Determine Cloud Type Profile**:
    Map `cloudType` to a specific cloud layer profile [S2, unofficial]. The mapping is defined as:
    *   $[0.0, 0.125)$: Cirrus (High layer) [S2, unofficial].
    *   $[0.125, 0.25)$: Cirrus + Cumulus (Dual layer) [S2, unofficial].
    *   $[0.25, 0.5)$: Cumulus [S2, unofficial].
    *   $[0.5, 1.0]$: Cumulonimbus [S2, unofficial].
    *   *Note*: For complex shapes like Cumulonimbus, coverage and erosion are adjusted based on height: high altitude has low coverage and high erosion; low altitude has high coverage and low erosion [S2, unofficial].

3.  **Apply Height Gradient**:
    Remap the vertical coordinate $y$ relative to the cloud layer defined by `baseHeight` and `thickness` from the `Weather` config [S1, S2, unofficial]. Use vertical remap functions to enforce a flat cloud base and rounded tops [S1, unofficial].

4.  **Sample Base Shape Noise**:
    Calculate the base shape noise $N_{base}$ using the `ShapeNoise` texture [S2, unofficial].
    *   Input coordinates use a low frequency to tile across kilometers [S1, unofficial].
    *   The noise is a Fractal Brownian Motion (FBM) of Perlin-Worley noise [S2, unofficial].
    *   Apply wind advection by offsetting the sampling coordinates with horizontal wind vectors scaled by time [S1, unofficial].
    *   The result is modulated by the `coverage` from the Weather Map [S2, unofficial].

5.  **Sample Detail Erosion Noise**:
    Calculate the detail noise $N_{detail}$ using the `DetailNoise` texture [S2, unofficial].
    *   Input coordinates are scaled by a higher frequency [S1, unofficial].
    *   The noise is a Fractal Brownian Motion (FBM) of Perlin noise [S2, unofficial].
    *   This noise is used to erode the edges of the base shape [S1, unofficial].
    *   *Pitfall*: The `CloudLut` G channel (Erosion) affects both detail noise and shape noise calculations [S2, unofficial].

6.  **Combine and Erode**:
    Combine the base shape and detail noise. The erosion factor (from `CloudMap` B channel or `CloudLut` G channel) controls the threshold at which the detail noise cuts into the base shape [S1, S2, unofficial].
    $$ \rho = \text{Remap}(N_{base} - \text{ErosionFactor} \cdot N_{detail}) $$
    Where `Remap` clamps the result to $[0, 1]$ and applies the vertical height gradient attenuation [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def SampleCloudDensity(world_pos: tuple[float, float, float], time: float, weather: dict, cloud_map: dict, shape_noise: dict, detail_noise: dict) -> float:
    # 1. Sample Weather Map
    uv = (world_pos[0], world_pos[2])
    weather_data = cloud_map.sample(uv)
    coverage = weather_data['r']
    cloud_type = weather_data['g']
    erosion_param = weather_data['b']
    wetness = weather_data['a']

    # 2. Determine Height Bounds
    base_h = weather['base_height']
    thick = weather['thickness']
    y_rel = (world_pos[1] - base_h) / thick

    # 3. Height Gradient Attenuation
    if y_rel < 0.0:
        return 0.0
    # Linear approximation of smoothstep for rounded top [G]
    top_atten = max(0.0, min(1.0, (1.0 - y_rel) / 0.2))

    # 4. Base Shape Noise (Perlin-Worley FBM)
    scale_base = weather['noise_scale_base']
    wind_offset = (weather['wind_x'] * time, weather['wind_z'] * time)
    uv_base = (uv[0] + wind_offset[0], uv[1] + wind_offset[1])
    base_noise_val = sample_fbm(shape_noise, (uv_base[0] * scale_base, uv_base[1] * scale_base, world_pos[1] * scale_base), primitive='perlin_worley')

    # 5. Detail Noise (Perlin FBM)
    scale_detail = weather['noise_scale_detail']
    uv_detail = (uv[0] + wind_offset[0], uv[1] + wind_offset[1])
    detail_noise_val = sample_fbm(detail_noise, (uv_detail[0] * scale_detail, uv_detail[1] * scale_detail, world_pos[1] * scale_detail), primitive='perlin')

    # 6. Combine and Erode
    eroded_shape = base_noise_val - erosion_param * detail_noise_val
    density = eroded_shape * coverage
    density *= top_atten
    return max(0.0, min(1.0, density))

def sample_fbm(tex: dict, uv: tuple[float, float, float], primitive: str) -> float:
    # Standard FBM octave summation using the specified primitive [G]
    val = 0.0
    amp = 1.0
    freq = 1.0
    for _ in range(4):
        val += amp * tex.sample(uv[0] * freq, uv[1] * freq, uv[2] * freq)
        amp *= 0.5
        freq *= 2.0
    return val
```

## Subtopics

### [Cumulus Cloud Rendering Configuration](2897-cumulus-cloud-rendering-configuration.md)
A procedural technique for generating and rendering volumetric cloud layers using 2D noise-based textures projected onto geometric primitives such as planes or domes. It solves the problem of efficiently simulating cloud cover in real-time simulations by managing layer ordering and environment integration to satisfy OpenGL transparency blending requirements.

### [IsimCloudTexture density evaluation](3530-isimcloudtexture-density-evaluation.md)
Computes the volumetric density of a cloud at a given point in space by combining geometric primitives (text segments or implicit cloud bodies), fractal Brownian motion (FBM) noise, and depth-based fading. It differs from general procedural gas modeling by focusing on specific cloud structures (text-based or layered bodies) and from simple cloud density sampling by generating the density field procedurally via CUDA kernels rather than sampling pre-baked data. The method outputs a grayscale density value (replicated to RGB) suitable for volume rendering.

### [Procedural Gas Modeling via Turbulence](3551-procedural-gas-modeling-via-turbulence.md)
Generates volumetric gas density by evaluating a turbulence function and mapping the result through a precomputed power table. It solves the problem of efficiently computing realistic gas density fields for volume rendering by replacing expensive per-sample power function calls with a lookup table.

### [Cloud Density Sampling](4806-cloud-density-sampling.md)
Generates the base volumetric density of clouds by combining low-frequency 3D noise textures using a weighted sum (Fractal Brownian Motion, FBM) and remapping the result to control cloud shape and coverage. It differs from its siblings by explicitly separating the low-frequency base shape generation from high-frequency detail erosion and atmospheric distortion, utilizing a specific 3D texture channel layout to encode FBM weights directly.

### [Physical Cloud Model (Cumulus Convection)](6212-physical-cloud-model-cumulus-convection.md)
Simulates the dynamic evolution of cumulus clouds by solving simplified atmospheric physics equations on a 3D grid. It solves the problem of generating realistic, time-evolving cloud shapes and densities by coupling fluid advection with thermodynamic phase transitions, distinguishing itself from static procedural noise methods by explicitly modeling buoyancy, condensation, and evaporation. Unlike full-scale Computational Fluid Dynamics (CFD) which resolves all turbulent scales, this model uses a coarse grid with parameterized friction and ignores Coriolis effects to maintain computational efficiency for animation.

### [Finite Layer Cloud Shape Generation](8292-finite-layer-cloud-shape-generation.md)
A procedural method for constructing the 3D volume shapes of layer cloud types (Cirrus, Altostratus, Nimbostratus, Stratocumulus, Stratus) by assembling a chain of connected 3D ellipsoidal lobes. It solves the geometric artifact where extruding a 2D cloud contour into a column creates a degenerate cylinder along the Z-axis, instead producing a natural side edge with vertical presence variation. It differs from its siblings [Cumulonimbus and Cumulus Shape Generation](8296-cumulonimbus-and-cumulus-shape-generation.md) and [IsimCloudTexture density evaluation](3530-isimcloudtexture-density-evaluation.md) by specifically targeting the flat, stratified structure of layer clouds rather than convective or generic volumetric structures.

### [Baked Cloud Density and AO Sampling](16026-baked-cloud-density-and-ao-sampling.md)
Replaces procedural noise evaluation with precomputed 3D volume textures containing analytical cloud density and Signed Distance Fields (SDF) derived from tileable 3D Worley cells. It solves the performance bottleneck of real-time procedural cloud rendering by baking physical density and local Ambient Occlusion (AO) into a 3D texture, allowing raymarchers to sample data directly. Unlike its siblings that rely on multi-octave 2D heightmaps or procedural turbulence, this approach uses horizontal tiling and full advection support for efficient space skipping.

### 3D Volume Bake Shader for Volumetric Clouds
A compute shader that computes physical evaluated cloud density at each voxel's Earth-curved world-space coordinate and stores it in a 3D texture [S3, unofficial]. It computes physical evaluated cloud density using full weather map, advection, advection offset, and noise detailing at each voxel's Earth-curved world-space coordinate [S3, unofficial]. It stores the evaluated density in both the baseAlbedo (B) and baseDensity (A) channels of the 3D texture [S3, unofficial]. The 3D texture uses RGBA channels, where A is baseDensity and B is baseAlbedo [S3, unofficial].

## Operating characteristics
*   **Performance**: Real-time procedural modeling is standard on PC/Console [S2, unofficial]. Baked approaches offer massive performance gains for raymarching by avoiding procedural evaluation [S3, unofficial].
*   **Strengths**: Generates density on-the-fly via noise functions rather than sampling pre-computed textures [S1, S2, unofficial]. Easy to animate via time offsets [S1, unofficial].
*   **Limitations**: Can be computationally expensive if high-frequency noise is sampled densely; requires careful tuning of noise parameters to avoid degenerate geometry (strength parameters $[0.0, 2.0]$) [S2, unofficial].
*   **Scaling**: Not given in the sources.

## Background
The method originates from real-time volumetric cloud rendering techniques for PC and console games, popularized by implementations in Unity HDRP and games like Horizon and Red Dead Redemption 2 [S2, unofficial]. It relies on the combination of Perlin-Worley noise for base shapes and Perlin noise for detail erosion, modulated by 2D weather maps [S1, S2, unofficial].

## Sources
[S1] Volumetric Clouds with 3D Perlin-Worley Noise in OpenGL, https://salivity.github.io/opengl/article/volumetric-clouds-with-3-d-perlin-worley-noise-in-open-gl, fetched 2026-10-29 (unofficial)
[S2] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
[S3] Enhance volumetric clouds system with precomputed density, 3D AO and shadow transmittance, https://github.com/ricecake/boidsish/pull/708, fetched 2026-10-27 (unofficial)
