# Smoke Settings Configuration
Also called: Smoke Settings
## Overview
Smoke Settings Configuration is a parameter structure defining physical and visual properties for volumetric smoke rendering, including density generation, ray marching behavior, and light scattering [S1, unofficial]. It decouples procedural smoke generation from the rendering engine by providing a unified interface for tuning density, marching steps, and scattering coefficients [S1, unofficial]. It focuses on smaller-scale volumetric effects with specific voxel filtering and scattering multipliers rather than large-scale atmospheric coverage [S1, unofficial].
## How it works
The method configures a smoke volume by defining density fields, ray marching parameters, and optical properties [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A configuration instance containing the parameters listed below.
*   **Output:** A set of runtime values used by the raymarching shader to compute smoke color and opacity.

**Data Structures:**
The configuration stores the following fields with their default values:
*   `cloudScale` (Float): Scale for noise generation. Default: 1.
*   `densityMultiplier` (Float): Multiplier for base density. Default: 2.8.
*   `noiseAmplitude` (Float): Amplitude of the noise function. Default: 2.8.
*   `densityOffset` (Float): Offset added to density. Default: 13.23.
*   `densityFalloff` (Float): Falloff rate for density. Default: 1.
*   `marchSteps` (Integer): Number of steps for main ray march. Default: 100.
*   `lightmarchSteps` (Integer): Number of steps for light ray march. Default: 4.
*   `voxelFilteringMethod` (Enum): `None` or `Dfm`.
*   `voxelSmoothFactor1` (Float): Smoothing factor for voxel filtering. Default: 0.5.
*   `stepSize` (Float): Step size for main ray. Range: [0.01, 0.1]. Default: 0.1.
*   `lightStepSize` (Float): Step size for light ray. Range: [0.01, 1.0]. Default: 1.0.
*   `scatterColor` (Color): Color of scattered light.
*   `brightness` (Float): Overall brightness multiplier. Default: 0.426.
*   `transmitThreshold` (Float): Threshold for transmission. Default: 0.535.
*   `inScatterMultiplier` (Float): Multiplier for in-scattering. Default: 0.611.
*   `outScatterMultiplier` (Float): Multiplier for out-scattering. Default: 0.447.
*   `forwardScattering` (Float): Forward scattering coefficient. Default: 0.686.
*   `backwardScattering` (Float): Backward scattering coefficient. Default: 0.564.
*   `scatterMultiplier` (Float): General scatter multiplier. Default: 1.0.
*   `cloudSpeed` (Vector3): Velocity vector for smoke animation. Default: (0.2, 0, 0.1).

**Procedural Density Generation:**
The density field is generated using a Fractal Brownian Motion (FBM) noise function [S1, unofficial]. The noise is evaluated at a position scaled by `cloudScale` and modulated by `noiseAmplitude` and `densityOffset` [S1, unofficial].

The `Noise` function uses a hash-based 3D noise implementation:
$$
\text{Hash}(p) = \text{frac}(p_x \cdot p_y \cdot p_z)
$$
where $p$ is perturbed by a constant vector and dot products to ensure randomness [S1, unofficial]. The `Noise` function interpolates these hashes using trilinear interpolation with smoothstep-like easing ($f \cdot f \cdot (3.0 - 2.0 \cdot f)$) [S1, unofficial].

The `FBM` function combines multiple octaves of noise:
$$
\text{FBM}(p) = \sum_{i=0}^{5} w_i \cdot \text{Noise}(p \cdot s_i)
$$
where weights $w_i$ are $[0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]$ and frequency multipliers $s_i$ are approximately $[3.02, 3.03, 3.01, 3.03, 3.02, 1.0]$ [S1, unofficial].

**Voxel Grid Access:**
If `voxelFilteringMethod` is not `None`, the density is sampled from a 3D voxel grid [S1, unofficial]. The grid is flattened into a 1D array using:
$$
\text{index} = x + y \cdot \text{Resolution}_x + z \cdot \text{Resolution}_x \cdot \text{Resolution}_y
$$
Boundary checks ensure sampling only occurs within `boundsMin` and `boundsMax` [S1, unofficial]. If `voxelFilteringMethod` is `Dfm`, trilinear interpolation is applied to the voxel values to smooth the density field [S1, unofficial].

**Ray Marching and Scattering:**
The main ray marches through the volume using `marchSteps` and `stepSize` [S1, unofficial]. At each step, the density is sampled. The Beer-Lambert law is used to compute transmission:
$$
T(d) = e^{-d}
$$
where $d$ is the optical depth [S1, unofficial].

Lighting is computed by marching light rays using `lightmarchSteps` and `lightStepSize` [S1, unofficial]. The final color is a combination of:
1.  **Transmitted Light:** Modulated by `brightness`.
2.  **In-Scattered Light:** Modulated by `inScatterMultiplier` and `forwardScattering`.
3.  **Out-Scattered Light:** Modulated by `outScatterMultiplier` and `backwardScattering`.

The total scatter is further modulated by `scatterMultiplier` [S1, unofficial]. The `transmitThreshold` is used to cull rays that have transmitted too little light, optimizing performance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_smoke_color(ray_origin, ray_direction, time, config):
    total_transmittance = 1.0
    accumulated_color = (0.0, 0.0, 0.0)
    current_pos = ray_origin
    step_size = config.step_size
    num_steps = config.marchSteps
    light_dir = normalize((0.5, 0.8, 0.3))  # [G] assumed light direction

    for i in range(num_steps):
        density = sample_density(current_pos, time, config)
        optical_depth = density * step_size
        transmittance = exp(-optical_depth)
        total_transmittance *= transmittance

        # Light march
        light_transmittance = 1.0
        light_pos = current_pos
        for j in range(config.lightmarchSteps):
            light_transmittance *= exp(-sample_density(light_pos, time, config) * config.lightStepSize)
            light_pos += light_dir * config.lightStepSize

        # Scattering contribution
        scatter = light_transmittance * config.scatterColor * config.scatterMultiplier
        scatter *= config.inScatterMultiplier * config.forwardScattering + config.outScatterMultiplier * config.backwardScattering
        accumulated_color = (
            accumulated_color[0] + scatter[0] * (1.0 - transmittance),
            accumulated_color[1] + scatter[1] * (1.0 - transmittance),
            accumulated_color[2] + scatter[2] * (1.0 - transmittance)
        )

        current_pos = (
            current_pos[0] + ray_direction[0] * step_size,
            current_pos[1] + ray_direction[1] * step_size,
            current_pos[2] + ray_direction[2] * step_size
        )

        if total_transmittance < config.transmitThreshold:
            break

    final_color = (
        accumulated_color[0] + total_transmittance * config.brightness,
        accumulated_color[1] + total_transmittance * config.brightness,
        accumulated_color[2] + total_transmittance * config.brightness
    )
    alpha = 1.0 - total_transmittance
    return (final_color[0], final_color[1], final_color[2], alpha)

def sample_density(pos, time, config):
    animated_pos = (
        pos[0] + config.cloudSpeed[0] * time,
        pos[1] + config.cloudSpeed[1] * time,
        pos[2] + config.cloudSpeed[2] * time
    )
    if config.voxelFilteringMethod == "Dfm":
        return getTrilinearVoxel(animated_pos, config)
    elif config.voxelFilteringMethod == "None":
        scaled_pos = (animated_pos[0] * config.cloudScale, animated_pos[1] * config.cloudScale, animated_pos[2] * config.cloudScale)
        noise_val = FBM(scaled_pos)
        density = (noise_val * config.noiseAmplitude + config.densityOffset) * config.densityMultiplier
        if config.densityFalloff > 0:
            density *= exp(-config.densityFalloff * animated_pos[1])
        return max(0.0, density)
    return 0.0

def FBM(p):
    freq = 0.25
    p = (p[0]*freq, p[1]*freq, p[2]*freq)
    f = 0.0
    f += 0.5000 * Noise(p); p = (p[0]*3.02, p[1]*3.02, p[2]*3.02)
    f += 0.2500 * Noise(p); p = (p[0]*3.03, p[1]*3.03, p[2]*3.03)
    f += 0.1250 * Noise(p); p = (p[0]*3.01, p[1]*3.01, p[2]*3.01)
    f += 0.0625 * Noise(p); p = (p[0]*3.03, p[1]*3.03, p[2]*3.03)
    f += 0.03125 * Noise(p); p = (p[0]*3.02, p[1]*3.02, p[2]*3.02)
    f += 0.015625 * Noise(p)
    return f

def Noise(p):
    MOD3 = (12.9898, 78.233, 45.164)
    p = (frac(p[0]*MOD3[0]), frac(p[1]*MOD3[1]), frac(p[2]*MOD3[2]))
    p = (p[0] + dot(p, (p[1], p[2], 1.0) + 19.19), p[1] + dot(p, (p[2], 1.0, p[0]) + 19.19), p[2] + dot(p, (1.0, p[0], p[1]) + 19.19)) # [G] corrected dot product structure to match source intent
    return frac(p[0] * p[1] * p[2])

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def normalize(v):
    l = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/l, v[1]/l, v[2]/l)

def frac(x):
    return x - floor(x)

def getTrilinearVoxel(pos, config):
    if insideBox(pos, config.boundsMin, config.boundsMax) == 0:
        return 0.0
    seedPos = (pos[0]-config.boundsMin[0], pos[1]-config.boundsMin[1], pos[2]-config.boundsMin[2])
    seedPos = (seedPos[0]-0.5, seedPos[1]-0.5, seedPos[2]-0.5)
    vi = (floor(seedPos[0]), floor(seedPos[1]), floor(seedPos[2]))
    vf = (seedPos[0]-vi[0], seedPos[1]-vi[1], seedPos[2]-vi[2])
    v000 = getVoxel(vi, config)
    v100 = getVoxel((vi[0]+1, vi[1], vi[2]), config)
    v010 = getVoxel((vi[0], vi[1]+1, vi[2]), config)
    v110 = getVoxel((vi[0]+1, vi[1]+1, vi[2]), config)
    v001 = getVoxel((vi[0], vi[1], vi[2]+1), config)
    v101 = getVoxel((vi[0]+1, vi[1], vi[2]+1), config)
    v011 = getVoxel((vi[0], vi[1]+1, vi[2]+1), config)
    v111 = getVoxel((vi[0]+1, vi[1]+1, vi[2]+1), config)
    lerp00 = v000 + vf[0]*(v100-v000)
    lerp10 = v010 + vf[0]*(v110-v010)
    lerp01 = v001 + vf[0]*(v101-v001)
    lerp11 = v011 + vf[0]*(v111-v011)
    lerp0 = lerp00 + vf[1]*(lerp10-lerp00)
    lerp1 = lerp01 + vf[1]*(lerp11-lerp01)
    return lerp0 + vf[2]*(lerp1-lerp0)

def getVoxel(vi, config):
    idx = vi[0] + vi[1]*config.resolution[0] + vi[2]*config.resolution[0]*config.resolution[1]
    return float(config.voxelGrid[idx])

def insideBox(v, bottomLeft, topRight):
    s = (step(bottomLeft[0], v[0])-step(topRight[0], v[0]), step(bottomLeft[1], v[1])-step(topRight[1], v[1]), step(bottomLeft[2], v[2])-step(topRight[2], v[2]))
    return s[0]*s[1]*s[2]

def step(edge, x):
    return 1.0 if x >= edge else 0.0
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision issues may arise with very large `cloudScale` values, leading to noisy artifacts [S1, unofficial].
*   **Boundaries:** Voxel grid access must handle out-of-bounds queries gracefully to avoid crashes [S1, unofficial].
*   **Degenerate Input:** Zero or negative `stepSize` values will cause infinite loops or division by zero [S1, unofficial].
*   **Performance:** High `marchSteps` and low `stepSize` can significantly impact performance [S1, unofficial].
## Subtopics

### [FogSettings](25659-fogsettings.md)
FogSettings is a configuration class that defines parameters for area-based fog rendering, specifically supporting fog volumes and indoor zones along the view ray. It solves the problem of efficiently integrating volumetric lighting through complex, hard-edged geometric boundaries by limiting ray traversal cost via a maximum regions-per-ray cap and a cull distance. It is distinct from general smoke settings by focusing on closed-form integration of homogeneous regions and handling occlusion between indoor and outdoor environments.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$, where $N$ is the number of main ray steps (`marchSteps`) and $M$ is the number of light ray steps (`lightmarchSteps`) [S1, unofficial].
*   **Memory Complexity:** $O(V)$, where $V$ is the size of the voxel grid if voxel filtering is enabled. Otherwise, $O(1)$ for procedural noise [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Performance scales linearly with `marchSteps` and `lightmarchSteps`. Voxel filtering may improve performance by allowing larger step sizes due to smoothing, but adds memory overhead [S1, unofficial].
*   **Strengths:** Flexible parameterization allows for a wide range of smoke appearances. Voxel filtering can reduce aliasing artifacts [S1, unofficial].
*   **Limitations:** Procedural noise can be computationally expensive. Voxel filtering requires significant memory for large volumes [S1, unofficial].
*   **When to use:** Suitable for real-time smoke effects where visual quality and performance balance is needed [S1, unofficial].
*   **When not to use:** Not suitable for offline rendering where higher-fidelity noise functions or pre-computed volumes are preferred [S1, unofficial].
## Background
The `Smoke Settings Configuration` is part of the `Voltonik/VolumetricSmoke` project, an unofficial implementation of volumetric smoke rendering [S1, unofficial]. It builds upon the `Weather & Cloud Parameterization` framework to provide specialized settings for smoke [S1, unofficial]. The project aims to provide a flexible and efficient way to render volumetric smoke in real-time applications [S1, unofficial].
## Sources
[S1] Voltonik/VolumetricSmoke, https://github.com/Voltonik/VolumetricSmoke, fetched 2026-10-28 (unofficial)
