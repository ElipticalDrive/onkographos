# Volumetric Smoke Raymarching with Voxel Grid and FBM Noise

Also called: Raymarcher smoke rendering, VoxelShader compute shader

## Overview
A GPU-based volumetric rendering technique that renders smoke clouds using a voxel grid density field combined with procedural Fractional Brownian Motion (FBM) noise, performing raymarching with Henyey-Greenstein scattering and Beer-Lambert absorption [S1, unofficial]. It differs from pure procedural noise renderers by using a voxel grid for base density and from pure voxel renderers by adding high-frequency FBM detail, combined via a sphere Signed Distance Function (SDF) falloff [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position, camera-to-world matrix, inverse projection matrix, scene depth texture (`_DepthTex`), voxel grid structured buffer, smoke sphere parameters (origin, max radius, normalized time), and rendering settings (steps, multipliers, colors) [S1, unofficial].
*   **Outputs:** `RWTexture2DArray<float4> SmokesArrayResult` (accumulated color) and `RWTexture2DArray<float> SmokeDepthResult` (distance traveled), indexed by `SmokeArrayIndex` [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** `StructuredBuffer<float> voxelGrid` storing density data [S1, unofficial]. Flattened 3D array access uses: `uint flatten(int3 pos) { return pos.x + pos.y * VoxelResolution.x + pos.z * VoxelResolution.x * VoxelResolution.y; }` [S1, unofficial].
*   **Voxel Resolution:** `int3 VoxelResolution` defining grid dimensions [S1, unofficial].
*   **Bounds:** `float3 boundsMin`, `float3 boundsMax` defining the axis-aligned bounding box of the voxel grid in world space [S1, unofficial].

**Parameters:**
*   `marchSteps`: Number of raymarching steps per ray [S1, unofficial].
*   `lightmarchSteps`: Number of steps for the light march [S1, unofficial].
*   `stepSize`: Step size for the main raymarch loop [S1, unofficial].
*   `lightStepSize`: Step size for the light march loop [S1, unofficial].
*   `densityMultiplier`: Multiplier applied to sampled density values [S1, unofficial].
*   `inScatterMultiplier`: Controls in-scattering contribution in Beer's law transmission [S1, unofficial].
*   `outScatterMultiplier`: Controls out-scattering contribution in Beer's law transmission [S1, unofficial].
*   `forwardScatter` ($g_{fwd}$): Asymmetry parameter for forward scattering [S1, unofficial].
*   `backwardScatter` ($g_{bwd}$): Asymmetry parameter for backward scattering [S1, unofficial].
*   `scatterMultiplier`: Multiplier for the scattering term [S1, unofficial].
*   `brightness`: Base brightness multiplier [S1, unofficial].
*   `transmitThreshold`: Minimum transmittance value for clamping [S1, unofficial].
*   `scale`: Frequency multiplier for FBM noise [S1, unofficial].
*   `noiseAmplitude`: Amplitude multiplier for FBM noise [S1, unofficial].
*   `densityOffset`: Threshold subtracted from FBM noise [S1, unofficial].
*   `cloudSpeed`: Vector3 for animating smoke position [S1, unofficial].
*   `normalizedTime`: Used to calculate expanding radius [S1, unofficial].
*   `maxRadius`: Maximum radius of the smoke sphere [S1, unofficial].
*   `_SmokeOrigin`: Center point of the smoke sphere in world space [S1, unofficial].
*   `MAX_DISTANCE`: 200.0 [S1, unofficial].

**Formulas:**
*   Henyey-Greenstein phase function: $H(g, \theta) = \frac{1 - g^2}{4\pi (1 + g^2 - 2g \cos\theta)^{3/2}}$ where $g$ is the asymmetry parameter and $\theta$ is the scattering angle [S1, unofficial].
*   Scatter average: $S = \frac{H(g_{fwd}, \theta) + H(-g_{bwd}, \theta)}{2}$ [S1, unofficial].
*   Beer's Law transmission: $T = e^{-d}$ where $d$ is optical depth [S1, unofficial].
*   FBM Noise: $f = 0.5 N(p) + 0.25 N(p \cdot 3.02) + 0.125 N(p \cdot 3.03) + 0.0625 N(p \cdot 3.01) + 0.03125 N(p \cdot 3.02) + 0.015625 N(p \cdot 3.03)$ [S1, unofficial].
*   Density at position: $D = \text{saturate}(v) \cdot (1 - \text{saturate}(SDF(dist, radius)))$ where $v$ is voxel density, $dist = \max(|rayPos - origin|, radius - v)$, and $SDF(dist, radius) = dist - radius$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Host parameters (set per dispatch)
cam_pos: vec3
inv_proj: mat4
cam_to_world: mat4
depth_tex: texture2d
voxel_grid: buffer<float>
voxel_res: int3
bounds_min: vec3
bounds_max: vec3
smoke_origin: vec3
max_radius: float
normalized_time: float
cloud_speed: vec3
time: float
scale: float
noise_amplitude: float
density_offset: float
density_multiplier: float
march_steps: int
step_size: float
in_scatter_mult: float
light_march_steps: int
light_step_size: float
out_scatter_mult: float
transmit_threshold: float
forward_scatter: float
backward_scatter: float
scatter_color: vec3
light_color: vec3
brightness: float
smoke_array_index: int
buffer_size: vec2
light_dir: vec3

def CSMain(id: int3):
    uv = id.xy / buffer_size
    ray_origin = cam_pos
    clip_uv = vec4(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, 0.0, 1.0)
    world_pos = inv_proj @ clip_uv
    ray_dir = normalize(world_pos.xyz / world_pos.w - ray_origin)
    view_length = length(ray_dir)
    scene_depth_linear = convert_depth_to_linear_eye(depth_tex[uv])
    scene_depth = scene_depth_linear * view_length

    ray_dist = 0.0
    transmit = 1.0
    I = vec3(0.0)
    sample_pos = ray_origin

    while ray_dist < 200.0 and ray_dist < scene_depth:
        if all(sample_pos >= bounds_min) and all(sample_pos < bounds_max):
            break
        sample_pos += ray_dir * 0.4
        ray_dist += 0.4

    if ray_dist >= scene_depth:
        SmokesArrayResult[id.xy, smoke_array_index] = vec4(0.0, 0.0, 0.0, 1.0)
        SmokeDepthResult[id.xy, smoke_array_index] = ray_dist
        return

    scatter = calculate_scatter(ray_dir, light_dir)

    for i in range(march_steps):
        ray_dist += step_size
        sample_pos = ray_origin + ray_dir * ray_dist
        if ray_dist >= scene_depth:
            break
        density = density_at_position(sample_pos) * density_multiplier
        I += density * transmit * light_march(sample_pos, light_dir) * scatter
        transmit *= exp(-density * (1.0 - in_scatter_mult))

    color = I * light_color * scatter_color
    alpha = 1.0 - transmit
    SmokesArrayResult[id.xy, smoke_array_index] = vec4(color * brightness, alpha)
    SmokeDepthResult[id.xy, smoke_array_index] = ray_dist

def density_at_position(pos: vec3) -> float:
    dist = length(pos - smoke_origin)
    radius = normalized_time * max_radius
    sdf = dist - radius
    voxel_pos = (pos - bounds_min) / (bounds_max - bounds_min) * voxel_res
    if not (all(voxel_pos >= vec3(0.0)) and all(voxel_pos < vec3(float(voxel_res.x), float(voxel_res.y), float(voxel_res.z)))):
        return 0.0
    v = trilinear_sample(voxel_grid, voxel_pos, voxel_res)
    noise_pos = pos + cloud_speed * time
    fbm_val = fbm(noise_pos * scale)
    base = v + noise_amplitude * max(0.0, fbm_val - density_offset)
    return saturate(base) * (1.0 - saturate(sdf))

def light_march(pos: vec3, light_dir: vec3) -> float:
    density = 0.0
    l_pos = pos
    for i in range(light_march_steps):
        l_pos += light_dir * light_step_size
        density += max(0.0, density_at_position(l_pos) * light_step_size) * density_multiplier
    transmit = exp(-density * (1.0 - out_scatter_mult))
    return lerp(transmit, 1.0, transmit_threshold)

def calculate_scatter(ray_dir: vec3, light_dir: vec3) -> float:
    cos_theta = dot(ray_dir, light_dir)
    h_fwd = heney_greenstein(forward_scatter, cos_theta)
    h_bwd = heney_greenstein(-backward_scatter, cos_theta)
    return (h_fwd + h_bwd) / 2.0

def heney_greenstein(g: float, cos_theta: float) -> float:
    g_sq = g * g
    num = 1.0 - g_sq
    den = 1.0 + g_sq - 2.0 * g * cos_theta
    return num / (4.0 * 3.14159265 * pow(den, 1.5))

def fbm(p: vec3) -> float:
    return (0.5 * noise(p) + 0.25 * noise(p * 3.02) + 0.125 * noise(p * 3.03) +
            0.0625 * noise(p * 3.01) + 0.03125 * noise(p * 3.02) + 0.015625 * noise(p * 3.03))

def trilinear_sample(grid: buffer<float>, pos: vec3, res: int3) -> float:
    vi = floor(pos)
    vf = frac(pos)
    def flatten(p): return p.x + p.y * res.x + p.z * res.x * res.y
    v000 = grid[flatten(vi)]
    v100 = grid[flatten(vi + vec3(1.0, 0.0, 0.0))]
    v010 = grid[flatten(vi + vec3(0.0, 1.0, 0.0))]
    v110 = grid[flatten(vi + vec3(1.0, 1.0, 0.0))]
    v001 = grid[flatten(vi + vec3(0.0, 0.0, 1.0))]
    v101 = grid[flatten(vi + vec3(1.0, 0.0, 1.0))]
    v011 = grid[flatten(vi + vec3(0.0, 1.0, 1.0))]
    v111 = grid[flatten(vi + vec3(1.0, 1.0, 1.0))]
    x00 = lerp(v000, v100, vf.x)
    x01 = lerp(v010, v110, vf.x)
    x10 = lerp(v001, v101, vf.x)
    x11 = lerp(v011, v111, vf.x)
    y0 = lerp(x00, x01, vf.y)
    y1 = lerp(x10, x11, vf.y)
    return lerp(y0, y1, vf.z)
```

**Edge Cases and Pitfalls:**
*   **Scene Depth Occlusion:** If the raymarch distance exceeds the scene depth (`distanceTraveled >= sceneDepth`), the ray must be terminated and black returned to prevent rendering smoke behind opaque geometry [S1, unofficial].
*   **Voxel Bounds:** Voxel access must be bounded by `boundsMin` and `boundsMax`. If the sample position is outside these bounds, return 0 density [S1, unofficial].
*   **Trilinear Interpolation:** The source mentions a custom weight calculation `weight = 1 - min(abs(seedPos - (vi + i)), VoxelResolution)` which may be incorrect for standard trilinear interpolation [S1, unofficial]. Implementers should verify this against the actual shader code or use standard trilinear interpolation if the custom method produces artifacts.

## Operating characteristics
*   **Dispatch:** Thread groups of $8 \times 8 \times 1$. Number of groups is $\lceil \text{width} / 8 \rceil \times \lceil \text{height} / 8 \rceil \times 1$ [S1, unofficial].
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Combines the structural control of voxel grids with the high-frequency detail of procedural noise. Efficiently handles dynamic smoke via FBM animation [S1, unofficial].
*   **Limitations:** Dependent on voxel grid resolution for base density. Performance scales linearly with march steps and light march steps. Custom trilinear interpolation may introduce artifacts.

## Background
This method is used in real-time graphics applications, specifically within Unity compute shader pipelines, to render dynamic volumetric smoke effects such as smoke grenades [S1, unofficial].

## Sources
[S1] Voltonik/VolumetricSmoke, https://github.com/Voltonik/VolumetricSmoke, fetched 2026-10-28 (unofficial)
