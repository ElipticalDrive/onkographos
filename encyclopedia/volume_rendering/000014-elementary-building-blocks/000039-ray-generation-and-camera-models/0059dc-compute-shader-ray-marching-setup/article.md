# Compute Shader Ray Marching Setup
Also called: Ray Marching Setup, Volume Ray Marching (Combined with Light)
## Overview
This method configures the GPU compute pipeline to render volumetric effects (such as smoke) by marching rays through a voxel grid and accumulating density, which is then composited over a camera feed [S2, unofficial]. It differs from standard CPU-based ray generation by mapping one thread per pixel to a tiled block structure and computing normalized UV coordinates and ray directions directly within the compute shader, rather than interpolating pre-computed corner rays [S1, unofficial][S2, unofficial].
## How it works
**Inputs and Outputs**
- **Inputs**: Screen resolution, camera matrices (`_CamToWorldMatrix`, `_invProjectionMatrix`), voxel grid occupancy data, procedural noise texture (Worley noise), and parameters (`_RayMaxLength`, `smoothing`, `densityMUlt`, `step_size`) [S1, unofficial][S2, unofficial].
- **Outputs**: A `RWTexture2D<float4>` result buffer (format `ARGB64`, linear) containing the accumulated smoke density [S2, unofficial].

**Data Structures**
- **Voxel Grid**: Flattened 1D buffer where 3D coordinates $(x, y, z)$ map to index $z \cdot (X \cdot Y) + y \cdot X + x$, with $X, Y$ representing grid dimensions [S2, unofficial]. Out-of-bounds access returns $-1$ to distinguish empty space from volume boundaries [S2, unofficial].
- **Noise Texture**: `RWTexture2D` storing animated Worley noise values [S2, unofficial].
- **Result Texture**: `RWTexture2D<float4>` for final output [S2, unofficial].

**Parameters**
- `_RayMaxLength`: Maximum ray length. Default: $50.0$ [S2, unofficial].
- `smoothing`: Density smoothing factor [S2, unofficial].
- `densityMUlt`: Density multiplier [S2, unofficial].
- `CB_SAMPLE_RES`: Sample resolution constant [S1, unofficial].
- `step_size`: Fixed step length per march iteration [S2, unofficial].

**Steps**
1. **Resolution Calculation**: Compute render width and height as $\lceil \text{Screen.width} / 8 \rceil$ and $\lceil \text{Screen.height} / 8 \rceil$ [S2, unofficial].
2. **Resource Binding**: Create and bind the result texture (`smokeTexture`) [S2, unofficial]. Bind CBVs for per-object, per-frame, and sample resolution [S1, unofficial]. Bind SRVs for colors (index 0) and light map (index 1) [S1, unofficial]. Bind cube map at specific LOD for culling if `_CPU_CUBE_FACE_CULL` is defined [S1, unofficial]. Bind `LINEAR_CLAMP` sampler [S1, unofficial].
3. **Dispatch Setup**: Calculate grid size for dispatch by shifting `m_gridSize.x` right by `m_cubeMapLOD` [S1, unofficial]. Dispatch compute shader with group counts: $x = \text{smokeTexture.width} / 8$, $y = \text{smokeTexture.height} / 8$, $z = 1$ (or `m_cubeFaceCount` for cubemaps) [S1, unofficial][S2, unofficial].
4. **Per-Pixel Ray Marching (Compute Shader)**: Reconstruct world-space ray from pixel UV [S2, unofficial]. Perform two-stage march: Stage 1 steps cheaply along the ray doing occupancy lookups until it enters a smoke voxel or exceeds the maximum ray length [S2, unofficial]. Stage 2 accumulates density over a bounded number of samples [S2, unofficial]. Composite result over camera feed [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mat_mul_vec_4x4(M, v):
    return (M[0]*v[0] + M[4]*v[1] + M[8]*v[2] + M[12]*v[3],
            M[1]*v[0] + M[5]*v[1] + M[9]*v[2] + M[13]*v[3],
            M[2]*v[0] + M[6]*v[1] + M[10]*v[2] + M[14]*v[3],
            M[3]*v[0] + M[7]*v[1] + M[11]*v[2] + M[15]*v[3])

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if mag == 0: return (0.0, 0.0, 0.0)
    return (v[0]/mag, v[1]/mag, v[2]/mag)

def length(v):
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)

def get_smoke_voxel(world_pos, grid_width, grid_height, grid_data):
    grid_x = int(world_pos[0])
    grid_y = int(world_pos[1])
    grid_z = int(world_pos[2])
    index = grid_z * (grid_width * grid_height) + grid_y * grid_width + grid_x
    if index < 0 or index >= len(grid_data):
        return -1.0
    return grid_data[index]

def CS_RayMarch(pixel_id, texture_width, texture_height, inv_projection_matrix, cam_to_world_matrix, cam_position, ray_max_length, step_size, grid_width, grid_height, voxel_data, noise_texture, noise_resolution, smoke_origin, smoothing, density_mUlt, result_texture):
    uv_x = pixel_id[0] / texture_width
    uv_y = pixel_id[1] / texture_height
    ndc_cs = (uv_x * 2.0 - 1.0, uv_y * 2.0 - 1.0, 0.0, 1.0)
    view_dir = mat_mul_vec_4x4(inv_projection_matrix, ndc_cs)[:3]
    ray_vector = normalize(mat_mul_vec_4x4(cam_to_world_matrix, (view_dir[0], view_dir[1], view_dir[2], 0.0))[:3])
    origin = cam_position

    length = 0.0
    smoke_value = 0.0

    # Stage 1: Empty-Space Skipping
    while smoke_value <= 0.0 and length < ray_max_length:
        length += step_size
        position_ws = (origin[0] + length * ray_vector[0], origin[1] + length * ray_vector[1], origin[2] + length * ray_vector[2])
        smoke_value = get_smoke_voxel(position_ws, grid_width, grid_height, voxel_data)

    # Stage 2: Density Accumulation (Fixed 40 steps, ignores volume bounds per known issue)
    accumulated_density = 0.0
    for _ in range(40):
        sample_point = (origin[0] + length * ray_vector[0], origin[1] + length * ray_vector[1], origin[2] + length * ray_vector[2])
        # Bug: Noise sampled in screen space (UV) instead of world space [S2, unofficial]
        noise_uv_x = int(uv_x * noise_resolution[0])
        noise_uv_y = int(uv_y * noise_resolution[1])
        noise_val = noise_texture[noise_uv_x, noise_uv_y]
        dist = length((sample_point[0] - smoke_origin[0], sample_point[1] - smoke_origin[1], sample_point[2] - smoke_origin[2]))
        density = smoothstep(0.0, 1.0, 1.0 - dist) * noise_val * density_mUlt
        accumulated_density += density
        length += step_size

    result_texture[pixel_id[0], pixel_id[1]] = (accumulated_density, 0.0, 0.0, 1.0)
```

**Edge Cases and Pitfalls**
- **Noise Sampling Bug**: Noise is sampled using screen-space UV coordinates rather than world-space positions, causing the noise pattern to "swim" across the smoke as the camera moves instead of being attached to the volume [S2, unofficial].
- **Volume Bounds Ignored**: Stage 2 accumulation runs for a fixed number of steps (40) regardless of whether the ray has exited the voxel grid, causing smoke to bleed past the volume boundaries [S2, unofficial].
- **Variable Reassignment**: The color variable `col` is reassigned every iteration of the accumulation loop instead of being written once after completion [S2, unofficial].
## Subtopics

### [Compute Shader Ray Generation](3508-compute-shader-ray-generation.md)
Generates initial camera rays using a pinhole model and rotation matrices, differing by computing direction directly from UV coordinates rather than interpolating corner rays.

### [Volumetric Smoke Raymarching with Voxel Grid and FBM Noise](21263-volumetric-smoke-raymarching-with-voxel-grid-and-fbm-noise.md)
Renders smoke using a voxel grid base density combined with FBM noise and Henyey-Greenstein scattering, differing by adding high-frequency procedural detail via SDF falloff.

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of pixels and the fixed number of march steps (40) [S2, unofficial]. Empty-space skipping reduces average samples for rays outside the volume [S2, unofficial].
- **Memory Complexity**: Proportional to the voxel grid size [S2, unofficial].
- **Performance**: Renders at 1/8th screen resolution (width/height divided by 8) [S2, unofficial].
- **Strengths**: Efficient empty-space skipping; procedural noise avoids large texture downloads [S2, unofficial].
- **Limitations**: Fixed step count ignores volume bounds; screen-space noise sampling artifact [S2, unofficial].
## Background
The method originates from GPU-based volumetric rendering implementations using compute shaders, specifically demonstrated in projects like `volumetric-smoke-raymarching` [S2, unofficial] and `FluidX12` [S1, unofficial]. It leverages the parallel execution model of compute shaders to map one thread per pixel, optimizing memory access through tiled block structures [S2, unofficial].
## Sources
[S1] StarsX/FluidX12, https://github.com/StarsX/FluidX12, fetched 2026-10-26 (unofficial)
[S2] Schokolasbotter/volumetric-smoke-raymarching, https://github.com/Schokolasbotter/volumetric-smoke-raymarching, fetched 2026-10-28 (unofficial)
