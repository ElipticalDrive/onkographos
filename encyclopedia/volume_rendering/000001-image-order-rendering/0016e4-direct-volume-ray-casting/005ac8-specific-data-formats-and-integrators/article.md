# Specific Data Formats and Integrators
## Overview
This family categorizes direct volume ray casting methods by their specific data storage formats (e.g., 3D textures, fixed-point grids) and the integrators used to process them [Raymarching with 3D Volume Texture](10839-raymarching-with-3d-volume-texture.md), [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md). It distinguishes between GPU-native texture-based ray marching and CPU-optimized fixed-point arithmetic, addressing performance bottlenecks in memory bandwidth and computational precision for large-scale datasets.
## Shared principles
All methods in this family build on the core mechanism of [Direct volume ray casting](19-direct-volume-ray-casting.md).
## Subtopics

### [Raymarching with 3D Volume Texture](10839-raymarching-with-3d-volume-texture.md)
This method performs direct volume ray casting by representing the voxel space as a `sampler3D` texture and executing the ray marching loop within the fragment shader [Raymarching with 3D Volume Texture](10839-raymarching-with-3d-volume-texture.md). It replaces previous texture atlas approaches, allowing for larger XYZ volumes, simpler edge handling, and a unified in-memory representation shared with path tracing and isosurface modes [Raymarching with 3D Volume Texture](10839-raymarching-with-3d-volume-texture.md). Unlike meshing methods, it avoids the overhead of generating and uploading geometry via a single draw call [Raymarching with 3D Volume Texture](10839-raymarching-with-3d-volume-texture.md). It requires WebGL2 for `Data3DTexture` support [Raymarching with 3D Volume Texture](10839-raymarching-with-3d-volume-texture.md).

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def ray_march_3d_texture(volume_data, lut_data, camera_params, params):
    """
    Simulates GPU ray marching with 3D volume texture.
    volume_data: 3D array of normalized intensities [0,1]
    lut_data: 2D array (256, 4) mapping intensity to RGBA
    camera_params: (origin, direction, tnear, tfar)
    params: (BREAK_STEPS, maxSteps, volumeScale, gNChannels)
    """
    origin, direction, tnear, tfar = camera_params
    BREAK_STEPS, maxSteps, volumeScale, gNChannels = params

    # 1. Calculate Step Count
    scaled_steps = BREAK_STEPS * math.sqrt(sum((d / s) ** 2 for d, s in zip(direction, volumeScale)))
    csteps = max(1.0, min(scaled_steps, maxSteps))

    # 2. Calculate Inverse Step Size
    invstep = (tfar - tnear) / csteps

    # 3. Ray Dithering
    r = random.random()

    acc_color = [0.0, 0.0, 0.0, 0.0]
    acc_alpha = 0.0

    # 4. Marching Loop
    for k in range(int(csteps)):
        t = tnear + (k + r) * invstep
        pos = [origin[i] + t * direction[i] for i in range(3)]

        # 5. Sample Volume (normalized to [0,1] for texture lookup)
        intensity = volume_data[int(pos[0])][int(pos[1])][int(pos[2])]

        # 6. Reconstruct Color/Alpha from LUT
        lut_idx = int(min(255, max(0, intensity * 255.0)))
        lut_entry = lut_data[lut_idx]
        alpha = lut_entry[3]
        color = lut_entry[:3]

        # 7. Front-to-Back Compositing
        weight = alpha * (1.0 - acc_alpha)
        acc_color = [acc_color[i] + color[i] * weight for i in range(3)]
        acc_alpha += weight

        if acc_alpha >= 1.0:
            break

    return acc_color
```

### [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md)
Fixed-Point Volume Ray Casting is a direct volume rendering technique that replaces standard floating-point arithmetic with fixed-point operations for interpolation and accumulation to improve computational efficiency [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md). It is specifically implemented in the Visualization Toolkit (VTK) via the `vtkFixedPointVolumeRayCastMapper` class [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md). Unlike general-purpose ray casting which may rely on hardware floating-point units, this method optimizes performance by intercepting decimal parts and using integer-based arithmetic, making it particularly suitable for large-scale volumetric datasets such as seismic or medical images where memory bandwidth and CPU cycles are constrained [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md). It builds on the standard front-to-back compositing algorithm but introduces optimizations like `MinMaxVolume` generation to skip empty voxels [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md).

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fixed_point_volume_ray_cast(volume_data, camera, transfer_functions, properties):
    """
    Simulates the core fixed-point volume ray casting loop.
    volume_data: dict with 'dims' (z,y,x), 'spacing' (dx,dy,dz), 'origin' (ox,oy,oz), 'data' (3D array)
    camera: dict with 'origin' (ox,oy,oz), 'direction' (dx,dy,dz), 'width', 'height', 'pixel_diagonal'
    transfer_functions: dict with 'color_map' and 'opacity_map' functions
    properties: dict with 'shade_on', 'sample_distance'
    """
    width, height = camera['width'], camera['height']
    output_image = [[(0.0, 0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]

    # Precompute MinMaxVolume for optimization
    # Not given in the sources.

    SCALE = 1024
    SHIFT = 6
    sample_dist = properties.get('sample_distance', camera['pixel_diagonal'] / 5.0)

    for y in range(height):
        for x in range(width):
            ray_o = camera['origin']
            ray_d = camera['direction']
            len_d = math.sqrt(sum(d ** 2 for d in ray_d))
            ray_d = [d / len_d for d in ray_d]

            t_min, t_max = intersect_bounding_box(ray_o, ray_d, volume_data)
            if t_max < t_min:
                continue

            ray_d_fp = [int(round(d * SCALE)) for d in ray_d]
            acc_color = [0.0, 0.0, 0.0, 0.0]
            acc_alpha = 0.0
            t = t_min

            while t < t_max:
                pos = [ray_o[i] + ray_d[i] * t for i in range(3)]
                if not is_inside_volume(pos, volume_data):
                    t += sample_dist
                    continue

                pos_fp = [int(round(p * SCALE)) for p in pos]
                scalar_val = interpolate_fixed_point(pos_fp, volume_data)

                color, alpha = transfer_functions['color_map'](scalar_val), transfer_functions['opacity_map'](scalar_val)

                weight = alpha * (1.0 - acc_alpha)
                acc_color = [acc_color[i] + color[i] * weight for i in range(3)]
                acc_alpha += weight

                if acc_alpha >= 0.99:
                    break
                t += sample_dist

            output_image[y][x] = (acc_color[0], acc_color[1], acc_color[2], acc_alpha)
    return output_image

def compute_min_max_volume(volume_data):
    # Not given in the sources.

def intersect_bounding_box(ray_o, ray_d, volume_data):
    bounds = volume_data['bounds']
    t1 = (bounds[0] - ray_o[0]) / ray_d[0] if ray_d[0] != 0 else float('-inf')
    t2 = (bounds[1] - ray_o[0]) / ray_d[0] if ray_d[0] != 0 else float('inf')
    t3 = (bounds[2] - ray_o[1]) / ray_d[1] if ray_d[1] != 0 else float('-inf')
    t4 = (bounds[3] - ray_o[1]) / ray_d[1] if ray_d[1] != 0 else float('inf')
    t5 = (bounds[4] - ray_o[2]) / ray_d[2] if ray_d[2] != 0 else float('-inf')
    t6 = (bounds[5] - ray_o[2]) / ray_d[2] if ray_d[2] != 0 else float('inf')
    t_min = max(min(t1, t2), min(t3, t4), min(t5, t6))
    t_max = min(max(t1, t2), max(t3, t4), max(t5, t6))
    return t_min, t_max

def is_inside_volume(pos, volume_data):
    bounds = volume_data['bounds']
    return bounds[0] <= pos[0] <= bounds[1] and bounds[2] <= pos[1] <= bounds[3] and bounds[4] <= pos[2] <= bounds[5]

def interpolate_fixed_point(pos_fp, volume_data):
    # Not given in the sources.
```

### CPU Volume Transport (Multi-Ray)
**Definition**: Solves transport for multiple rays in parallel on CPU by iterating over rays and calling the single-ray solver for each [S1, unofficial].
**Step**: Loop ray from 0 to `num_rays` - 1. Calculate `offset = ray * num_samples`. Call `solve_one_ray` with `sigma + offset`, `source + offset`, `num_samples`, `ds`, and `initial_intensity[ray]`. Store result in `output[ray]` [S1, unofficial].
**Layout**: Input arrays `sigma`, `source`, `initial_intensity` are row-major `[ray][sample]`. Output array `output` is `[ray]` [S1, unofficial].

### Uniform Grid Resampling for AMR
**Definition**: Resamples an AMR hierarchy onto a uniform grid at the finest resolution for parallel rendering [S2, unofficial].
**Step**: Evenly subdivide the resulting grid [S2, unofficial]. Render each part in parallel on a separate processor [S2, unofficial]. Combine partial images using binary-swap composition [S2, unofficial].

## Background
The use of 3D textures for ray marching became standard with the advent of programmable GPUs and WebGL2, allowing direct access to volumetric data without intermediate geometry [Raymarching with 3D Volume Texture](10839-raymarching-with-3d-volume-texture.md). Fixed-point ray casting was developed to address performance limitations in CPU-based rendering engines like VTK, particularly for large medical and seismic datasets where floating-point precision was not strictly necessary for visual fidelity but consumed significant resources [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md).
## Sources
[S1] wyh1309/hpc_foundational_demos, https://github.com/wyh1309/hpc_foundational_demos, fetched 2026-10-26 (unofficial)
[S2] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
