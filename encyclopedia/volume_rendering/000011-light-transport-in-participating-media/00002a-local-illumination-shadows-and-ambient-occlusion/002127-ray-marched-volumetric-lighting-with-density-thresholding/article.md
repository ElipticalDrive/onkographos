# Ray-marched Volumetric Lighting with Density Thresholding

Also called: Light Intensity Volume, Volumetric Light Map Precomputation

## Overview
This method precomputes light intensities and shadows within a 3D volume based on a global light source's direction, color, decay, and a density mask, storing the result in a 3D texture for use during rendering [S1, unofficial]. It differs from its siblings by using a GPU compute shader to ray-march from each voxel in the light texture space towards the global light direction, accumulating density and applying exponential decay [S1, unofficial]. Unlike [Light Propagation Volume](11130-light-propagation-volume-lpv-opacity-propagation-volume-opv.md) which propagates optical depth radially, or [Pseudo Volume Textures with Per-Voxel Lighting](7063-pseudo-volume-textures-with-per-voxel-lighting.md) which recomputes lighting per frame via secondary ray marches, this method performs a single precomputation pass per light source direction to generate a static light map volume [S1, unofficial].

## How it works
**Inputs:**
*   `light_density_texture`: A 3D `RenderTexture` (format `R8` or `RGBA8`, wrap `Clamp`, filter `Bilinear`) of dimensions `light_map_resolution` (x, y, z) [S1, unofficial].
*   `mask_texture_3D`: A 3D texture representing the density mask, accessed via `solver.density_rt` with dimensions `mask_texture_dims` [S1, unofficial].
*   `noise_texture_3D`: A 3D texture containing noise data, accessed via `worley_noise_texture` [S1, unofficial].
*   `global_light_direction`: A `float3` vector defining the direction of the light source [S1, unofficial].
*   `global_light_color`: A `float3` vector defining the color of the light [S1, unofficial].
*   `light_decay`: A float controlling the rate of exponential light attenuation per unit density [S1, unofficial].
*   `god_rays_intensity`: A float scalar applied to simulate god rays [S1, unofficial].
*   `light_sample_count`: An integer determining the number of samples for light computation [S1, unofficial].
*   `density_threshold`: A float used to filter noise; densities below this value are treated as transparent unless god rays conditions are met [S1, unofficial].

**Outputs:**
*   `light_density_texture`: The resulting 3D volume where each voxel stores the computed light intensity [S1, unofficial].

**Data Structures:**
The core data structure is the `light_density_texture`, a 3D texture with `R8` or `RGBA8` format [S1, unofficial][S2]. The dimensions are defined by `light_map_resolution` [S1, unofficial]. The mask and noise textures are also 3D textures, accessed via specific indices mapped from the light texture coordinates [S1, unofficial].

**Parameters:**
*   `light_map_resolution`: `Vector3` defining the resolution of the 3D light map volume [S1, unofficial].
*   `light_decay`: Float, range [0, 100] [S1, unofficial].
*   `god_rays_strength`: Float, range [0, 0.03f] [S1, unofficial].
*   `light_sample_count`: Integer, range [0, 128] [S1, unofficial].
*   `density_threshold`: Float, range [0, 1] [S1, unofficial].
*   `light_color`: `Vector3` [S1, unofficial].
*   `light_direction`: `Vector3` [S1, unofficial].
*   `light_texture_dims`: `float3` dimensions of the light density texture space [S1, unofficial].
*   `mask_texture_dims`: `float3` dimensions of the mask texture [S1, unofficial].

**Steps:**
1.  **Initialize:** Create `light_density_texture` with dimensions `light_map_resolution`. Set format to `R8`, wrap to `Clamp`, filter to `Bilinear`. Enable random write. Bind to material property `_LightTexture` [S1, unofficial].
2.  **Dispatch Kernel:** Find kernel "compute_light_intensities". Set texture size params `noise_texture_size_x/y/z`. Set light params `light_texture_dims`, `global_light_direction`, `global_light_color`, `light_decay`, `god_rays_intensity`, `step_size` (calculated as `1.0f / light_sample_count`), `density_threshold`. Bind `light_density_texture` to `light_map_3D`, `noise_texture_3D` to `worley_noise_texture`, `mask_texture_3D` to `solver.density_rt`. Dispatch with thread groups `Mathf.CeilToInt(light_map_resolution.x / 8)`, `Mathf.CeilToInt(light_map_resolution.y / 8)`, `Mathf.CeilToInt(light_map_resolution.z / 8)` [S1, unofficial].
3.  **Loop Initialization:** For each voxel `id` in the 3D grid:
    *   `current_coordinates` = `id` (voxel index) [S1, unofficial].
    *   `density` = 0.0 [S1, unofficial].
    *   `density_so_far` = 0.0 [S1, unofficial].
    *   `light_intensity` = 1.0 [S1, unofficial].
    *   `normalized_light_direction` = `normalize(global_light_direction)` [S1, unofficial].
    *   `scaled_step_size` = `light_texture_dims.x * step_size` [S1, unofficial].
    *   `max_iteration` = 256 [S1, unofficial].
4.  **Ray Marching Loop:** While `!is_frag_out_boundries` and `max_iteration > 0`:
    *   Sample `noise_density` from `noise_texture_3D` at the current coordinates [S1, unofficial].
    *   Sample `mask` from `mask_texture_3D` at the current coordinates [S1, unofficial].
    *   **Apply Mask and Threshold:** `density` = `min(1.0, mask - abs(density_threshold)) * noise_density` [S1, unofficial].
    *   **Accumulate Density:** `density_so_far` += `density` [S1, unofficial].
    *   **Apply God Rays Logic:**
        *   If `density < density_threshold` and `density_so_far < 0.5`: `density` = `god_rays_intensity` [S1, unofficial].
        *   Else if `density < density_threshold`: `density` = 0.0 [S1, unofficial].
    *   **Update Light Intensity:** `light_intensity` *= `exp(-density * light_decay * step_size)` [S1, unofficial].
    *   **Advance Ray:** `current_coordinates` += `-normalized_light_direction * scaled_step_size` [S1, unofficial].
    *   **Check Boundary:** `is_frag_out_boundries` = `current_coordinates.x >= light_texture_dims.x` OR `current_coordinates.y >= light_texture_dims.y` OR `current_coordinates.z >= light_texture_dims.z` OR `current_coordinates.x < 0` OR `current_coordinates.y < 0` OR `current_coordinates.z < 0` [S1, unofficial].
5.  **Write Result:** `light_density_texture[id]` = `light_intensity` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_light_intensities(id_x, id_y, id_z, light_map_3d, mask_texture_3d, noise_texture_3d, 
                              light_texture_dims, global_light_direction, light_decay, 
                              god_rays_intensity, step_size, density_threshold):
    # Initialize loop variables
    current_coordinates = [float(id_x), float(id_y), float(id_z)]
    density = 0.0
    density_so_far = 0.0
    light_intensity = 1.0
    
    # Normalize light direction
    len_dir = math.sqrt(sum(d*d for d in global_light_direction))
    if len_dir > 0.0:
        normalized_light_direction = [d / len_dir for d in global_light_direction]
    else:
        normalized_light_direction = [0.0, 0.0, 0.0]
        
    scaled_step_size = light_texture_dims[0] * step_size
    max_iteration = 256
    
    # Check initial boundary
    is_frag_out_boundries = (
        current_coordinates[0] >= light_texture_dims[0] or
        current_coordinates[1] >= light_texture_dims[1] or
        current_coordinates[2] >= light_texture_dims[2] or
        current_coordinates[0] < 0 or
        current_coordinates[1] < 0 or
        current_coordinates[2] < 0
    )
    
    # Ray marching loop
    while not is_frag_out_boundries and max_iteration > 0:
        max_iteration -= 1
        
        # Sample textures at current coordinates
        # Clamp coordinates to valid texture range for sampling
        sx = max(0, min(light_texture_dims[0] - 1, int(current_coordinates[0])))
        sy = max(0, min(light_texture_dims[1] - 1, int(current_coordinates[1])))
        sz = max(0, min(light_texture_dims[2] - 1, int(current_coordinates[2])))
        
        noise_density = noise_texture_3d[sx, sy, sz]
        mask = mask_texture_3d[sx, sy, sz]
        
        # Apply mask and threshold filtering
        density = min(1.0, mask - abs(density_threshold)) * noise_density
        
        # Accumulate density
        density_so_far += density
        
        # Apply god rays logic
        if density < density_threshold and density_so_far < 0.5:
            density = god_rays_intensity
        elif density < density_threshold:
            density = 0.0
            
        # Update light intensity using exponential decay
        light_intensity *= math.exp(-density * light_decay * step_size)
        
        # Advance ray
        current_coordinates[0] -= normalized_light_direction[0] * scaled_step_size
        current_coordinates[1] -= normalized_light_direction[1] * scaled_step_size
        current_coordinates[2] -= normalized_light_direction[2] * scaled_step_size
        
        # Check boundary conditions
        is_frag_out_boundries = (
            current_coordinates[0] >= light_texture_dims[0] or
            current_coordinates[1] >= light_texture_dims[1] or
            current_coordinates[2] >= light_texture_dims[2] or
            current_coordinates[0] < 0 or
            current_coordinates[1] < 0 or
            current_coordinates[2] < 0
        )
        
    # Write result
    light_map_3d[id_x, id_y, id_z] = light_intensity
```

## Subtopics

### [Pseudo Volume Textures with Per-Voxel Lighting](7063-pseudo-volume-textures-with-per-voxel-lighting.md)
This method implements direct volume rendering using 2D textures containing tiles that represent low-resolution 2D slices of the volume, referred to as 'pseudo volume textures'. It solves the problem of rendering dynamic volumetric data by allowing the volume to be "painted" at runtime. It differs from true 3D volume textures by restricting effective maximum volume resolution further, but distinguishes itself from its parent [Ray-marched Volumetric Lighting with Density Thresholding](2456-ray-marched-volumetric-lighting-with-density-thresholding.md) by recomputing lighting for each frame via secondary ray marches for every voxel sample.

### [Light Propagation Volume (LPV) / Opacity Propagation Volume (OPV)](11130-light-propagation-volume-lpv-opacity-propagation-volume-opv.md)
Light Propagation Volume (LPV), specifically the Opacity Propagation Volume (OPV) variant, is a real-time method for precomputing the optical depth $T(S,X)$ from each light source $S$ to each cell $X$ in a 3D grid. It solves the problem of efficiently calculating light attenuation (extinction) through heterogeneous participating media by propagating density information radially from light sources through a 3D volume on the GPU. Unlike standard radiance propagation which suffers from rapid scattering errors in dense media, OPV focuses on accurate optical depth integration, enabling correct shadowing and attenuation for subsequent ray-marched rendering. It builds on [Ray-marched Volumetric Lighting with Density Thresholding](2456-ray-marched-volumetric-lighting-with-density-thresholding.md) by providing the precomputed attenuation data required for that rendering step.

### Volumetric Lighting (Cheat Method)
An approach using cone-shaped geometry matching the light source, combined with translucency and the Fresnel effect to soften edges [S3, unofficial]. It is computationally inexpensive to render but comes with limitations: the effect disappears when the viewer is inside the volume, does not hold up from all angles, and cannot account for light occlusion (e.g., shadows) [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The time complexity is proportional to the number of voxels in the light map volume multiplied by the number of samples per ray (`light_sample_count`) [S1, unofficial]. The memory complexity is proportional to the size of the 3D light map texture (`light_map_resolution.x * light_map_resolution.y * light_map_resolution.z` bytes, assuming `R8` format) [S1, unofficial].

**Measured Performance:**
Not given in the sources.

**Scaling:**
The method scales with the resolution of the light map volume and the number of samples [S1, unofficial]. Calculating the lightmap is rather expensive and depends on the amount of lights, the structure of the volume, the resolution of the lightmap, and the step size of the ray during lightmap calculation [S2].

**Strengths and Limitations:**
Calculating the lightmap is rather expensive and depends on the amount of lights, the structure of the volume, the resolution of the lightmap, and the step size of the ray during lightmap calculation [S2]. The method is only updated if lighting properties (location, direction) or the volume's optical properties change, which keeps performance high when moving the camera by allowing reuse of the pre-computed lightmap [S2].

**When to Use:**
Use this method when rendering static or slowly changing volumetric scenes with a global light source, where precomputed lighting is acceptable and dynamic lighting is not required [S2].

**When Not to Use:**
Do not use this method for dynamic volumetric scenes with changing light sources or rapidly changing densities, as the precomputed light map will become outdated [S2].

## Background
This method originates from the project "VolumetricSmoke" by furkanunsal42, an unofficial source [S1, unofficial]. It is a GPU compute shader technique designed to simulate light attenuation through a volumetric medium by ray-marching from each voxel in the light texture space towards the global light direction, accumulating density and applying Beer-Lambert-like exponential decay [S1, unofficial].

## Sources
[S1] furkanunsal42/VolumetricSmoke, https://github.com/furkanunsal42/VolumetricSmoke, fetched 2026-10-26 (unofficial)
[S2] Direct-volume raycasting, https://met3d.readthedocs.io/en/latest/05_developer_manual/03_actors/algorithms/direct_volume_rendering.html, fetched 2026-10-27
[S3] Building beautiful worlds across platforms with PlayCanvas and the Magnopus Web Renderer; featuring volumetric lighting — Mag..., https://www.magnopus.com/blog/building-beautiful-worlds-across-platforms-with-playcanvas-and-the-magnopus-web-renderer-featuring-volumetric-lighting, fetched 2026-10-29 (unofficial)
