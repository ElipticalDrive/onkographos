# Volumetric Smoke Rendering with Worley Noise and Light Maps

Also called: Unity Volumetric Smoke, Volumetric Smoke Rendering

## Overview
A real-time volumetric rendering technique for smoke implemented in Unity, combining 3D Worley noise for density generation, ray marching with adaptive step sizes, and front-to-back color blending to simulate light scattering and god rays [S1, unofficial]. It uses Compute Shaders for texture generation and a vertex/fragment shader pipeline for rendering [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:** Camera position, view direction, volume bounding box (AABB), light direction, light color, noise parameters (octaves, persistence, lacunarity, amplitude, size), and simulation parameters [S1, unofficial].
**Outputs:** Final surface color with alpha clamped to 1.0 and RGB channels divided by alpha [S1, unofficial].

### Data Structures
**Compute Shader Buffers:**
- `StructuredBuffer<float2> feature_points_buffer_2D`: Buffer of 2D feature points for 2D Worley noise [S1, unofficial].
- `RWTexture2D<float> noise_texture_2D`: Read-write 2D texture for storing 2D Worley noise [S1, unofficial].
- `StructuredBuffer<float3> feature_points_buffer_3D`: Buffer of 3D feature points for 3D Worley noise [S1, unofficial].
- `RWTexture3D<float> noise_texture_3D`: Read-write 3D texture for storing 3D Worley noise [S1, unofficial].
- `RWTexture2D<float> slice_texture`: Read-write 2D texture for storing a slice of the 3D noise texture [S1, unofficial].
- `RWTexture3D<float> light_density_texture`: Read-write 3D texture for storing light density [S1, unofficial].

**Merged Texture:**
- `union_texture`: RenderTexture with format `R8G8B8A8_UNorm`, dimension `Tex3D`, size `max_size x max_size x max_size` (where `max_size` is the maximum of `worley_noise_size`, `light_map_resolution`, and `solver.density_rt` dimensions) [S1, unofficial]. `enableRandomWrite` is true [S1, unofficial].

**MergedSample Struct:**
- Contains four floats: `noise`, `detail`, `light`, `mask` [S1, unofficial].

### Steps
1. **Worley Noise Generation (Compute Shaders):** Generate noise by iterating over neighboring cells to find the minimum distance to feature points [S1, unofficial].
   ```python
   import math

   def add_worley_noise_2D(id_x, id_y, noise_texture_size_x, noise_texture_size_y, cell_size_x, cell_size_y, feature_points_buffer_2D, noise_strength, noise_texture_2D):
       if id_x >= noise_texture_size_x or id_y >= noise_texture_size_y:
           return
       cell_count_x = noise_texture_size_x // cell_size_x
       cell_count_y = noise_texture_size_y // cell_size_y
       texture_coordinates = (float(id_x), float(id_y))
       cell_coordinates = (int(texture_coordinates[0] // cell_size_x), int(texture_coordinates[1] // cell_size_y))
       local_coordinates = (texture_coordinates[0] / cell_size_x - cell_coordinates[0], texture_coordinates[1] / cell_size_y - cell_coordinates[1])
       min_distance = 1.0
       for offset_y in range(-1, 2):
           for offset_x in range(-1, 2):
               neighbour_cell = (cell_coordinates[0] + offset_x, cell_coordinates[1] + offset_y)
               wrapped_cell = ((neighbour_cell[0] + cell_count_x) % cell_count_x, (neighbour_cell[1] + cell_count_y) % cell_count_y)
               cell_index = wrapped_cell[0] + wrapped_cell[1] * cell_count_x
               feature_point_offset = (neighbour_cell[0] + feature_points_buffer_2D[cell_index][0], neighbour_cell[1] + feature_points_buffer_2D[cell_index][1])
               dx = (cell_coordinates[0] + local_coordinates[0]) - feature_point_offset[0]
               dy = (cell_coordinates[1] + local_coordinates[1]) - feature_point_offset[1]
               dist = math.sqrt(dx * dx + dy * dy)
               min_distance = min(min_distance, dist)
       noise_texture_2D[id_x, id_y] += (1.0 - min_distance) * noise_strength
   ```
   The 3D kernel (`add_worley_noise_3D`) follows the same logic over a 3×3×3 grid of neighboring cells [S1, unofficial].

2. **Octave Generation:** Octave generation parameters are configured, but the exact loop implementation is not provided in the sources.

3. **Texture Merging:** Merge textures into a single `union_texture` using a compute kernel [S1, unofficial].

4. **Ray Marching (Vertex/Fragment Shaders):**
   - Vertex shader computes world position, screen position, and camera view direction for each vertex of the rendering quad/plane [S1, unofficial].
   - Fragment shader calculates local camera position and normalized view direction relative to the volume object [S1, unofficial].
   - Ray-AABB intersection computes entry point (`hit.x`) and distance inside the box (`hit.y`) for the ray originating at the camera [S1, unofficial]:
     ```python
     def RayIntersectAABB(bounds_min, bounds_max, ray_origin, ray_dir):
         inv_ray_dir = (1.0 / ray_dir[0], 1.0 / ray_dir[1], 1.0 / ray_dir[2])
         t0 = (bounds_min[0] - ray_origin[0]) * inv_ray_dir[0], (bounds_min[1] - ray_origin[1]) * inv_ray_dir[1], (bounds_min[2] - ray_origin[2]) * inv_ray_dir[2]
         t1 = (bounds_max[0] - ray_origin[0]) * inv_ray_dir[0], (bounds_max[1] - ray_origin[1]) * inv_ray_dir[1], (bounds_max[2] - ray_origin[2]) * inv_ray_dir[2]
         t_min = (min(t0[0], t1[0]), min(t0[1], t1[1]), min(t0[2], t1[2]))
         t_max = (max(t0[0], t1[0]), max(t0[1], t1[1]), max(t0[2], t1[2]))
         dst_a = max(t_min[0], max(t_min[1], t_min[2]))
         dst_b = min(t_max[0], min(t_max[1], t_max[2]))
         dst_to_box = max(0.0, dst_a)
         dst_inside_box = max(0.0, dst_b - dst_to_box)
         return (dst_to_box, dst_inside_box)
     ```
   - Ray start point is calculated as `camera position + view direction * entry distance` [S1, unofficial].
   - At each step, the merged texture is sampled to get noise, detail, and mask values [S1, unofficial].
     - Non-united path: Calculate `minimalized_object_scale = object_scale.xyz / max(max(object_scale.x, object_scale.y), object_scale.z)` [S1, unofficial]. Scale `texCoord` by `minimalized_object_scale` [S1, unofficial]. Sample noise from `_DensityTexture` at `scaled texCoord + 0.5` [S1, unofficial]. If `use_light_map`, sample light from `_LightTexture` at `scaled texCoord + 0.5`; else set light to `0.65f` [S1, unofficial]. Unscale `texCoord` [S1, unofficial]. Sample mask from `_MaskTexture` at `original texCoord + 0.5` [S1, unofficial].
     - United path: Calculate `final texCoord = fmod(texCoord + 0.5 + texture_offset / noise_texture_size + 1, 1)` [S1, unofficial]. Sample data from `_UnitedTexture` [S1, unofficial]. Set `sample_data.noise = data.r`, `detail = data.g`, `light = data.b`, `mask = data.a * 32.0f` [S1, unofficial].
   - Process sampled values to calculate density [S1, unofficial]. If density is below `density_threshold`, replace with `god_rays_strength` to allow light to pass through empty areas for god ray effects [S1, unofficial].
   - If density is near `god_rays_strength` threshold and light intensity is high, boost light intensity by 1.5x [S1, unofficial].
   - Blend color using front-to-back blending [S1, unofficial]:
     ```python
     def BlendFTB(color, new_color):
         color_rgb = (color[0] + (1.0 - color[3]) * new_color[3] * new_color[0],
                      color[1] + (1.0 - color[3]) * new_color[3] * new_color[1],
                      color[2] + (1.0 - color[3]) * new_color[3] * new_color[2])
         color_a = color[3] + (1.0 - color[3]) * new_color[3]
         return (color_rgb[0], color_rgb[1], color_rgb[2], color_a)
     ```
   - Break loop if accumulated alpha reaches 0.96 [S1, unofficial].
   - Return final surface color with alpha clamped to 1.0, and RGB channels divided by alpha [S1, unofficial].

5. **Update Loop:** Set `use_united_texture` and `use_light_map` [S1, unofficial]. If `iterate_time`, call `solver.step(Time.deltaTime * 1000)` [S1, unofficial]. In `FixedUpdate`, set material textures and parameters [S1, unofficial]. If `use_light_map` and `counter <= 0`, call `_compute_light_map()` and reset counter [S1, unofficial].

### Parameters
- `density_threshold`: Threshold for density values; if density is below this, it is treated as empty/god ray area [S1, unofficial].
- `god_rays_strength`: Constant density value assigned to empty areas to allow god rays to shine through [S1, unofficial].
- `light_decay`: Exponential decay factor for light intensity over distance [S1, unofficial].
- `density_sample_count`: Number of steps for density sampling in the ray march [S1, unofficial].
- `light_sample_count`: Number of steps for light sampling [S1, unofficial].
- `light_sample_per_density_sample`: Ratio of light samples to density samples [S1, unofficial].
- `light_color`: RGB color of the light source [S1, unofficial].
- `light_direction`: Direction vector of the light source [S1, unofficial].
- `noise_strength`: Multiplier for the Worley noise output [S1, unofficial].
- `global_light_direction`: Direction of the global light [S1, unofficial].
- `global_light_color`: Color of the global light [S1, unofficial].
- `god_rays_intensity`: Intensity of the god rays effect [S1, unofficial].
- `step_size`: Step size for light sampling [S1, unofficial].
- `density_threashold`: Threshold for density in light sampling [S1, unofficial].
- `octave_count`: Number of octaves for Worley noise generation. Default: 5 [S1, unofficial].
- `persistance`: Amplitude multiplier per octave. Default: 0.5f [S1, unofficial].
- `lacurancy`: Frequency multiplier per octave. Default: 2.0f [S1, unofficial].
- `amplitude`: Initial amplitude for Worley noise. Default: 0.075f [S1, unofficial].
- `size`: Initial resolution for Worley noise texture. Default: 16 [S1, unofficial].
- `use_united_texture`: Boolean flag to switch between merged texture sampling and individual texture sampling. Default: 0 [S1, unofficial].
- `use_light_map`: Boolean flag to enable light map sampling. Default: 0 [S1, unofficial].
- `texture_offset`: Vector3 parameter for noise animation offset [S1, unofficial].
- `noise_texture_size`: Vector3 parameter for Worley noise texture dimensions [S1, unofficial].
- `light_texture_size`: Vector3 parameter for light map texture dimensions [S1, unofficial].
- `mask_texture_size`: Vector3 parameter for density mask texture dimensions [S1, unofficial].
- `object_scale`: Vector4 parameter for object scaling, used to normalize texture coordinates [S1, unofficial].
- `iterate_z_every`: Integer parameter controlling how often to iterate through Z slices. Default: 1 [S1, unofficial].
- `update_light_map_every`: Integer parameter controlling how often to update the light map. Default: 1 [S1, unofficial].
- `time_ms`: Float parameter for time in milliseconds, used for animation. Range: 0 to 128 [S1, unofficial].

### Edge Cases and Pitfalls
- **Texture Coordinate Wrapping:** The united texture sampling uses `fmod` with `+1` to handle negative coordinates and ensure wrapping within `[0,1)` [S1, unofficial].
- **Mask Scaling:** The mask value from the united texture is scaled by `32.0f` [S1, unofficial].
- **Light Map Fallback:** If `use_light_map` is false, the light value is hardcoded to `0.65f` [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Depends on the number of ray marching steps (`density_sample_count`) and the complexity of the Worley noise generation (number of octaves and grid size) [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** Real-time performance is achieved by using Compute Shaders for preprocessing and optimizing the ray marching loop with early exit conditions [S1, unofficial].
- **Strengths:** Efficient real-time rendering, dynamic smoke effects, support for god rays and light scattering [S1, unofficial].
- **Limitations:** Quality depends on the resolution of the noise textures and the number of ray marching steps [S1, unofficial].

## Background
This technique is implemented in Unity projects for real-time volumetric smoke effects, leveraging Compute Shaders for preprocessing and a standard vertex/fragment shader for rendering [S1, unofficial]. It builds upon the principles of procedural volumetric rendering and ray marching [S1, unofficial].

## Sources
[S1] furkanunsal42/VolumetricSmoke, https://github.com/furkanunsal42/VolumetricSmoke, fetched 2026-10-26 (unofficial)
