# Path Tracing Extension with MIS

Also called: voxel path tracing

## Overview
A path tracing kernel that extends rays by marching them through sparse voxels, shading intersections using albedo and normal, and generating new ray directions using Multiple Importance Sampling (MIS) between sun disk and cosine-weighted hemisphere sampling [S1, unofficial]. It differs from basic voxel path tracing by combining multiple sampling strategies via MIS to reduce variance when shading voxel surfaces [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input Ray Buffer:** `StructuredBuffer<path_tracer_ray>`. Each ray contains `origin_and_path_index` (float4, where xyz is the origin and w is the path index as a uint) and `direction` (float3) [S1, unofficial].
*   **Path State Buffer:** `RWStructuredBuffer<path_tracer_path_state>`. Stores `radiance` (float3) and `throughput_and_spatial_index` (float3) [S1, unofficial].
*   **Output Ray Buffer:** `RWStructuredBuffer<path_tracer_ray>`. Stores extended rays for the next pass [S1, unofficial].
*   **Voxel Data:** `Texture3D<uint> voxels`. Each texel is a uint index into the `palette_rgba` buffer [S1, unofficial].
*   **Palette:** `StructuredBuffer<uint> palette_rgba`. Each uint is a packed RGBA color. Albedo is unpacked via `unpack_albedo(palette_rgba[voxels.Load(...)].r).rgb` [S1, unofficial].
*   **Uniforms:** `sun_direction` (float3), `transmitted_sun_color` (float3), `bounce` (uint), `cos_theta_max` (float, derived from solar radius), and a `sky_radiance` function [S1, unofficial].

**Data Structures:**
*   **Ray:** `origin_and_path_index` (float4), `direction` (float3) [S1, unofficial].
*   **Path State:** `radiance` (float3), `throughput_and_spatial_index` (float3) [S1, unofficial].
*   **Voxel Cell:** Packed uint. Bits 0–29 store cell coordinates, bits 30–31 store axis index [S1, unofficial].

**Parameters:**
*   `VX_PI_F`: The value of Pi used in PDF calculation. Exact value not given, but used as divisor [S1, unofficial].
*   `VX_SKY_SOLAR_RADIUS_RAD`: Solar radius in radians. Defined as `1.5 * 0.0044506` [S1, unofficial].

**Steps:**
1.  **Dispatch Check:** If `thread_id >= input_ray_count[0]`, return [S1, unofficial].
2.  **Load Ray:** `ray = input_ray_buffer[thread_id]`. Extract `ray_origin = ray.origin_and_path_index.xyz`, `ray_dir = ray.direction`, `path_index = asuint(ray.origin_and_path_index.w)` [S1, unofficial].
3.  **March Ray:** `packed_cell = sparse_ray_march(ray_origin, ray_dir)` [S1, unofficial].
4.  **Handle Miss:** If `packed_cell == VX_NO_CELL`, add sky radiance to path state: `state.radiance.xyz += state.throughput_and_spatial_index.xyz * sky_radiance(ray_dir, uniforms.transmitted_sun_color.rgb)` [S1, unofficial]. Update state and return [S1, unofficial].
5.  **Unpack Intersection:** `cell = unpack_voxel_cell(packed_cell)`, `axis_index = packed_cell >> 30u` [S1, unofficial]. Compute normal: `axis_mask = float3(axis_index == uint3(0,1,2))`, `normal = -sign(ray_dir) * axis_mask` [S1, unofficial].
6.  **Compute Intersection Position:** `entry_plane = float3(cell) + (float3)(ray_dir < 0.0)` [S1, unofficial]. `distance = dot(entry_plane - ray_origin, axis_mask) / dot(ray_dir, axis_mask)` [S1, unofficial]. `position = ray_origin + distance * ray_dir` [S1, unofficial].
7.  **Fetch Albedo:** `albedo = unpack_albedo(palette_rgba[voxels.Load(int4(cell, 0)).r]).rgb` [S1, unofficial].
8.  **Sample Direction:** `sample_index = sample_ordinals[path_index] - 1u` [S1, unofficial]. `samples = halton_sample_3d(sample_index, uniforms.bounce, path_index)` [S1, unofficial]. `u = samples.xy` [S1, unofficial]. `sample_sun = samples.z < 0.5` [S1, unofficial]. If `sample_sun`, `local_dir = sample_cone(u, cos_theta_max)` [S1, unofficial]. Else `local_dir = sample_cosine_weighted_hemisphere(u)` [S1, unofficial].
9.  **Orient Direction:** If `sample_sun`, `next_ray_dir = orient_sample_direction(local_dir, uniforms.sun_direction.xyz)` [S1, unofficial]. Else `next_ray_dir = orient_axis_aligned_sample_direction(local_dir, normal)` [S1, unofficial].
10. **Compute Shading:** `n_dot_l = max(dot(normal, next_ray_dir), 0.0)` [S1, unofficial]. If `n_dot_l == 0.0`, return [S1, unofficial].
11. **Compute PDF:** `pdf = 0.5 * (pdf_cone(dot(uniforms.sun_direction.xyz, next_ray_dir), cos_theta_max) + pdf_cosine_weighted_hemisphere(n_dot_l))` [S1, unofficial].
12. **Update Throughput:** `throughput = state.throughput_and_spatial_index.xyz` [S1, unofficial]. `throughput *= albedo * n_dot_l / (VX_PI_F * max(pdf, 1e-6))` [S1, unofficial]. Update state [S1, unofficial].
13. **Output Ray:** `InterlockedAdd(output_ray_count[0], 1u, output_ray_index)` [S1, unofficial]. `output_ray.origin_and_path_index = float4(offset_ray(position, normal), asfloat(path_index))` [S1, unofficial]. `output_ray.direction = next_ray_dir` [S1, unofficial]. Write to `output_ray_buffer[output_ray_index]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def path_tracer_extend(thread_id, input_ray_count, input_ray_buffer,
                       output_ray_buffer, output_ray_count, state_buffer,
                       voxels, palette_rgba, uniforms):
    # 1. Dispatch Check
    if thread_id >= input_ray_count[0]:
        return

    # 2. Load Ray
    ray = input_ray_buffer[thread_id]
    ray_origin = ray.origin_and_path_index[:3]
    ray_dir = ray.direction
    path_index = int(ray.origin_and_path_index[3])

    # 3. March Ray
    # [G] Standard sparse voxel ray traversal returning packed cell ID
    packed_cell = sparse_ray_march(ray_origin, ray_dir)

    # 4. Handle Miss
    if packed_cell == VX_NO_CELL:
        state = state_buffer[thread_id]
        sky_rad = sky_radiance(ray_dir, uniforms.transmitted_sun_color)
        state.radiance = [state.radiance[i] + state.throughput_and_spatial_index[i] * sky_rad[i] for i in range(3)]
        state_buffer[thread_id] = state
        return

    # 5. Unpack Intersection
    cell = unpack_voxel_cell(packed_cell)
    axis_index = packed_cell >> 30
    axis_mask = [1.0 if axis_index == i else 0.0 for i in range(3)]
    # normal = -sign(ray_dir) * axis_mask
    normal = [-1.0 if ray_dir[i] > 0.0 else 1.0 if ray_dir[i] < 0.0 else 0.0 for i in range(3)]
    normal = [normal[i] * axis_mask[i] for i in range(3)]

    # 6. Compute Intersection Position
    entry_plane = [cell[i] + (1.0 if ray_dir[i] < 0.0 else 0.0) for i in range(3)]
    denominator = sum(ray_dir[i] * axis_mask[i] for i in range(3))
    distance = sum((entry_plane[i] - ray_origin[i]) * axis_mask[i] for i in range(3)) / denominator
    position = [ray_origin[i] + distance * ray_dir[i] for i in range(3)]

    # 7. Fetch Albedo
    voxel_index = voxels.load(int4(cell, 0)).r
    albedo = unpack_albedo(palette_rgba[voxel_index].r).rgb

    # 8. Sample Direction
    # [G] Precomputed ordinal table for low-discrepancy sampling
    sample_index = sample_ordinals[path_index] - 1
    samples = halton_sample_3d(sample_index, uniforms.bounce, path_index)
    u = samples[:2]
    sample_sun = samples[2] < 0.5

    if sample_sun:
        local_dir = sample_cone(u, uniforms.cos_theta_max)
    else:
        local_dir = sample_cosine_weighted_hemisphere(u)

    # 9. Orient Direction
    if sample_sun:
        next_ray_dir = orient_sample_direction(local_dir, uniforms.sun_direction)
    else:
        next_ray_dir = orient_axis_aligned_sample_direction(local_dir, normal)

    # 10. Compute Shading
    n_dot_l = max(sum(normal[i] * next_ray_dir[i] for i in range(3)), 0.0)
    if n_dot_l == 0.0:
        return

    # 11. Compute PDF
    pdf_cone_val = pdf_cone(sum(uniforms.sun_direction[i] * next_ray_dir[i] for i in range(3)), uniforms.cos_theta_max)
    pdf_cosine_val = pdf_cosine_weighted_hemisphere(n_dot_l)
    pdf = 0.5 * (pdf_cone_val + pdf_cosine_val)

    # 12. Update Throughput
    state = state_buffer[thread_id]
    throughput = state.throughput_and_spatial_index[:]
    for i in range(3):
        throughput[i] *= albedo[i] * n_dot_l / (VX_PI_F * max(pdf, 1e-6))
    state.throughput_and_spatial_index = throughput
    state_buffer[thread_id] = state

    # 13. Output Ray
    # [G] Standard atomic counter increment
    output_ray_index = interlocked_add(output_ray_count, 1, 0)
    output_ray = PathTracerRay()
    output_ray.origin_and_path_index = list(offset_ray(position, normal)) + [float(path_index)]
    output_ray.direction = next_ray_dir
    output_ray_buffer[output_ray_index] = output_ray
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** In step 6, `dot(ray_dir, axis_mask)` is used as a divisor [S1, unofficial]. Since `axis_mask` selects the axis the ray actually crosses during marching, this component is non-zero by construction, preventing division by zero [S1, unofficial].
*   **PDF Zero:** In step 11, `max(pdf, 1e-6)` clamps the PDF to prevent division by zero during throughput updates [S1, unofficial].
*   **Self-Intersection:** The `offset_ray` function shifts the new ray origin along the surface normal to prevent self-intersection artifacts [S1, unofficial].

## Subtopics

### [Wavefront Path Tracer with Spatial Hashing](4490-wavefront-path-tracer-with-spatial-hashing.md)
A path tracing method that uses spatial hashing to accumulate radiance estimates before final display. It differs from standard path tracing by decoupling the accumulation buffer from the pixel grid, enabling spatial averaging of radiance estimates across hash buckets.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Combines sun disk and cosine-weighted hemisphere sampling via MIS to reduce variance when shading voxel surfaces [S1, unofficial].
*   **Limitations:** Relies on a sparse voxel data structure, which may introduce overhead for extremely sparse or dense scenes [S1, unofficial].
*   **When to Use:** Scenes with strong directional lighting where MIS between sun disk and hemisphere sampling improves convergence [S1, unofficial].
*   **When Not to Use:** Scenes where simple hemisphere sampling is sufficient or where the overhead of sparse voxel traversal outweighs the benefits [S1, unofficial].

## Background
Origin: The method is part of the `vxray` project by Nelarius [S1, unofficial]. The project uses LLMs to generate C code and bits of shaders [S1, unofficial]. The specific kernel is named `PATH_TRACER_EXTEND_CS` [S1, unofficial].

## Sources
[S1] Nelarius/vxray, https://github.com/Nelarius/vxray, fetched 2026-10-24 (unofficial)
