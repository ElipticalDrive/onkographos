# Ray Casting and Fragment Shading

Also called: Fragment Shading with Voxel Lighting

## Overview
This method evaluates shading for traced voxel materials by casting primary rays per fragment to determine surface interaction, then computing direct lighting, ambient occlusion (AO), and indirect lighting contributions [S1, unofficial]. It differs from [Basic Gas Rendering Algorithm](12423-basic-gas-rendering-algorithm.md) by focusing on discrete surface hits and fragment-based shading rather than volumetric integration along the ray [G], and builds on [Primary Shading](12386-primary-shading.md) by handling the specific ray-casting-to-fragment pipeline for voxel environments [G].

## How it works
**Inputs:** Fragment position (`in.position.xy`), UV coordinates (`in.uv`), camera inverse matrix (`trace_uniforms.camera_inverse`), voxel texture size (`voxel_uniforms.texture_size`), time (`trace_uniforms.time`), samples count (`trace_uniforms.samples`), debug flag (`trace_uniforms.show_ray_steps`), and voxel scale (`VOXELS_PER_METER`) [S1, unofficial].
**Outputs:** Final color (`output_color`), hit normal texture (`normal`), and hit position texture (`position`) [S1, unofficial].

**Data Structures:**
- `hit`: Struct containing `material` (with `.rgb`), `pos` (world position), `normal` (world normal), `steps` (u32 ray step count), and `reprojection_pos` (reprojected position) [S1, unofficial].
- `ao`: Vector of 4 floats (`vec4<f32>`) representing corner AO values [S1, unofficial].

**Steps and Formulas:**
1. **Seed Generation:** Generate a deterministic seed for lighting calculations [S1, unofficial].
   $$ seed = \text{vec3<u32>}(in.position.xyz) \times 100u + u32(trace\_uniforms.time \times 120.0) \times 15236u $$
2. **Ray Setup:** Convert fragment UV to clip space and unproject to world space [S1, unofficial].
   $$ clip\_space = \text{vec2}(1.0, -1.0) \times (in.uv \times 2.0 - 1.0) $$
   $$ pos1 = trace\_uniforms.camera\_inverse \times \text{vec4}(clip\_space.x, clip\_space.y, 1.0, 1.0) $$
   $$ dir1 = trace\_uniforms.camera\_inverse \times \text{vec4}(clip\_space.x, clip\_space.y, 0.01, 1.0) $$
   $$ pos = pos1.xyz / pos1.w $$
   $$ dir = \text{normalize}(dir1.xyz / dir1.w - pos) $$
3. **Ray Casting:** Cast the ray into the voxel scene [S1, unofficial].
   $$ hit = \text{shoot\_ray}(ray, 0.0, 0u) $$
   $$ steps = hit.steps $$
4. **Shading (if hit):**
   - **Direct Lighting:** Calculate direct illumination based on material, position, normal, seed, and samples [S1, unofficial].
     $$ direct\_lighting = \text{calculate\_direct}(hit.material, hit.pos, hit.normal, seed + 1u, trace\_uniforms.samples) $$
   - **AO Coordinates:** Compute texture coordinates for AO lookup [S1, unofficial].
     $$ texture\_coords = hit.pos \times VOXELS\_PER\_METER + \text{f32}(voxel\_uniforms.texture\_size) / 2.0 $$
   - **AO Interpolation UV:** Calculate UV for bilinear interpolation of AO values [S1, unofficial].
     $$ uv = \text{glmod}(\text{vec2}(\text{dot}(hit.normal \times texture\_coords.yzx, \text{vec3}(1.0)), \text{dot}(hit.normal \times texture\_coords.zxy, \text{vec3}(1.0))), \text{vec2}(1.0)) $$
   - **Interpolate AO:** Mix the 4 AO values using the calculated UV [S1, unofficial].
     $$ interpolated\_ao\_pweig = \text{mix}(\text{mix}(ao.z, ao.w, uv.x), \text{mix}(ao.y, ao.x, uv.x), uv.y) $$
   - **AO Gamma Correction:** Apply gamma correction to AO [S1, unofficial].
     $$ voxel\_ao = \text{pow}(interpolated\_ao\_pweig, 1.0 / 3.0) $$
   - **Indirect Lighting:** Approximate indirect lighting using the gamma-corrected AO [S1, unofficial].
     $$ indirect\_lighting\_color = \text{vec3}(0.3 \times voxel\_ao) $$
   - **Final Color:** Combine indirect, direct, and material color [S1, unofficial].
     $$ output\_color = (indirect\_lighting\_color + direct\_lighting.color) \times hit.material.rgb $$
5. **No Hit Case:** If the ray misses, set a default color [S1, unofficial].
   $$ output\_color = \text{vec3}(0.3) $$
6. **Debug Override:** If enabled, override color with step count visualization [S1, unofficial].
   $$ \text{if } trace\_uniforms.show\_ray\_steps \neq 0u: output\_color = \text{vec3<f32>}(f32(steps) / 100.0) $$
7. **Clamping:** Ensure no negative color values [S1, unofficial].
   $$ output\_color = \text{max}(output\_color, \text{vec3}(0.0)) $$
8. **Store Results:** Write hit normal and reprojection position to textures [S1, unofficial].
   $$ \text{textureStore}(normal, \text{vec2<i32>}(in.position.xy), \text{vec4}(hit.normal, 0.0)) $$
   $$ \text{textureStore}(position, \text{vec2<i32>}(in.position.xy), \text{vec4}(hit.reprojection\_pos, 0.0)) $$
9. **Return:** Output the final color with alpha 1.0 [S1, unofficial].
   $$ \text{return } \text{vec4<f32>}(output\_color, 1.0) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_casting_fragment_shading(in_position, in_uv, camera_inverse, voxel_texture_size, time, samples, show_ray_steps, voxels_per_meter):
    # 1. Seed Generation
    seed = (int(in_position[0]) * 100 + int(in_position[1]) * 100 + int(in_position[2]) * 100) + int(time * 120.0) * 15236

    # 2. Ray Setup
    clip_x = in_uv[0] * 2.0 - 1.0
    clip_y = -(in_uv[1] * 2.0 - 1.0)
    pos1 = camera_inverse.mul_vec4([clip_x, clip_y, 1.0, 1.0])
    dir1 = camera_inverse.mul_vec4([clip_x, clip_y, 0.01, 1.0])
    pos = [pos1[0] / pos1[3], pos1[1] / pos1[3], pos1[2] / pos1[3]]
    dir_raw = [dir1[0] / dir1[3] - pos[0], dir1[1] / dir1[3] - pos[1], dir1[2] / dir1[3] - pos[2]]
    dir_len = (dir_raw[0]**2 + dir_raw[1]**2 + dir_raw[2]**2)**0.5
    dir = [dir_raw[0] / dir_len, dir_raw[1] / dir_len, dir_raw[2] / dir_len]

    # External: shoot_ray(ray, 0.0, 0u)
    hit = None
    steps = 0

    # 4. Shading
    if hit is not None:
        # External: calculate_direct(hit.material, hit.pos, hit.normal, seed + 1, samples)
        direct_lighting_color = [0.8, 0.8, 0.8]

        texture_coords = [hit.pos[0] * voxels_per_meter + voxel_texture_size[0] / 2.0,
                          hit.pos[1] * voxels_per_meter + voxel_texture_size[1] / 2.0,
                          hit.pos[2] * voxels_per_meter + voxel_texture_size[2] / 2.0]

        uv_x = (hit.normal[0] * texture_coords[1] + hit.normal[1] * texture_coords[2] + hit.normal[2] * texture_coords[0]) % 1.0
        uv_y = (hit.normal[0] * texture_coords[2] + hit.normal[1] * texture_coords[0] + hit.normal[2] * texture_coords[1]) % 1.0
        uv = [uv_x, uv_y]

        # External: fetch_ao_corners(texture_coords)
        ao = [0.5, 0.5, 0.5, 0.5]
        interpolated_ao_pweig = mix(mix(ao[2], ao[3], uv[0]), mix(ao[1], ao[0], uv[0]), uv[1])

        voxel_ao = interpolated_ao_pweig ** (1.0 / 3.0)
        indirect_lighting_color = [0.3 * voxel_ao, 0.3 * voxel_ao, 0.3 * voxel_ao]

        output_color = [(indirect_lighting_color[i] + direct_lighting_color[i]) * hit.material.rgb[i] for i in range(3)]
    else:
        output_color = [0.3, 0.3, 0.3]

    if show_ray_steps != 0:
        output_color = [steps / 100.0, steps / 100.0, steps / 100.0]

    output_color = [max(c, 0.0) for c in output_color]

    # External: textureStore(normal, vec2<i32>(in.position.xy), vec4(hit.normal, 0.0))
    # External: textureStore(position, vec2<i32>(in.position.xy), vec4(hit.reprojection_pos, 0.0))

    return [output_color[0], output_color[1], output_color[2], 1.0]

def mix(a, b, t):
    return a + (b - a) * t

def glmod(a, b):
    return a - b * (a // b)
```

**Parameters:**
- `VOXELS_PER_METER`: Not given in the sources [S1, unofficial].
- `trace_uniforms.samples`: Not given in the sources [S1, unofficial].
- `trace_uniforms.time`: Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- Division by zero in ray unprojection if `pos1.w` or `dir1.w` is zero [S1, unofficial].
- The AO interpolation assumes a specific layout of `ao` values (z, w, y, x) which may not be standard bilinear interpolation without clarification on texture sampling [S1, unofficial].

## Subtopics

### Volume Ray Casting Shader
A shader that adds up all measured data values along the ray and applies a transfer function to display the pixel color [S2]. It may also add up all measured data of the ray, apply a lighting function, and then apply a transfer function to display the pixel value [S2].

## Operating characteristics
Time complexity is linear with respect to the number of ray steps for shading, plus constant time for AO interpolation and lighting calculations [G]. Memory complexity is constant per fragment for temporary variables, requiring storage for normal and position textures [G]. Performance depends heavily on the efficiency of ray casting and lighting functions, leveraging GPU parallelism across pixels [G]. Strengths include simple implementation, GPU parallelism, and basic shading/AO [G]. Limitations include no volumetric effects, approximate indirect lighting, and debug visualization overrides [G]. Use it for real-time voxel rendering where performance is critical and high-fidelity lighting is not required [G]. Avoid it for scenes requiring accurate global illumination, subsurface scattering, or volumetric effects [G].

## Background
This method is implemented in the `bevy-voxel-engine` repository [S1, unofficial].

## Sources
[S1] ria8651/bevy-voxel-engine, https://github.com/ria8651/bevy-voxel-engine, fetched 2026-10-27 (unofficial)
[S2] Volume Rendering in Architecture: Overlapping and combining 3d voxel volume data with 3d building models, https://doi.org/10.52842/conf.ecaade.2012.1.719, fetched 2026-10-26
