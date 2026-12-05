# Voxel Instance Rendering with Structured Buffer

Also called: Instanced Rendering with Scale Culling, Instancing with zero-scale hiding, StructuredBuffer Voxel Instancing

## Overview
Voxel Instance Rendering with Structured Buffer renders dynamic voxel grids by treating individual voxels as instanced geometry, controlling visibility by setting instance scale to zero instead of rebuilding geometry buffers [S1, unofficial]. It differs from per-voxel rendering by issuing a single draw call, trading off vertex shader overhead for reduced draw call frequency [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A base geometry representing a single unit cube (positions, texture coordinates, normals) and a structured buffer (SSBO/StructuredBuffer) containing per-voxel instance data [S1, unofficial].
- **Output:** A rasterized image of the visible voxels with lighting and shadows applied [S2, unofficial].

**Data Structures:**
The instance buffer stores per-voxel records [S1, unofficial]. The exact layout depends on the implementation: [S2, unofficial] defines it as `float3 Position` (world position offset) and `float3 Color` (albedo), while [S1, unofficial] describes storing position and a per-instance scale value.

**Numbered Steps:**
1. **Create Base Geometry:** Define a single unit cube mesh with vertex positions, texture coordinates, and normals [S1, unofficial].
2. **Populate Instance Buffer:** Create a structured buffer containing per-voxel data, specifically position and either color or scale [S1, S2, unofficial].
3. **Vertex Shader Execution:** Load instance data using the built-in `gl_InstanceID` (or `SV_InstanceID`) to index into the structured buffer [S2, unofficial]. Calculate the world position by adding the local vertex position to the instance position [S2, unofficial]. Transform the world position to clip space, applying a global voxel scale factor [S2, unofficial]. Hide a voxel by setting its scale value to zero [S1, unofficial].
4. **Lighting Calculation:** Compute ambient lighting using Spherical Harmonics (SH9) based on the world normal [S2, unofficial]. Compute diffuse lighting using the dot product of the normal and light direction [S2, unofficial]. Apply shadow attenuation [S2, unofficial].
5. **Fragment Shader Execution:** Sample the albedo texture using the vertex-shader-passed UV coordinates `i.uv_MainTex` [S2, unofficial]. Combine albedo, instance color, diffuse lighting, shadow, and ambient lighting to produce the final color [S2, unofficial].
6. **Draw Call:** Issue a single instanced draw call (e.g., `glDrawArraysInstanced` or Direct3D11 equivalent) with the instance count equal to the total number of voxels in the buffer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vertex Shader Logic
def vertex_shader(vertex_id, instance_id):
    # Fetch instance data dynamically using gl_InstanceID
    instance_data = instance_buffer[instance_id]
    local_position = base_geometry.vertices[vertex_id].position
    local_normal = base_geometry.vertices[vertex_id].normal
    local_uv = base_geometry.vertices[vertex_id].uv

    # Calculate world position
    world_position = instance_data.position + local_position

    # Transform to clip space with global voxel scale
    clip_position = projection_matrix * view_matrix * vec4(world_position * _VoxelScale, 1.0)

    # Compute lighting
    world_normal = normalize(normal_matrix * local_normal)
    ambient = shade_sh9(vec4(world_normal, 1.0))
    ndotl = max(dot(world_normal, light_direction), 0.0)
    diffuse = ndotl * light_color

    # Pass to fragment shader
    return {
        'clip_position': clip_position,
        'uv': local_uv,
        'color': instance_data.color,
        'diffuse': diffuse,
        'ambient': ambient
    }

# Fragment Shader Logic
def fragment_shader(input_data):
    # Sample albedo texture
    albedo = texture2d(main_texture, input_data.uv)
    
    # Combine lighting
    lighting = input_data.diffuse * shadow_attenuation + input_data.ambient * 0.5
    
    # Final color
    output_color = albedo.rgb * input_data.color * lighting
    return vec4(output_color, 1.0)
```

**Parameters:**
- `_VoxelScale`: Global scale factor applied to all voxels in the vertex shader [S2, unofficial].
- `shadow_attenuation`: Shadow factor applied to diffuse lighting in the fragment shader [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Dynamic vs. Static:** This method assumes dynamic voxels that move, rotate, or change visibility; for static scenes, other methods are more efficient [S1, unofficial].
- **Zero-Scale Hiding:** Setting scale to zero hides the voxel but still incurs vertex shader overhead for every instance in the draw call [S1, unofficial].
- **Buffer Size:** The instance buffer size must accommodate the maximum number of voxels in the grid, even if many are hidden [S1, unofficial].

## Operating characteristics
- **Time Complexity:** O(N) for vertex processing, where N is the number of voxels, while the draw call remains O(1) [S1, unofficial].
- **Memory Complexity:** O(N) for the instance buffer, storing position and either color or scale per voxel depending on the implementation [S1, S2, unofficial].
- **Performance:** Reduces draw calls from N (per-voxel) to 1, significantly improving performance for dynamic scenes [S1, unofficial].
- **Strengths:** Simple implementation that supports dynamic visibility changes without geometry rebuilds [S1, unofficial].
- **Limitations:** Vertex shader overhead for hidden voxels and potential cache inefficiency due to dynamic SSBO lookup [G].
- **When to Use:** Dynamic voxel grids with frequent visibility changes [S1, unofficial].
- **When Not to Use:** Static scenes or scenes with very high voxel counts where geometry culling is more efficient [S1, unofficial].

## Background
This technique is commonly used in voxel-based games and simulations where dynamic modification of the voxel grid is required [S1, S2, unofficial]. It leverages hardware instancing capabilities to efficiently render large numbers of similar objects [G].

## Sources
[S1] How do I create a cube made out of smaller cubes (voxels)?, https://stackoverflow.com/questions/53039647/how-do-i-create-a-cube-made-out-of-smaller-cubes-voxels, fetched 2026-10-26 (unofficial)
[S2] Voltonik/VolumetricSmoke, https://github.com/Voltonik/VolumetricSmoke, fetched 2026-10-28 (unofficial)
