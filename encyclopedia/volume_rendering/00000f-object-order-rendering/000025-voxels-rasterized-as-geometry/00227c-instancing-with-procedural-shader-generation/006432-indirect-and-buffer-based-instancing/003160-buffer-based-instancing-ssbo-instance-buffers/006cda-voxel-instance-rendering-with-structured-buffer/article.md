# Voxel Instance Rendering with Structured Buffer

Also called: Instanced Rendering with Scale Culling, Instancing with zero-scale hiding, StructuredBuffer Voxel Instancing

## Overview
Voxel Instance Rendering with Structured Buffer is a technique for rendering dynamic voxel grids by treating individual voxels as instanced geometry, where visibility is managed by setting instance scale to zero rather than rebuilding geometry buffers [S1, unofficial]. It differs from [Procedural Instancing for Voxel Blocks](1637-procedural-instancing-for-voxel-blocks.md) by using explicit per-instance buffers and scale-based culling instead of procedural generation, and from [Cube Rasterization via SSBO](2267-cube-rasterization-via-ssbo.md) by relying on standard vertex shader instancing with explicit world position transformation [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A structured buffer containing per-voxel data (position, color) and a base cube mesh (vertices, normals, texture coordinates) [S2, unofficial].
*   **Output:** A rendered image with lit, colored voxels [S2, unofficial].

**Data Structures:**
1.  **Base Geometry Buffer:** Contains vertex data for a single unit cube [S1, unofficial]. Fields: `float3 Position` (local vertex position), `float2 UV`, `float3 Normal`.
2.  **Instance StructuredBuffer (`voxelBuffer`):** Contains per-voxel instance data [S2, unofficial]. Layout: `float3 Position` (world position offset), `float3 Color` (albedo/color), `float Scale` (instance scale for culling) [S1, S2, unofficial].

**Numbered Steps:**
1.  **Buffer Creation:** Create a base geometry buffer with vertex data for one cube (positions, texture coordinates, normals) [S1, unofficial]. Create a second buffer (instance buffer) containing per-voxel data: position, color, and a scale value [S1, unofficial].
2.  **Visibility Update:** To hide a voxel, update its instance data to set the scale value to zero [S1, unofficial].
3.  **Draw Call:** Render all voxels using a single draw call for the instanced geometry [S1, unofficial].
4.  **Vertex Shader Execution:** Load instance data from the structured buffer using the instance ID: `voxel_data = voxelBuffer[instanceID]` [S2, unofficial]. Calculate world position by adding local vertex position to the instance position: `world_position = data.Position + local_position` [S2, unofficial]. Transform world position to clip space, applying a global voxel scale: `o.pos = UnityObjectToClipPos(world_position * _VoxelScale)` [S2, unofficial]. Compute lighting by sampling SH9 for ambient and calculating diffuse dot product: `ambient = ShadeSH9(float4(worldNormal, 1.0f))` and `diffuse = ndotl * _LightColor0.rgb` [S2, unofficial].
5.  **Fragment Shader Execution:** Sample albedo texture: `albedo = tex2D(_MainTex, i.uv_MainTex)` [S2, unofficial]. Combine lighting, shadow attenuation, and instance color: `lighting = i.diffuse * shadow + i.ambient * 0.5` and `output = fixed4(albedo.rgb * i.color * lighting, 1)` [S2, unofficial].

**Formulas:**
*   World Position: $P_{world} = P_{local} + P_{instance}$ [S2, unofficial].
*   Clip Space Position: $P_{clip} = \text{Transform}(P_{world} \times S_{global})$ [S2, unofficial].
*   Final Color: $C_{out} = C_{albedo} \times C_{instance} \times (L_{diffuse} \times S_{shadow} + L_{ambient} \times 0.5)$ [S2, unofficial].
*   Symbols: $P_{local}$ is local vertex position, $P_{instance}$ is instance position offset, $S_{global}$ is global voxel scale factor, $C_{albedo}$ is sampled albedo, $C_{instance}$ is instance color, $L_{diffuse}$ is diffuse lighting, $S_{shadow}$ is shadow attenuation, $L_{ambient}$ is ambient lighting.

**Parameters:**
*   `_VoxelScale`: Global scale factor for voxels [S2, unofficial].
*   `shadow`: Shadow attenuation factor [S2, unofficial].
*   `ndotl`: Dot product of normal and light direction [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Static Scenes:** This method assumes dynamic voxels (moving/rotating/changing visibility) [S1, unofficial]. For static scenes, other methods are more efficient [S1, unofficial].
*   **Zero Scale:** Setting scale to zero hides the voxel but may still incur overhead if not handled by the driver's instancing optimization [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class VoxelInstance:
    position: list  # [x, y, z] world position offset
    color: list     # [r, g, b] albedo/color
    scale: float    # Instance scale for culling

voxel_buffer: list[VoxelInstance]
global_voxel_scale: float = 1.0
light_direction: list = [0.0, 1.0, 0.0]
light_color: list = [1.0, 1.0, 1.0]
main_texture: dict  # Texture lookup table

def dot(a: list, b: list) -> float:
    return sum(x * y for x, y in zip(a, b))

def normalize(v: list) -> list:
    length = math.sqrt(sum(x * x for x in v))
    return [x / length for x in v]

def transform_to_clip_space(pos: list) -> list:
    # Standard MVP transformation applied to pos
    return pos

def compute_sh_ambient(normal: list) -> list:
    # Spherical Harmonics 9 ambient lighting approximation
    return [0.5, 0.5, 0.5]

def compute_shadow_attenuation() -> float:
    # Shadow map lookup and comparison
    return 1.0

def vertex_shader(instance_id: int, local_position: list, local_normal: list, local_uv: list) -> dict:
    instance = voxel_buffer[instance_id]
    world_position = [local_position[i] + instance.position[i] for i in range(3)]
    world_position = [world_position[i] * instance.scale * global_voxel_scale for i in range(3)]
    clip_position = transform_to_clip_space(world_position)
    ambient = compute_sh_ambient(local_normal)
    ndotl = dot(normalize(local_normal), normalize(light_direction))
    diffuse = [ndotl * c for c in light_color]
    return {
        'clip_position': clip_position,
        'normal': local_normal,
        'uv': local_uv,
        'color': instance.color,
        'diffuse': diffuse,
        'ambient': ambient
    }

def fragment_shader(clip_position: list, normal: list, uv: list, color: list, diffuse: list, ambient: list) -> list:
    albedo = sample_texture(main_texture, uv)
    shadow = compute_shadow_attenuation()
    lighting = [diffuse[i] * shadow + ambient[i] * 0.5 for i in range(3)]
    output_color = [albedo[i] * color[i] * lighting[i] for i in range(3)]
    return output_color + [1.0]
```

## Subtopics

### Procedural Instancing for Voxel Blocks
Generates voxel geometry procedurally within the shader, avoiding instance buffers [G]. Choose when memory bandwidth for instance data is a bottleneck [G]. [Link](1637-procedural-instancing-for-voxel-blocks.md)

### Cube Rasterization via SSBO
Uses SSBOs for more flexible data access and potentially more complex voxel shapes [G]. Choose when dynamic voxel shapes are needed [G]. [Link](2267-cube-rasterization-via-ssbo.md)

### Instanced Voxel Renderer
A broader category of renderers using instancing [G]. Choose when a complete rendering pipeline is needed [G]. [Link](4102-instanced-voxel-renderer.md)

### Hardware Instancing (Instance ID Lookup)
Uses hardware instancing with ID lookups for attributes [G]. Choose when attribute data is sparse or large [G]. [Link](11005-hardware-instancing-instance-id-lookup.md)

### Per-Instance Attribute Buffering
Buffers per-instance attributes separately [G]. Choose when attribute data is large and needs to be updated frequently [G]. [Link](12563-per-instance-attribute-buffering.md)

## Operating characteristics
*   **Time Complexity:** $O(N)$ for $N$ voxels, as each voxel is processed in a single draw call [G].
*   **Memory Complexity:** $O(N)$ for the instance buffer, where each voxel requires position and color data [G].
*   **Measured Performance:** Reduces the number of draw calls to one, improving performance compared to rendering each voxel individually [S1, unofficial].
*   **Strengths:** Simple implementation, efficient for dynamic scenes with frequent visibility changes [S1, unofficial].
*   **Limitations:** Not efficient for static scenes; zero-scale culling may not be optimized by all drivers [S1, unofficial].
*   **When to Use:** Dynamic voxel grids with frequent visibility changes [S1, unofficial].
*   **When Not to Use:** Static scenes, or when memory bandwidth for instance data is a bottleneck [S1, unofficial].

## Background
This technique was discussed in the context of Direct3D 11 for creating dynamic voxel grids where voxels can be hidden or shown at will [S1, unofficial]. It leverages the instancing capabilities of modern graphics APIs to render large numbers of simple primitives efficiently [S1, unofficial]. Unity implementations demonstrate its application with spherical harmonic lighting and shadow attenuation [S2, unofficial].

## Sources
[S1] How do I create a cube made out of smaller cubes (voxels)?, https://stackoverflow.com/questions/53039647/how-do-i-create-a-cube-made-out-of-smaller-cubes-voxels, fetched 2026-10-26 (unofficial)
[S2] Voltonik/VolumetricSmoke, https://github.com/Voltonik/VolumetricSmoke, fetched 2026-10-28 (unofficial)
