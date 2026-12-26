# Per-Instance Attribute Buffering

Also called: Regular Vertex Buffers, Textures and Texture Buffers, Uniform Buffers

## Overview
Per-Instance Attribute Buffering specifies per-instance data in hardware-accelerated geometry instancing using three distinct buffer mechanisms: Uniform Buffers, Textures and Texture Buffers, and Regular Vertex Buffers [S1, unofficial]. It transfers instance-specific parameters to the vertex program without requiring explicit instance identifier lookups in the shader code [S1, unofficial].

## How it works
The method provides three alternative pathways for the vertex program to access per-instance attributes [S1, unofficial].

1. **Uniform Buffers:** Expose per-instance data as regular shader uniform array variables [S1, unofficial]. The maximum size is limited, typically to 64 KB [S1, unofficial]. Size limits are circumvented by issuing multiple draw calls on multiple buffers or subregions of a larger buffer [S1, unofficial].
2. **Textures and Texture Buffers:** Embed per-instance data into texels, retrieved via texel-fetching instructions [S1, unofficial]. Data must be converted and encoded according to the pixel description of the texture [S1, unofficial]. The maximum size is constrained by video memory and the maximum texture resolution and texel format supported by the hardware [S1, unofficial].
3. **Regular Vertex Buffers:** Feed per-instance data as regular vertex attribute shader variables [S1, unofficial]. The hardware loads data into registers prior to invoking the vertex program, dispensing the need for an instance identifier [S1, unofficial]. The only buffer size restriction is the amount of available video memory [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Conceptual access patterns for per-instance attribute buffering
# All helpers are defined below to ensure self-containment.

BASE_GEOMETRY = {"type": "quad", "vertices": 4}
INSTANCE_COUNT = 100

class InstanceData:
    def __init__(self, transform_matrix, color):
        self.transform_matrix = transform_matrix  # 4x4 matrix
        self.color = color  # vec4

def render_with_uniform_buffers(instances: list[InstanceData]):
    # Upload all instances to a uniform buffer (size limited to ~64KB)
    # If instances exceed limit, split into multiple draw calls
    set_uniform_array("instances", instances)
    # Hardware handles indexing based on instance ID
    draw_instanced(BASE_GEOMETRY, INSTANCE_COUNT)

def render_with_texture_buffers(instances: list[InstanceData]):
    # Encode instance data into a texture
    texture_data = encode_instances_to_texture(instances)
    set_texture("instance_texture", texture_data)
    # In vertex shader: vec4 data = texelFetch(instance_texture, ivec2(instanceID, 0), 0);
    draw_instanced(BASE_GEOMETRY, INSTANCE_COUNT)

def render_with_vertex_buffers(instances: list[InstanceData]):
    # Create a vertex buffer with per-instance attributes
    instance_vbo = create_vertex_buffer(instances)
    # Enable vertex attribute for instance data
    # Set divisor to 1 so it advances once per instance
    enable_vertex_attribute(instance_vbo, divisor=1)
    draw_instanced(BASE_GEOMETRY, INSTANCE_COUNT)

def encode_instances_to_texture(instances: list[InstanceData]) -> dict:
    # Encode matrices and colors into texels
    # This requires converting data to fit the texture format
    # Not given in the sources. [G]
    return {"format": "RGBA8", "data": []}

def draw_instanced(geometry, count):
    # Simulates issuing a draw call for 'count' instances of 'geometry'
    for i in range(count):
        process_instance(i)

def process_instance(instance_id):
    # Conceptual vertex program execution for one instance
    pass

def create_vertex_buffer(data):
    # Allocates GPU memory and uploads data
    return {"type": "VBO", "data": data}

def enable_vertex_attribute(vbo, divisor):
    # Configures the vertex attribute pointer with the given divisor
    pass

def set_uniform_array(name, data):
    # Maps data to a uniform array in the shader
    pass

def set_texture(name, texture):
    # Binds texture to a sampler in the shader
    pass
```

## Subtopics

### [GPU Instancing with Per-Instance Arrays](20832-gpu-instancing-with-per-instance-arrays.md)
This method enables GPU instancing by passing fixed-size per-instance data arrays via `MaterialPropertyBlock` (MPB) rather than standard vertex buffers. It differs from [Per-Instance Attribute Buffering](12563-per-instance-attribute-buffering.md) by using engine-specific property blocks instead of SSBOs/UBOs, and from [GPU Instancing with Texture Buffer Objects](22065-gpu-instancing-with-texture-buffer-objects.md) by relying on MPB flattening rather than raw texture buffers.

## Operating characteristics
*   **Uniform Buffers:** Limited by size (typically 64 KB) [S1, unofficial]. Requires multiple draw calls for large datasets [S1, unofficial].
*   **Textures and Texture Buffers:** Limited by video memory and max texture resolution/format [S1, unofficial]. Requires data encoding/decoding overhead [S1, unofficial].
*   **Regular Vertex Buffers:** Limited only by available video memory [S1, unofficial].

## Background
This classification of per-instance attribute buffering methods originates from research on hardware-accelerated geometry instancing for surfel and voxel rendering of scanned 4D media [S1, unofficial]. The work highlights the three primary ways hardware offers to specify and address per-instance attributes in buffers within the vertex program [S1, unofficial].

## Sources
[S1] Hardware-accelerated geometry instancing for surfel and voxel rendering of scanned 4d media, http://133.5.19.150/papers/2010_2013/1-1-36.pdf, fetched 2026-10-31 (unofficial)
