# Packed Voxel Vertex Unpacking & Rendering


## Overview
This method renders voxel geometry by unpacking a single 32-bit integer per vertex into spatial coordinates, material ID, face ID, ambient occlusion ID, and flip ID [S1, unofficial]. It differs from standard voxel rendering by encoding multiple vertex attributes into a single 32-bit integer per vertex, reducing memory bandwidth and enabling efficient GPU-side geometry generation without transmitting individual vertex data [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A stream of 32-bit unsigned integers (`packed_data`), one per vertex [S1, unofficial].
*   **Output:** Rendered fragments with color, depth, and shading applied [S1, unofficial].

**Data Structures:**
The `packed_data` integer uses the following bit layout (MSB to LSB): bits 31–28: x (4 bits), bits 27–22: y (6 bits), bits 21–14: z (8 bits), bits 13–6: voxel_id (8 bits), bits 5–3: face_id (3 bits), bits 2–1: ao_id (2 bits), bit 0: flip_id (1 bit) [S1, unofficial].

**Parameters:**
*   `gamma = vec3(2.2)`: Standard sRGB gamma correction factor [S1, unofficial].
*   `water_line`: Uniform float threshold for underwater tinting [S1, unofficial].
*   `bg_color`: Uniform vec3 for fog background color [S1, unofficial].
*   `ao_values[4] = [0.1, 0.25, 0.5, 1.0]`: Ambient occlusion intensity multipliers [S1, unofficial].
*   `face_shading[6] = [1.0, 0.5, 0.5, 0.8, 0.5, 0.8]`: Base shading multipliers for top, bottom, right, left, front, back faces [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Matrices, textures, and uniforms are provided by the application; exact initialization is not given in the sources.
m_model = None
m_view = None
m_proj = None
u_texture_array_0 = None
water_line = 0.0
bg_color = vec3(0.0, 0.0, 0.0)
ao_values = [0.1, 0.25, 0.5, 1.0]
face_shading = [1.0, 0.5, 0.5, 0.8, 0.5, 0.8]
uv_coords = [] # Not given in the sources.
uv_indices = [] # Not given in the sources.

def vertex_shader(packed_data, gl_VertexID):
    x = packed_data >> 28
    y = (packed_data >> 22) & 63
    z = (packed_data >> 14) & 255
    voxel_id = (packed_data >> 6) & 255
    face_id = (packed_data >> 3) & 7
    ao_id = (packed_data >> 2) & 3
    flip_id = packed_data & 1

    uv_index = (gl_VertexID % 6) + ((face_id & 1) + flip_id * 2) * 6
    uv = uv_coords[uv_indices[uv_index]]
    shading = face_shading[face_id] * ao_values[ao_id]

    frag_world_pos = (m_model * vec4(x, y, z, 1.0)).xyz
    gl_Position = m_proj * m_view * vec4(frag_world_pos, 1.0)
    return uv, shading, frag_world_pos, face_id, voxel_id # Returns unpacked attributes for fragment shader [S1, unofficial].

def fragment_shader(uv, shading, frag_world_pos, face_id, voxel_id):
    face_uv = vec2(uv.x / 3.0 - min(face_id, 2) / 3.0, uv.y)
    tex_col = texture(u_texture_array_0, vec3(face_uv, voxel_id)).rgb
    tex_col = pow(tex_col, vec3(2.2))
    tex_col *= shading
    if frag_world_pos.y < water_line:
        tex_col *= vec3(0.0, 0.3, 1.0)
    fog_dist = gl_FragCoord.z / gl_FragCoord.w
    tex_col = mix(tex_col, bg_color, 1.0 - exp2(-0.00001 * fog_dist * fog_dist))
    tex_col = pow(tex_col, 1.0 / vec3(2.2))
    return tex_col
```

**Edge Cases and Pitfalls:**
*   **Precision:** The bit packing limits X to 4 bits (0–15), Y to 6 bits (0–63), and Z to 8 bits (0–255) [S1, unofficial].
*   **Face ID:** The face ID uses 3 bits (0–7), but only 6 values correspond to cube faces [S1, unofficial].
*   **AO ID:** The AO ID uses 2 bits, supporting 4 discrete levels [S1, unofficial].
*   **Flip ID:** The flip ID uses 1 bit to control quad winding order [S1, unofficial].

## Subtopics

### [Bit-packed Voxel Rendering via Vertex Texture Fetch](15416-bit-packed-voxel-rendering-via-vertex-texture-fetch.md)
Bit-packed Voxel Rendering via Vertex Texture Fetch renders a 128×128×128 voxel grid by packing existence data into four 128×128 RGBA images, where each pixel's 32 bits represent 32 voxels along the Z-axis. It sets itself apart by using vertex texture fetch to sample bitmasks and discard empty voxels before rasterization, rather than transmitting individual vertex data. Choose it when rendering large, sparse voxel grids on hardware supporting vertex texture fetch.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Measured Performance:** Not given in the sources. [S1, unofficial]
*   **Scaling:** Not given in the sources. [S1, unofficial]
*   **Strengths:** Compact data representation, efficient GPU processing, low memory bandwidth usage [S1, unofficial].
*   **Limitations:** Limited coordinate range due to bit packing, fixed shading model, no support for complex lighting or shadows [S1, unofficial].
*   **When to Use:** Not given in the sources. [S1, unofficial]
*   **When Not to Use:** Not given in the sources. [S1, unofficial]

## Background
This method is derived from the implementation of a Minecraft-like voxel renderer, where efficient rendering of large voxel grids is essential [S1, unofficial]. The specific bit layout and shading parameters are tailored to the requirements of the Minecraft-like aesthetic, with simple face-based shading and ambient occlusion [S1, unofficial].

## Sources
[S1] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
