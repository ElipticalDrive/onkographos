# Cube Rasterization via SSBO

Also called: GL_DRAW_ELEMENTS instancing, Voxel Instance Rendering, glDrawElementsInstanced Voxel Draw

## Overview
Renders $N$ voxels as instances of a base unit cube geometry using a single draw call, where each instance is transformed by an offset and colored via a palette texture lookup [S1, unofficial]. It rasterizes 3 faces of each cube per voxel to optimize for visibility and performance [S2, unofficial]. Unlike point-sprite or ray-traced approaches, it uses explicit triangle geometry with an index buffer and instance buffer, providing exact cube geometry and explicit face culling logic based on camera orientation [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of $N$ voxels, each defined by a 3D integer position and material properties (albedo, metalness, roughness, etc.) [S2, unofficial].
*   **Output:** A rasterized image of the voxel scene [S1, unofficial].

**Data Structures:**
1.  **Instance Data Buffer (SSBO):** A `GL_SHADER_STORAGE_BUFFER` bound at binding point 0 [S2, unofficial]. It stores voxel data as an array of `uvec2` per voxel [S2, unofficial].
    *   `data.x`: Packs the voxel position.
        *   Bits 0-10 (11 bits): X coordinate.
        *   Bits 11-20 (10 bits): Y coordinate.
        *   Bits 21-31 (11 bits): Z coordinate.
    *   `data.y`: Packs material properties.
        *   Bits 0-15 (16 bits): ALBEDO (R5G6B5 format) [S2, unofficial].
        *   Bits 16-19 (4 bits): METAL.
        *   Bits 20-23 (4 bits): ROUGH.
        *   Bits 24-27 (4 bits): INTENSITY.
        *   Bits 28-31 (4 bits): TYPE.
2.  **Index Buffer (EBO):** A static buffer containing 18 indices per voxel instance [S2, unofficial]. It defines 3 faces of a cube (6 triangles, 3 vertices per triangle) [S2, unofficial]. The indices are generated as `indices[i] = cube_indices[cube_local] + cube * num_cube_vertices`, where `num_cube_vertices = 8` [S2, unofficial].
3.  **Vertex Buffer (VBO):** Contains the base unit cube geometry [S1, unofficial].
    *   Stride: `CubeGeometry.FLOATS_PER_VERTEX * 4` bytes.
    *   Layout:
        *   `[0:3]`: `aLocalPosition` (`vec3`, float).
        *   `[3:6]`: `aNormal` (`vec3`, float).
4.  **Palette Texture:** A 2D texture mapping color indices to RGB values, used for albedo lookup [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:**
    *   Create and bind the static index buffer with 18 indices per voxel. Total indices: `no_of_instances * 3 * 2 * 3` [S2, unofficial].
    *   Create and bind the SSBO with voxel data packed as `uvec2` [S2, unofficial].
    *   Create the VAO with the base cube vertex attributes. Set vertex attribute divisors for instance attributes to 1 [S1, unofficial].
2.  **Rendering:**
    *   Bind the VAO, EBO, and SSBO.
    *   Call `glDrawElementsInstanced` with `GL_TRIANGLES`, index count, `GL_UNSIGNED_SHORT`, offset 0, and `instanceCount` [S1, unofficial].
3.  **Vertex Shader Processing (per vertex):**
    *   Determine the instance index from `gl_VertexID`: `instance = gl_VertexID >> 3` [S2, unofficial].
    *   Unpack voxel position and material properties from the SSBO using bitmasks [S2, unofficial].
    *   Compute world position from the unpacked coordinates [S2, unofficial].
    *   Determine the cube face orientation based on the camera position relative to the voxel:
        *   Compute `local_camera_pos = camera_origin - world_position` [S2, unofficial].
        *   Flip the `xyz` components of the local vertex coordinates based on the sign of `local_camera_pos` to ensure correct face culling/orientation [S2, unofficial].
    *   Transform the local cube vertex: `uvw * 2.0 - 1.0`, scaled by 0.05, added to `world_position`, and multiplied by the view-projection matrix [S2, unofficial].
    *   Set `gl_Position` and output the color [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vertex Shader Logic (GLSL-like)
# Definitions for built-ins and uniforms
gl_VertexID = built_in_vertex_id  # Standard OpenGL built-in vertex ID
SSBO_VOXELS = bound_shader_storage_buffer_array  # SSBO bound at binding point 0
CAMERA_ORIGIN = uniform_camera_position  # Camera world position
VIEW_PROJECTION_MATRIX = uniform_view_projection_matrix  # VP matrix

# 1. Determine instance index
instance_id = gl_VertexID >> 3

# 2. Unpack voxel data from SSBO
voxel_data = SSBO_VOXELS[instance_id]
voxel_pos_x = voxel_data.x & 0x7FF
voxel_pos_y = (voxel_data.x & 0x7C00) >> 10
voxel_pos_z = (voxel_data.x & 0xFFC00) >> 20
voxel_albedo = voxel_data.y & 0xFFFF
voxel_metal = (voxel_data.y & 0xF0000) >> 16
voxel_rough = (voxel_data.y & 0xF00000) >> 20
voxel_intensity = (voxel_data.y & 0xF000000) >> 24
voxel_type = (voxel_data.y & 0xF0000000) >> 28

# 3. Compute world position (assuming unit voxel size and integer grid)
world_position = Vector3(float(voxel_pos_x), float(voxel_pos_y), float(voxel_pos_z))

# 4. Determine face orientation
local_camera_pos = CAMERA_ORIGIN - world_position
# Extract local vertex index within the 8-vertex cube instance
local_vertex_index = gl_VertexID & 0x7
xyz = Vector3i(local_vertex_index & 0x1, (local_vertex_index & 0x2) >> 1, (local_vertex_index & 0x4) >> 2)

if local_camera_pos.x > 0.0:
    xyz.x = 1 - xyz.x
if local_camera_pos.y > 0.0:
    xyz.y = 1 - xyz.y
if local_camera_pos.z > 0.0:
    xyz.z = 1 - xyz.z

uvw = Vector3(xyz)

# 5. Transform vertex
local_vertex = uvw * 2.0 - 1.0
position = VIEW_PROJECTION_MATRIX * Vector4(local_vertex * 0.05 + world_position, 1.0)

# 6. Output
gl_Position = position
clip_pos = position.xyz
world_pos = world_position

# 7. Compute color (simplified R5G6B5 unpacking)
u_red = voxel_albedo & 0x1F
u_green = (voxel_albedo & 0x7E0) >> 5
u_blue = (voxel_albedo & 0xF800) >> 11
albedo = Vector3(float(u_red) / 32.0, float(u_green) / 64.0, float(u_blue) / 32.0)
color = albedo
```

**Parameters:**
*   `num_cube_indices`: Total indices for all instances, calculated as `no_of_instances * 3 * 2 * 3` [S2, unofficial].
*   `MIN_ZOOM`: 0.3f [S1, unofficial].
*   `MAX_ZOOM`: 3.0f [S1, unofficial].
*   `ROTATION_SENSITIVITY`: 0.4f [S1, unofficial].
*   `AMBIENT_INTENSITY`: 0.35f [S1, unofficial].
*   `SPECULAR_INTENSITY`: 0.5f [S1, unofficial].
*   `SHININESS`: 32f [S1, unofficial].
*   `LIGHT_POS_WORLD`: `{10f, 15f, 10f}` [S1, unofficial].
*   `cameraDistance`: 5f [S1, unofficial].
*   `FPS_UPDATE_INTERVAL_NANOS`: 500,000,000 nanoseconds [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **VAO Availability:** VAOs are not universally available via pure GLES30 on Android; explicit VBO/EBO binding may be required every frame, though overhead is negligible due to the single draw call [S1, unofficial].
*   **Zoom Clamping:** The zoom factor must be clamped to `[MIN_ZOOM, MAX_ZOOM]` to prevent extreme scaling artifacts [S1, unofficial].
*   **Rotation Direction:** Rotation direction depends on drag direction across screen halves (right/left), handled naturally by the sign of `dx` [S1, unofficial].
*   **Precision:** Position packing uses limited bits (11/10/11), which may limit the maximum voxel grid size [S2, unofficial].

## Subtopics

### [SVO Node Visualization via Instanced Cubes](16506-svo-node-visualization-via-instanced-cubes.md)
A compute-to-draw pipeline that converts Sparse Voxel Octree (SVO) nodes into instanced cubes for visualization. It differs from [Cube Rasterization via SSBO](2267-cube-rasterization-via-ssbo.md) by using a compute shader to explicitly generate instance data (positions and sizes) from SVO node metadata, rather than relying on a pre-populated SSBO of voxel data. This allows for efficient visualization of the tree structure itself, including empty nodes, by rendering only the active or relevant nodes at a specific level.

## Operating characteristics
*   **Time Complexity:** O(1) draw call overhead plus O(N) vertex processing for N instances [S1, unofficial].
*   **Memory Complexity:** O(N) for the SSBO and index buffer, where N is the number of voxels [G].
*   **Performance:** On Intel Integrated graphics, `MODE_CUBE` performs similarly to `MODE_QUAD` [S2, unofficial]. On dedicated graphics cards, `MODE_QUAD` is about twice as fast as `MODE_CUBE` [S2, unofficial].
*   **Strengths:** Exact cube geometry, explicit face culling logic, efficient single-draw-call rendering [S2, unofficial].
*   **Limitations:** Higher memory bandwidth usage due to explicit triangle geometry and index buffer compared to point sprites [S2, unofficial]. Slower on dedicated GPUs compared to quad-based methods [S2, unofficial].

## Background
This method is implemented in Android OpenGL ES 3.0 voxel visualization via the `VoxelRenderer` class [S1, unofficial]. It is also used in a Linux-based voxel renderer experiment [S2, unofficial]. The approach of rasterizing 3 faces of a cube per voxel is attributed to Sebastian Aaltonen [S2, unofficial].

## Sources
[S1] Il-castor/VoxelRenderer, https://github.com/Il-castor/VoxelRenderer, fetched 2026-10-26 (unofficial)
[S2] GitHub - clayjohn/voxel-renderer: A short experiment in high ..., https://github.com/clayjohn/voxel-renderer, fetched 2026-10-27 (unofficial)
