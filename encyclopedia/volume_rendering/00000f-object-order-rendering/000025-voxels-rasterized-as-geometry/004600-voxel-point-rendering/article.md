# Voxel Point Rendering
## Overview
Voxel Point Rendering is an object-order technique that represents occupied voxels or voxel faces as point primitives submitted to the graphics pipeline [S1, unofficial][S3, unofficial]. It reduces vertex count compared to cube-based geometry by submitting a single point per voxel or face [S3, unofficial].

## How it works
### Inputs and Outputs
*   **Input**: A voxel grid defined by dimensions $(W, H, D)$, bounds $P_{min}$, and a solid/occupied status for each voxel [S1, unofficial].
*   **Output**: Rasterized points on the screen, colored based on voxel properties such as solidity or face ID [S1, unofficial][S3, unofficial].

### Data Structures
The implementation relies on specific buffer layouts to pass voxel data to the GPU [S1, unofficial][S3, unofficial].
1.  **Voxel Buffer (Structured Buffer)**: Used in Unity-style implementations [S1, unofficial].
    *   Struct `Voxel`:
        *   `position`: `float3` (Local grid position of the voxel center) [S1, unofficial].
        *   `isSolid`: `float` (1.0 if solid, 0.0 otherwise) [S1, unofficial].
    *   Accessed via `SV_InstanceID` [S1, unofficial].
2.  **Face Data Buffer (VBO)**: Used in C++/OpenGL implementations with face expansion [S3, unofficial].
    *   Stride: 7 floats per vertex [S3, unofficial].
    *   Attribute 0 (Position): 3 floats at offset 0 [S3, unofficial].
    *   Attribute 1 (Size): 2 floats at offset 12 [S3, unofficial].
    *   Attribute 2 (Face ID): 1 float at offset 20 [S3, unofficial].
    *   Attribute 3 (Block ID): 1 float at offset 24 [S3, unofficial].
    *   Total vertices $\_nbVertices = \_faces.size() / 7$ [S3, unofficial].

### Numbered Steps
1.  **Voxel Data Generation (Compute Shader)**: Iterate through the voxel grid indices $(i, j, k)$ [S1, unofficial]. Calculate the cell size $c = 2 \times \text{CellHalfSize}$ [S1, unofficial]. Compute the local position $P_{local} = P_{min} + (i \cdot c, j \cdot c, k \cdot c)$ [S1, unofficial]. Build an AABB at $P_{local}$ with extents $\text{CellHalfSize}$ [S1, unofficial]. Test intersection against mesh triangles [S1, unofficial]. Set `isSolid = 1.0` if intersecting, else `0.0` [S1, unofficial]. Store $(P_{local}, \text{isSolid})$ in `_Voxels[i + W \cdot (j + H \cdot k)]$ [S1, unofficial].
2.  **Buffer Upload**: Bind the VAO/VBO and upload the face data to GPU memory with `GL_STATIC_DRAW` if using face expansion [S3, unofficial].
3.  **Shader Execution (Vertex Shader)**: Retrieve `position` and `isSolid` from `_Voxels[SV_InstanceID]` [S1, unofficial]. Transform `position` to clip space [S1, unofficial]. Interpolate color: $C = \text{lerp}(\_Color, \_CollisionColor, \text{isSolid})$ [S1, unofficial]. For face expansion variants, apply view, model, and projection matrices, where the model matrix is translated by $\_chunkPos - \text{chunkOffset}$ [S3, unofficial].
4.  **Shader Execution (Fragment Shader)**: Return the interpolated color $C$ [S1, unofficial]. If face expansion is handled in the geometry shader, the fragment shader receives the expanded quad coordinates [S3, unofficial].
5.  **Rendering**: Issue a point draw call for the uploaded data [S3, unofficial]. If `mDrawingPointGrid` is true, enable `GL_POINT_SMOOTH` and `GL_VERTEX_PROGRAM_POINT_SIZE` before drawing [S2, unofficial].

### Formulas
*   Local Position: $P_{local} = P_{min} + (i \cdot 2 \cdot \text{CellHalfSize}, j \cdot 2 \cdot \text{CellHalfSize}, k \cdot 2 \cdot \text{CellHalfSize})$ [S1, unofficial].
*   Color Interpolation: $C = \text{lerp}(\_Color, \_CollisionColor, \text{isSolid})$ [S1, unofficial].
*   Vertex Count: $\_nbVertices = \_faces.size() / 7$ [S3, unofficial].

### Parameters
*   `_Color`: Color for non-solid voxels [S1, unofficial].
*   `_CollisionColor`: Color for solid voxels [S1, unofficial].
*   `_CellHalfSize`: Half the dimension of a voxel cell, used to calculate center positions [S1, unofficial].
*   `_GridWidth`, `_GridHeight`, `_GridDepth`: Dimensions of the voxel grid [S1, unofficial].
*   `viewPos`, `view`, `model`: Camera and object transformation matrices [S3, unofficial].
*   `nightProgress`, `pointLight.position`, `pointLight.enabled`: Lighting parameters [S3, unofficial].
*   `_nbVertices`: Number of faces to render, calculated as `_faces.size() / 7$ [S3, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Checks**: Ensure grid indices do not exceed `_GridWidth`, `_GridHeight`, or `_GridDepth` to prevent out-of-bounds memory access [S1, unofficial].
*   **Point Size**: Ensure `gl_PointSize` is set correctly to make voxels visible [S2, unofficial].
*   **Face Expansion Overhead**: Rendering faces as points and expanding them in the geometry shader can be costly if the number of faces is high [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fill_voxel_grid(id_x, id_y, id_z, grid_width, grid_height, grid_depth, cell_half_size, bounds_min, mesh_triangles):
    if id_x >= grid_width or id_y >= grid_height or id_z >= grid_depth:
        return
    cell_size = cell_half_size * 2.0
    position = (bounds_min[0] + id_x * cell_size, bounds_min[1] + id_y * cell_size, bounds_min[2] + id_z * cell_size)
    aabb_center = position
    aabb_extents = (cell_half_size, cell_half_size, cell_half_size)
    is_solid = 0.0
    for tri in mesh_triangles:
        if standard_aabb_triangle_intersection(aabb_center, aabb_extents, tri):
            is_solid = 1.0
            break
    voxel_index = id_x + grid_width * (id_y + grid_height * id_z)
    voxels[voxel_index].position = position
    voxels[voxel_index].isSolid = is_solid

def draw_face_points(faces, chunk_pos, chunk_offset, view, model, point_light):
    nb_vertices = len(faces) // 7
    if nb_vertices > 0:
        bind_vertex_array_object()
        bind_vertex_buffer_object()
        upload_data_to_buffer(faces, usage=STATIC_DRAW)
        set_shader_uniforms(view_position, view_matrix, model_matrix + (chunk_pos - chunk_offset), point_light)
        configure_vertex_attributes(stride=7, offsets=[0, 12, 20, 24])
        draw_primitives(mode=POINTS, count=nb_vertices)
```

## Subtopics

### Voxel Module Initialization and Rendering
In `init()`, check if the grid is a `PointDataGrid` [S2, unofficial]. If true, set `mDrawingPointGrid = true` and run `PointDataOp` [S2, unofficial]. Otherwise, run `ActiveScalarValuesOp` or `ActiveVectorValuesOp` [S2, unofficial]. In `render()`, if `mDrawingPointGrid` is true, enable `GL_POINT_SMOOTH` and `GL_VERTEX_PROGRAM_POINT_SIZE`, start the flat shader, render the interior buffer, stop the shader, and disable the point smooth states [S2, unofficial]. If false, start the flat shader, render the interior and vector buffers, stop, then start the surface shader, render the surface buffer, and stop [S2, unofficial].

### Point-based Voxel Rendering with Face Expansion
Uploads generated face data to a GPU buffer and renders voxel faces as points, relying on a geometry or vertex shader to expand them into quads [S3, unofficial]. Calculates `_nbVertices = _faces.size() / 7$ [S3, unofficial]. If `_meshUpdated`, binds VAO/VBO, uploads `_faces` with `GL_STATIC_DRAW`, sets uniforms for `viewPos`, `view`, `model` (translated by `_chunkPos - chunkOffset`), `nightProgress`, `pointLight.position`, and `pointLight.enabled` [S3, unofficial]. Configures vertex attributes with a 7-float stride: position (3 floats @ 0), size (2 floats @ 12), face ID (1 float @ 20), block ID (1 float @ 24) [S3, unofficial]. Draws points [S3, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Voxel Point Rendering is an object-order technique that represents occupied voxels or voxel faces as point primitives submitted to the graphics pipeline [S1, unofficial][S3, unofficial]. It reduces vertex count compared to cube-based geometry by submitting a single point per voxel or face [S3, unofficial]. The method is employed in Unity compute shader pipelines, OpenVDB grid data mapping, and C++/OpenGL chunk rendering systems [S1, unofficial][S2, unofficial][S3, unofficial]. It leverages the GPU's ability to process large numbers of points efficiently through structured buffers and vertex buffer objects [S1, unofficial][S3, unofficial].

## Sources
[S1] bzgeb/UnityGPUMeshVoxelizerPart5, https://github.com/bzgeb/UnityGPUMeshVoxelizerPart5, fetched 2026-10-26 (unofficial)
[S2] AcademySoftwareFoundation/openvdb, https://github.com/AcademySoftwareFoundation/openvdb, fetched 2026-10-27 (unofficial)
[S3] zer0nim/ft_vox, https://github.com/zer0nim/ft_vox, fetched 2026-10-27 (unofficial)
