# Voxel Point Rendering


## Overview
Voxel Point Rendering is an object-order technique that represents occupied voxels or voxel faces as point primitives submitted to the graphics pipeline [S1, S3, unofficial]. It reduces vertex count compared to cube-based geometry by submitting a single point per voxel or face [S3, unofficial].

## How it works
### Inputs and Outputs
*   **Input**: A voxel grid defined by dimensions $(W, H, D)$, bounds $P_{min}$, and a solid/occupied status for each voxel [S1, unofficial].
*   **Output**: Rasterized points on the screen, colored based on voxel properties such as solidity or face ID [S1, S3, unofficial].

### Data Structures
The implementation relies on specific buffer layouts to pass voxel data to the GPU [S1, S3, unofficial].
1.  **Voxel Buffer (Structured Buffer)**: Used in Unity-style implementations [S1, unofficial].
    *   Struct `Voxel`:
        *   `position`: `float3` (World space position of the voxel center) [S1, unofficial].
        *   `isSolid`: `float` (1.0 if solid, 0.0 otherwise) [S1, unofficial].
    *   Accessed via `instance_id` or `SV_InstanceID` [S1, unofficial].
2.  **Face Data Buffer (VBO)**: Used in C++/OpenGL implementations with face expansion [S3, unofficial].
    *   Stride: 7 floats per vertex [S3, unofficial].
    *   Attribute 0 (Position): 3 floats at offset 0 [S3, unofficial].
    *   Attribute 1 (Size): 2 floats at offset 12 [S3, unofficial].
    *   Attribute 2 (Face ID): 1 float at offset 20 [S3, unofficial].
    *   Attribute 3 (Block ID): 1 float at offset 24 [S3, unofficial].
    *   Total vertices $\_nbVertices = \_faces.size() / 7$ [S3, unofficial].

### Numbered Steps
1.  **Voxel Data Generation**: Iterate through the voxel grid indices $(i, j, k)$ [S1, unofficial]. Calculate the world position $P_{world}$ for each voxel [S1, unofficial]. Determine the `isSolid` status by performing AABB intersection checks against mesh triangles [S1, unofficial]. Store $(P_{world}, isSolid)$ in the Voxel Buffer [S1, unofficial].
2.  **Buffer Upload**: Bind the VBO or Structured Buffer [S1, S3, unofficial]. Upload the voxel data to GPU memory with `GL_STATIC_DRAW` or equivalent [S1, S3, unofficial]. If using face expansion, calculate `_nbVertices` and upload the 7-float stride data [S3, unofficial].
3.  **Shader Execution (Vertex Shader)**: Retrieve `position` and `isSolid` from `_Voxels[instance_id]` [S1, unofficial]. Transform `position` to clip space using `UnityWorldToClipPos` [S1, unofficial]. Interpolate color: $o.color = lerp(_Color, _CollisionColor, isSolid)$ [S1, unofficial]. For face expansion variants, apply view, model, and projection matrices, where the model matrix is translated by `_chunkPos - chunkOffset` [S3, unofficial].
4.  **Shader Execution (Fragment Shader)**: Return the interpolated color $o.color$ [S1, unofficial]. If face expansion is handled in the geometry shader, the fragment shader receives the expanded quad coordinates [S3, unofficial].
5.  **Rendering**: Draw the points using `glDrawArrays(GL_POINTS, ...)` or `DrawProcedural` [S1, S3, unofficial]. If `mDrawingPointGrid` is true, enable `GL_POINT_SMOOTH` and `GL_VERTEX_PROGRAM_POINT_SIZE` [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fill_voxel_grid(id_x, id_y, id_z, grid_width, grid_height, grid_depth, cell_half_size, bounds_min, mesh_triangles):
    """Compute shader logic from [S1, unofficial]."""
    if id_x >= grid_width or id_y >= grid_height or id_z >= grid_depth:
        return
    cell_size = cell_half_size * 2.0
    position = (bounds_min.x + id_x * cell_size, bounds_min.y + id_y * cell_size, bounds_min.z + id_z * cell_size)
    aabb_center = position
    aabb_extents = (cell_half_size, cell_half_size, cell_half_size)
    is_solid = 0.0
    for tri in mesh_triangles:
        if intersects_triangle_aabb(tri, aabb_center, aabb_extents):
            is_solid = 1.0
            break
    voxel_index = id_x + grid_width * (id_y + grid_height * id_z)
    voxels[voxel_index].position = position
    voxels[voxel_index].isSolid = is_solid

def draw_face_points(faces, chunk_pos, chunk_offset, view, model, point_light):
    """Draw logic from [S3, unofficial]."""
    nb_vertices = len(faces) / 7
    if nb_vertices > 0:
        bind_vao_vbo()
        upload_to_vbo(faces, GL_STATIC_DRAW)
        set_uniforms(view_pos, view, model + (chunk_pos - chunk_offset), point_light)
        set_vertex_attributes(stride=7, offsets=[0, 12, 20, 24])
        draw_arrays(GL_POINTS, count=nb_vertices)
```

### Parameters
*   `_Color`: Color for non-solid voxels [S1, unofficial].
*   `_CollisionColor`: Color for solid voxels [S1, unofficial].
*   `_CellHalfSize`: Half the dimension of a voxel cell, used to calculate center positions [S1, unofficial].
*   `_GridWidth`, `_GridHeight`, `_GridDepth`: Dimensions of the voxel grid [S1, unofficial].
*   `viewPos`, `view`, `model`: Camera and object transformation matrices [S3, unofficial].
*   `nightProgress`, `pointLight.position`, `pointLight.enabled`: Lighting parameters [S3, unofficial].
*   `_nbVertices`: Number of faces to render, calculated as `_faces.size() / 7` [S3, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Checks**: Ensure grid indices do not exceed `_GridWidth`, `_GridHeight`, or `_GridDepth` to prevent out-of-bounds memory access [S1, unofficial].
*   **Precision**: Floating-point precision in world space transformation can cause z-fighting if the camera is too close or the grid is too large [S1, unofficial].
*   **Point Size**: Ensure `gl_PointSize` is set correctly to make voxels visible [S2, unofficial].
*   **Face Expansion Overhead**: Rendering faces as points and expanding them in the geometry shader can be costly if the number of faces is high [S3, unofficial].

## Subtopics

### Voxel Module Initialization and Rendering
A variant that handles both point grids and surface grids [S2, unofficial]. In `init()`, it checks if the grid is a `PointDataGrid` [S2, unofficial]. If true, it sets `mDrawingPointGrid = true` and runs `PointDataOp` [S2, unofficial]. Otherwise, it runs `ActiveScalarValuesOp` or `ActiveVectorValuesOp` [S2, unofficial]. In `render()`, if `mDrawingPointGrid` is true, it enables `GL_POINT_SMOOTH` and `GL_VERTEX_PROGRAM_POINT_SIZE`, renders the interior buffer, and disables point smooth states [S2, unofficial]. If false, it renders interior, vector, and surface buffers using flat and surface shaders respectively [S2, unofficial].

### Point-based Voxel Rendering with Face Expansion
A variant that uploads generated face data to a GPU buffer and renders voxel faces as points, relying on a geometry or vertex shader to expand them into quads [S3, unofficial]. It calculates `_nbVertices = _faces.size() / 7` and uploads 7-float stride data (position, size, face ID, block ID) to a VBO [S3, unofficial]. It sets shader uniforms for view, model, and lighting, and draws points with the calculated vertex count [S3, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Voxel Point Rendering is a technique used in real-time graphics for visualizing voxel-based data [S1, S2, S3, unofficial]. It is employed in implementations such as Unity compute shader pipelines, OpenVDB grid data mapping, and C++/OpenGL chunk rendering systems [S1, S2, S3, unofficial]. The method leverages the GPU's ability to process large numbers of points efficiently through structured buffers and vertex buffer objects [S1, S3, unofficial].

## Sources
[S1] bzgeb/UnityGPUMeshVoxelizerPart5, https://github.com/bzgeb/UnityGPUMeshVoxelizerPart5, fetched 2026-10-26 (unofficial)
[S2] AcademySoftwareFoundation/openvdb, https://github.com/AcademySoftwareFoundation/openvdb, fetched 2026-10-27 (unofficial)
[S3] zer0nim/ft_vox, https://github.com/zer0nim/ft_vox, fetched 2026-10-27 (unofficial)
