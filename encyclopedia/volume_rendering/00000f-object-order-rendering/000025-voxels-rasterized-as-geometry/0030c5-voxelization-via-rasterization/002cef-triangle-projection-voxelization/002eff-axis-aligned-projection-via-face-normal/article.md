# Axis-Aligned Projection via Face Normal

Also called: Axis-aligned Voxelization, Dominant Axis Projection, Face Normal Axis Selection, Optimal Axis Projection, Voxelization via Geometry Shader

## Overview
This method voxelizes 3D triangle meshes by projecting each triangle onto a 2D plane aligned with the world axis most perpendicular to the triangle's face normal, thereby minimizing projection distortion and overlap [S2, unofficial]. It differs from standard axis-aligned voxelization by dynamically selecting the optimal projection axis per triangle rather than using a fixed global axis, and it approximates conservative rasterization to ensure complete coverage of the triangle's footprint in the voxel grid [S1, S2, unofficial].

## How it works
**Inputs:**
- Input triangle vertices in world space, each containing position (`vec3 pos`), normal (`vec3 normal`), and UV coordinates (`vec2 uv`) [S2, unofficial].
- Uniform parameters:
  - `voxelTexSize`: Resolution of the target 3D voxel texture [S1, unofficial].
  - `voxelGridSize`: World-space dimensions of the entire voxel volume [S1, unofficial].
  - `voxelGridTransformI`: Inverse of the voxel grid transform matrix [S1, unofficial].
  - `viewProjs`: Array of three pre-computed view/projection matrices, one for each axis-aligned projection plane [S1, unofficial].
  - `UNITY_NEAR_CLIP_VALUE`: Platform-specific constant indicating clip space Z range. If $\ge 0$, the platform uses 0-1 Z range (e.g., DirectX); if $< 0$, it uses -1-1 range (e.g., OpenGL/Vulkan) [S2, unofficial].

**Outputs:**
- Geometry stream containing transformed clip-space positions, world-space positions, and texture UVs for rasterization into the voxel texture [S2, unofficial].
- Fragment shader inputs: `posTexSpace` (`vec3`), `normal` (`vec3`), `uv` (`vec2`) [S2, unofficial].

**Data Structures:**
- Input Vertex Struct:
  ```cpp
  struct InputVertex {
      vec3 pos;
      vec3 normal;
      vec2 uv;
  };
  ```
- Output Geometry Struct:
  ```cpp
  struct OutputGeometry {
      vec4 positionCS; // Clip space position
      vec3 positionWS; // World space position
      vec2 uv;         // Texture UV
  };
  ```

**Steps:**
1. **Compute Voxel Size:** Calculate the physical size of a single voxel by dividing the world-space volume dimensions by the texture resolution [S1, unofficial]:
   $$ \text{voxelSize} = \frac{\text{voxelGridSize}}{\text{voxelTexSize}} $$

2. **Calculate Face Normal:** Compute the face normal by averaging the normals of the three input vertices and normalizing the result [S1, S2, unofficial]:
   $$ \text{faceNrm} = \text{normalize}(\text{input}[0].\text{normal} + \text{input}[1].\text{normal} + \text{input}[2].\text{normal}) $$

3. **Select Projection Axis:** Iterate over the three world axes (X: `(1,0,0)`, Y: `(0,1,0)`, Z: `(0,0,1)`) and calculate the absolute dot product between the triangle's normal and each axis [S1, unofficial]. Select the axis index `projAxis` that yields the maximum dot product, which corresponds to the axis most perpendicular to the face (and thus the axis with the largest projected area) [S1, S2, unofficial]:
   $$ d_X = |\text{dot}(\text{faceNrm}, (1,0,0))| $$
   $$ d_Y = |\text{dot}(\text{faceNrm}, (0,1,0))| $$
   $$ d_Z = |\text{dot}(\text{faceNrm}, (0,0,1))| $$
   $$ \text{projAxis} = \text{argmax}(d_X, d_Y, d_Z) $$
   Index 0 corresponds to the X-axis dominant (projection onto ZY plane), 1 to Y-axis dominant (projection onto XZ plane), and 2 to Z-axis dominant (projection onto XY plane) [S2, unofficial].

4. **Transform Vertices to Voxel Space:** For each of the 3 vertices, transform the world position to voxel grid space using the inverse grid transform [S1, unofficial]:
   $$ \text{projPos}_i = \text{voxelGridTransformI} \times \text{vec4}(\text{In}[i].\text{pos}, 1.0) $$

5. **Project to 2D Plane:** Project the voxel-space vertex onto the 2D plane of the selected axis using the corresponding pre-computed view/projection matrix [S1, unofficial]:
   $$ \text{projPos}_i = \text{viewProjs}[\text{projAxis}] \times \text{projPos}_i $$

6. **Calculate Centroid:** Calculate the centroid of the triangle in the selected projection plane [S1, unofficial]:
   $$ \text{middle} = (\text{viewProjs}[\text{projAxis}] \times \text{vec4}(\frac{\text{In}[0].\text{pos} + \text{In}[1].\text{pos} + \text{In}[2].\text{pos}}{3.0}, 1.0)).\text{xyz} $$

7. **Apply Conservative Rasterization Offset:** Push each vertex outward from the triangle centroid by half a voxel width to approximate conservative rasterization and ensure complete coverage [S1, unofficial]:
   $$ \text{projPos}_i = \text{projPos}_i + \text{normalize}(\text{projPos}_i - \text{middle}) \times \frac{\text{voxelSize}.x}{2.0} $$

8. **Handle Clip Space Z Range:** Adjust the Z coordinate from 0-1 to -1-1 range if the platform uses 0-1 clip space (checked via `UNITY_NEAR_CLIP_VALUE >= 0`) [S2, unofficial]:
   ```cpp
   if (UNITY_NEAR_CLIP_VALUE >= 0) {
       projPos.z = projPos.z * 2.0 - 1.0;
   }
   ```

9. **Map to Clip Space:** Map the 2D projection coordinates to clip space for standard rasterization [S1, unofficial]:
   $$ \text{gl\_Position} = \text{vec4}((\text{projPos}.xy - 0.5) \times 2.0, 0.5, 1.0) $$

10. **Permute Coordinates:** Permute the XYZ coordinates of the clip space position to align the selected projection axis with the depth (Z) axis for rasterization into the correct slice of the 3D texture [S2, unofficial]:
    - If `projAxis == 0` (X-axis dominant, ZY plane): Swap to ZY (`positionCS.xyz = positionCS.zyx`) [S2, unofficial].
    - If `projAxis == 1` (Y-axis dominant, XZ plane): Swap to XZ (`positionCS.xyz = positionCS.xzy`) [S2, unofficial].
    - If `projAxis == 2` (Z-axis dominant, XY plane): No swap [S2, unofficial].

11. **Restore Clip Space Z Range:** Restore the Z coordinate to 0-1 range if the platform uses 0-1 clip space [S2, unofficial]:
    ```cpp
    if (UNITY_NEAR_CLIP_VALUE >= 0) {
        positionCS.z = positionCS.z * 0.5 + 0.5;
    }
    ```

12. **De-normalize Position:** Multiply by w to restore the position from NDC to clip space [S2, unofficial]:
    $$ \text{positionCS}.xyz = \text{positionCS}.xyz \times \text{positionCS}.w $$

13. **Output Geometry:** Output the transformed clip space position, the original world space position, and the texture UV to the geometry stream [S2, unofficial]:
    ```cpp
    o.positionCS = positionCS;
    o.positionWS = input[i].vertex.xyz;
    o.uv = input[i].uv; // Standard UV pass [G]
    outStream.Append(o);
    ```

14. **Restart Strip:** Restart the triangle strip after processing all vertices [S2, unofficial]:
    ```cpp
    outStream.RestartStrip();
    ```

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OutputGeometry:
    positionCS: vec4
    positionWS: vec3
    uv: vec2

def process_triangle(input_vertices: list[InputVertex], 
                     voxel_grid_size: vec3, 
                     voxel_tex_size: vec3, 
                     voxel_grid_transform_i: mat4, 
                     view_projs: list[mat4], 
                     unity_near_clip_value: float) -> list[OutputGeometry]:
    
    # 1. Compute Voxel Size
    voxel_size = voxel_grid_size / voxel_tex_size
    
    # 2. Calculate Face Normal
    face_nrm = normalize(input_vertices[0].normal + input_vertices[1].normal + input_vertices[2].normal)
    
    # 3. Select Projection Axis
    dot_x = abs(dot(face_nrm, vec3(1.0, 0.0, 0.0)))
    dot_y = abs(dot(face_nrm, vec3(0.0, 1.0, 0.0)))
    dot_z = abs(dot(face_nrm, vec3(0.0, 0.0, 1.0)))
    
    if dot_x >= dot_y and dot_x >= dot_z:
        proj_axis = 0
    elif dot_y >= dot_x and dot_y >= dot_z:
        proj_axis = 1
    else:
        proj_axis = 2
        
    # 4. Transform Vertices to Voxel Space
    proj_pos = []
    for i in range(3):
        pos_voxel = voxel_grid_transform_i * vec4(input_vertices[i].pos, 1.0)
        proj_pos.append(pos_voxel)
        
    # 5. Project to 2D Plane
    for i in range(3):
        proj_pos[i] = view_projs[proj_axis] * proj_pos[i]
        
    # 6. Calculate Centroid
    centroid_world = (input_vertices[0].pos + input_vertices[1].pos + input_vertices[2].pos) / 3.0
    middle = (view_projs[proj_axis] * vec4(centroid_world, 1.0)).xyz
    
    # 7. Apply Conservative Rasterization Offset
    for i in range(3):
        direction = normalize(proj_pos[i].xyz - middle)
        proj_pos[i].xyz += direction * (voxel_size.x / 2.0)
        
    # 8. Handle Clip Space Z Range
    for i in range(3):
        if unity_near_clip_value >= 0:
            proj_pos[i].z = proj_pos[i].z * 2.0 - 1.0
            
    # 9. Map to Clip Space
    output_geometries = []
    for i in range(3):
        # Map XY from [0,1] to [-1,1], Z to 0.5, W to 1.0
        gl_position = vec4((proj_pos[i].xy - 0.5) * 2.0, 0.5, 1.0)
        
        # 10. Permute Coordinates
        if proj_axis == 0: # X-axis dominant, ZY plane
            gl_position.xyz = gl_position.zyx
        elif proj_axis == 1: # Y-axis dominant, XZ plane
            gl_position.xyz = gl_position.xzy
        # else: proj_axis == 2, no swap
            
        # 11. Restore Clip Space Z Range
        if unity_near_clip_value >= 0:
            gl_position.z = gl_position.z * 0.5 + 0.5
            
        # 12. De-normalize Position
        gl_position.xyz *= gl_position.w
        
        # 13. Output Geometry
        output_geom = OutputGeometry()
        output_geom.positionCS = gl_position
        output_geom.positionWS = input_vertices[i].pos
        output_geom.uv = input_vertices[i].uv # Standard UV pass [G]
        output_geometries.append(output_geom)
        
    # 14. Restart Strip
    # Primitive restart handled by rasterizer [G]
    return output_geometries
```

**Edge Cases and Pitfalls:**
- The conservative rasterization offset (Step 7) is commented out in the source code. If uncommented, it may cause over-voxelization on thin geometry or require careful tuning of the half-voxel offset to avoid gaps [S1, unofficial].
- The visual output of the geometry shader is incorrect if rendered directly because the coordinate permutation is intended for rasterization into a specific texture layout, not for standard screen projection. The technique relies on the pixel shader running, not on the visual correctness of the geometry shader output [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of triangles, as each triangle is processed independently in the geometry shader [G].
- **Memory Complexity:** $O(V)$ where $V$ is the number of voxels in the grid, for storing the voxel texture [G].
- **Performance:** Performance depends on the efficiency of the geometry shader and the rasterization backend. The use of pre-computed view/projection matrices avoids per-triangle matrix calculations [S2, unofficial].
- **Strengths:** Minimizes projection distortion by selecting the optimal axis per triangle. Approximates conservative rasterization to ensure complete coverage [S2, unofficial].
- **Limitations:** May cause over-voxelization if conservative rasterization offset is used. Coordinate permutation makes direct visualization difficult [S2, unofficial].
- **When to use:** When high-quality voxelization of complex meshes is required, and projection distortion is a concern [S2, unofficial].
- **When not to use:** Not given in the sources.

## Background
This method is implemented in the Voxel-Cone-Tracing project [S1, unofficial] and described in a Unity-focused blog post [S2, unofficial]. It leverages geometry shaders to perform voxelization on the GPU, a technique popularized for real-time global illumination applications [S2, unofficial]. The approach of selecting the dominant axis based on face normal is a common heuristic in voxelization to minimize aliasing and coverage errors [G].

## Sources
[S1] league1991/Voxel-Cone-Tracing, https://github.com/league1991/Voxel-Cone-Tracing, fetched 2026-10-26 (unofficial)
[S2] 【Unity】GPUで3Dモデルをリアルタイムにボクセル化する, https://qiita.com/seyakara/items/b635939f6c6106a15d40, fetched 2026-10-29 (unofficial)
