# Voxel Meshing via Compute Shader

Also called: indirect voxel meshing

## Overview
A technique that converts a 3D voxel grid into a triangle mesh using a compute shader [S1, unofficial]. It processes voxels column-by-column along the Y-axis to generate quads for exposed faces, using indirect draw commands to handle variable output counts without host-side buffer management [S1, unofficial]. It builds on [Voxel Meshing via Column Flushing](21370-voxel-meshing-via-column-flushing.md) by replacing host-side buffer management with GPU-side atomic counters and indirect draw calls [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid stored in a Structured Buffer (SSBO) `voxels`, where each element packs 4 voxel color indices (8 bits each) into a single 32-bit integer [S1, unofficial]. The grid dimensions are provided as `model_size` (x, y, z) [S1, unofficial].
*   **Output:** A vertex buffer `final_vertices` containing vertex positions and packed data (color index + normal index), and an `indirect_buffer` containing a `DrawArraysIndirectCommand` with the total vertex count [S1, unofficial].

**Data Structures:**
*   `VoxelData`: `uint four_voxels`. Packs 4 `uint8` color indices into one 32-bit integer [S1, unofficial].
*   `Vertex`: `vec3 position` (12 bytes) and `uint packed_data` (4 bytes), totaling 16 bytes per vertex [S1, unofficial].
*   `DrawArraysIndirectCommand`: `uint count`, `uint instanceCount`, `uint first`, `uint baseInstance` [S1, unofficial].
*   `InstanceData`: `vec3 instance_size` and `vec3 instance_position_offset`, each followed by a `uint` padding field [S1, unofficial].

**Algorithm Steps:**
1.  Dispatch the compute shader with `local_size_x = 16`, `local_size_y = 1`, `local_size_z = 16` [S1, unofficial].
2.  Calculate the global invocation ID `gl_GlobalInvocationID.xz` to determine the 2D column position `(col_x, col_z)` [S1, unofficial].
3.  Check bounds against `model_size` [S1, unofficial].
4.  Initialize `starting_pos` variables for 4 face directions (y0, y1, z0, z1) to `vec3(-1)` [S1, unofficial].
5.  Loop `i` from 0 to `model_size.y - 1` (vertical column traversal) [S1, unofficial].
6.  Compute `voxel_index` using row-major ordering: `col_x + i * model_size.x + col_z * model_size.x * model_size.y` [S1, unofficial].
7.  Extract `col_idx` from `voxels[voxel_index / 4]` by shifting right by `8 * (voxel_index % 4)` and masking with `255` [S1, unofficial].
8.  Transform `voxel_pos` to `voxel_pos_flipped` by swapping axes: `vec3(voxel_pos.y, voxel_pos.z, voxel_pos.x)` [S1, unofficial].
9.  Apply offset: `instance_data.instance_position_offset.yzx` minus half-size floor offsets [S1, unofficial].
10. Check neighbors for empty space (color index 0) [S1, unofficial]. For each of 4 directions (y0, y1, z0, z1), compute neighbor position, check bounds, and retrieve neighbor color index [S1, unofficial].
11. For each face direction, if current voxel is non-empty and neighbor is empty, start or continue a face segment [S1, unofficial]. If color changes or voxel becomes empty, flush the current face segment by calling the specific `create_face_*` function with `starting_pos` and `ending_pos` [S1, unofficial].
12. Flush remaining open faces at the end of the Y-loop (`i == model_size.y - 1`) if `starting_pos` is not `-1` [S1, unofficial].
13. `create_face_*` functions: Atomically add 6 to `indirect_command.count` to reserve space [S1, unofficial]. Construct 6 vertices (2 triangles) for the quad [S1, unofficial]. Set `packed_data` with `(col_idx & 255) | (normal_index << 8)` [S1, unofficial]. Write vertices to `final_vertices` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global state (simulated GPU buffers)
voxels = [...]
model_size = vec3(0, 0, 0)
instance_data = InstanceData()
final_vertices = [...]
final_packed = [...]
indirect_command = DrawArraysIndirectCommand()

def get_voxel(x, y, z):
    if x < 0 or x >= model_size.x or y < 0 or y >= model_size.y or z < 0 or z >= model_size.z:
        return 0
    idx = x + y * model_size.x + z * model_size.x * model_size.y
    packed = voxels[idx // 4].four_voxels
    return (packed >> (8 * (idx % 4))) & 255

def create_face(start, end, col_idx, normal_idx):
    # Reserve space atomically (GPU context)
    indirect_command.count += 6
    base_idx = indirect_command.count - 6
    face_idx = base_idx // 6
    base_vtx = face_idx * 4
    
    packed_val = (col_idx & 255) | (normal_idx << 8)
    final_packed[face_idx] = packed_val
    
    # Construct quad vertices (2 triangles)
    # Standard quad layout relative to start/end positions
    v0 = vec3(start.x, start.y, start.z)
    v1 = vec3(end.x, end.y, end.z)
    v2 = vec3(end.x, end.y + 1.0, end.z)
    v3 = vec3(start.x, start.y + 1.0, start.z)
    
    final_vertices[base_vtx + 0] = v0
    final_vertices[base_vtx + 1] = v1
    final_vertices[base_vtx + 2] = v2
    final_vertices[base_vtx + 3] = v3

def main():
    col_x = gl_GlobalInvocationID.x
    col_z = gl_GlobalInvocationID.z
    
    if col_x >= model_size.x or col_z >= model_size.z:
        return

    starting_pos_y0 = vec3(-1)
    starting_pos_y1 = vec3(-1)
    starting_pos_z0 = vec3(-1)
    starting_pos_z1 = vec3(-1)

    for i in range(model_size.y):
        voxel_index = col_x + i * model_size.x + col_z * model_size.x * model_size.y
        packed_voxel = voxels[voxel_index // 4].four_voxels
        col_idx = (packed_voxel >> (8 * (voxel_index % 4))) & 255
        
        voxel_pos = vec3(col_x, i, col_z)
        voxel_pos_flipped = vec3(voxel_pos.y, voxel_pos.z, voxel_pos.x)
        final_pos = voxel_pos_flipped + instance_data.instance_position_offset.yzx - floor(instance_data.instance_size.yzx / 2.0)
        
        # Direction Y0 (Down)
        neighbor_idx = get_voxel(col_x, i - 1, col_z)
        if col_idx != 0 and neighbor_idx == 0:
            if starting_pos_y0 == vec3(-1):
                starting_pos_y0 = final_pos
        else:
            if starting_pos_y0 != vec3(-1):
                create_face(starting_pos_y0, final_pos, col_idx, 4)
                starting_pos_y0 = vec3(-1)
                
        # Direction Y1 (Up)
        neighbor_idx = get_voxel(col_x, i + 1, col_z)
        if col_idx != 0 and neighbor_idx == 0:
            if starting_pos_y1 == vec3(-1):
                starting_pos_y1 = final_pos
        else:
            if starting_pos_y1 != vec3(-1):
                create_face(starting_pos_y1, final_pos, col_idx, 5)
                starting_pos_y1 = vec3(-1)
                
        # Direction Z0 (Neg Z)
        neighbor_idx = get_voxel(col_x, i, col_z - 1)
        if col_idx != 0 and neighbor_idx == 0:
            if starting_pos_z0 == vec3(-1):
                starting_pos_z0 = final_pos
        else:
            if starting_pos_z0 != vec3(-1):
                create_face(starting_pos_z0, final_pos, col_idx, 2)
                starting_pos_z0 = vec3(-1)
                
        # Direction Z1 (Pos Z)
        neighbor_idx = get_voxel(col_x, i, col_z + 1)
        if col_idx != 0 and neighbor_idx == 0:
            if starting_pos_z1 == vec3(-1):
                starting_pos_z1 = final_pos
        else:
            if starting_pos_z1 != vec3(-1):
                create_face(starting_pos_z1, final_pos, col_idx, 3)
                starting_pos_z1 = vec3(-1)
                
        # Flush remaining at end of column
        if i == model_size.y - 1:
            if starting_pos_y0 != vec3(-1):
                create_face(starting_pos_y0, final_pos, col_idx, 4)
            if starting_pos_y1 != vec3(-1):
                create_face(starting_pos_y1, final_pos, col_idx, 5)
            if starting_pos_z0 != vec3(-1):
                create_face(starting_pos_z0, final_pos, col_idx, 2)
            if starting_pos_z1 != vec3(-1):
                create_face(starting_pos_z1, final_pos, col_idx, 3)
```

**Parameters:**
*   Normal indices: y0=4, y1=5, z0=2, z1=3. These are stored in the upper 8 bits of `packed_data` [S1, unofficial].
*   Local workgroup size: `local_size_x = 16`, `local_size_y = 1`, `local_size_z = 16` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Coordinate System Mismatch:** The code flips axes (`x->y, y->z, z->x`) likely to match MagicaVoxel's internal coordinate system (Y-up) to OpenGL's (Y-up) or vice versa, requiring careful handling of `instance_position_offset` components [S1, unofficial].
*   **Precision:** Using `float16_t` for vertex positions may lead to precision issues for large scenes [G].
*   **Boundary Conditions:** Neighbors outside the grid bounds are treated as empty (color index 0) [G].

## Operating characteristics
*   **Time Complexity:** O(N) where N is the number of voxels, as each voxel is processed once per column [G].
*   **Memory Complexity:** O(N) for the output buffers (vertices, packed data) [G].
*   **Performance:** Depends on GPU compute shader capabilities and atomic operation efficiency. Indirect draw commands reduce host-GPU synchronization overhead [G].
*   **Strengths:** No host-side buffer management for variable output counts. Efficient parallel processing [G].
*   **Limitations:** Precision issues with `float16_t`. Coordinate system conversion complexity [G].

## Background
Not given in the sources.

## Sources
[S1] knosvoxel/voxel-meshing-v2, https://github.com/knosvoxel/voxel-meshing-v2, fetched 2026-10-26 (unofficial)
