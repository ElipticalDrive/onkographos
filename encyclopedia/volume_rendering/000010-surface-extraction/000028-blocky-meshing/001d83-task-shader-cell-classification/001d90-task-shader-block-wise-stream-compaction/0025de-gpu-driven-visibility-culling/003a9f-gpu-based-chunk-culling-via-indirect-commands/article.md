# GPU-Based Chunk Culling via Indirect Commands

Also called: Compute Shader Culling, Compute Shader Frustum Culling with Indirect Draw, Frustum culling in compute shader, GPU frustum culling, GPU-side Frustum Culling, Indirect Draw Culling, Indirect Rendering Culling

## Overview
A rendering optimization that uses a compute shader to filter visible chunks and generates indirect draw arguments on the GPU, reducing CPU-GPU synchronization overhead [S1, unofficial][S2, unofficial]. It differs from CPU-side culling by moving the visibility test and command buffer population entirely to the GPU, and from [GPU-driven Visibility Culling](3640-gpu-driven-visibility-culling.md) by specifically targeting chunk-based mesh data and using atomic counters to compact the output command list [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of chunk mesh data (bounding boxes, geometry references) and camera frustum parameters (position, plane normals/distances) [S2, unofficial].
*   **Output:** An indirect draw command buffer containing draw calls only for visible chunks [S1, unofficial][S2, unofficial].

**Data Structures:**

1.  **IndirectCommand** (CPU-side preparation, D3D12 style) [S1, unofficial]:
    *   `render_resources`: Struct containing `scene_constant_buffer_index` and `chunk_constant_buffer_index` [S1, unofficial].
    *   `index_buffer_view`: `D3D12_INDEX_BUFFER_VIEW` [S1, unofficial].
    *   `draw_arguments`: `D3D12_DRAW_INDEXED_ARGUMENTS` struct with fields: `IndexCountPerInstance` (uint), `InstanceCount` (uint), `StartIndexLocation` (uint), `BaseVertexLocation` (int), `StartInstanceLocation` (uint) [S1, unofficial].

2.  **MeshData** (GPU-side input, GLSL std430) [S2, unofficial]:
    *   `center`: `vec3` (mesh center position) [S2, unofficial].
    *   `data1`: `uint` (packed: bits 0-2 are `normalID`, bits 3-31 are `squaresCount`) [S2, unofficial].
    *   `size`: `vec3` (bounding box half-extents or size) [S2, unofficial].
    *   `data2`: `uint` (packed: `startSquare` offset) [S2, unofficial].

3.  **GPUCullRenderResources** (CPU-side constants, D3D12 root constants) [S1, unofficial]:
    *   `number_of_chunks`: `u32` [S1, unofficial].
    *   `indirect_command_srv_index`: `u32` [S1, unofficial].
    *   `output_command_uav_index`: `u32` [S1, unofficial].
    *   `scene_constant_buffer_index`: `u32` [S1, unofficial].

4.  **IndirectDrawArgs** (GPU-side output, GLSL std430) [S2, unofficial]:
    *   `count`: `uint` [S2, unofficial].
    *   `instanceCount`: `uint` [S2, unofficial].
    *   `first`: `uint` [S2, unofficial].
    *   `baseInstance`: `uint` [S2, unofficial].

5.  **Uniforms** (Camera data) [S2, unofficial]:
    *   `position`: `vec3` (camera position) [S2, unofficial].
    *   `farPlane`, `leftPlane`, `rightPlane`, `upPlane`, `downPlane`: `vec4` (xyz = plane normal, w = distance) [S2, unofficial].

6.  **Buffers** (GPU memory) [S2, unofficial]:
    *   `meshDataBuffer`: binding 0, std430, readonly restrict, holds `MeshData` array [S2, unofficial].
    *   `commandsBuffer`: binding 1, std430, restrict, holds `IndirectDrawArgs` array [S2, unofficial].
    *   `commandsCount`: binding 0, offset 0, uniform atomic_uint, tracks output count [S2, unofficial].

**Numbered Steps:**

1.  **CPU Preparation:**
    *   Iterate through loaded chunks and populate a vector of `IndirectCommand` structs [S1, unofficial].
    *   Set compute root constants (D3D12) with `GPUCullRenderResources` [S1, unofficial], or set camera frustum plane uniforms (OpenGL) [S2, unofficial].
    *   Transition indirect command buffer to `COPY_DEST` state and copy CPU data via `memcpy` [S1, unofficial].

2.  **GPU Culling Dispatch:**
    *   Reset the UAV counter buffer to zero using `CopyBufferRegion` [S1, unofficial].
    *   Transition the indirect command buffer state to `UNORDERED_ACCESS` [S1, unofficial].
    *   Dispatch the compute shader. Workgroup count is `ceil(meshData.size() / threadGroupSize)` [S2, unofficial].

3.  **Compute Shader Execution:**
    *   Read `MeshData` from the readonly buffer [S2, unofficial].
    *   Extract `normalID` and `squaresCount` from `data1` [S2, unofficial].
    *   Reconstruct normal vector: `normalID = data1 & 7u` (mask 3 bits) [S2, unofficial]. Axis index: `normalID >> 1`. Sign: `normalID & 1u`. Normal vector: `axis * (-2 * float(normalID & 1u) + 1)` [S2, unofficial].
    *   Test visibility against the camera frustum [S2, unofficial]:
        *   Check if the mesh is behind the camera relative to its normal: `dot(center - normal * size - position, normal) > 0`. If true, discard [S2, unofficial].
        *   Check if the bounding box is outside any frustum plane (far, left, right, up, down) using `outsidePlane` [S2, unofficial].
    *   If visible:
        *   Atomically increment the command counter [S2, unofficial].
        *   Write the `IndirectDrawArgs` (or equivalent draw arguments) to the output buffer at the returned index [S2, unofficial].

4.  **Execution:**
    *   Transition the indirect command buffer state to `INDIRECT_ARGUMENT` [S1, unofficial].
    *   Issue a memory barrier for indirect commands [S2, unofficial].
    *   Execute indirect draw using the counter offset to determine the number of commands [S1, unofficial].

**Formulas:**

*   `outsidePlane(center, size, plane)`: `normalSign = sign(plane.xyz)`, `closestPoint = center + size * normalSign`, `return dot(closestPoint, plane.xyz) + plane.w < 0` [S2, unofficial].
*   `cameraCulling(center, size, normal)`: Returns false if `dot(center - normal * size - position, normal) > 0`. Returns false if `outsidePlane` returns true for far, left, right, up, or down planes. Otherwise returns true [S2, unofficial].

**Parameters:**
*   `MAX_CHUNKS_TO_BE_DRAWN`: Maximum number of indirect draw calls per frame. Used as the second argument to `ExecuteIndirect` [S1, unofficial].
*   `mask3Bits`: Constant 7u (0b111) used to extract the 3-bit normal ID from `data1` [S2, unofficial].
*   `threadGroupSize`: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Resource State Transitions:** Must strictly follow D3D12 rules: `INDIRECT_ARGUMENT` -> `COPY_DEST` -> `UNORDERED_ACCESS` -> `INDIRECT_ARGUMENT`. Missing transitions cause validation errors or undefined behavior [S1, unofficial].
*   **Normal Reconstruction:** Assumes `normalID >> 1` maps to axis index (0=x, 1=y, 2=z) and `normalID & 1` maps to sign. The formula `-2 * float(normalID & 1u) + 1` yields +1 for positive, -1 for negative [S2, unofficial].
*   **Backface Culling:** The logic `dot(center - normal * size - position, normal) > 0` ignores meshes whose normal points away from the camera position relative to the mesh center [S2, unofficial].

**Pseudocode (Compute Shader Logic):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def outside_plane(center, size, plane):
    normal_sign = tuple(1.0 if x > 0 else -1.0 for x in plane[:3])
    closest_point = tuple(c + s * ns for c, s, ns in zip(center, size, normal_sign))
    return dot(closest_point, plane[:3]) + plane[3] < 0.0

def cull_meshes(mesh_id, mesh_data, commands, count_ref,
                position, far_plane, left_plane, right_plane,
                up_plane, down_plane):
    mesh = mesh_data[mesh_id]
    center = mesh['center']
    data1 = mesh['data1']
    size = mesh['size']
    data2 = mesh['data2']

    # Extract packed fields from data1
    normal_id = data1 & 7  # mask3Bits
    squares_count = data1 >> 3

    # Reconstruct normal vector
    axis_idx = normal_id >> 1
    sign = -2 * (normal_id & 1) + 1
    normal = [0.0, 0.0, 0.0]
    if axis_idx == 0: normal[0] = float(sign)
    elif axis_idx == 1: normal[1] = float(sign)
    else: normal[2] = float(sign)

    # Backface check: dot(center - normal * size - position, normal) > 0
    vec = tuple(c - n * s - p for c, n, s, p in zip(center, normal, size, position))
    if dot(vec, normal) > 0.0:
        return

    # Frustum culling
    planes = [far_plane, left_plane, right_plane, up_plane, down_plane]
    for plane in planes:
        if outside_plane(center, size, plane):
            return

    # Write command (simulates GPU atomic_uint counter)
    cmd_index = count_ref[0]
    commands[cmd_index] = {
        'count': squares_count,
        'instanceCount': 1,
        'first': data2,
        'baseInstance': 0
    }
    count_ref[0] += 1
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Reduces CPU-GPU synchronization overhead by eliminating CPU-side frustum culling and command buffer population [S1, unofficial][S2, unofficial].
*   **Strengths:** Efficient for large scenes with many chunks; minimal CPU intervention [S1, unofficial][S2, unofficial].
*   **Limitations:** Requires GPU support for indirect drawing and compute shaders; overhead of buffer management and state transitions [S1, unofficial].
*   **When to use:** Large voxel terrains or chunk-based scenes where culling is a bottleneck [S1, unofficial][S2, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Originating from implementations in voxel engines and terrain renderers, this technique leverages modern GPU capabilities (compute shaders, indirect drawing) to optimize rendering [S1, unofficial][S2, unofficial]. It is commonly used in real-time voxel rendering applications [S1, unofficial][S2, unofficial].

## Sources
[S1] rtarun9/voxel-engine, https://github.com/rtarun9/voxel-engine, fetched 2026-10-27 (unofficial)
[S2] Gamengineer314/GLVoxelTerrain, https://github.com/Gamengineer314/GLVoxelTerrain, fetched 2026-10-27 (unofficial)
