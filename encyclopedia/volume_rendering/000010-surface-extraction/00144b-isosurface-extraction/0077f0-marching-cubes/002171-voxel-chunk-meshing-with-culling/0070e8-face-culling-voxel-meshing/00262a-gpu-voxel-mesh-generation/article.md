# GPU Voxel Mesh Generation

Also called: GPU voxel meshing, Surface Extraction from Voxels, Voxel Mesh Generation (Marching Cubes-like Surface Extraction), Voxel Meshing (Marching Cubes-like Surface Extraction), Voxel chunk mesh generation

## Overview
A GPU-based surface extraction technique that generates triangle meshes from voxel data by processing 2D slices along X, Y, and Z axes using compute shaders, outputting vertices, indices, and packed face data [S1, unofficial]. It converts a 3D voxel grid into a triangle mesh by identifying exposed faces of active voxels and generating geometry for each face entirely on the GPU, avoiding CPU readback [S2, unofficial]. Unlike [Face Culling Voxel Meshing](2268-face-culling-voxel-meshing.md) which produces a single quad per visible face, this method generates a full triangle mesh suitable for standard rendering pipelines while maintaining high performance through indirect procedural drawing [S2, unofficial].

## How it works
The method operates in three distinct compute shader passes: Voxel Generation, Feedback (Counting), and Voxelization (Geometry Generation) [S2, unofficial]. It processes voxel chunks of fixed size, typically $80^3$ voxels, divided into workgroups of $8^3$ threads [S2, unofficial].

### Inputs and Outputs
**Inputs:**
- `modelSize`: `vec3` defining the dimensions of the voxel model in voxels [S1, unofficial].
- `worldOffset`: `vec3` defining the world-space translation offset for the mesh [S1, unofficial].
- `modelSSBO`: Buffer index 0, containing the source voxel data (0 for inactive, >0 for active) [S1, unofficial].

**Outputs:**
- `vertexSSBO`: Buffer index 1, temporary buffer for output vertices [S1, unofficial].
- `packedSSBO`: Buffer index 3, temporary buffer for output packed face data [S1, unofficial].
- `ibo`: Buffer index 2, temporary buffer for output indices [S1, unofficial].
- `indirectCommand`: Buffer index 4, stores `DrawElementsIndirectCommand` for GPU readback [S1, unofficial].

### Data Structures

**Vertex Structure:**
Contains `position` (`vec3`) and `packed_data` (`uint`) [S1, unofficial].
- Bits 0-7: Column index (`col_idx`) [S1, unofficial].
- Bits 8+: Normal index (0-5) [S1, unofficial].

**ChunkFeedback Struct:**
Used to store metadata per chunk [S2, unofficial].
- `vertexOffset`: `uint`
- `vertexCount`: `uint`
- `indexOffset`: `uint`
- `indexCount`: `uint`
Stored in a buffer indexed by chunk ID calculated as `groupID.x + 10 * (groupID.y + 10 * groupID.z)` [S2, unofficial].

**GeometryData Struct:**
- `vertexCount`: `uint`
- `indexCount`: `uint`
Stored at index 0 of the feedback buffer [S2, unofficial].

**Buffers (for a chunk of size $N=80$):**
- `_voxelBuffer`: `ComputeBuffer` of size $N^3$ (512,000) elements, type `int` [S2, unofficial].
- `_chunkFeedbackBuffer`: `ComputeBuffer` of size 1, type `ChunkFeedback` [S2, unofficial].
- `_subChunkFeedbackBuffer`: `ComputeBuffer` of size $(N/8)^3$ (1,000) elements, type `SubChunkFeedback` [S2, unofficial].
- `_vertexBuffer`: `ComputeBuffer` of size $VoxelCount \times 4 \times 6$ (1,920,000) elements, type `Vertex` [S2, unofficial].
- `_indexBuffer`: `ComputeBuffer` of size $VoxelCount \times 6 \times 6$ (2,880,000) elements, type `int` [S2, unofficial].
- `_indirectBuffer`: `ComputeBuffer` of size 1, type `uint[5]`, `ComputeBufferType.IndirectArguments` [S2, unofficial].

### Parameters
- `CHUNK_SIZE`: The dimension of the voxel chunk processed by each compute shader dispatch. Value is 80 [S2, unofficial].
- `WorkGroupSize`: The compute shader workgroup size, set to 8 [S2, unofficial].
- `SubChunkSize`: The dispatch size for compute shaders, calculated as `ChunkSize / WorkGroupSize` (10) [S2, unofficial].
- Thread block size: $8 \times 8 \times 8$ threads per group [S2, unofficial].

### Steps

1.  **Voxel Generation:** Generate voxel data (0/1) using a 3D noise function in a compute shader [S2, unofficial].
2.  **Feedback Pass (Counting):**
    -   Initialize shared memory counters for vertex and index counts to zero at the start of each thread group execution [S2, unofficial].
    -   Synchronize all threads in the group to ensure shared memory initialization is visible to all threads [S2, unofficial].
    -   For each thread, calculate the global voxel index from the dispatch ID and check if the voxel at that position is active (value > 0) [S2, unofficial].
    -   For each active voxel, check its 6 neighbors (+X, -X, +Y, -Y, +Z, -Z). If a neighbor is inactive or out of bounds, increment local vertex count by 4 and index count by 6 [S2, unofficial].
    -   Atomically add the local vertex and index counts to the group-shared counters [S2, unofficial].
    -   Synchronize again to ensure all threads have finished updating shared counters [S2, unofficial].
    -   The first thread in the group atomically adds the group's total vertex and index counts to the global feedback buffer offsets and stores chunk-specific metadata [S2, unofficial].
3.  **Voxelizer Pass (Geometry Generation):**
    -   In the voxelizer pass, each thread loads chunk feedback data (offsets and counts) into shared memory for its assigned chunk [S2, unofficial].
    -   For each active voxel, if a face is exposed, atomically allocate space in the global vertex and index buffers using the shared offsets [S2, unofficial].
    -   Write vertex data (position, texcoord, normal) to the allocated vertex buffer slots. Positions are offset by +/-0.5 from the voxel center to form a unit cube face [S2, unofficial].
    -   Write index data to the index buffer, forming two triangles per face using the allocated vertex indices [S2, unofficial].
4.  **Indirect Draw:**
    -   Read back indirect draw command to get `indexCount`. Calculate `vertexCount = (indexCount / 6) * 4` and `faceCount = indexCount / 6` [S1, unofficial].
    -   If `vertexCount > 0`, create and copy final buffers: `vertexSSBO` from `meshingSSBO_V`, `packedSSBO` from `meshingSSBO_P`, and `ibo` from `meshingSSBO_I` [S1, unofficial].
    -   Draw the mesh using `Graphics.DrawProceduralIndirect` with data from the index and vertex buffers [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
CHUNK_SIZE = 80
WORK_GROUP_SIZE = 8
SUB_CHUNK_SIZE = CHUNK_SIZE // WORK_GROUP_SIZE  # 10
VOXEL_COUNT = CHUNK_SIZE ** 3

# Buffer Sizes
MAX_VERTICES = VOXEL_COUNT * 4 * 6  # 1,920,000
MAX_INDICES = VOXEL_COUNT * 6 * 6   # 2,880,000

# Helper: Convert 3D coord to 1D index
def to_1d(pos_x, pos_y, pos_z):
    return pos_x + CHUNK_SIZE * (pos_y + CHUNK_SIZE * pos_z)

# Helper: Check if voxel exists and is active
def has_voxel(coord_x, coord_y, coord_z, voxel_buffer):
    if coord_x < 0 or coord_x >= CHUNK_SIZE or \
       coord_y < 0 or coord_y >= CHUNK_SIZE or \
       coord_z < 0 or coord_z >= CHUNK_SIZE:
        return False
    idx = to_1d(coord_x, coord_y, coord_z)
    return voxel_buffer[idx] > 0

# Helper: Write vertex data
def write_vertex(buffer, index, x, y, z, normal_idx):
    buffer[index].position = (x, y, z)
    buffer[index].texcoord = (0.0, 0.0)
    buffer[index].normal = (0.0, 0.0, 0.0)  # Normal index maps to packed_data bits 8+

# Helper: Write index data
def write_index(buffer, index, v0, v1, v2):
    buffer[index] = v0
    buffer[index + 1] = v1
    buffer[index + 2] = v2

# Helper: Read indirect command
def read_indirect(buffer):
    return buffer[0]  # Returns [vertexCount, indexCount, ...]

# Helper: Draw procedural indirect
def draw_indirect(buffer):
    pass  # Maps to Graphics.DrawProceduralIndirect

# Helper: Clear buffers
def clear_buffers(*buffers):
    for buf in buffers:
        buf[:] = [0] * len(buf)

# Kernel 1: Feedback (Counting)
def feedback_kernel(global_id, local_id, group_id, voxel_buffer, feedback_buffer, chunk_feedback_buffer):
    # Initialize shared counters (simulated as mutable lists for valid Python)
    shared_vertex_count = [0]
    shared_index_count = [0]
    
    # Synchronize to ensure visibility
    # barrier()
    
    global_voxel_index = to_1d(global_id.x, global_id.y, global_id.z)
    
    if voxel_buffer[global_voxel_index] > 0:
        coord_x, coord_y, coord_z = global_id.x, global_id.y, global_id.z
        local_v_count = 0
        local_i_count = 0
        
        # Check 6 neighbors
        if not has_voxel(coord_x + 1, coord_y, coord_z, voxel_buffer):
            local_v_count += 4
            local_i_count += 6
        if not has_voxel(coord_x - 1, coord_y, coord_z, voxel_buffer):
            local_v_count += 4
            local_i_count += 6
        if not has_voxel(coord_x, coord_y + 1, coord_z, voxel_buffer):
            local_v_count += 4
            local_i_count += 6
        if not has_voxel(coord_x, coord_y - 1, coord_z, voxel_buffer):
            local_v_count += 4
            local_i_count += 6
        if not has_voxel(coord_x, coord_y, coord_z + 1, voxel_buffer):
            local_v_count += 4
            local_i_count += 6
        if not has_voxel(coord_x, coord_y, coord_z - 1, voxel_buffer):
            local_v_count += 4
            local_i_count += 6
            
        # Atomically add to shared counters
        shared_vertex_count[0] += local_v_count
        shared_index_count[0] += local_i_count
        
    # barrier()
    
    # First thread updates global feedback
    if local_id.x == 0 and local_id.y == 0 and local_id.z == 0:
        vertex_offset = feedback_buffer.vertex_count + shared_vertex_count[0]
        index_offset = feedback_buffer.index_count + shared_index_count[0]
        
        chunk_index = group_id.x + 10 * (group_id.y + 10 * group_id.z)
        chunk_feedback_buffer[chunk_index].vertex_offset = vertex_offset
        chunk_feedback_buffer[chunk_index].vertex_count = shared_vertex_count[0]
        chunk_feedback_buffer[chunk_index].index_offset = index_offset
        chunk_feedback_buffer[chunk_index].index_count = shared_index_count[0]

# Kernel 2: Voxelizer (Geometry Generation)
def voxelizer_kernel(global_id, local_id, group_id, voxel_buffer, vertex_buffer, index_buffer, chunk_feedback_buffer):
    # Load chunk feedback into shared memory
    chunk_index = group_id.x + 10 * (group_id.y + 10 * group_id.z)
    shared_feedback = chunk_feedback_buffer[chunk_index]
    
    global_voxel_index = to_1d(global_id.x, global_id.y, global_id.z)
    
    if voxel_buffer[global_voxel_index] > 0:
        coord_x, coord_y, coord_z = global_id.x, global_id.y, global_id.z
        
        # Generate +X face (normal_index=1)
        if not has_voxel(coord_x + 1, coord_y, coord_z, voxel_buffer):
            v_idx = shared_feedback.vertex_offset
            i_idx = shared_feedback.index_offset
            shared_feedback.vertex_offset += 4
            shared_feedback.index_offset += 6
            
            write_vertex(vertex_buffer, v_idx, coord_x + 0.5, coord_y, coord_z, 1)
            write_vertex(vertex_buffer, v_idx + 1, coord_x + 0.5, coord_y + 1, coord_z, 1)
            write_vertex(vertex_buffer, v_idx + 2, coord_x + 0.5, coord_y, coord_z + 1, 1)
            write_vertex(vertex_buffer, v_idx + 3, coord_x + 0.5, coord_y + 1, coord_z + 1, 1)
            
            write_index(index_buffer, i_idx, v_idx, v_idx + 1, v_idx + 2)
            write_index(index_buffer, i_idx + 1, v_idx + 1, v_idx + 3, v_idx + 2)
            
        # Generate -X face (normal_index=0)
        if not has_voxel(coord_x - 1, coord_y, coord_z, voxel_buffer):
            v_idx = shared_feedback.vertex_offset
            i_idx = shared_feedback.index_offset
            shared_feedback.vertex_offset += 4
            shared_feedback.index_offset += 6
            
            write_vertex(vertex_buffer, v_idx, coord_x - 0.5, coord_y, coord_z, 0)
            write_vertex(vertex_buffer, v_idx + 1, coord_x - 0.5, coord_y + 1, coord_z, 0)
            write_vertex(vertex_buffer, v_idx + 2, coord_x - 0.5, coord_y, coord_z + 1, 0)
            write_vertex(vertex_buffer, v_idx + 3, coord_x - 0.5, coord_y + 1, coord_z + 1, 0)
            
            write_index(index_buffer, i_idx, v_idx, v_idx + 1, v_idx + 2)
            write_index(index_buffer, i_idx + 1, v_idx + 1, v_idx + 3, v_idx + 2)
            
        # Generate +Y face (normal_index=4)
        if not has_voxel(coord_x, coord_y + 1, coord_z, voxel_buffer):
            v_idx = shared_feedback.vertex_offset
            i_idx = shared_feedback.index_offset
            shared_feedback.vertex_offset += 4
            shared_feedback.index_offset += 6
            
            write_vertex(vertex_buffer, v_idx, coord_x, coord_y + 0.5, coord_z, 4)
            write_vertex(vertex_buffer, v_idx + 1, coord_x + 1, coord_y + 0.5, coord_z, 4)
            write_vertex(vertex_buffer, v_idx + 2, coord_x, coord_y + 0.5, coord_z + 1, 4)
            write_vertex(vertex_buffer, v_idx + 3, coord_x + 1, coord_y + 0.5, coord_z + 1, 4)
            
            write_index(index_buffer, i_idx, v_idx, v_idx + 1, v_idx + 2)
            write_index(index_buffer, i_idx + 1, v_idx + 1, v_idx + 3, v_idx + 2)
            
        # Generate -Y face (normal_index=5)
        if not has_voxel(coord_x, coord_y - 1, coord_z, voxel_buffer):
            v_idx = shared_feedback.vertex_offset
            i_idx = shared_feedback.index_offset
            shared_feedback.vertex_offset += 4
            shared_feedback.index_offset += 6
            
            write_vertex(vertex_buffer, v_idx, coord_x, coord_y - 0.5, coord_z, 5)
            write_vertex(vertex_buffer, v_idx + 1, coord_x + 1, coord_y - 0.5, coord_z, 5)
            write_vertex(vertex_buffer, v_idx + 2, coord_x, coord_y - 0.5, coord_z + 1, 5)
            write_vertex(vertex_buffer, v_idx + 3, coord_x + 1, coord_y - 0.5, coord_z + 1, 5)
            
            write_index(index_buffer, i_idx, v_idx, v_idx + 1, v_idx + 2)
            write_index(index_buffer, i_idx + 1, v_idx + 1, v_idx + 3, v_idx + 2)
            
        # Generate +Z face (normal_index=3)
        if not has_voxel(coord_x, coord_y, coord_z + 1, voxel_buffer):
            v_idx = shared_feedback.vertex_offset
            i_idx = shared_feedback.index_offset
            shared_feedback.vertex_offset += 4
            shared_feedback.index_offset += 6
            
            write_vertex(vertex_buffer, v_idx, coord_x, coord_y, coord_z + 0.5, 3)
            write_vertex(vertex_buffer, v_idx + 1, coord_x + 1, coord_y, coord_z + 0.5, 3)
            write_vertex(vertex_buffer, v_idx + 2, coord_x, coord_y + 1, coord_z + 0.5, 3)
            write_vertex(vertex_buffer, v_idx + 3, coord_x + 1, coord_y + 1, coord_z + 0.5, 3)
            
            write_index(index_buffer, i_idx, v_idx, v_idx + 1, v_idx + 2)
            write_index(index_buffer, i_idx + 1, v_idx + 1, v_idx + 3, v_idx + 2)
            
        # Generate -Z face (normal_index=2)
        if not has_voxel(coord_x, coord_y, coord_z - 1, voxel_buffer):
            v_idx = shared_feedback.vertex_offset
            i_idx = shared_feedback.index_offset
            shared_feedback.vertex_offset += 4
            shared_feedback.index_offset += 6
            
            write_vertex(vertex_buffer, v_idx, coord_x, coord_y, coord_z - 0.5, 2)
            write_vertex(vertex_buffer, v_idx + 1, coord_x + 1, coord_y, coord_z - 0.5, 2)
            write_vertex(vertex_buffer, v_idx + 2, coord_x, coord_y + 1, coord_z - 0.5, 2)
            write_vertex(vertex_buffer, v_idx + 3, coord_x + 1, coord_y + 1, coord_z - 0.5, 2)
            
            write_index(index_buffer, i_idx, v_idx, v_idx + 1, v_idx + 2)
            write_index(index_buffer, i_idx + 1, v_idx + 1, v_idx + 3, v_idx + 2)

# Main Execution Flow
def generate_mesh(voxel_buffer, vertex_buffer, index_buffer, indirect_buffer):
    # 1. Dispatch Feedback Kernel
    feedback_kernel.dispatch(SUB_CHUNK_SIZE, SUB_CHUNK_SIZE, SUB_CHUNK_SIZE)
    
    # 2. Dispatch Voxelizer Kernel
    voxelizer_kernel.dispatch(SUB_CHUNK_SIZE, SUB_CHUNK_SIZE, SUB_CHUNK_SIZE)
    
    # 3. Read back indirect command
    index_count = read_indirect(indirect_buffer)
    
    if index_count > 0:
        vertex_count = (index_count // 6) * 4
        face_count = index_count // 6
        
        # Update indirect buffer for drawing
        indirect_buffer.set_data([vertex_count, index_count, 0, 0, 0])
        
        # Draw using indirect procedural drawing
        draw_indirect(indirect_buffer)
    else:
        # If vertexCount is 0, all output buffers are set to 0 to indicate no mesh was generated
        clear_buffers(vertex_buffer, index_buffer, indirect_buffer)
```

### Edge Cases and Pitfalls
-   **Boundary Checks:** Boundary checks are required for neighbor lookups to avoid out-of-bounds memory access when checking voxels at the edge of the chunk [S2, unofficial].
-   **Empty Mesh:** If `vertexCount` is 0, all output buffers (`vao`, `vertexSSBO`, `packedSSBO`, `ibo`) are set to 0 to indicate no mesh was generated [S1, unofficial].
-   **Indirect Buffer Update:** The indirect buffer must be reset or updated with correct counts before drawing; the code shows an initial set of `{0, 1, 0, 0, 0}` but relies on the feedback shader to update the counts in the buffers bound to the indirect arguments [S2, unofficial].

## Operating characteristics
-   **Time Complexity:** Proportional to the volume of the voxel grid, processed in 2D slices. Dispatch counts are calculated as `roundedSizeX = (model_size.x + 15) // 16`, `roundedSizeY = (model_size.y + 15) // 16`, `roundedSizeZ = (model_size.z + 15) // 16`, with axis-specific dispatches of `(roundedSizeY, roundedSizeZ, 1)`, `(roundedSizeX, roundedSizeZ, 1)`, and `(roundedSizeX, roundedSizeY, 1)` [S1, unofficial].
-   **Measured Performance:** Meshing and drawing at around 650 FPS on an RTX 4090. The mesh generation itself runs at more than 1000 FPS with camera disabled [S2, unofficial].
-   **Comparison:** GPU-only generation is much faster than reading data back to CPU to create a Mesh object, which runs at 5 FPS [S2, unofficial].

## Background
This method is an experiment to generate a cubic voxel chunk mesh as efficiently as possible, leveraging modern GPU compute capabilities [S2, unofficial]. It builds on techniques such as OpenGL voxelizer compute shaders by Demurzasty and GPU Noise by keijiro [S2, unofficial]. The approach utilizes `Graphics.DrawProceduralIndirect`, a feature recently made possible in Unity with the addition of the VertexId node to shader graph [S2, unofficial].

## Sources
[S1] knosvoxel/voxel-meshing-v2, https://github.com/knosvoxel/voxel-meshing-v2, fetched 2026-10-26 (unofficial)
[S2] artnas/UnityVoxelMeshGPU, https://github.com/artnas/UnityVoxelMeshGPU, fetched 2026-10-27 (unofficial)
