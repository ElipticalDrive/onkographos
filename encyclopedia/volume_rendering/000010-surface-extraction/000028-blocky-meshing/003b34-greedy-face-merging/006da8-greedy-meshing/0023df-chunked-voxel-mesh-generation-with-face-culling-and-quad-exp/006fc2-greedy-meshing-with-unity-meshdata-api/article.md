# Greedy Meshing with Unity MeshData API

Also called: MeshBuildJob

## Overview
A method to generate optimized voxel meshes using greedy mesher algorithms, executed in parallel via Unity Jobs, and written directly to GPU buffers using the MeshData API to avoid CPU-GPU synchronization overhead [S1, unofficial]. It distinguishes itself from standard `Mesh` modifications by allowing parallel job execution without locking the main thread or causing garbage collection spikes [S1, unofficial]. It builds on [Chunked Voxel Mesh Generation with Face Culling and Quad Expansion](3133-chunked-voxel-mesh-generation-with-face-culling-and-quad-exp.md) by handling the specific data transfer and buffer management required to apply the generated geometry to Unity's rendering pipeline [S1, unofficial].

## How it works
**Inputs:**
- `Jobs`: A `NativeList` of chunk positions to process [S1, unofficial].
- `Accessor`: A voxel data accessor providing voxel values for the greedy mesher [S1, unofficial].
- `ChunkSize`: The dimensions of the voxel chunk (`int3`) [S1, unofficial].
- `MeshDataArray`: An array of writable mesh data structures, one per chunk, obtained via `Mesh.AllocateWritableMeshData` [S1, unofficial].
- `VertexParams`: A `NativeArray` of 6 `VertexAttributeDescriptor` objects defining the vertex layout [S1, unofficial].

**Outputs:**
- Updated `MeshDataArray` containing vertex and index data [S1, unofficial].
- `Results`: A mapping of chunk positions to their corresponding mesh indices in the `MeshDataArray` [S1, unofficial].

**Data Structures:**
- `VertexParams`: A `NativeArray` of 6 `VertexAttributeDescriptor` objects, allocated with `Allocator.Persistent` [S1, unofficial]. The layout is fixed as follows: Index 0: Position, `Float32`, 3 components; Index 1: Normal, `Float32`, 3 components; Index 2: Color, `Float32`, 4 components; Index 3: TexCoord0, `Float32`, 3 components; Index 4: TexCoord1, `Float32`, 2 components; Index 5: TexCoord2, `Float32`, 4 components [S1, unofficial].
- `meshBuffer`: A temporary structure returned by the greedy mesher, containing `VertexBuffer` (vertex data), `IndexBuffer0` (indices), and `IndexBuffer1` (indices, potentially empty) [S1, unofficial].

**Steps:**
1. Iterate over each `position` in the `Jobs` `NativeList` [S1, unofficial].
2. Call `GreedyMesher.GenerateMesh(Accessor, position, ChunkSize)` to produce a `meshBuffer` [S1, unofficial].
3. Retrieve the `Mesh` object from `MeshDataArray[index]`, where `index` corresponds to the current chunk's position in the array [S1, unofficial].
4. Set vertex buffer parameters: $\text{vertexCount} = \text{meshBuffer.VertexBuffer.Length}$, then call `mesh.SetVertexBufferParams(vertexCount, VertexParams)` [S1, unofficial].
5. Copy vertex data: `mesh.GetVertexData<Vertex>().CopyFrom(meshBuffer.VertexBuffer.AsArray())` [S1, unofficial].
6. Calculate total index count: $\text{index0Count} = \text{meshBuffer.IndexBuffer0.Length}$ and $\text{index1Count} = \text{meshBuffer.IndexBuffer1.Length}$ [S1, unofficial].
7. Set index buffer parameters: `mesh.SetIndexBufferParams(index0Count + index1Count, IndexFormat.UInt32)` [S1, unofficial].
8. Get the index data array: `var indexBuffer = mesh.GetIndexData<int>()` [S1, unofficial].
9. Copy the first index buffer: `NativeArray<int>.Copy(meshBuffer.IndexBuffer0.AsArray(), 0, indexBuffer, 0, index0Count)` [S1, unofficial].
10. If `index1Count > 1`, copy the second index buffer: `NativeArray<int>.Copy(meshBuffer.IndexBuffer1.AsArray(), 0, indexBuffer, index0Count, index1Count)` [S1, unofficial].
11. Set submesh count to 2: `mesh.subMeshCount = 2` [S1, unofficial].
12. Create submesh descriptors: `descriptor0` covers indices `0` to `index0Count`, and `descriptor1` covers indices `index0Count` to `index0Count + index1Count` [S1, unofficial].
13. Set submeshes: `mesh.SetSubMesh(0, descriptor0, MeshUpdateFlags.DontRecalculateBounds)` and `mesh.SetSubMesh(1, descriptor1, MeshUpdateFlags.DontRecalculateBounds)` [S1, unofficial].
14. Record the mapping: `Results.TryAdd(position, index)` [S1, unofficial].
15. Dispose of the temporary mesh buffer: `meshBuffer.Dispose()` [S1, unofficial].

**Formulas:**
- No explicit mathematical formulas are provided in the sources [S1, unofficial].

**Parameters:**
- `ChunkSize`: The dimensions of the voxel chunk, passed as `int3` to the job and the `GreedyMesher` [S1, unofficial].
- `VertexParams`: An array of 6 `VertexAttributeDescriptor` objects defining the vertex layout, allocated with `Allocator.Persistent` [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Index Buffer Splitting:** The mesh generation produces two separate index buffers (`IndexBuffer0` and `IndexBuffer1`) [S1, unofficial]. The implementation must handle this by concatenating them into a single index buffer array in the `MeshData` API [S1, unofficial]. The second part is only copied if its length is greater than 1 [S1, unofficial].
- **Garbage Collection:** Using standard `Mesh.SetVertices`/`Mesh.SetIndices` causes garbage collection spikes [S1, unofficial]. This method avoids that by using `MeshData` API [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class SubMeshDescriptor:
    def __init__(self, base, count):
        self.base = base
        self.count = count

class IndexFormat:
    UInt32 = 0

class MeshUpdateFlags:
    DontRecalculateBounds = 0

def native_copy(src, src_offset, dst, dst_offset, count):
    for i in range(count):
        dst[dst_offset + i] = src[src_offset + i]

def ProcessChunk(index, position, mesh_data_array, vertex_params, greedy_mesher, accessor, chunk_size, results):
    # Step 2: Generate mesh using the greedy mesher
    # Note: GreedyMesher.GenerateMesh implementation is not provided in the sources [G]
    mesh_buffer = greedy_mesher.GenerateMesh(accessor, position, chunk_size)
    
    # Step 3: Retrieve mesh data
    mesh = mesh_data_array[index]
    
    # Step 4: Set vertex buffer parameters
    vertex_count = len(mesh_buffer.vertex_buffer)
    mesh.set_vertex_buffer_params(vertex_count, vertex_params)
    
    # Step 5: Copy vertex data
    vertex_data = mesh.get_vertex_data()
    vertex_data.copy_from(mesh_buffer.vertex_buffer)
    
    # Step 6: Calculate index counts
    index0_count = len(mesh_buffer.index_buffer0)
    index1_count = len(mesh_buffer.index_buffer1)
    
    # Step 7: Set index buffer parameters
    mesh.set_index_buffer_params(index0_count + index1_count, IndexFormat.UInt32)
    
    # Step 8: Get index data array
    index_buffer = mesh.get_index_data()
    
    # Step 9: Copy first index buffer
    native_copy(mesh_buffer.index_buffer0, 0, index_buffer, 0, index0_count)
    
    # Step 10: Copy second index buffer if present
    if index1_count > 1:
        native_copy(mesh_buffer.index_buffer1, 0, index_buffer, index0_count, index1_count)
    
    # Step 11: Set submesh count
    mesh.sub_mesh_count = 2
    
    # Step 12: Create descriptors
    descriptor0 = SubMeshDescriptor(0, index0_count)
    descriptor1 = SubMeshDescriptor(index0_count, index1_count)
    
    # Step 13: Set submeshes
    mesh.set_sub_mesh(0, descriptor0, MeshUpdateFlags.DontRecalculateBounds)
    mesh.set_sub_mesh(1, descriptor1, MeshUpdateFlags.DontRecalculateBounds)
    
    # Step 14: Record mapping
    results[position] = index
    
    # Step 15: Dispose temporary buffer
    mesh_buffer.dispose()
```

## Subtopics

### [Mesh Build Scheduling and Application](21983-mesh-build-scheduling-and-application.md)
A scheduler that manages the lifecycle of mesh building jobs, handling job submission, completion, and the application of generated mesh data to Unity Mesh objects, including pool management for mesh instances. It distinguishes itself from its parent method by explicitly handling the synchronization between the asynchronous Unity Job System execution and the synchronous Unity Mesh API, ensuring that generated geometry is correctly mapped to persistent mesh objects via a chunk pool.

## Operating characteristics
- **Performance:** Avoids CPU-GPU synchronization overhead by writing directly to GPU buffers via `MeshData` API [S1, unofficial].
- **Strengths:** Parallel execution via Unity Jobs, no main thread locking, reduced garbage collection compared to standard Mesh modifications [S1, unofficial].
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
This method is part of the Vloxy Engine project, which aims to provide a high-performance voxel engine for Unity [S1, unofficial]. It leverages Unity's Job System and `MeshData` API to achieve efficient mesh generation and update [S1, unofficial].

## Sources
[S1] BLaZeKiLL/VloxyEngine, https://github.com/BLaZeKiLL/VloxyEngine, fetched 2026-10-26 (unofficial)
