# Chunk Rendering with Multidraw Indirect

Also called: GPU-driven rendering, Indirect Chunk Rendering, Indirect Drawing with Multidraw Indirect, Indirect draw, Indirect rendering with glMultiDrawArraysIndirectCount, MegaSSBO, glMultiDrawArraysIndirectCount, glMultiDrawElementsIndirect

## Overview
Chunk Rendering with Multidraw Indirect is a technique for efficiently rendering large voxel worlds by batching the geometry of multiple spatial chunks into a single GPU draw call using indirect command buffers [S1, S3, S5, unofficial]. It solves the CPU overhead bottleneck of issuing thousands of individual draw calls per frame by offloading the iteration and argument generation to the GPU or a single CPU-side buffer upload [S4, S5, unofficial]. Unlike standard instancing which renders identical meshes, this method renders distinct, non-identical chunk meshes by aggregating their vertex/index data into a single large buffer (VBO or SSBO) and using indirect commands to specify per-chunk offsets and counts [S3, S5, unofficial].

## How it works
The method aggregates mesh data from visible chunks into a single large buffer and issues a single indirect draw call that reads per-chunk parameters from a GPU-accessible indirect command buffer [S5, unofficial].

### Inputs and Outputs
*   **Input:** A list of visible chunks, each containing a mesh (vertices and indices).
*   **Output:** A rasterized image of the voxel terrain.

### Data Structures

#### 1. Indirect Draw Command Struct (DAIC)
The indirect command buffer contains a contiguous array of structs defining each draw call. The layout defined in [S1, unofficial] is:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct DAIC {
    uint cnt;       // Total number of indices to draw
    uint instCnt;   // Total number of instances (typically 1)
    uint start;     // First index in the index buffer
    uint baseVert;  // First vertex in the vertex buffer
    uint baseInst;  // Base instance ID (used for encoding chunk identity)
    uint* index;    // Pointer to the index in the indirect buffer itself (for GPU-side updates)
};
```
*Note: The `index` pointer allows the GPU to update the command in-place [S1, unofficial]. Standard OpenGL `glMultiDrawElementsIndirect` does not support pointers within the struct; implementations using standard API must store offsets or use compute shaders to update the struct fields directly [S1, S5, unofficial].*

#### 2. MegaSSBO / Huge VBO
A single large buffer containing all vertex data for all visible chunks.
*   **Layout:** Contiguous blocks of vertex data. Each chunk's data is stored at an offset `m_MegaSSBOOffset` with a size `m_MegaSSBOFaceCount` [S5, unofficial].
*   **Compaction:** When chunks are added/removed, the buffer is compacted to remove gaps [S5, unofficial].

#### 3. Index Buffer (Shared)
A single index buffer containing the pre-generated indices for a single quad mesh, repeated for the maximum expected chunk size [S3, unofficial].
*   **Generation:** For a chunk with `maxIndices`, the buffer is filled by looping `i` from `0` to `maxIndices / 6` and writing 6 indices per quad:
    ```cpp
    // indices[0..5] are the base indices for a quad (e.g., 0,2,1,0,3,2)
    buffer[index++] = indices[0] + (i * 4);
    buffer[index++] = indices[1] + (i * 4);
    buffer[index++] = indices[2] + (i * 4);
    buffer[index++] = indices[3] + (i * 4);
    buffer[index++] = indices[4] + (i * 4);
    buffer[index++] = indices[5] + (i * 4);
    ```
*   **Size:** `CHUNK_SIZE * 6 * 6` indices [S3, unofficial].

### Numbered Steps

1.  **Frustum Culling and Visibility Check:**
    Iterate over all chunks. Skip chunks that are not mesh-ready, outside the frustum, or have zero faces [S5, unofficial].
    ```cpp
    for (auto& chunk : m_Chunks) {
        if (!chunk->IsMeshReady()) continue;
        float wx = chunk->GetXWorldPos() * Chunk::m_XSize;
        float wz = chunk->GetZWorldPos() * Chunk::m_ZSize;
        if (!frustum.IsChunkInFrustum(wx, wz)) continue;
        if (chunk->GetMegaSSBOFaceCount() == 0) continue;
        // ... add to draw list
    }
    ```

2.  **Encode Chunk Identity (Optional but Recommended):**
    To allow the shader to identify which chunk is being drawn, encode the chunk's world coordinates into the `baseInstance` field of the indirect command [S5, unofficial].
    *   Chunk X occupies lower 16 bits, Chunk Z occupies upper 16 bits.
    *   Handle signed integers by adding 32768:
        ```cpp
        uint32_t baseInstance = ((uint32_t)(chunk->GetXWorldPos() + 32768) & 0xFFFF) |
                                (((uint32_t)(chunk->GetZWorldPos() + 32768) & 0xFFFF) << 16);
        ```

3.  **Build Indirect Commands:**
    For each visible chunk, create a `DAIC` (or equivalent struct) and populate it:
    *   `cnt`: `chunk->GetMegaSSBOFaceCount()` (or index count) [S5, unofficial].
    *   `start`: 0 (if using a shared index buffer) or chunk-specific index offset [S3, S5, unofficial].
    *   `baseVert`: `chunk->GetMegaSSBOOffset()` [S5, unofficial].
    *   `baseInst`: The encoded `baseInstance` from Step 2 [S5, unofficial].
    *   `instCnt`: 1 [S5, unofficial].

4.  **Upload Indirect Commands:**
    Upload the array of indirect commands to the GPU using `GL_DRAW_INDIRECT_BUFFER` target with `GL_DYNAMIC_DRAW` hint [S1, unofficial].
    ```cpp
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, indbo);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, indirect.size() * sizeof(DAIC), &indirect[0], GL_DYNAMIC_DRAW);
    ```

5.  **Issue Indirect Draw Call:**
    Bind the VAO, Element Array Buffer (if not using SSBO), and Draw Indirect Buffer. Call `glMultiDrawElementsIndirect` (or `glMultiDrawArraysIndirect`) [S1, S3, unofficial].
    ```cpp
    glBindVertexArray(vao);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo); // If using indexed drawing with VBO
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, indbo);
    
    glMultiDrawElementsIndirect(
        GL_TRIANGLES, 
        GL_UNSIGNED_INT, 
        (const void*)0, // Offset into indirect buffer
        chunksToDraw,   // Number of commands
        sizeof(DAIC)    // Stride
    );
    ```
    *Note: If using an empty VAO with SSBO (MegaSSBO), bind the SSBO and use `glMultiDrawArraysIndirect` [S5, unofficial].*

6.  **Shader Processing:**
    The vertex shader uses `baseInstance` to retrieve chunk-specific data (e.g., world position) from a buffer or uniform, and applies the offset to the vertex position [S3, S5, unofficial].
    ```glsl
    // Example offset calculation
    vec3 chunkLocation = vec3(chunkPos.x * CHUNK_LENGTH, chunkPos.y * CHUNK_LENGTH, chunkPos.z * CHUNK_LENGTH);
    gl_Position = projection * view * (modelMatrix * (vec4(position, 1.0) + vec3(chunkLocation - playerPos)));
    ```

### Parameters
*   **Thread Group Size:** 64 threads per work group for compute shader culling [S4, unofficial].
*   **Chunk Size:** Typically 16x16x512 (X, Z, Y) [S5, unofficial].
*   **VBO Reserve Capacity:** `std::pow(renderDistance, 3) * CHUNK_SIZE / 2` elements [S3, unofficial].

### Edge Cases and Pitfalls
*   **Signed Coordinates:** Chunk world positions can be negative. Encoding them into `baseInstance` requires unsigned 16-bit integers. Adding 32768 shifts the range `[-32768, 2027]` to `[0, 65535]` [S5, unofficial].
*   **GPU Synchronization:** Writes to persistently bound VBOs/SSBOs must complete before drawing. GPU synchronization locks are required for correctness, though some implementations omit them relying on multi-buffering [S1, unofficial].
*   **Empty Chunks:** Chunks with 0 quads must be skipped during buffer copy and command generation to avoid drawing errors [S3, unofficial].
*   **Buffer Compaction:** When chunks are removed, the MegaSSBO must be compacted to prevent fragmentation. This involves moving data with `glCopyBufferSubData` and updating offsets [S5, unofficial].

## Subtopics

### [Voxel Chunk Lighting Pass](19013-voxel-chunk-lighting-pass.md)
A rasterization pass that renders voxel chunks as textured quads with lighting, using indirect draw calls and texture buffer objects (TBOs) to supply materials and light data to the shader. It builds on Chunk Rendering with Multidraw Indirect by adding the lighting computation and post-processing pipeline required to produce the final image from the geometry generated by the parent method.

### Indirect Drawing with BaseInstance Encoding
Encodes chunk coordinates into the `baseInstance` parameter of `glDrawArraysInstancedBaseInstance` for indirect drawing [S5, unofficial]. This allows the shader to identify the chunk's world position from the instance ID, enabling per-chunk transformations without per-chunk uniforms [S5, unofficial].

### Chunking and Mesh Batching
Divides the voxel grid into fixed-size spatial chunks, generates a single combined mesh (VBO) for each chunk, and renders each chunk with a single draw call [S6, unofficial]. This replaces per-voxel draw calls with per-chunk draw calls, reducing CPU overhead and draw call count significantly [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of visible chunks, for building the indirect command buffer. The draw call itself is $O(1)$ in terms of CPU API overhead, regardless of $N$.
*   **Memory Complexity:** $O(V + I)$ where $V$ is total vertices and $I$ is total indices across all visible chunks, stored in the MegaSSBO/VBO.
*   **Measured Performance:** Reduces CPU-GPU synchronization overhead significantly compared to individual draw calls [S4, unofficial].
*   **Strengths:** Minimal CPU overhead, efficient batching of heterogeneous geometry (different chunks have different meshes).
*   **Limitations:** Requires buffer compaction when chunks change; complex to implement with dynamic geometry updates; GPU synchronization issues if not handled correctly [S1, unofficial].
*   **When to Use:** Large voxel worlds with many visible chunks where CPU draw call overhead is a bottleneck.
*   **When Not to Use:** Small scenes with few chunks, or when geometry changes every frame without batching (e.g., dynamic voxel destruction without chunk remeshing).

## Background
Originated from the need to render large voxel worlds efficiently in OpenGL [S1, S3, unofficial]. The technique leverages `glMultiDrawElementsIndirect` (introduced in OpenGL 4.0) to offload draw call issuing to the GPU [S1, unofficial]. It is commonly used in voxel engine implementations such as those by Nick McDermott [S1, unofficial], Gabkhanfig [S3, unofficial], and Adrien Labayle [S5, unofficial].

## Sources
[S1] High Performance Voxel Engine (2021), https://nickmcd.me/2021/04/04/high-performance-voxel-engine/, fetched 2026-10-26 (unofficial)
[S2] TanTanDev/first_voxel_engine, https://github.com/TanTanDev/first_voxel_engine, fetched 2026-10-26 (unofficial)
[S3] gabkhanfig/Cube, https://github.com/gabkhanfig/Cube, fetched 2026-10-27 (unofficial)
[S4] Gamengineer314/GLVoxelTerrain, https://github.com/Gamengineer314/GLVoxelTerrain, fetched 2026-10-27 (unofficial)
[S5] adrienlabayle/VoxelEngine, https://github.com/adrienlabayle/VoxelEngine, fetched 2026-10-27 (unofficial)
[S6] Voxel engine to draw cubes, https://codereview.stackexchange.com/questions/184258, fetched 2026-10-30 (unofficial)
