# ChunkMesh Vertex Packing and Management

Also called: Block Face Culling, Cube Face Mesh Generation

## Overview
ChunkMesh Vertex Packing and Management is a dynamic mesh construction technique for voxel terrain that packs vertex attributes into compact 32-bit integers and manages buffer updates via a free-list of reusable vertex indices [S1, unofficial]. It solves the problem of high memory overhead and frequent GPU buffer reallocations in dynamic voxel worlds by enabling efficient addition and removal of individual block faces without rebuilding the entire mesh [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid where each block has a type, visibility flags (invisible, translucent, transparent), and texture data [S1, unofficial].
*   **Output:** Three GPU buffers: `vertex0Buffer`, `vertex1Buffer`, and `indexBuffer`, containing packed vertex data and triangle indices [S1, unofficial].

**Data Structures:**
The vertex data is packed into two 32-bit unsigned integers (`uint`) per vertex [S1, unofficial].
*   **`vertex0` Layout (Position):**
    *   Bits 0–9: X coordinate (10 bits, range 0–1023) [S1, unofficial].
    *   Bits 10–19: Y coordinate (10 bits, range 0–1023) [S1, unofficial].
    *   Bits 20–29: Z coordinate (10 bits, range 0–1023) [S1, unofficial].
    *   Bits 30–31: Unused.
*   **`vertex1` Layout (Attributes):**
    *   Bits 0–9: Texture layer (10 bits) [S1, unofficial].
    *   Bits 10–14: Texture coordinate X (5 bits, range 0–31) [S1, unofficial].
    *   Bits 15–19: Texture coordinate Y (5 bits, range 0–31) [S1, unofficial].
    *   Bits 20–21: Shading/Lighting value (2 bits, range 0–3) [S1, unofficial].
    *   Bits 22–31: Unused.

Indices are stored in a flat array of 32-bit integers [S1, unofficial]. A free-list (`vertexSlots`) stores available vertex indices for reuse [S1, unofficial]. A boolean flag `this.update` triggers buffer refresh when set to `true` [S1, unofficial].

**Parameters:**
*   Block size ($n$): 16 units [S1, unofficial].
*   Direction mapping: 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z [S1, unofficial].
*   Texcoord orientation mapping: `[2, 3, 0, 0, 3, 2][dir]` [S1, unofficial].
*   Lighting mapping: `[1, 1, 3, 0, 2, 2][dir]` [S1, unofficial].

**Algorithm Steps:**
1.  **Face Interaction Logic:** Determine if a face should exist between two adjacent blocks [S1, unofficial].
    *   Let `blockData0` be the current block and `blockData1` be the neighbor [S1, unofficial].
    *   Let `add` be `true` if a block is being added, `false` if being removed [S1, unofficial].
    *   **If adding (`add=true`):**
        *   Add face if: Neighbor is invisible/translucent/transparent AND block types differ [S1, unofficial].
        *   Remove face (from neighbor) if: Neighbor is NOT invisible AND (Current block is NOT translucent/transparent OR block types are identical) [S1, unofficial].
    *   **If removing (`add=false`):**
        *   Reverse the logic: Remove face if neighbor conditions for addition were met; Add face to neighbor if removal conditions were met [S1, unofficial].
    *   *Note:* If the current block is invisible, no faces are added or removed for it [S1, unofficial].
2.  **Vertex Packing:** When adding a vertex, pack coordinates and attributes into `uint32` [S1, unofficial].
    *   Position: $v_0 = x \mid (y \ll 10) \mid (z \ll 20)$ [S1, unofficial].
    *   Attributes: $v_1 = \text{textureLayer} \mid (\text{texcoordX} \ll 10) \mid (\text{texcoordY} \ll 15) \mid (\text{dLight} \ll 20)$ [S1, unofficial].
    *   Texture coordinates are scaled by $0.0625$ ($1/16$) in the shader [S1, unofficial].
    *   Lighting values are mapped from direction: $[1, 1, 3, 0, 2, 2][\text{dir}]$ [S1, unofficial].
3.  **Index Reuse:**
    *   If `vertexSlots` is not empty, pop the last index `idx` to reuse [S1, unofficial].
    *   If empty, push new values to `vertex0` and `vertex1` arrays [S1, unofficial].
    *   Set `this.update = true` to mark buffers for refresh [S1, unofficial].
4.  **Face Generation:**
    *   Calculate 4 vertex positions using `cubeFacePosition(x, y, z, dir)` with block size $n=16$ [S1, unofficial].
    *   Calculate 4 texture coordinates using `cubeFaceTexcoord(dir)` with orientation mapping `[2, 3, 0, 0, 3, 2][dir]` [S1, unofficial].
    *   Add 4 vertices using the reuse logic [S1, unofficial].
    *   Push indices $(a, b, c, c, d, a)$ to the indices array [S1, unofficial].
5.  **Face Removal:**
    *   Search `vertex0` array in steps of 4. Skip entries where `vertex0[i]` is `NaN` [S1, unofficial].
    *   Reconstruct the packed `vertex0` for the target face's 4 vertices and compare against stored values [S1, unofficial].
    *   If found at index `i`:
        *   Set `vertex0[i...i+3]` and `vertex1[i...i+3]` to `NaN` [S1, unofficial].
        *   Remove the 6 corresponding indices from the indices array using `splice` [S1, unofficial].
        *   Push `i` to `vertexSlots` for reuse [S1, unofficial].
        *   Set `this.update = true` [S1, unofficial].
6.  **Buffer Update:**
    *   Bind VAO.
    *   Upload `vertex0`, `vertex1`, and `indices` as `Uint32Array` with `gl.DYNAMIC_DRAW` hint [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def add_vertex(vertex0_list, vertex1_list, indices_list, vertexSlots, update_flag, x, y, z, texture_layer, texcoord_x, texcoord_y, d_light, index_hint=-1):
    v0 = x | (y << 10) | (z << 20)
    v1 = texture_layer | (texcoord_x << 10) | (texcoord_y << 15) | (d_light << 20)
    if index_hint >= 0:
        vertex0_list[index_hint] = v0
        vertex1_list[index_hint] = v1
        return index_hint
    else:
        vertex0_list.append(v0)
        vertex1_list.append(v1)
        update_flag[0] = True
        return len(vertex0_list) - 1

def find_face(vertex0_list, face_positions):
    for i in range(0, len(vertex0_list), 4):
        if vertex0_list[i] != vertex0_list[i]:  # Skip NaN
            continue
        packed = [p[0] | (p[1] << 10) | (p[2] << 20) for p in face_positions]
        if (vertex0_list[i] == packed[0] and
            vertex0_list[i+1] == packed[1] and
            vertex0_list[i+2] == packed[2] and
            vertex0_list[i+3] == packed[3]):
            return i
    return -1

def remove_face(vertex0_list, vertex1_list, indices_list, vertexSlots, update_flag, face_positions):
    idx = find_face(vertex0_list, face_positions)
    if idx == -1:
        return
    for k in range(4):
        vertex0_list[idx + k] = float('nan')
        vertex1_list[idx + k] = float('nan')
    # Linear scan to find face start in indices array (step 6)
    start_idx = -1
    for i in range(0, len(indices_list), 6):
        if indices_list[i] == idx:
            start_idx = i
            break
    if start_idx != -1:
        del indices_list[start_idx:start_idx+6]
    vertexSlots.append(idx)
    update_flag[0] = True

def update_buffers(vertex0_list, vertex1_list, indices_list):
    # Upload as Uint32Array with gl.DYNAMIC_DRAW hint
    return list(vertex0_list), list(vertex1_list), list(indices_list)
```

**Edge Cases and Pitfalls:**
*   **Neighbor Chunk Loading:** When removing a block, the neighbor chunk's mesh must be loaded if it does not already exist before adding the exposed face to it [S1, unofficial].
*   **Precision:** Using `NaN` to mark deleted vertices requires careful handling in the search loop, as `NaN != NaN` [S1, unofficial].
*   **Index Consistency:** The indices array is not sorted, so binary search cannot be used to find face indices; linear scan or a separate mapping is required [S1, unofficial].
*   **Neighbor Direction Mapping:** When updating neighbor chunks, the direction index for the neighbor's face is calculated as `i + (i % 2 === 0 ? 1 : -1)` to map the outward normal of the current block to the inward normal of the neighbor block [S1, unofficial].

## Subtopics

### [Voxel Face Meshing with Packed Attributes](4153-voxel-face-meshing-with-packed-attributes.md)
A mesh generation technique for voxel terrain where vertex data (position, type, direction) is packed into a single float attribute to reduce buffer overhead, unpacked in the vertex shader, and used to generate quad faces for visible voxel surfaces. It sets itself apart by focusing on the attribute layout and shader unpacking logic rather than the index management or buffer update mechanics. Choose this when minimizing vertex buffer size is the primary constraint and the GPU supports integer attributes or efficient bit-packing in shaders. Link: [Voxel Face Meshing with Packed Attributes](4153-voxel-face-meshing-with-packed-attributes.md).

### [Mesh Reindexing and Vertex Compaction](4160-mesh-reindexing-and-vertex-compaction.md)
Mesh Reindexing and Vertex Compaction is a mesh construction technique that ensures vertices are reused across adjacent faces to prevent rasterization gaps. It solves the problem where duplicating vertices per face causes the GPU rasterizer to treat adjacent faces as discrete objects, leading to floating-point precision failures that leave gaps visible as the clear color. Unlike [Voxel Face Meshing with Packed Attributes](4153-voxel-face-meshing-with-packed-attributes.md), which focuses on attribute layout, or [Chunk Mesh Data Structure & Buffer Update](4182-chunk-mesh-data-structure-buffer-update.md), which handles buffer management, this method specifically remaps indices to enforce vertex sharing. It differs from [Alpha/Translucent Block Rendering](4860-alpha-translucent-block-rendering.md) by addressing geometric continuity rather than transparency sorting. Link: [Mesh Reindexing and Vertex Compaction](4160-mesh-reindexing-and-vertex-compaction.md).

### [Chunk Mesh Data Structure & Buffer Update](4182-chunk-mesh-data-structure-buffer-update.md)
This method manages the creation, population, and recycling of GPU vertex buffers for meshed chunk geometry, specifically addressing the dynamic allocation of face data in large, contiguous memory regions. It solves the problem of efficiently mapping variable-sized mesh outputs from blocky surface extraction into a fixed-capacity GPU buffer without frequent reallocation. It sets itself apart from sibling methods by focusing on the low-level memory allocator (free-list) and buffer upload mechanics rather than the mesh generation algorithm itself or the final rendering submission. Link: [Chunk Mesh Data Structure & Buffer Update](4182-chunk-mesh-data-structure-buffer-update.md).

### [Alpha/Translucent Block Rendering](4860-alpha-translucent-block-rendering.md)
Alpha/Translucent Block Rendering renders semi-transparent voxel blocks using standard rasterization with pre-computed vertex attributes and fragment shading. It avoids per-pixel ray-marching by applying distance-based fog and shading in the fragment shader. Link: [Alpha/Translucent Block Rendering](4860-alpha-translucent-block-rendering.md).

### Unity Mesh Splitting
Splits large isosurface structures into smaller parts to comply with Unity's single mesh vertex limit [S2]. The maximum number of vertices per single mesh object is 65,535 [S2]. This is a constraint-driven variant of mesh management rather than a packing technique itself [S2].

## Operating characteristics
*   **Time Complexity:** Face addition is $O(1)$ amortized using the free-list. Face removal is $O(V)$ due to linear search through `vertex0` in steps of 4. Buffer upload is $O(V + I)$ where $V$ is vertices and $I$ is indices [S1, unofficial].
*   **Memory Complexity:** Each vertex uses 8 bytes (two 32-bit unsigned integers). Indices use 4 bytes per vertex (32-bit integers) [S1, unofficial].
*   **Performance:** Efficient for dynamic scenes with frequent block changes due to free-list reuse and `gl.DYNAMIC_DRAW` hint [S1, unofficial].
*   **Strengths:** Low memory overhead, simple implementation, supports dynamic updates [S1, unofficial].
*   **Limitations:** Linear search for face removal can be slow for large chunks [S1, unofficial].

## Background

## Sources
[S1] kvxy/exolands, https://github.com/kvxy/exolands, fetched 2026-10-27 (unofficial)
[S2] Immersive Isosurface Visualisation for Engineering Datasets, https://doi.org/10.1109/bdva.2017.8114624, fetched 2026-10-26
