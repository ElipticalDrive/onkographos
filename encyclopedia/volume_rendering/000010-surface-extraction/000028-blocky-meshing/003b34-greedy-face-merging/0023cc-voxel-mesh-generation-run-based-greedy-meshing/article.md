# Voxel Mesh Generation (Run-based Greedy Meshing)
Also called: Greedy Mesh Generation, Optimised voxel mesh generation, Sector's Edge meshing

## Overview
Voxel Mesh Generation (Run-based Greedy Meshing) is a CPU-based algorithm that converts voxel data into a manifold triangle mesh by merging adjacent faces into rectangular quads to reduce draw calls and vertex count [S1, S2, unofficial]. It builds on [Greedy face merging](8935-greedy-face-merging.md) by extending the 2D greedy approach to 3D chunks, specifically optimizing for generation speed over minimal triangle count [S2, unofficial]. Unlike standard greedy meshing which produces fewer triangles but requires complex data structures, this method uses a linear scan with a `done` mask to achieve significantly faster generation times, making it suitable for real-time chunk regeneration in multiplayer environments [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A chunk of voxel data (typically $32 \times 32 \times 32$ blocks) [S2, unofficial]. Each block has a type (texture/health) and visibility flags [G].
*   **Output:** A vertex buffer containing packed 32-bit integers representing vertex attributes, and an index buffer (or implicit indices via `AppendQuad` logic) [S2, unofficial].

**Data Structures:**
1.  **Chunk Data:** A 1D array of size $CHUNK\_SIZE^3$ (32,768) storing block types [S2, unofficial].
2.  **Visit Masks:** Six boolean arrays of size $CHUNK\_SIZE^3$ (`visitXN`, `visitXP`, `visitZN`, `visitZP`, `visitYN`, `visitYP`) to track which faces have already been generated for each block, preventing duplicates [S2, unofficial].
3.  **Vertex Buffer:** A dynamic integer array (`int[]`) storing packed vertex data [S2, unofficial]. Each vertex is a single 32-bit integer [S2, unofficial].
4.  **Packed Vertex Layout (32-bit int):**
    *   Bits 0–5 (6 bits): X position (0–31) [S2, unofficial].
    *   Bits 6–11 (6 bits): Y position (0–31) [S2, unofficial].
    *   Bits 12–17 (6 bits): Z position (0–31) [S2, unofficial].
    *   Bits 18–22 (5 bits): Texture ID (0–31) [S2, unofficial].
    *   Bits 23–26 (4 bits): Health/Brightness (0–15) [S2, unofficial].
    *   Bits 27–29 (3 bits): Normal (0–7, corresponding to face direction) [S2, unofficial].
    *   Bits 30–31: Unused/Reserved [S2, unofficial].

**Algorithm Steps:**
The algorithm iterates through each chunk [S2, unofficial]. For each chunk, it initializes the vertex buffer and visit masks [S2, unofficial]. It then scans the chunk along the Z-axis (depth), then X-axis (width), and finally Y-axis (height) to find runs of visible blocks [S2, unofficial].

1.  **Initialization:**
    *   Set `vertex_buffer.used = 0` [S2, unofficial].
    *   Initialize `visitXN`, `visitXP`, `visitZN`, `visitZP`, `visitYN`, `visitYP` to `false` [S2, unofficial].
    *   Load neighbor chunk references for X-, X+, Y-, Y+, Z-, Z+ directions. Handle boundary conditions where neighbor is null if the chunk is at the map edge [S2, unofficial].

2.  **Scan Loop:**
    *   Iterate $k$ from 0 to $CHUNK\_SIZE-1$ (Z-axis) [S2, unofficial].
    *   Calculate `kCS2 = k * CHUNK_SIZE_SQUARED` [S2, unofficial].
    *   Determine `minZEdge` ($k==0$) and `maxZEdge` ($k==CHUNK\_SIZE-1$) [S2, unofficial].
    *   Iterate $i$ from 0 to $CHUNK\_SIZE-1$ (X-axis) [S2, unofficial].
    *   Calculate `heightMapAccess = k * CHUNK_SIZE + i` [S2, unofficial].
    *   Get `j = MinY[heightMapAccess]` and `topJ = MaxY[heightMapAccess]`. These define the vertical range of non-empty blocks for this $(i, k)$ column [S2, unofficial].
    *   Determine `minXEdge` ($i==0$) and `maxXEdge` ($i==CHUNK\_SIZE-1$) [S2, unofficial].
    *   Iterate $j$ from `MinY` to `MaxY-1` (Y-axis) [S2, unofficial].
    *   Calculate `access = kCS2 + i * CHUNK_SIZE + j` [S2, unofficial].
    *   If `block[access]` is not EMPTY, call `CreateRun(block, i, j, k, ...)` [S2, unofficial].

3.  **CreateRun (Face Generation):**
    For a block at $(i, j, k)$ with type $B$:
    *   Calculate `textureHealth16 = indexToTextureShifted[B.index] | ((B.health / 16) << 23)` [S2, unofficial].
    *   Calculate `jS = j << 6` and `jS1 = (j + 1) << 6`. These are used for run-length encoding in the vertex buffer [S2, unofficial].
    *   **Check X- Face:**
        *   If `!visitXN[access]` and `DrawFaceXN` returns true (block is visible on this side):
            *   Set `visitXN[access] = true` [S2, unofficial].
            *   Initialize `length = jS1` [S2, unofficial].
            *   Loop while `length < Constants.ChunkSizeShifted`:
                *   Calculate `chunkAccess` for the next block in the Y-direction [S2, unofficial].
                *   If `DifferentBlock(chunkAccess, B)` break [S2, unofficial].
                *   Set `visitXN[chunkAccess] = true` [S2, unofficial].
                *   Append quad using `BlockVertex.AppendQuadX` [S2, unofficial].
                *   Increment `length` by $(1 \ll 6)$ [S2, unofficial].
    *   **Check X+ Face:** Similar to X-, using `visitXP` and `AppendQuadX` [S2, unofficial].
    *   **Check Z- Face:** Similar to X-, using `visitZN` and `AppendQuadZ` [S2, unofficial].
    *   **Check Z+ Face:** Similar to X-, using `visitZP` and `AppendQuadZ` [S2, unofficial].

4.  **Vertex Buffer Extension:**
    *   If `vertexBuffer.used > vertexBuffer.data.Length - 2048`, extend the buffer by 2048 integers [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_chunk_mesh(chunk_data, chunk_size=32):
    CHUNK_SIZE_SQUARED = chunk_size * chunk_size
    CHUNK_SIZE_CUBED = CHUNK_SIZE_SQUARED * chunk_size
    CHUNK_SIZE_SHIFTED = chunk_size << 6
    EMPTY = 0
    
    vertex_buffer = []
    visit_masks = {
        'XN': [False] * CHUNK_SIZE_CUBED,
        'XP': [False] * CHUNK_SIZE_CUBED,
        'ZN': [False] * CHUNK_SIZE_CUBED,
        'ZP': [False] * CHUNK_SIZE_CUBED,
        'YN': [False] * CHUNK_SIZE_CUBED,
        'YP': [False] * CHUNK_SIZE_CUBED
    }
    buffer_capacity = 100000
    
    for k in range(chunk_size):
        kCS2 = k * CHUNK_SIZE_SQUARED
        minZEdge = (k == 0)
        maxZEdge = (k == chunk_size - 1)
        
        for i in range(chunk_size):
            heightMapAccess = k * chunk_size + i
            j_min = chunk_data.MinY[heightMapAccess]
            j_max = chunk_data.MaxY[heightMapAccess]
            
            minXEdge = (i == 0)
            maxXEdge = (i == chunk_size - 1)
            
            iCS = i * chunk_size
            access = kCS2 + iCS + j_min
            
            for j in range(j_min, j_max):
                block = chunk_data.data[access]
                if block.kind != EMPTY:
                    create_run(
                        block=block, i=i, j=j, k=k,
                        y=j, access=access,
                        minX=minXEdge, maxX=maxXEdge,
                        minY=(j==0), maxY=(j==chunk_size-1),
                        minZ=minZEdge, maxZ=maxZEdge,
                        iCS=iCS, kCS2=kCS2,
                        vertex_buffer=vertex_buffer,
                        visit_masks=visit_masks,
                        buffer_capacity=buffer_capacity,
                        chunk_size=chunk_size,
                        CHUNK_SIZE_SHIFTED=CHUNK_SIZE_SHIFTED
                    )
                
                access += 1
                if len(vertex_buffer) > buffer_capacity - 2048:
                    vertex_buffer.extend([0] * 2048)

def create_run(block, i, j, k, y, access, minX, maxX, minY, maxY, minZ, maxZ, iCS, kCS2, vertex_buffer, visit_masks, buffer_capacity, chunk_size, CHUNK_SIZE_SHIFTED):
    texture_health = (block.index_to_texture_shifted | ((block.health // 16) << 23))
    jS = j << 6
    jS1 = (j + 1) << 6
    
    # X- Face
    if not visit_masks['XN'][access] and is_face_visible(access, 'XN', chunk_data): # Visibility check abstracted [G]
        visit_masks['XN'][access] = True
        chunk_access = access + 1
        length = jS1
        while length < CHUNK_SIZE_SHIFTED:
            if chunk_data.data[chunk_access].kind != block.kind: # DifferentBlock
                break
            visit_masks['XN'][chunk_access] = True
            append_quad_x(vertex_buffer, x=i, yL=j, yR=length, kL=k, kR=k, normal=3, texture_health=texture_health)
            chunk_access += 1
            length += (1 << 6)
            
    # X+ Face
    if not visit_masks['XP'][access] and is_face_visible(access, 'XP', chunk_data):
        visit_masks['XP'][access] = True
        chunk_access = access + 1
        length = jS1
        while length < CHUNK_SIZE_SHIFTED:
            if chunk_data.data[chunk_access].kind != block.kind:
                break
            visit_masks['XP'][chunk_access] = True
            append_quad_x(vertex_buffer, x=i+1, yL=j, yR=length, kL=k, kR=k, normal=2, texture_health=texture_health)
            chunk_access += 1
            length += (1 << 6)

    # Z- Face
    if not visit_masks['ZN'][access] and is_face_visible(access, 'ZN', chunk_data):
        visit_masks['ZN'][access] = True
        chunk_access = access + 1
        length = jS1
        while length < CHUNK_SIZE_SHIFTED:
            if chunk_data.data[chunk_access].kind != block.kind:
                break
            visit_masks['ZN'][chunk_access] = True
            append_quad_z(vertex_buffer, xL=i, xR=i, yL=j, yR=length, z=0, normal=5, texture_health=texture_health)
            chunk_access += 1
            length += (1 << 6)

    # Z+ Face
    if not visit_masks['ZP'][access] and is_face_visible(access, 'ZP', chunk_data):
        visit_masks['ZP'][access] = True
        chunk_access = access + 1
        length = jS1
        while length < CHUNK_SIZE_SHIFTED:
            if chunk_data.data[chunk_access].kind != block.kind:
                break
            visit_masks['ZP'][chunk_access] = True
            append_quad_z(vertex_buffer, xL=i, xR=i, yL=j, yR=length, z=1, normal=4, texture_health=texture_health)
            chunk_access += 1
            length += (1 << 6)

def append_quad_x(buffer, x, yL, yR, kL, kR, normal, texture_health):
    shared = x | texture_health | normal
    buffer.append(yR | kL | shared)
    buffer.append(yL | kL | shared)
    buffer.append(yR | kR | shared)
    buffer.append(yL | kR | shared)
    buffer.append(yL | kL | shared)
    buffer.append(yR | kR | shared)

def append_quad_z(buffer, xL, xR, yL, yR, z, normal, texture_health):
    shared = z | texture_health | normal
    buffer.append(xR | yR | shared)
    buffer.append(xR | yL | shared)
    buffer.append(xL | yR | shared)
    buffer.append(xL | yL | shared)
    buffer.append(xL | yL | shared)
    buffer.append(xR | yR | shared)

def is_face_visible(access, face, chunk_data):
    # Placeholder for visibility logic: returns true if face is exposed to air or different block [G]
    return True
```

**Edge Cases and Pitfalls:**
*   **Array Index Out of Bounds:** The original width-finding loop in some implementations checks `mask[sum + w]` before ensuring `w < 15 - x`, causing out-of-bounds access. The fix is to check bounds first: `w < 15 - x && mask[sum + 1 + w] == type` [S1, unofficial].
*   **Buffer Overflow:** The vertex buffer must be dynamically extended if it nears capacity (e.g., when `used > data.Length - 2048`) [S2, unofficial].
*   **Boundary Conditions:** Neighbor chunks must be checked for null references at map edges to avoid crashes when accessing adjacent chunks [S2, unofficial].

## Subtopics

### [Monotone Mesh Generation](12948-monotone-mesh-generation.md)
Monotone Mesh Generation is a CPU-based algorithm that converts voxel data into a manifold triangle mesh by decomposing the surface into monotone polygons along scan lines and triangulating them. It builds on [Voxel Mesh Generation (Run-based Greedy Meshing)](3127-voxel-mesh-generation-run-based-greedy-meshing.md) by replacing per-voxel face extraction with a sweep-line approach that merges adjacent faces into larger polygons, ensuring manifold geometry without per-voxel vertex duplication. Unlike the basic greedy approach which optimizes for speed over minimal triangle count, this method produces cleaner, lower-poly geometry by creating larger planar patches.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** The algorithm runs in $O(N)$ time relative to the number of blocks in the chunk, with a very small constant factor due to the linear scan and simple bitwise operations [S2, unofficial].
*   **Memory:** Requires $O(N)$ memory for the chunk data, visit masks ($6 \times N$ booleans), and the vertex buffer. The vertex buffer size is proportional to the number of visible faces [S2, unofficial].

**Measured Performance:**
Benchmarks on a Ryzen 5 1600 CPU show the following average Chunk Mesh Generation Times (CMGT) per chunk:
*   Crashed Freighter (799 chunks): 0.527 ms [S2, unofficial].
*   Soltrium Temple (648 chunks): 0.432 ms [S2, unofficial].
*   Aegis Desert (441 chunks): 0.456 ms [S2, unofficial].
*   Magma Chamber (293 chunks): 0.535 ms [S2, unofficial].
*   Arena (108 chunks): 0.278 ms [S2, unofficial].

**Scaling:**
The algorithm is designed for single-threaded chunk generation but can be parallelized by processing multiple chunks on different threads, as mesh generation and VBO buffering are kept separate [S2, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Extremely fast generation speed (~390% faster than standard greedy meshing) [S2, unofficial]. Simple data structures and bitwise packing make it efficient for CPU execution and GPU buffering [S2, unofficial].
*   **Limitations:** Produces ~20% more triangles than standard greedy meshing due to less aggressive merging [S2, unofficial]. Not suitable for scenes requiring minimal polygon counts [S2, unofficial].

**When to Use:**
Use this method when real-time chunk regeneration is critical, such as in multiplayer voxel games with frequent world modifications [S2, unofficial].

**When Not to Use:**
Avoid if minimal triangle count is the primary optimization goal, or if the scene is static and can be pre-processed with slower, more optimal algorithms [S2, unofficial].

## Background
This algorithm was developed for the game *Sector's Edge* (and its successor *Vercidium*) to handle real-time mesh regeneration for multiple players on older hardware [S2, unofficial]. It was published as part of the Vercidium project's technical blog and source code repository [S2, unofficial]. The approach is a variation of greedy meshing adapted for 3D chunks with a focus on speed and simplicity over optimal triangle reduction [S1, S2, unofficial].

## Sources
[S1] Greedy Mesh generation for a voxel-based game, https://gamedev.stackexchange.com/questions/106168/greedy-mesh-generation-for-a-voxel-based-game, fetched 2026-10-26 (unofficial)
[S2] Vercidium/voxel-mesh-generation, https://github.com/Vercidium/voxel-mesh-generation, fetched 2026-10-26 (unofficial)
