# ChunkMesh GPU Upload


## Overview
Transfers CPU-side chunk geometry (vertices and indices) to GPU buffers (VBO/EBO) and configures vertex attribute pointers for rendering [S1, unofficial].

## How it works
**Inputs:** CPU-side `std::vector<ChunkVertex>` vertices, `std::vector<uint32_t>` indices, and existing GPU buffer IDs (VAO, VBO, EBO) which may be 0 if unallocated [S1, unofficial].
**Outputs:** Populated GPU VBO, EBO, and configured VAO; CPU memory for vertices and indices is freed [S1, unofficial].

**Data Structures:**
The vertex layout is defined by the `ChunkVertex` struct, which is 24 bytes in size [S1, unofficial]:
- Offset 0 (4 bytes): `x`, `y_lo`, `y_hi`, `z` (four `uint8_t` values) [S1, unofficial].
- Offset 4 (4 bytes): `u`, `v`, `tileX`, `tileY` (four `uint8_t` values) [S1, unofficial].
- Offset 8 (1 byte): `ao` (one `uint8_t`) [S1, unofficial].
- Offset 9 (3 bytes): padding (`pad[3]`, three `uint8_t` values) [S1, unofficial].
- Offset 12 (12 bytes): `normal` (three `float` values) [S1, unofficial].

The `ChunkMesh` object stores: `vertices`, `indices`, `vao`, `vbo`, `ebo`, `dirty`, `uploaded`, and `indexCount` [S1, unofficial].

**Steps:**
1. Check if `vertices` is empty. If so, set `dirty = false` and return [S1, unofficial].
2. If `vao`, `vbo`, and `ebo` IDs are 0, generate them using `glGenVertexArrays` and `glGenBuffers` [S1, unofficial].
3. Bind the VAO [S1, unofficial].
4. Bind the VBO as `GL_ARRAY_BUFFER` and upload vertex data using `glBufferData` with size `vertices.size() * sizeof(ChunkVertex)` and usage `GL_STATIC_DRAW` [S1, unofficial].
5. Bind the EBO as `GL_ELEMENT_ARRAY_BUFFER` and upload index data using `glBufferData` with size `indices.size() * sizeof(uint32_t)` and usage `GL_STATIC_DRAW` [S1, unofficial].
6. Enable and configure Attribute 0: packed position (`x`, `y_lo`, `y_hi`, `z`) as `uvec4`, 4 components, `GL_UNSIGNED_BYTE`, stride `sizeof(ChunkVertex)`, offset 0 [S1, unofficial].
7. Enable and configure Attribute 1: UV + tile coords (`u`, `v`, `tileX`, `tileY`) as `uvec4`, 4 components, `GL_UNSIGNED_BYTE`, stride `sizeof(ChunkVertex)`, offset 4 [S1, unofficial].
8. Enable and configure Attribute 2: normal as `vec3` floats, 3 components, `GL_FLOAT`, normalized `GL_FALSE`, stride `sizeof(ChunkVertex)`, offset 12 [S1, unofficial].
9. Enable and configure Attribute 3: AO as single unsigned byte, 1 component, `GL_UNSIGNED_BYTE`, stride `sizeof(ChunkVertex)`, offset 8 [S1, unofficial].
10. Enable and configure Attribute 4: packed light as single unsigned byte, 1 component, `GL_UNSIGNED_BYTE`, stride `sizeof(ChunkVertex)`, offset 9; low nibble is skylight (0-15), high nibble is blocklight (0-15) [S1, unofficial].
11. Unbind the VAO [S1, unofficial].
12. Set `indexCount` to `indices.size()`, set `dirty = false`, and set `uploaded = true` [S1, unofficial].
13. Free CPU memory for vertices and indices by swapping with empty vectors [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard OpenGL constants and operations defined for self-containment
GL_ARRAY_BUFFER = 0x8892
GL_ELEMENT_ARRAY_BUFFER = 0x8893
GL_STATIC_DRAW = 0x88E0
GL_UNSIGNED_BYTE = 0x1401
GL_FLOAT = 0x1406
GL_FALSE = 0
CHUNK_VERTEX_SIZE = 24

def glGenVertexArrays(n): return [1] * n
def glGenBuffers(n): return [1] * n
def glBindVertexArray(id): pass  # Binds the specified VAO ID
def glBindBuffer(target, id): pass  # Binds the buffer ID to the target
def glBufferData(target, size, data, usage): pass  # Allocates and copies data to the buffer
def glEnableVertexAttribArray(index): pass  # Enables the vertex attribute array at index
def glVertexAttribPointer(index, size, type, normalized, stride, offset): pass  # Sets the attribute pointer at offset

def upload_chunk_mesh_to_gpu(mesh):
    # Step 1: Early exit if empty
    if len(mesh.vertices) == 0:
        mesh.dirty = False
        return

    # Step 2: Generate buffers if not already created
    if mesh.vao == 0:
        mesh.vao = glGenVertexArrays(1)[0]
        mesh.vbo = glGenBuffers(1)[0]
        mesh.ebo = glGenBuffers(1)[0]

    # Step 3: Bind VAO
    glBindVertexArray(mesh.vao)

    # Step 4: Upload Vertices
    glBindBuffer(GL_ARRAY_BUFFER, mesh.vbo)
    glBufferData(GL_ARRAY_BUFFER, len(mesh.vertices) * CHUNK_VERTEX_SIZE, mesh.vertices, GL_STATIC_DRAW)

    # Step 5: Upload Indices
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh.ebo)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, len(mesh.indices) * 4, mesh.indices, GL_STATIC_DRAW)

    # Step 6: Attribute 0 - Position (x, y_lo, y_hi, z)
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(0, 4, GL_UNSIGNED_BYTE, GL_FALSE, CHUNK_VERTEX_SIZE, 0)

    # Step 7: Attribute 1 - UV + Tile (u, v, tileX, tileY)
    glEnableVertexAttribArray(1)
    glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_FALSE, CHUNK_VERTEX_SIZE, 4)

    # Step 8: Attribute 2 - Normal
    glEnableVertexAttribArray(2)
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, CHUNK_VERTEX_SIZE, 12)

    # Step 9: Attribute 3 - AO
    glEnableVertexAttribArray(3)
    glVertexAttribPointer(3, 1, GL_UNSIGNED_BYTE, GL_FALSE, CHUNK_VERTEX_SIZE, 8)

    # Step 10: Attribute 4 - Light
    glEnableVertexAttribArray(4)
    glVertexAttribPointer(4, 1, GL_UNSIGNED_BYTE, GL_FALSE, CHUNK_VERTEX_SIZE, 9)

    # Step 11: Unbind VAO
    glBindVertexArray(0)

    # Step 12: Update state
    mesh.indexCount = len(mesh.indices)
    mesh.dirty = False
    mesh.uploaded = True

    # Step 13: Free CPU memory by swapping with empty vectors
    mesh.vertices, mesh.indices = [], []
```

**Parameters:**
- `GL_STATIC_DRAW`: Usage hint for buffer data that is set once and used many times [S1, unofficial].
- `sizeof(ChunkVertex)`: 24 bytes [S1, unofficial].

**Edge Cases and Pitfalls:**
- Empty vertex lists must be handled to avoid uploading zero-sized buffers or leaving the mesh in a dirty state [S1, unofficial].
- The vertex layout includes padding at offset 9 to align the `float` normal array at offset 12, which is required for correct `glVertexAttribPointer` interpretation [S1, unofficial].
- The light attribute uses a packed byte format; the shader must unpack the nibbles correctly [S1, unofficial].

## Operating characteristics
**Time Complexity:** $O(V + I)$ where $V$ is the number of vertices and $I$ is the number of indices, due to data copying and buffer upload [S1, unofficial].
**Memory Complexity:** $O(V + I)$ for GPU buffer storage [S1, unofficial].
**Measured Performance:** Not given in the sources [S1, unofficial].
**Scaling:** Not given in the sources [S1, unofficial].
**Strengths:** Not given in the sources [S1, unofficial].
**Limitations:** Not given in the sources [S1, unofficial].
**When to use:** Not given in the sources [S1, unofficial].

## Background
Origin: Implemented in the HyperVoxel-Engine by HubmacPL [S1, unofficial]. The method is part of a voxel engine renderer that uses chunk-based meshing [S1, unofficial]. The engine employs OpenGL for rendering and manages chunk geometry via CPU-side vectors before uploading to GPU buffers [S1, unofficial].

## Sources
[S1] HubmacPL/HyperVoxel-Engine, https://github.com/HubmacPL/HyperVoxel-Engine, fetched 2026-11-06 (unofficial)
