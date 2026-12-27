# Voxel Mesh Generation

Also called: Block Face Generation, Chunk Face Culling, Voxel Chunk Mesh Generation, Voxel Face Culling / Adjacency Quad Emission, Voxel Meshing with Neighbor Chunk Lookup, Voxel Surface Extraction

## Overview
Voxel Mesh Generation is a surface extraction technique that iterates through every block in a chunk and generates geometry only for faces exposed to air (null blocks) or water, minimizing vertex count and draw calls [S1, S2, S3, unofficial]. It differs from naive per-block meshing by culling interior faces and handling chunk boundaries via adjacent chunk references, ensuring seamless geometry across chunk borders [S2, S3, unofficial].

## How it works
**Inputs:**
- Chunk dimensions: `CHUNK_WIDTH`, `CHUNK_DEPTH`, `CHUNK_HEIGHT` (typically 32 for all axes) [S1, S2, unofficial].
- Block size: `blockSize` (physical size of a single voxel in world units) [S1, unofficial].
- Chunk data: `chunkData` (a 3D array or flat vector of size `CHUNK_WIDTH × CHUNK_DEPTH × CHUNK_HEIGHT`) where each element is a block object or null [S1, S2, unofficial]. A block is solid if it exists and `block.Id == 1` (e.g., STONE) [S2, S3, unofficial]. Water is treated as non-solid for culling purposes [S1, S3, unofficial].
- Adjacent chunks: `adjChunks` array of references indexed by face direction: 1=LEFT, 3=FRONT, 5=RIGHT, 7=BACK [S3, unofficial].

**Outputs:**
- Mesh buffers containing `vertices` (3D positions), `normals` (3D vectors), `uvs` (2D vectors), and `indices` (integers) [S1, S3, unofficial].

**Data Structures:**
- `chunkData`: Layout matches input dimensions [S1, S2, unofficial].
- `adjChunks`: Array of chunk references for boundary handling [S3, unofficial].
- Mesh buffers: `vertices`, `normals`, `uvs`, `indices` [S3, unofficial].
- `vertexId`: Integer tracking the starting index of the current face's vertices in the buffer, incrementing by 4 after each face [S3, unofficial].

**Steps:**
1. Initialize `vertices`, `normals`, `uvs`, and `indices` lists. Set `vertexId = 0` [S1, S3, unofficial].
2. Iterate through every block in the chunk using nested loops for `x` (0 to `CHUNK_WIDTH-1`), `y` (0 to `CHUNK_HEIGHT-1`), and `z` (0 to `CHUNK_DEPTH-1`) [S1, S2, S3, unofficial].
3. For each block at `(x, y, z)`: skip if null or type is WATER [S1, S3, unofficial].
4. Check the 6 neighboring positions (Front, Back, Top, Bottom, Left, Right) [S2, S3, unofficial].
5. A neighbor is solid if it exists and `Id == 1` [S2, S3, unofficial].
6. If a neighbor is not solid, generate a quad for that face [S1, S2, S3, unofficial].

**Neighbor Lookup Logic:**
- If the neighbor coordinate is within the current chunk bounds, check `chunkData` directly [S2, S3, unofficial].
- If the neighbor coordinate is out of bounds, calculate the adjacent chunk's data:
  - LEFT (`x-1 < 0`): Check `adjChunks[1].chunkData[CHUNK_WIDTH-1, y, z]` [S3, unofficial].
  - RIGHT (`x+1 >= CHUNK_WIDTH`): Check `adjChunks[5].chunkData[0, y, z]` [S3, unofficial].
  - FRONT (`z+1 >= CHUNK_DEPTH`): Check `adjChunks[3].chunkData[x, y, 0]` [S3, unofficial].
  - BACK (`z-1 < 0`): Check `adjChunks[7].chunkData[x, y, CHUNK_DEPTH-1]` [S3, unofficial].
  - TOP (`y+1 >= CHUNK_HEIGHT`): Treat as non-solid (air) [S1, S3, unofficial].
  - BOTTOM (`y-1 < 0`): Treat as non-solid (air) [S1, S3, unofficial].
- If the adjacent chunk reference is null, treat the neighbor as non-solid to avoid crashes [S2, unofficial].

**Face Generation:**
For each exposed face, append 4 vertices, 2 triangles (6 indices), 4 normals, and 4 UVs to the buffers [S3, unofficial]. The vertex positions are relative to the block's local coordinates [S3, unofficial]. After adding a face, increment `vertexId` by 4 [S3, unofficial].

- **TOP Face** (`y == CHUNK_HEIGHT - 1` or neighbor above is non-solid):
  - Vertices: `(x, y, z)`, `(x, y, z+1)`, `(x+1, y, z)`, `(x+1, y, z+1)` [S3, unofficial].
  - Triangles: `(v0, v2, v1)`, `(v2, v3, v1)` [S3, unofficial].
  - Normal: `(0, 1, 0)` [S3, unofficial].
  - UVs: `(0, 0)`, `(0.5, 0)`, `(0, 1)`, `(0.5, 1)` [S3, unofficial].

- **BOTTOM Face** (`y == 0` or neighbor below is non-solid):
  - Vertices: `(x, y, z)`, `(x, y, z+1)`, `(x+1, y, z)`, `(x+1, y, z+1)` [S3, unofficial].
  - Triangles: `(v0, v2, v1)`, `(v2, v3, v1)` [S3, unofficial].
  - Normal: `(0, -1, 0)` [S3, unofficial].
  - UVs: `(0, 0)`, `(0.5, 0)`, `(0, 1)`, `(0.5, 1)` [S3, unofficial].

- **RIGHT Face** (`x == CHUNK_WIDTH - 1` or neighbor right is non-solid):
  - Vertices: `(x+1, y, z)`, `(x+1, y, z+1)`, `(x+1, y+1, z)`, `(x+1, y+1, z+1)` [S3, unofficial].
  - Triangles: `(v0, v2, v1)`, `(v2, v3, v1)` [S3, unofficial].
  - Normal: `(1, 0, 0)` [S3, unofficial].
  - UVs: `(0, 0)`, `(0.5, 0)`, `(0, 1)`, `(0.5, 1)` [S3, unofficial].

- **LEFT Face** (`x == 0` or neighbor left is non-solid):
  - Vertices: `(x, y, z)`, `(x, y+1, z)`, `(x, y, z+1)`, `(x, y+1, z+1)` [S3, unofficial].
  - Triangles: `(v0, v2, v1)`, `(v2, v3, v1)` [S3, unofficial].
  - Normal: `(-1, 0, 0)` [S3, unofficial].
  - UVs: `(0, 0)`, `(0.5, 0)`, `(0, 1)`, `(0.5, 1)` [S3, unofficial].

- **FRONT Face** (`z == CHUNK_DEPTH - 1` or neighbor front is non-solid):
  - Vertices: `(x, y, z+1)`, `(x+1, y, z+1)`, `(x, y+1, z+1)`, `(x+1, y+1, z+1)` [S3, unofficial].
  - Triangles: `(v1, v2, v0)`, `(v1, v3, v2)` [S3, unofficial].
  - Normal: `(0, 0, 1)` [S3, unofficial].
  - UVs: `(0, 0)`, `(0.5, 0)`, `(0, 1)`, `(0.5, 1)` [S3, unofficial].

- **BACK Face** (`z == 0` or neighbor back is non-solid):
  - Vertices: `(x, y, z)`, `(x, y+1, z)`, `(x+1, y, z)`, `(x+1, y+1, z)` [S3, unofficial].
  - Triangles: `(v1, v2, v0)`, `(v1, v3, v2)` [S3, unofficial].
  - Normal: `(0, 0, -1)` [S3, unofficial].
  - UVs: `(0, 0)`, `(0.5, 0)`, `(0, 1)`, `(0.5, 1)` [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_voxel_mesh(chunk_data, adj_chunks, chunk_width, chunk_depth, chunk_height):
    vertices = []
    normals = []
    uvs = []
    indices = []
    vertex_id = 0
    WATER = 2  # Constant representing water block type

    for x in range(chunk_width):
        for y in range(chunk_height):
            for z in range(chunk_depth):
                block = chunk_data[x][y][z]
                if block is None or block.type == WATER:
                    continue

                # Check TOP
                if y == chunk_height - 1 or not is_solid(chunk_data, adj_chunks, x, y + 1, z, chunk_width, chunk_depth, chunk_height):
                    add_face(vertices, normals, uvs, indices, vertex_id, 'TOP', x, y, z)
                    vertex_id += 4

                # Check BOTTOM
                if y == 0 or not is_solid(chunk_data, adj_chunks, x, y - 1, z, chunk_width, chunk_depth, chunk_height):
                    add_face(vertices, normals, uvs, indices, vertex_id, 'BOTTOM', x, y, z)
                    vertex_id += 4

                # Check RIGHT
                if x == chunk_width - 1 or not is_solid(chunk_data, adj_chunks, x + 1, y, z, chunk_width, chunk_depth, chunk_height):
                    add_face(vertices, normals, uvs, indices, vertex_id, 'RIGHT', x, y, z)
                    vertex_id += 4

                # Check LEFT
                if x == 0 or not is_solid(chunk_data, adj_chunks, x - 1, y, z, chunk_width, chunk_depth, chunk_height):
                    add_face(vertices, normals, uvs, indices, vertex_id, 'LEFT', x, y, z)
                    vertex_id += 4

                # Check FRONT
                if z == chunk_depth - 1 or not is_solid(chunk_data, adj_chunks, x, y, z + 1, chunk_width, chunk_depth, chunk_height):
                    add_face(vertices, normals, uvs, indices, vertex_id, 'FRONT', x, y, z)
                    vertex_id += 4

                # Check BACK
                if z == 0 or not is_solid(chunk_data, adj_chunks, x, y, z - 1, chunk_width, chunk_depth, chunk_height):
                    add_face(vertices, normals, uvs, indices, vertex_id, 'BACK', x, y, z)
                    vertex_id += 4

    return vertices, normals, uvs, indices

def is_solid(chunk_data, adj_chunks, x, y, z, width, depth, height):
    if y < 0 or y >= height:
        return False
    if x < 0:
        if adj_chunks[1] is None: return False
        x_local = width - 1
        chunk = adj_chunks[1]
    elif x >= width:
        if adj_chunks[5] is None: return False
        x_local = 0
        chunk = adj_chunks[5]
    else:
        chunk = None
    if z < 0:
        if adj_chunks[7] is None: return False
        z_local = depth - 1
        chunk = adj_chunks[7]
    elif z >= depth:
        if adj_chunks[3] is None: return False
        z_local = 0
        chunk = adj_chunks[3]
    else:
        chunk = None
    if chunk is None:
        block = chunk_data[x][y][z]
    else:
        block = chunk.chunk_data[x_local][y][z_local]
    return block is not None and block.id == 1

def add_face(vertices, normals, uvs, indices, vertex_id, face, x, y, z):
    if face == 'TOP':
        v = [(x, y, z), (x, y, z + 1), (x + 1, y, z), (x + 1, y, z + 1)]
        n = (0, 1, 0)
        t = (0, 2, 1, 2, 3, 1)
    elif face == 'BOTTOM':
        v = [(x, y, z), (x, y, z + 1), (x + 1, y, z), (x + 1, y, z + 1)]
        n = (0, -1, 0)
        t = (0, 2, 1, 2, 3, 1)
    elif face == 'RIGHT':
        v = [(x + 1, y, z), (x + 1, y, z + 1), (x + 1, y + 1, z), (x + 1, y + 1, z + 1)]
        n = (1, 0, 0)
        t = (0, 2, 1, 2, 3, 1)
    elif face == 'LEFT':
        v = [(x, y, z), (x, y + 1, z), (x, y, z + 1), (x, y + 1, z + 1)]
        n = (-1, 0, 0)
        t = (0, 2, 1, 2, 3, 1)
    elif face == 'FRONT':
        v = [(x, y, z + 1), (x + 1, y, z + 1), (x, y + 1, z + 1), (x + 1, y + 1, z + 1)]
        n = (0, 0, 1)
        t = (1, 2, 0, 1, 3, 2)
    elif face == 'BACK':
        v = [(x, y, z), (x, y + 1, z), (x + 1, y, z), (x + 1, y + 1, z)]
        n = (0, 0, -1)
        t = (1, 2, 0, 1, 3, 2)
    for i in range(4):
        vertices.append(v[i])
        normals.append(n)
        uvs.append((0.0, 0.0) if i == 0 else ((0.5, 0.0) if i == 1 else ((0.0, 1.0) if i == 2 else (0.5, 1.0))))
    for i in t:
        indices.append(vertex_id + i)
```

## Operating characteristics
- Time complexity: Not given in the sources.
- Memory complexity: Not given in the sources.
- Performance: Reduces draw calls and vertex count by culling interior faces [S1, unofficial]. Performance depends on the ratio of exposed to total blocks [S1, unofficial].
- Strengths: Simple to implement, effective for voxel worlds with large solid areas [S1, S2, unofficial].
- Limitations: Does not merge adjacent quads into larger polygons (unlike Greedy Meshing), resulting in higher vertex counts than optimal [S1, S3, unofficial].

## Background
Voxel Mesh Generation is used in C++-based procedural generation projects [S1, unofficial] and Unity-based voxel worlds [S2, S3, unofficial]. It is described in various unofficial tutorials and GitHub repositories [S1, S2, S3, unofficial].

## Sources
[S1] jayzonty/ProceduralGenerationWorld, https://github.com/jayzonty/ProceduralGenerationWorld, fetched 2026-11-06 (unofficial)
[S2] ghostrider0470/Unity-Voxel-World-Procedural-Generation, https://github.com/ghostrider0470/Unity-Voxel-World-Procedural-Generation, fetched 2026-11-06 (unofficial)
[S3] PolsCommits/ProceduralChunks, https://github.com/PolsCommits/ProceduralChunks, fetched 2026-12-26 (unofficial)
