# Procedural Liquid Mesh Generation

Also called: Block_Liquid meshing

## Overview
Procedural Liquid Mesh Generation is a method for creating a triangular mesh representation of a liquid block within a chunk-based voxel system, handling adjacency with neighboring chunks and rendering the liquid surface based on a flow level [S1, unofficial]. It explicitly calculates the vertical position of the top surface using a normalized flow parameter rather than assuming a full block height, while maintaining a uniform vertex format [S1, unofficial].

## How it works
**Inputs:**
- `at`: A 3D coordinate $(x, y, z)$ of the liquid block [S1, unofficial].
- `chunk`: The chunk object containing the block and its adjacency data [S1, unofficial].
- `vertices`, `normals`, `tri`, `uv`: Lists to store the generated mesh geometry [S1, unofficial].
- `vertexId`: An integer tracking the current vertex index in the output lists [S1, unofficial].
- `currentFlow`: The current fill level of the liquid block [S1, unofficial].
- `maxFlow`: The maximum capacity of the liquid block [S1, unofficial].

**Outputs:**
- Updated `vertices`, `normals`, `tri`, and `uv` lists containing the mesh geometry for exposed faces [S1, unofficial].
- Updated `vertexId` [S1, unofficial].

**Data Structures:**
- `chunk.chunkData`: A 3D array storing block references, indexed by `[x, y, z]` [S1, unofficial].
- `chunk.adjChunks`: An array of adjacent chunk references, indexed by integer IDs: 1 (Left), 3 (Front), 5 (Right), 7 (Back) [S1, unofficial].
- `chunk.width`, `chunk.height`, `chunk.depth`: Dimensions of the chunk [S1, unofficial].

**Parameters:**
- `currentFlow`: Normalized by `maxFlow` to determine the vertical position of the liquid surface [S1, unofficial].
- `maxFlow`: Used as the divisor for normalization [S1, unofficial].

**Algorithm:**
The method iterates through the six faces of the block (TOP, BOTTOM, RIGHT, FRONT, LEFT, BACK) [S1, unofficial]. For each face, it checks if the face is exposed (i.e., the neighboring block is null or has an ID not equal to 1, which represents the liquid block itself) [S1, unofficial]. If exposed, it generates a quad (two triangles) for that face [S1, unofficial]. Boundary checks are performed to access adjacent chunks when the block is at the edge of the current chunk [S1, unofficial].

1. Extract integer coordinates $x, y, z$ from `at`. Retrieve `width`, `height`, `depth` from `chunk` [S1, unofficial].
2. **TOP Face:** If $y < height - 1$:
   - Check neighbor at $(x, y+1, z)$. If `chunk.chunkData[x, y+1, z]` is null or its `Id != 1`, generate the top face [S1, unofficial].
   - Vertices are generated at height $y + (currentFlow / maxFlow)$ [S1, unofficial].
   - Vertex positions: $(x, y+flow, z)$, $(x+1, y+flow, z)$, $(x, y+flow, z+1)$, $(x+1, y+flow, z+1)$, where $flow = currentFlow / maxFlow$ [S1, unofficial].
   - Triangles: $(vertexId, vertexId+2, vertexId+1)$ and $(vertexId+2, vertexId+3, vertexId+1)$ [S1, unofficial].
   - Normals: All set to $(0, 1, 0)$ [S1, unofficial].
   - UVs: $(0.5, 0), (1, 0), (0.5, 1), (1, 1)$ [S1, unofficial].
   - Increment `vertexId` by 4 [S1, unofficial].
3. **BOTTOM Face:** If $y > 0$:
   - Check neighbor at $(x, y-1, z)$. If `chunk.chunkData[x, y-1, z]` is null or its `Id != 1`, generate the bottom face [S1, unofficial].
   - Vertices are generated at height $y$ [S1, unofficial].
   - Vertex positions: $(x, y, z)$, $(x, y, z+1)$, $(x+1, y, z)$, $(x+1, y, z+1)$ [S1, unofficial].
   - Triangles: $(vertexId, vertexId+2, vertexId+1)$ and $(vertexId+2, vertexId+3, vertexId+1)$ [S1, unofficial].
   - Normals: All set to $(0, -1, 0)$ [S1, unofficial].
   - UVs: $(0.5, 0), (1, 0), (0.5, 1), (1, 1)$ [S1, unofficial].
   - Increment `vertexId` by 4 [S1, unofficial].
4. **RIGHT Face:** If $x < width - 1$:
   - Check neighbor at $(x+1, y, z)$. If `chunk.chunkData[x+1, y, z]` is null or its `Id != 1`, generate the right face [S1, unofficial].
   - Vertices are generated at $x+1$ [S1, unofficial].
   - Vertex positions: $(1+x, y, z)$, $(1+x, y, z+1)$, $(1+x, y+flow, z)$, $(1+x, y+flow, z+1)$ [S1, unofficial].
   - Triangles: $(vertexId, vertexId+2, vertexId+1)$ and $(vertexId+2, vertexId+3, vertexId+1)$ [S1, unofficial].
   - Normals: All set to $(1, 0, 0)$ [S1, unofficial].
   - UVs: $(0.5, 0), (1, 0), (0.5, 1), (1, 1)$ [S1, unofficial].
   - Increment `vertexId` by 4 [S1, unofficial].
   - Else if $x \ge width - 1$ and `chunk.adjChunks[5]` exists:
     - Check neighbor at $(0, y, z)$ in the adjacent chunk. If `chunk.adjChunks[5].chunkData[0, y, z]` is null or its `Id != 1`, generate the right face with the same geometry and attributes as above [S1, unofficial].
     - Increment `vertexId` by 4 [S1, unofficial].
5. **FRONT Face:** If $z < depth - 1$:
   - Check neighbor at $(x, y, z+1)$. If `chunk.chunkData[x, y, z+1]` is null or its `Id != 1`, generate the front face [S1, unofficial].
   - Vertices are generated at $z+1$ [S1, unofficial].
   - Vertex positions: $(x, y, z+1)$, $(x+1, y, z+1)$, $(x, y+flow, z+1)$, $(x+1, y+flow, z+1)$ [S1, unofficial].
   - Triangles: $(vertexId+1, vertexId+2, vertexId)$ and $(vertexId+1, vertexId+3, vertexId+2)$ [S1, unofficial].
   - Normals: All set to $(0, 0, 1)$ [S1, unofficial].
   - UVs: $(0.5, 0), (1, 0), (0.5, 1), (1, 1)$ [S1, unofficial].
   - Increment `vertexId` by 4 [S1, unofficial].
   - Else if $z \ge depth - 1$ and `chunk.adjChunks[3]` exists:
     - Check neighbor at $(x, y, 0)$ in the adjacent chunk. If `chunk.adjChunks[3].chunkData[x, y, 0]` is null or its `Id != 1`, generate the front face with the same geometry and attributes as above [S1, unofficial].
     - Increment `vertexId` by 4 [S1, unofficial].
6. **LEFT Face:** If $x > 0$:
   - Check neighbor at $(x-1, y, z)$. If `chunk.chunkData[x-1, y, z]` is null or its `Id != 1`, generate the left face [S1, unofficial].
   - Vertices are generated at $x$ [S1, unofficial].
   - Vertex positions: $(x, y, z)$, $(x, y+flow, z)$, $(x, y, z+1)$, $(x, y+flow, z+1)$ [S1, unofficial].
   - Triangles: $(vertexId, vertexId+2, vertexId+1)$ and $(vertexId+2, vertexId+3, vertexId+1)$ [S1, unofficial].
   - Normals: All set to $(-1, 0, 0)$ [S1, unofficial].
   - UVs: $(0.5, 0), (1, 0), (0.5, 1), (1, 1)$ [S1, unofficial].
   - Increment `vertexId` by 4 [S1, unofficial].
   - Else if $x \le 0$ and `chunk.adjChunks[1]` exists:
     - Check neighbor at $(width-1, y, z)$ in the adjacent chunk. If `chunk.adjChunks[1].chunkData[width-1, y, z]` is null or its `Id != 1`, generate the left face with the same geometry and attributes as above [S1, unofficial].
     - Increment `vertexId` by 4 [S1, unofficial].
7. **BACK Face:** If $z > 0$:
   - Check neighbor at $(x, y, z-1)$. If `chunk.chunkData[x, y, z-1]` is null or its `Id != 1`, generate the back face [S1, unofficial].
   - Vertices are generated at $z$ [S1, unofficial].
   - Vertex positions: $(x, y, z)$, $(x, y+flow, z)$, $(x+1, y, z)$, $(x+1, y+flow, z)$ [S1, unofficial].
   - Triangles: $(vertexId+1, vertexId+2, vertexId)$ and $(vertexId+1, vertexId+3, vertexId+2)$ [S1, unofficial].
   - Normals: All set to $(0, 0, -1)$ [S1, unofficial].
   - UVs: $(0.5, 0), (1, 0), (0.5, 1), (1, 1)$ [S1, unofficial].
   - Increment `vertexId` by 4 [S1, unofficial].
   - Else if $z \le 0$ and `chunk.adjChunks[7]` exists:
     - Check neighbor at $(x, y, depth-1)$ in the adjacent chunk. If `chunk.adjChunks[7].chunkData[x, y, depth-1]` is null or its `Id != 1`, generate the back face with the same geometry and attributes as above [S1, unofficial].
     - Increment `vertexId` by 4 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_liquid_mesh(at, chunk, vertices, normals, tri, uv, vertex_id, current_flow, max_flow):
    x = int(at[0])
    y = int(at[1])
    z = int(at[2])
    width = chunk.width
    height = chunk.height
    depth = chunk.depth
    flow = current_flow / max_flow

    # TOP Face
    if y < height - 1:
        neighbor = chunk.chunk_data[x, y + 1, z]
        if neighbor is None or neighbor.Id != 1:
            v0 = (x, y + flow, z)
            v1 = (x + 1, y + flow, z)
            v2 = (x, y + flow, z + 1)
            v3 = (x + 1, y + flow, z + 1)
            vertices.extend([v0, v1, v2, v3])
            normals.extend([(0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0)])
            uv.extend([(0.5, 0), (1, 0), (0.5, 1), (1, 1)])
            tri.extend([vertex_id, vertex_id + 2, vertex_id + 1, vertex_id + 2, vertex_id + 3, vertex_id + 1])
            vertex_id += 4

    # BOTTOM Face
    if y > 0:
        neighbor = chunk.chunk_data[x, y - 1, z]
        if neighbor is None or neighbor.Id != 1:
            v0 = (x, y, z)
            v1 = (x, y, z + 1)
            v2 = (x + 1, y, z)
            v3 = (x + 1, y, z + 1)
            vertices.extend([v0, v1, v2, v3])
            normals.extend([(0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0)])
            uv.extend([(0.5, 0), (1, 0), (0.5, 1), (1, 1)])
            tri.extend([vertex_id, vertex_id + 2, vertex_id + 1, vertex_id + 2, vertex_id + 3, vertex_id + 1])
            vertex_id += 4

    # RIGHT Face
    if x < width - 1:
        neighbor = chunk.chunk_data[x + 1, y, z]
        if neighbor is None or neighbor.Id != 1:
            v0 = (x + 1, y, z)
            v1 = (x + 1, y, z + 1)
            v2 = (x + 1, y + flow, z)
            v3 = (x + 1, y + flow, z + 1)
            vertices.extend([v0, v1, v2, v3])
            normals.extend([(1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)])
            uv.extend([(0.5, 0), (1, 0), (0.5, 1), (1, 1)])
            tri.extend([vertex_id, vertex_id + 2, vertex_id + 1, vertex_id + 2, vertex_id + 3, vertex_id + 1])
            vertex_id += 4
    elif chunk.adj_chunks[5] is not None:
        neighbor = chunk.adj_chunks[5].chunk_data[0, y, z]
        if neighbor is None or neighbor.Id != 1:
            v0 = (x + 1, y, z)
            v1 = (x + 1, y, z + 1)
            v2 = (x + 1, y + flow, z)
            v3 = (x + 1, y + flow, z + 1)
            vertices.extend([v0, v1, v2, v3])
            normals.extend([(1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)])
            uv.extend([(0.5, 0), (1, 0), (0.5, 1), (1, 1)])
            tri.extend([vertex_id, vertex_id + 2, vertex_id + 1, vertex_id + 2, vertex_id + 3, vertex_id + 1])
            vertex_id += 4

    # FRONT Face
    if z < depth - 1:
        neighbor = chunk.chunk_data[x, y, z + 1]
        if neighbor is None or neighbor.Id != 1:
            v0 = (x, y, z + 1)
            v1 = (x + 1, y, z + 1)
            v2 = (x, y + flow, z + 1)
            v3 = (x + 1, y + flow, z + 1)
            vertices.extend([v0, v1, v2, v3])
            normals.extend([(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)])
            uv.extend([(0.5, 0), (1, 0), (0.5, 1), (1, 1)])
            tri.extend([vertex_id + 1, vertex_id + 2, vertex_id, vertex_id + 1, vertex_id + 3, vertex_id + 2])
            vertex_id += 4
    elif chunk.adj_chunks[3] is not None:
        neighbor = chunk.adj_chunks[3].chunk_data[x, y, 0]
        if neighbor is None or neighbor.Id != 1:
            v0 = (x, y, z + 1)
            v1 = (x + 1, y, z + 1)
            v2 = (x, y + flow, z + 1)
            v3 = (x + 1, y + flow, z + 1)
            vertices.extend([v0, v1, v2, v3])
            normals.extend([(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)])
            uv.extend([(0.5, 0), (1, 0), (0.5, 1), (1, 1)])
            tri.extend([vertex_id + 1, vertex_id + 2, vertex_id, vertex_id + 1, vertex_id + 3, vertex_id + 2])
            vertex_id += 4

    # LEFT Face
    if x > 0:
        neighbor = chunk.chunk_data[x - 1, y, z]
        if neighbor is None or neighbor.Id != 1:
            v0 = (x, y, z)
            v1 = (x, y + flow, z)
            v2 = (x, y, z + 1)
            v3 = (x, y + flow, z + 1)
            vertices.extend([v0, v1, v2, v3])
            normals.extend([(-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0)])
            uv.extend([(0.5, 0), (1, 0), (0.5, 1), (1, 1)])
            tri.extend([vertex_id, vertex_id + 2, vertex_id + 1, vertex_id + 2, vertex_id + 3, vertex_id + 1])
            vertex_id += 4
    elif chunk.adj_chunks[1] is not None:
        neighbor = chunk.adj_chunks[1].chunk_data[width - 1, y, z]
        if neighbor is None or neighbor.Id != 1:
            v0 = (x, y, z)
            v1 = (x, y + flow, z)
            v2 = (x, y, z + 1)
            v3 = (x, y + flow, z + 1)
            vertices.extend([v0, v1, v2, v3])
            normals.extend([(-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0)])
            uv.extend([(0.5, 0), (1, 0), (0.5, 1), (1, 1)])
            tri.extend([vertex_id, vertex_id + 2, vertex_id + 1, vertex_id + 2, vertex_id + 3, vertex_id + 1])
            vertex_id += 4

    # BACK Face
    if z > 0:
        neighbor = chunk.chunk_data[x, y, z - 1]
        if neighbor is None or neighbor.Id != 1:
            v0 = (x, y, z)
            v1 = (x, y + flow, z)
            v2 = (x + 1, y, z)
            v3 = (x + 1, y + flow, z)
            vertices.extend([v0, v1, v2, v3])
            normals.extend([(0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1)])
            uv.extend([(0.5, 0), (1, 0), (0.5, 1), (1, 1)])
            tri.extend([vertex_id + 1, vertex_id + 2, vertex_id, vertex_id + 1, vertex_id + 3, vertex_id + 2])
            vertex_id += 4
    elif chunk.adj_chunks[7] is not None:
        neighbor = chunk.adj_chunks[7].chunk_data[x, y, depth - 1]
        if neighbor is None or neighbor.Id != 1:
            v0 = (x, y, z)
            v1 = (x, y + flow, z)
            v2 = (x + 1, y, z)
            v3 = (x + 1, y + flow, z)
            vertices.extend([v0, v1, v2, v3])
            normals.extend([(0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1)])
            uv.extend([(0.5, 0), (1, 0), (0.5, 1), (1, 1)])
            tri.extend([vertex_id + 1, vertex_id + 2, vertex_id, vertex_id + 1, vertex_id + 3, vertex_id + 2])
            vertex_id += 4

    return vertex_id
```

**Edge Cases and Pitfalls:**
- Division by zero: If `maxFlow` is 0, the flow calculation will fail. This is not handled in the source code [S1, unofficial].
- Boundary conditions: The method correctly handles chunk boundaries by checking `adjChunks` arrays. If an adjacent chunk is null, the face is not generated [S1, unofficial].
- Vertex ordering: The triangle winding order differs between faces (e.g., TOP uses `(v0, v2, v1)` while FRONT uses `(v1, v2, v0)`). This is consistent with the outward-facing normals provided [S1, unofficial].

## Operating characteristics
**Time Complexity:** $O(1)$ per liquid block, as it checks a constant number of neighbors (6 faces) and generates a constant number of vertices and triangles (up to 24 vertices and 12 triangles).
**Memory Complexity:** $O(1)$ per liquid block for the generated mesh data.
**Measured Performance:** Not given in the sources.
**Scaling:** Linear with the number of liquid blocks. Performance may degrade if many liquid blocks are exposed, as each generates up to 6 quads.
**Strengths:** Simple to implement, handles chunk boundaries correctly, uses a uniform vertex format.
**Limitations:** Does not optimize for shared edges or vertices between adjacent liquid blocks, leading to potential overdraw and higher vertex counts. The flow level is static per block, so it does not support dynamic fluid simulation within the mesh generation itself.

## Background
This method is part of a larger system that includes terrain and liquid block handling, where liquid blocks are rendered with a variable fill level based on `currentFlow` and `maxFlow` parameters [S1, unofficial].

## Sources
[S1] PolsCommits/ProceduralChunks, https://github.com/PolsCommits/ProceduralChunks, fetched 2026-12-26 (unofficial)
