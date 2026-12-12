# Chunk Mesh Creation

Also called: Block Face Culling, Chunk Mesh Builder, Chunk-based Marching Cubes-like Mesh Generation, Voxel Chunk Mesh Generation (Face Culling), Voxel Face Culling / Adjacency Quad Emission

## Overview
Chunk Mesh Creation generates a surface mesh for a 3D voxel chunk by iterating over every voxel and emitting geometry only for faces adjacent to empty space or non-solid blocks [S1, S3, S4, unofficial]. It solves the problem of rendering large voxel worlds efficiently by culling internal faces that are never visible, thereby reducing vertex and index counts [S1, S3, unofficial]. Unlike [Voxel Face Mesh Generation](4212-voxel-face-mesh-generation.md), which produces a single quad mesh for an exposed face, this method assembles these individual face meshes into a combined chunk mesh, handling inter-chunk boundaries by checking for the existence of neighboring chunks [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A chunk data structure containing block indices (e.g., a `byte[]` array of 4096 elements for a $16^3$ chunk [S2, unofficial]) or voxel boolean flags [S4, unofficial]. Parameters include `CHUNK_SIZE` (cubic dimension, e.g., 16 or 32 [S2, S4, unofficial]), `WORLD_W`, `WORLD_H`, `WORLD_D` (world dimensions in chunks [S4, unofficial]), and `WORLD_AREA` ($WORLD_W \times WORLD_D$ [S4, unofficial]). An optional `emptyMesh` boolean flag can skip generation [S1, unofficial].
- **Output:** A combined `Mesh` object containing vertices, normals, UVs, and indices for all exposed faces [S2, unofficial], or a flat buffer of vertex attributes [S4, unofficial].

**Data Structures:**
1.  **Chunk Block Data:** A 1D array of size $CHUNK\_SIZE^3$ [S2, S4, unofficial]. For a $16^3$ chunk, this is 4096 bytes [S2, unofficial]. The linear index $i$ maps to 3D coordinates $(x, y, z)$ via:
    $$ x = i \pmod{CHUNK\_SIZE} $$
    $$ z = \lfloor i / CHUNK\_SIZE \rfloor \pmod{CHUNK\_SIZE} $$
    $$ y = \lfloor i / CHUNK\_SIZE^2 \rfloor $$
    [S2, S4, unofficial]. Note: Source [S2, unofficial] uses a specific layout where $y$ is the vertical axis and $z$ is depth, with indices calculated as `i % 16`, `Mathf.Floor(i % 256)`, etc., implying a $16 \times 16 \times 16$ structure where $x$ is the fastest varying index [S2, unofficial].
2.  **Mesh Data:**
    -   **Unity Approach:** A list of intermediate `Mesh` objects (`meshesToCombine`) is populated, then combined using `Mesh.CombineMeshes` [S2, unofficial].
    -   **GPU/Flat Buffer Approach:** A flat array `vertex_data` of dtype `uint8` [S4, unofficial]. Each vertex has 5 attributes (x, y, z, voxel_id, face_id), each 1 byte [S4, unofficial]. Each face (2 triangles) uses 6 vertices. Pre-allocated size: $CHUNK\_VOL \times 18 \times 1$ bytes [S4, unofficial].
    -   **Vertex Packing:** Positions can be packed into a 32-bit unsigned integer:
        $$ ipos = pos.x + pos.z \times (CHUNK\_SIZE + 1) + pos.y \times (CHUNK\_SIZE + 1) \times (CHUNK\_SIZE + 1) $$
        [S4, unofficial].
3.  **Face Definition:** Each face is defined by 4 vertices and 2 triangles [S2, S4, unofficial]. The vertex order and triangle indices depend on the face direction (Top, Bottom, Left, Right, Front, Back) [S2, S4, unofficial].

**Steps:**
1.  **Initialization:** If `emptyMesh` is true, return immediately [S1, unofficial]. Initialize the mesh container (list of meshes or flat buffer) [S2, S4, unofficial].
2.  **Iteration:** Loop through every voxel in the chunk [S4, unofficial]. For a chunk of size $N$, iterate $x, y, z$ from $0$ to $N-1$ [S3, S4, unofficial]. Calculate the linear index $i$ [S2, unofficial].
3.  **Neighbor Check:** For each of the 6 cardinal directions (Up, Down, Left, Right, Front, Back), check the neighbor:
    -   **Within Chunk:** If the neighbor voxel is empty (0 or false) [S3, S4, unofficial].
    -   **Adjacent Chunk:** If the neighbor is outside the current chunk boundaries, check if the adjacent chunk exists in the world manager (`_loadedChunkObjs` [S2, unofficial]) or if the world boundary is reached [S4, unofficial].
        -   If the adjacent chunk does not exist or is out of world bounds, treat the space as solid (non-void) to prevent rendering edges of the world [S4, unofficial].
        -   If the adjacent chunk exists but the specific block is empty, emit the face [S2, unofficial].
4.  **Face Emission:** If a face is exposed, emit the corresponding quad geometry:
    -   **Top Face:** Neighbors at $(x, y+1, z)$ are void [S4, unofficial]. Vertices: $v_0(x,y+1,z), v_1(x+1,y+1,z), v_2(x+1,y+1,z+1), v_3(x,y+1,z+1)$. Triangles: $(0,3,2), (0,2,1)$ [S4, unofficial]. Or in Unity: `0, 3, 2, 2, 1, 0` [S2, unofficial].
    -   **Bottom Face:** Neighbors at $(x, y-1, z)$ are void [S4, unofficial]. Vertices: $v_0(x,y,z), v_1(x+1,y,z), v_2(x+1,y,z+1), v_3(x,y,z+1)$. Triangles: $(0,2,3), (0,1,2)$ [S4, unofficial]. Or Unity: `0, 2, 3, 0, 1, 2` [S2, unofficial].
    -   **Right Face:** Neighbors at $(x+1, y, z)$ are void [S4, unofficial]. Vertices: $v_0(x+1,y,z), v_1(x+1,y+1,z), v_2(x+1,y+1,z+1), v_3(x+1,y,z+1)$. Triangles: $(0,1,2), (0,2,3)$ [S4, unofficial]. Or Unity: `0, 1, 2, 2, 3, 0` [S2, unofficial].
    -   **Left Face:** Neighbors at $(x-1, y, z)$ are void [S4, unofficial]. Vertices: $v_0(x,y,z), v_1(x,y+1,z), v_2(x,y+1,z+1), v_3(x,y,z+1)$. Triangles: $(0,2,1), (0,3,2)$ [S4, unofficial]. Or Unity: `0, 3, 1, 3, 2, 1` [S2, unofficial].
    -   **Back Face:** Neighbors at $(x, y, z-1)$ are void [S4, unofficial]. Vertices: $v_0(x,y,z), v_1(x,y+1,z), v_2(x+1,y+1,z), v_3(x+1,y,z)$. Triangles: $(0,1,2), (0,2,3)$ [S4, unofficial]. Or Unity: `0, 1, 2, 2, 1, 0` (Note: S2 code for Back/Top seems to share logic, but S4 defines Back as Z-1) [S2, S4, unofficial].
    -   **Front Face:** Neighbors at $(x, y, z+1)$ are void [S4, unofficial]. Vertices: $v_0(x,y,z+1), v_1(x,y+1,z+1), v_2(x+1,y+1,z+1), v_3(x+1,y,z+1)$. Triangles: $(0,2,1), (0,3,2)$ [S4, unofficial]. Or Unity: `0, 2, 1, 0, 3, 2` [S2, unofficial].
5.  **Attribute Computation:**
    -   **UVs:** Compute texture tile offsets based on block type. $tex\_size.x = 1.0 / tex\_num\_x$; $tex\_offset.x = (texIndex \pmod{tex\_num\_x}) \times tex\_size.x$ [S3, unofficial].
    -   **Lighting:** Compute light level based on block and sky light. $light\_level = \max(block\_light, sky\_light) / 15.0$ [S3, unofficial].
    -   **Normals:** Set normal based on face direction (e.g., Up, Down, Left, Right, Forward, Backward) [S2, unofficial].
6.  **Combination:** If using the Unity approach, create a `CombineInstance` array for each generated mesh, set the transform to the chunk's local-to-world matrix, and call `mesh.CombineMeshes` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Mesh:
    def __init__(self):
        self.vertices = []
        self.indices = []
        self.normals = []
        self.uvs = []
        self.vertex_count = 0

def create_chunk_mesh(chunk_data, chunk_size, chunk_world_pos, world_dims, loaded_chunks):
    CHUNK_VOL = chunk_size ** 3
    WORLD_W, WORLD_H, WORLD_D = world_dims
    meshes_to_combine = []

    if not chunk_data:
        return None

    for i in range(CHUNK_VOL):
        if chunk_data[i] == 0:
            continue

        x = i % chunk_size
        z = (i // chunk_size) % chunk_size
        y = i // (chunk_size * chunk_size)
        block_pos = (x, y, z)

        directions = [
            ('top', 0, 1, 0, 0, 1, 0),
            ('bottom', 0, -1, 0, 0, -1, 0),
            ('right', 1, 0, 0, 0, 0, 1),
            ('left', -1, 0, 0, 0, 0, -1),
            ('back', 0, 0, -1, 0, 0, -1),
            ('front', 0, 0, 1, 0, 0, 1)
        ]

        for face_name, dx, dy, dz, dcx, dcy, dcz in directions:
            nx, ny, nz = x + dx, y + dy, z + dz
            is_exposed = False

            if 0 <= nx < chunk_size and 0 <= ny < chunk_size and 0 <= nz < chunk_size:
                neighbor_idx = nx + nz * chunk_size + (ny * chunk_size * chunk_size)
                if chunk_data[neighbor_idx] == 0:
                    is_exposed = True
            else:
                adj_cx = chunk_world_pos[0] + dcx
                adj_cy = chunk_world_pos[1] + dcy
                adj_cz = chunk_world_pos[2] + dcz

                if not (0 <= adj_cx < WORLD_W and 0 <= adj_cy < WORLD_H and 0 <= adj_cz < WORLD_D):
                    is_exposed = False
                elif (adj_cx, adj_cy, adj_cz) not in loaded_chunks:
                    is_exposed = False
                else:
                    neighbor_chunk = loaded_chunks[(adj_cx, adj_cy, adj_cz)]
                    local_nx = nx % chunk_size
                    local_ny = ny % chunk_size
                    local_nz = nz % chunk_size
                    neighbor_idx = local_nx + local_nz * chunk_size + (local_ny * chunk_size * chunk_size)
                    if neighbor_chunk.data[neighbor_idx] == 0:
                        is_exposed = True

            if is_exposed:
                mesh = create_face_mesh(face_name, block_pos)
                meshes_to_combine.append(mesh)

    if not meshes_to_combine:
        return None

    combined = Mesh()
    for m in meshes_to_combine:
        combined.vertices.extend(m.vertices)
        combined.normals.extend(m.normals)
        combined.uvs.extend(m.uvs)
        combined.indices.extend([idx + combined.vertex_count for idx in m.indices])
        combined.vertex_count += len(m.vertices)
    return combined

def create_face_mesh(face_name, block_pos):
    x, y, z = block_pos
    mesh = Mesh()
    if face_name == 'top':
        mesh.vertices = [(x, y+1, z), (x+1, y+1, z), (x+1, y+1, z+1), (x, y+1, z+1)]
        mesh.indices = [0, 3, 2, 0, 2, 1]
        mesh.normals = [(0, 1, 0)] * 4
    elif face_name == 'bottom':
        mesh.vertices = [(x, y, z), (x+1, y, z), (x+1, y, z+1), (x, y, z+1)]
        mesh.indices = [0, 2, 3, 0, 1, 2]
        mesh.normals = [(0, -1, 0)] * 4
    elif face_name == 'right':
        mesh.vertices = [(x+1, y, z), (x+1, y+1, z), (x+1, y+1, z+1), (x+1, y, z+1)]
        mesh.indices = [0, 1, 2, 0, 2, 3]
        mesh.normals = [(1, 0, 0)] * 4
    elif face_name == 'left':
        mesh.vertices = [(x, y, z), (x, y+1, z), (x, y+1, z+1), (x, y, z+1)]
        mesh.indices = [0, 2, 1, 0, 3, 2]
        mesh.normals = [(-1, 0, 0)] * 4
    elif face_name == 'back':
        mesh.vertices = [(x, y, z), (x, y+1, z), (x+1, y+1, z), (x+1, y, z)]
        mesh.indices = [0, 1, 2, 0, 2, 3]
        mesh.normals = [(0, 0, -1)] * 4
    elif face_name == 'front':
        mesh.vertices = [(x, y, z+1), (x, y+1, z+1), (x+1, y+1, z+1), (x+1, y, z+1)]
        mesh.indices = [0, 2, 1, 0, 3, 2]
        mesh.normals = [(0, 0, 1)] * 4
    return mesh
```

## Subtopics

### Block Face Mesh Generation
Generates the mesh for a single block, including all 6 faces if exposed [S2, unofficial]. Used when blocks are not merged into chunks or for debugging [G]. [Link](10913-block-face-mesh-generation.md)

### Voxel Meshing with Smooth Lighting
Extends chunk mesh creation by computing smooth normals and lighting across faces, rather than flat face normals [G]. [Link](10951-voxel-meshing-with-smooth-lighting.md)

### Voxel Face Generation with Ambient Occlusion
Adds ambient occlusion calculations to the face generation step, darkening corners and crevices [G]. [Link](21976-voxel-face-generation-with-ambient-occlusion.md)

### GPU Geometry Assembly and Coordinate Conversion
Handles the transfer of the generated mesh data to the GPU, including coordinate system conversions (e.g., local to world) [G]. [Link](19349-gpu-geometry-assembly-and-coordinate-conversion.md)

### Face Direction and Quad Geometry
Defines the specific vertex positions and triangle indices for each of the 6 face directions [S2, S4, unofficial]. [Link](4881-face-direction-and-quad-geometry.md)

### Texture Atlas UV Mapping
Computes UV coordinates for the generated faces, mapping them to a texture atlas [S3, unofficial]. [Link](4238-texture-atlas-uv-mapping.md)

## Operating characteristics
-   **Time Complexity:** $O(N)$ where $N$ is the number of voxels in the chunk ($CHUNK\_SIZE^3$) [G]. Each voxel is processed once, and up to 6 neighbors are checked [G].
-   **Memory Complexity:** $O(F)$ where $F$ is the number of exposed faces [G]. In the worst case (all faces exposed), this is $O(N)$ [G]. The flat buffer approach pre-allocates $CHUNK\_VOL \times 18$ bytes [S4, unofficial].
-   **Measured Performance:** Performance depends heavily on the density of the chunk. Sparse chunks generate less geometry. Source [S4, unofficial] uses a $32^3$ chunk size [S4, unofficial]. Source [S2, unofficial] uses a $16^3$ chunk size [S2, unofficial].
-   **Scaling:** Scales linearly with chunk size. Larger chunks reduce the overhead of mesh combining and chunk management but increase memory usage per chunk [G].
-   **Strengths:** Simple to implement, efficient culling of internal faces, easy to parallelize (each voxel can be processed independently) [G].
-   **When to use:** Ideal for voxel-based games and applications where performance is critical and the visual style allows for blocky geometry [G].
-   **When not to use:** When smooth terrain is required without additional smoothing steps, or when complex block shapes (non-cubic) are needed [G].

## Background
Chunk mesh creation is a fundamental technique in voxel engine development, popularized by games like Minecraft. It allows for the efficient rendering of large, dynamic voxel worlds by breaking them down into manageable chunks and only rendering visible surfaces. The method has been implemented in various forms in open-source projects and tutorials [S1, S2, S3, S4, unofficial].

## Sources
[S1] BayatGames/VoxelFramework, https://github.com/BayatGames/VoxelFramework, fetched 2026-10-26 (unofficial)
[S2] Unity C# Generating custom mesh for voxel terrain not loading properly, https://stackoverflow.com/questions/72852301/unity-c-generating-custom-mesh-for-voxel-terrain-not-loading-properly, fetched 2026-10-27 (unofficial)
[S3] StormCreeper/Voxel_Game, https://github.com/StormCreeper/Voxel_Game, fetched 2026-10-27 (unofficial)
[S4] GitHub - Shubhayu15/PYVOXEL-Procedural-World: A Python-based procedural ..., https://github.com/Shubhayu15/PYVOXEL-Procedural-World, fetched 2026-10-29 (unofficial)
