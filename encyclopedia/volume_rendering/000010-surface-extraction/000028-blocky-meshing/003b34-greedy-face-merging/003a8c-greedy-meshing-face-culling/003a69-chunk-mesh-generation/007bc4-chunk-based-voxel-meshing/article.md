# Chunk-based Voxel Meshing

Also called: Greedy Meshing (simplified face extraction), Marching Cubes for Voxels

## Overview
Chunk-based Voxel Meshing generates 3D geometry from a voxel grid by dividing the world into fixed-size chunks and extracting visible faces where a solid block is adjacent to air [S1, unofficial]. It differs from its sibling [Greedy Meshing / Face Culling](8755-greedy-meshing-face-culling.md) by extracting individual quads for each exposed face rather than merging adjacent coplanar faces into larger rectangles, resulting in higher vertex counts but simpler logic [S1, unofficial]. It builds on [Chunk Mesh Generation](8755-chunk-mesh-generation.md) by handling chunk boundaries and dirty-state management to ensure geometry is only regenerated when necessary [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- A voxel world represented as a collection of chunks [S1, unofficial].
- Each chunk contains a 3D array of block types (e.g., `0` for air, `1` for solid) [S1, unofficial].
- The player's position to determine visible chunks [S1, unofficial].
- `CHUNK_SIZE`: The dimension of a chunk in blocks [S1, unofficial].
- `RENDER_DISTANCE`: The radius of chunks to render around the player [S1, unofficial].

**Outputs:**
- A list of vertices and indices representing the visible surface mesh [S1, unofficial].
- Updated chunk states (dirty/visible flags) [S1, unofficial].

### Data Structures
The implementation relies on the following structures [S1, unofficial]:

1.  **Direction Enum**: Represents the 6 neighbor directions [S1, unofficial].
    ```rust
    enum Direction {
        PosX, NegX,
        PosY, NegY,
        PosZ, NegZ
    }
    ```
    Offsets corresponding to these directions:
    - `PosX`: `(1, 0, 0)`
    - `NegX`: `(-1, 0, 0)`
    - `PosY`: `(0, 1, 0)`
    - `NegY`: `(0, -1, 0)`
    - `PosZ`: `(0, 0, 1)`
    - `NegZ`: `(0, 0, -1)`

2.  **Vertex Struct**:
    ```rust
    struct Vertex {
        position: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2]
    }
    ```

3.  **ChunkStorage**: A hash map mapping chunk coordinates `(i32, i32)` (x, z) to `Chunk` objects [S1, unofficial].
    ```rust
    HashMap<(i32, i32), Chunk>
    ```

4.  **VisibleChunks**: A vector of `(i32, i32)` tuples representing the chunk coordinates currently within the render distance [S1, unofficial].

5.  **Chunk Object**: Contains:
    - `blocks`: 3D array of block types [S1, unofficial].
    - `is_dirty`: Boolean flag indicating if the mesh needs regeneration [S1, unofficial].
    - `just_became_visible`: Boolean flag indicating if the chunk was just added to the visible set [S1, unofficial].
    - `chunk_x`, `chunk_y`, `chunk_z`: Integer coordinates identifying the chunk's position in the world grid [G].

### Numbered Steps

1.  **Determine Visible Chunks**: Calculate the player's chunk coordinates `(cx, cz)` based on their world position and `CHUNK_SIZE` [S1, unofficial]. Generate a list of chunk coordinates within `[-RENDER_DISTANCE, RENDER_DISTANCE]` of `(cx, cz)` [S1, unofficial].
2.  **Load Missing Chunks**: For each chunk in the visible list, if it does not exist in `ChunkStorage`, generate it (initialize blocks) and insert it into `ChunkStorage` [S1, unofficial]. Mark it as `just_became_visible = true` and `is_dirty = true` [S1, unofficial].
3.  **Unload Far Chunks**: Remove any chunks from `ChunkStorage` that are no longer in the visible list [S1, unofficial].
4.  **Check for Changes**: If the set of visible chunks has changed since the last frame (or if any chunk is dirty): iterate through each visible chunk [S1, unofficial]. If the chunk is `is_dirty` or `just_became_visible`, call `BuildMesh(chunk)` [S1, unofficial]. Reset `just_became_visible` to `false` and `is_dirty` to `false` after building [S1, unofficial].
5.  **BuildMesh(chunk)**: Initialize empty `vertices` and `indices` lists for the chunk [S1, unofficial]. Iterate through all block coordinates `(x, y, z)` where `0 <= x, y, z < CHUNK_SIZE` [S1, unofficial]. Let `block = chunk.get(x, y, z)` [S1, unofficial]. If `block == AIR`, continue to the next block [S1, unofficial]. For each of the 6 `directions`: calculate neighbor coordinates `(nx, ny, nz) = (x, y, z) + direction_offset` [S1, unofficial]. Determine the neighbor block: if `(nx, ny, nz)` is inside the current chunk bounds, `neighbor = chunk.get(nx, ny, nz)` [S1, unofficial]. Else, get the neighbor chunk from `ChunkStorage` using global coordinates [S1, unofficial]. If the neighbor chunk exists, get the local block at the corresponding local coordinates [S1, unofficial]. If the neighbor chunk does not exist, `neighbor = AIR` [S1, unofficial]. If `neighbor == AIR`, call `add_face(x, y, z, direction, vertices, indices)` [S1, unofficial].
6.  **Add Face**: For a solid block at `(x, y, z)` with `direction`: calculate the 4 vertex positions and the face normal [S1, unofficial]. Assign UVs `[0,0], [1,0], [1,1], [0,1]` to the vertices [S1, unofficial]. Append the 4 vertices to `vertices` [S1, unofficial]. Append 6 indices forming two triangles (quad) to `indices` [S1, unofficial].

### Formulas
- **Chunk Coordinates**:
  $$ cx = \lfloor \frac{player\_x}{CHUNK\_SIZE} \rfloor, \quad cz = \lfloor \frac{player\_z}{CHUNK\_SIZE} \rfloor $$
- **Visible Chunk Range**:
  $$ \forall dx, dz \in [-RENDER\_DISTANCE, RENDER\_DISTANCE], \quad chunk\_coord = (cx + dx, cz + dz) $$
- **Neighbor Check**:
  $$ \text{is\_exposed}(x,y,z,d) = \begin{cases} \text{true} & \text{if } \text{neighbor}(x,y,z,d) == \text{AIR} \\ \text{false} & \text{otherwise} \end{cases} $$

### Parameters
- `CHUNK_SIZE`: Not given in the sources, but used in loops `0..CHUNK_SIZE` [S1, unofficial].
- `RENDER_DISTANCE`: Not given in the sources, but used in loops `-RENDER_DISTANCE..=RENDER_DISTANCE` [S1, unofficial].

### Edge Cases and Pitfalls
- **Chunk Boundaries**: When a block is on the edge of a chunk, its neighbor may be in a different chunk [S1, unofficial]. The algorithm must check if the neighbor chunk exists in `ChunkStorage` before accessing it [S1, unofficial]. If it does not exist, treat the neighbor as AIR [S1, unofficial].
- **Dirty State Management**: Chunks must be marked `is_dirty = true` when: a block within the chunk changes, a block in a neighbor chunk changes (affecting the boundary), a chunk is newly created, or a chunk becomes newly visible [S1, unofficial].
- **Initialization**: The initial visible chunk list must be populated at startup to avoid empty worlds [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
AIR = 0
CHUNK_SIZE = 16  # Example value
RENDER_DISTANCE = 4  # Example value

# Data Structures
class Vertex:
    position: list[float]
    normal: list[float]
    uv: list[float]

class Chunk:
    blocks: list[list[list[int]]]  # 3D array CHUNK_SIZE x CHUNK_SIZE x CHUNK_SIZE
    is_dirty: bool
    just_became_visible: bool
    chunk_x: int
    chunk_y: int
    chunk_z: int

class ChunkStorage:
    chunks: dict[tuple[int, int], Chunk]  # Key: (chunk_x, chunk_z)

class World:
    storage: ChunkStorage
    visible_chunks: list[tuple[int, int]]
    player_pos: list[float]

def get_chunk_coords(world_pos):
    return (int(world_pos[0] // CHUNK_SIZE), int(world_pos[2] // CHUNK_SIZE))

def determine_visible_chunks(world):
    cx, cz = get_chunk_coords(world.player_pos)
    new_visible = []
    for dx in range(-RENDER_DISTANCE, RENDER_DISTANCE + 1):
        for dz in range(-RENDER_DISTANCE, RENDER_DISTANCE + 1):
            new_visible.append((cx + dx, cz + dz))
    return new_visible

def load_missing_chunks(world, visible):
    for (cx, cz) in visible:
        if (cx, cz) not in world.storage.chunks:
            chunk = Chunk()
            chunk.blocks = [[[AIR] * CHUNK_SIZE for _ in range(CHUNK_SIZE)] for _ in range(CHUNK_SIZE)]  # [G] World generation logic not provided in sources.
            chunk.is_dirty = True
            chunk.just_became_visible = True
            chunk.chunk_x = cx
            chunk.chunk_y = 0  # [G] Y-level initialization not specified in sources.
            chunk.chunk_z = cz
            world.storage.chunks[(cx, cz)] = chunk

def unload_far_chunks(world, visible):
    keys_to_remove = [k for k in world.storage.chunks if k not in visible]
    for k in keys_to_remove:
        del world.storage.chunks[k]

def get_neighbor_block(chunk, x, y, z, direction, world):
    offsets = {
        'PosX': (1, 0, 0), 'NegX': (-1, 0, 0),
        'PosY': (0, 1, 0), 'NegY': (0, -1, 0),
        'PosZ': (0, 0, 1), 'NegZ': (0, 0, -1)
    }
    dx, dy, dz = offsets[direction]
    nx, ny, nz = x + dx, y + dy, z + dz
    
    # Check if neighbor is inside current chunk
    if 0 <= nx < CHUNK_SIZE and 0 <= ny < CHUNK_SIZE and 0 <= nz < CHUNK_SIZE:
        return chunk.blocks[nx][ny][nz]
    
    # Neighbor is in a different chunk. Calculate global coordinates.
    gx = chunk.chunk_x * CHUNK_SIZE + nx
    gy = chunk.chunk_y * CHUNK_SIZE + ny
    gz = chunk.chunk_z * CHUNK_SIZE + nz
    
    # Get neighbor chunk coordinates
    ncx = int(gx // CHUNK_SIZE)
    ncz = int(gz // CHUNK_SIZE)
    
    if (ncx, ncz) in world.storage.chunks:
        neighbor_chunk = world.storage.chunks[(ncx, ncz)]
        # Get local coordinates in neighbor chunk
        lx = int(gx % CHUNK_SIZE)
        ly = int(gy % CHUNK_SIZE)
        lz = int(gz % CHUNK_SIZE)
        return neighbor_chunk.blocks[lx][ly][lz]
    else:
        return AIR

def add_face(x, y, z, direction, vertices, indices):
    base_index = len(vertices)
    fx, fy, fz = float(x), float(y), float(z)
    
    positions = []
    normal = [0.0, 0.0, 0.0]
    
    if direction == 'PosX':
        positions = [[fx+1, fy, fz], [fx+1, fy+1, fz], [fx+1, fy+1, fz+1], [fx+1, fy, fz+1]]
        normal = [1.0, 0.0, 0.0]
    elif direction == 'NegX':
        positions = [[fx, fy, fz+1], [fx, fy+1, fz+1], [fx, fy+1, fz], [fx, fy, fz]]
        normal = [-1.0, 0.0, 0.0]
    elif direction == 'PosY':
        positions = [[fx, fy+1, fz], [fx+1, fy+1, fz], [fx+1, fy+1, fz+1], [fx, fy+1, fz+1]]
        normal = [0.0, 1.0, 0.0]
    elif direction == 'NegY':
        positions = [[fx, fy, fz+1], [fx+1, fy, fz+1], [fx+1, fy, fz], [fx, fy, fz]]
        normal = [0.0, -1.0, 0.0]
    elif direction == 'PosZ':
        positions = [[fx, fy, fz+1], [fx+1, fy, fz+1], [fx+1, fy+1, fz+1], [fx, fy+1, fz+1]]
        normal = [0.0, 0.0, 1.0]
    elif direction == 'NegZ':
        positions = [[fx+1, fy, fz], [fx, fy, fz], [fx, fy+1, fz], [fx+1, fy+1, fz]]
        normal = [0.0, 0.0, -1.0]
        
    uvs = [[0, 0], [1, 0], [1, 1], [0, 1]]
    
    for i in range(4):
        vertices.append(Vertex(position=positions[i], normal=normal, uv=uvs[i]))
        
    indices.extend([base_index, base_index + 1, base_index + 2,
                    base_index, base_index + 2, base_index + 3])

def build_mesh(chunk, world):
    vertices = []
    indices = []
    directions = ['PosX', 'NegX', 'PosY', 'NegY', 'PosZ', 'NegZ']
    
    for x in range(CHUNK_SIZE):
        for y in range(CHUNK_SIZE):
            for z in range(CHUNK_SIZE):
                block = chunk.blocks[x][y][z]
                if block == AIR:
                    continue
                
                for direction in directions:
                    neighbor = get_neighbor_block(chunk, x, y, z, direction, world)
                    if neighbor == AIR:
                        add_face(x, y, z, direction, vertices, indices)
                        
    return vertices, indices

def update(world):
    old_visible = world.visible_chunks
    world.visible_chunks = determine_visible_chunks(world)
    
    if old_visible != world.visible_chunks:
        load_missing_chunks(world, world.visible_chunks)
        unload_far_chunks(world, world.visible_chunks)
        
    for (cx, cz) in world.visible_chunks:
        if (cx, cz) in world.storage.chunks:
            chunk = world.storage.chunks[(cx, cz)]
            if chunk.is_dirty or chunk.just_became_visible:
                vertices, indices = build_mesh(chunk, world)
                # [G] Upload vertices and indices to GPU buffer
                chunk.is_dirty = False
                chunk.just_became_visible = False

def set_block(world, chunk_x, chunk_y, chunk_z, x, y, z, block_type):
    # [G] Update block in chunk and mark dirty. Also mark neighbor chunks as dirty if on boundary.
    pass
```

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: This method extracts individual faces rather than using a full marching cubes algorithm [S1, unofficial]. It is simpler but may produce more vertices than greedy meshing if adjacent faces are not merged [S1, unofficial].
- **Strengths**: Easy to implement, handles dynamic worlds well with dirty flags, low memory overhead per chunk [S1, unofficial].
- **Limitations**: High vertex count compared to greedy meshing, no smooth shading or curved surfaces [S1, unofficial].

## Background
This method is commonly used in voxel-based games and simulations where performance and simplicity are key [S1, unofficial]. It is often referred to as "Greedy Meshing (simplified face extraction)" or "Marching Cubes for Voxels" in informal contexts, although it is distinct from the actual Marching Cubes algorithm [S1, unofficial]. The approach of chunking and boundary checking is standard in voxel engines to manage large worlds efficiently [S1, unofficial].

## Sources
[S1] meshing, https://github.com/philipp345/VoxelGameRust/issues/1, fetched 2026-11-08 (unofficial)
