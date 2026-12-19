# Chunk System (Dynamic Loading)
Also called: Chunk Management System, Dynamic Chunk Loading, On-Demand Chunk Generation, World Chunk Loader
## Overview
The Chunk System (Dynamic Loading) manages procedural world generation by loading and unloading fixed-size chunks on-demand based on camera position, enabling infinite or very large worlds without pre-generating geometry [S1, unofficial]. It distinguishes itself from static world generation by decoupling data persistence from rendering visibility, allowing the world to expand infinitely as the player moves [S1, unofficial].
## How it works
### Inputs and Outputs
- **Inputs**: Camera position (world coordinates), chunk dimensions (width, depth, height), load radius, unload radius, and a deterministic world seed or generator function [S1, unofficial][G].
- **Outputs**: A set of active chunk objects containing geometry and/or voxel data, synchronized with the camera's current position [G].

### Data Structures
The system maintains three primary collections to track chunk states [S2, unofficial]:
1. **Active Chunks (`active_chunks`)**: A dictionary mapping chunk coordinates `(x, z)` to chunk objects. Represents chunks currently loaded in the scene [S2, unofficial].
2. **Generating Chunks (`generating_chunks`)**: A set of chunk coordinates currently being processed by asynchronous generation tasks. Prevents duplicate generation requests [S2, unofficial].
3. **Desired Chunks (`desired_chunks`)**: A temporary set of chunk coordinates calculated for the current frame based on the camera position and load radius [S2, unofficial].

### Parameters
- **Chunk Size**: Fixed dimensions for each chunk. Example: $50 \times 50 \times 50$ world units [S1, unofficial].
- **Load Radius**: Number of chunks to load around the current chunk. Example: 3 chunks (150 units) [S1, unofficial].
- **Unload Radius**: Number of chunks to keep loaded after the camera moves away. Example: 5 chunks (250 units) [S1, unofficial].
- **CHUNK_WIDTH / CHUNK_DEPTH**: Constants used to calculate chunk indices from camera coordinates [S2, unofficial].

### Steps
1. **Calculate Current Chunk Coordinates**: Determine the chunk index containing the camera.
   $$currentChunkX = \lfloor camera.position.x / CHUNK\_WIDTH \rfloor$$
   $$currentChunkZ = \lfloor camera.position.z / CHUNK\_DEPTH \rfloor$$
   [S2, unofficial]
2. **Check for Stale State**: If the current chunk coordinates match the last processed chunk position (`lastChunkPosRef`), return early to avoid redundant calculations [S2, unofficial].
3. **Generate Desired Chunk Set**: Create a set of chunk keys within the load radius $R$ around the current chunk:
   $$desiredChunks = \{ (cx, cz) \mid |cx - currentChunkX| \le R \land |cz - currentChunkZ| \le R \}$$
   [S2, unofficial]
4. **Unload Distant Chunks**: Iterate through `activeChunksRef`. If a chunk key is not in `desiredChunks`, dispose of its geometry, remove it from the scene, delete it from the map, and update statistics [S2, unofficial].
5. **Identify Chunks to Generate**: Filter `desiredChunks` for keys not present in `activeChunksRef` or `generatingChunksRef` [S2, unofficial].
6. **Sort by Distance**: Calculate the Manhattan distance for each chunk to generate:
   $$dist = |cx - currentChunkX| + |cz - currentChunkZ|$$
   Sort the list of chunks to generate by distance in ascending order [S2, unofficial].
7. **Asynchronous Generation**: For each chunk in the sorted list:
   a. Add the chunk key to `generatingChunksRef` [S2, unofficial].
   b. Call the asynchronous generation function `generateChunkAsync(chunkKey)` [S2, unofficial].
8. **Handle Generation Completion**: In the async callback:
   a. Check if the chunk is still within the render radius relative to `lastChunkPosRef` [S2, unofficial].
   b. If yes, add the chunk to `activeChunksRef`, update statistics, and attach geometry to the scene [S2, unofficial].
   c. If no, dispose of the geometry, remove it from the scene, and update statistics [S2, unofficial].
   d. Remove the chunk key from `generatingChunksRef` [S2, unofficial].
9. **Update Last Position**: Update `lastChunkPosRef` to the current chunk coordinates after processing [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Global state
active_chunks = {}  # Map: (x, z) -> ChunkObject
generating_chunks = set()  # Set: (x, z)
last_chunk_pos = (0, 0)
load_radius = 3
chunk_width = 50
chunk_depth = 50
scene_objects = []  # Simulated scene graph
stats = {"loaded": 0, "generated": 0}

def update(camera_position):
    global last_chunk_pos
    
    # 1. Calculate current chunk coordinates
    current_chunk_x = math.floor(camera_position.x / chunk_width)
    current_chunk_z = math.floor(camera_position.z / chunk_depth)
    
    # 2. Check for stale state
    if (current_chunk_x, current_chunk_z) == last_chunk_pos:
        return
    
    # 3. Generate desired chunk set
    desired_chunks = set()
    for dx in range(-load_radius, load_radius + 1):
        for dz in range(-load_radius, load_radius + 1):
            desired_chunks.add((current_chunk_x + dx, current_chunk_z + dz))
    
    # 4. Unload distant chunks
    chunks_to_remove = [k for k in active_chunks if k not in desired_chunks]
    for chunk_key in chunks_to_remove:
        chunk = active_chunks[chunk_key]
        if chunk.geometry is not None:
            chunk.geometry.dispose()
        if chunk.node in scene_objects:
            scene_objects.remove(chunk.node)
        del active_chunks[chunk_key]
        stats["loaded"] -= 1
    
    # 5. Identify chunks to generate
    chunks_to_generate = []
    for chunk_key in desired_chunks:
        if chunk_key not in active_chunks and chunk_key not in generating_chunks:
            # 6. Calculate Manhattan distance
            dist = abs(chunk_key[0] - current_chunk_x) + abs(chunk_key[1] - current_chunk_z)
            chunks_to_generate.append((dist, chunk_key))
    
    # 7. Sort by distance
    chunks_to_generate.sort(key=lambda x: x[0])
    
    # 8. Asynchronous generation
    for dist, chunk_key in chunks_to_generate:
        generating_chunks.add(chunk_key)
        # Simulate async callback execution
        generate_chunk_async(chunk_key)
    
    # 9. Update last position
    last_chunk_pos = (current_chunk_x, current_chunk_z)

def generate_chunk_async(chunk_key):
    # Perform procedural generation or data loading
    chunk_data = generate_procedural_data(chunk_key)
    
    # 8a. Check if still within render radius relative to lastChunkPosRef
    if is_within_render_radius(chunk_key, last_chunk_pos):
        chunk = create_chunk(chunk_key, chunk_data)
        active_chunks[chunk_key] = chunk
        scene_objects.append(chunk.node)
        stats["loaded"] += 1
        stats["generated"] += 1
    else:
        # 8c. Dispose geometry and remove from scene
        if chunk_data is not None and chunk_data.geometry is not None:
            chunk_data.geometry.dispose()
    
    # 8d. Remove from generating set
    generating_chunks.discard(chunk_key)

def generate_procedural_data(chunk_key):
    # Standard procedural generation logic
    return {"geometry": None, "node": None}

def is_within_render_radius(chunk_key, last_pos):
    # Standard distance check
    return abs(chunk_key[0] - last_pos[0]) <= load_radius and abs(chunk_key[1] - last_pos[1]) <= load_radius

def create_chunk(chunk_key, data):
    # Standard chunk creation
    class ChunkObject:
        def __init__(self, key, d):
            self.key = key
            self.geometry = d.get("geometry")
            self.node = d.get("node")
    return ChunkObject(chunk_key, data)
```

### Edge Cases and Pitfalls
- **Async Completion After Movement**: If asynchronous generation completes after the player has moved away from the chunk, the system must check the distance against the current camera position (or `lastChunkPosRef` if it updates only on chunk boundary crossing) to decide whether to keep or discard the generated mesh [S2, unofficial].
- **Precision**: Floating-point division and floor operations must be consistent to ensure chunk indices match between calculation and lookup [G].
- **Degenerate Input**: Empty or invalid camera positions should be handled to prevent negative chunk indices or division by zero [G].
## Subtopics

### [Procedural Bypass Logic](14131-procedural-bypass-logic.md)
A strategy where pure procedural chunks are regenerated from a deterministic seed on demand rather than being persisted to disk, minimizing I/O overhead. It builds on [Chunk System (Dynamic Loading)](13544-chunk-system-dynamic-loading.md) by discarding internal voxel data and storing only user modifications.

### [Voxel LOD System](16413-voxel-lod-system.md)
Manages rendering of massive procedural voxel worlds by dynamically adjusting chunk resolution based on viewer proximity. It combines on-the-fly procedural generation with a transition mesh system to eliminate visual seams between chunks of differing resolutions.

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of chunks in the load radius for loading/unloading [G]. Generation is asynchronous and non-blocking, but the cost is proportional to the complexity of the procedural generator [G].
- **Memory Complexity**: $O(R^2 \cdot V)$ where $R$ is the load radius and $V$ is the number of voxels per chunk [G]. Only chunks within the load radius are stored in memory [S2, unofficial].
- **Measured Performance**: With a chunk size of $50 \times 50 \times 50$ and a load radius of 3 chunks, the system can handle large worlds without pre-generation [S1, unofficial].
- **Strengths**: Enables infinite worlds, reduces initial load time, and minimizes memory usage by only loading visible chunks [G].
- **Limitations**: Potential for pop-in if generation is slow, and increased complexity in managing asynchronous states [G].
- **When to Use**: Ideal for open-world games with large or infinite procedural terrains [G].
- **When Not to Use**: Not suitable for small, static worlds where pre-generation is more efficient [G].
## Background
The Chunk System (Dynamic Loading) is a common technique in voxel-based games and simulations, popularized by games like *Minecraft* [G]. It allows for the creation of vast, explorable worlds by dividing the world into manageable chunks that are loaded and unloaded dynamically [G]. The specific implementation described here is based on open-source projects such as `floating-islands-generator` and `CubWrldJS` [S1, unofficial][S2, unofficial].
## Sources
[S1] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S2] RainArcanjo/CubWrldJS, https://github.com/RainArcanjo/CubWrldJS, fetched 2026-10-27 (unofficial)
