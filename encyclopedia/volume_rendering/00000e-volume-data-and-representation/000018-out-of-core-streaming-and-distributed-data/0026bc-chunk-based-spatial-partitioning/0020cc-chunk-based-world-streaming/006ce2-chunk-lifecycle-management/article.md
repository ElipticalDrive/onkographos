# Chunk Lifecycle Management

Also called: Chunk Lifecycle Management and Loading, Chunk Management, Chunk Management and Loading, Chunk Spawning and Despawn

## Overview
Chunk Lifecycle Management is a system for managing the instantiation, loading, unloading, and generation of voxel chunks using a task queue and thread pool, handling the serialization and deserialization of chunk data [S1, unofficial]. It solves the problem of maintaining a contiguous, procedurally generated world in memory by loading new chunks as the player approaches and unloading distant ones to free resources [S1, unofficial][S2, unofficial]. Unlike [Synchronous Chunk Loading](3904-synchronous-chunk-loading.md), which blocks the main thread, this method decouples chunk state transitions from the render loop via asynchronous task processing [S1, unofficial]. It differs from [Chunk-Based World Management & Asynchronous Loading](6440-chunk-based-world-management-asynchronous-loading.md) by explicitly defining a granular state machine (`EmptyChunk` to `Ready`) and managing neighbor mesh regeneration upon state completion [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: Camera position, load distance, unload distance, chunk size, thread pool configuration [S1, unofficial].
- **Outputs**: A set of active chunks in the world map, serialized data for unloaded chunks, and rendered meshes for active chunks [S1, unofficial].

**Data Structures**
The core data structure is the `Chunk` object, which contains the following fields [S1, unofficial]:
- `uint8_t *voxelMap`: Pointer to the voxel data array.
- `uint8_t *lightMap`: Pointer to the lighting data array.
- `glm::ivec2 pos`: The 2D position of the chunk in world space [S1, unofficial].
- `std::atomic<ChunkState> state`: Atomic enum tracking processing stage [S1, unofficial].
- `std::atomic<bool> concurrent_use`: Flag indicating if the chunk is currently being accessed by a thread other than the manager [S1, unofficial].
- `std::atomic<bool> out_of_thread`: Flag indicating if the chunk is being processed outside the main manager thread [S1, unofficial].
- `std::mutex chunk_mutex`: Mutex for serializing access to the chunk's internal data [S1, unofficial].
- `ChunkManager *chunk_manager`: Pointer back to the manager for neighbor updates [S1, unofficial].

The `ChunkState` enum defines the lifecycle stages [S1, unofficial]:
1. `EmptyChunk`
2. `Allocated`
3. `BlockArrayInitialized`
4. `LightMapGenerated`
5. `MeshBuilt`
6. `Ready`

Global synchronization primitives include `map_mutex` for protecting the global chunk map and a `taskQueue` protected by a condition variable for worker threads [S1, unofficial].

**Algorithm Steps**

1. **Update Queue (Main Thread)**
   - Calculate `chunk_pos_center` from the camera position [S1, unofficial].
   - Iterate `i` and `j` from `-load_distance` to `load_distance` [S1, unofficial].
   - Calculate `chunk_pos` for each grid coordinate [S1, unofficial].
   - Compute `chunk_distance(chunk_pos)` [S1, unofficial]. If `chunk_distance >= load_distance * Chunk::chunk_size.x`, skip this chunk [S1, unofficial].
   - Check if `chunk_pos` exists in the global `chunks` map [S1, unofficial].
   - If not present:
     - Get a new chunk from the dealer [S1, unofficial].
     - Initialize it [S1, unofficial].
     - Insert into the `chunks` map [S1, unofficial].
     - Push a task to `taskQueue` [S1, unofficial].
     - Notify the condition variable to wake a worker thread [S1, unofficial].

2. **Unload Chunks (Main Thread)**
   - Iterate through the `chunks` map [S1, unofficial].
   - If `chunk_distance(chunk_pos) >= unload_distance * Chunk::chunk_size.x`:
     - Move the chunk to a `toDelete` queue [S1, unofficial].
     - Remove the chunk from the `chunks` map [S1, unofficial].
   - Process `toDelete`:
     - Attempt to lock `chunk_mutex` [S1, unofficial].
     - If locked:
       - Serialize the chunk if it has been modified [S1, unofficial].
       - Return the chunk to the dealer [S1, unofficial].
     - If locked fails (chunk is in use):
       - Push the chunk back to an `undeleted` list [S1, unofficial].
       - Re-queue it to `toDelete` for retry in the next frame [S1, unofficial].

3. **Thread Loop (Worker Threads)**
   - Wait on the condition variable for `taskQueue` to be non-empty or `should_terminate` to be true [S1, unofficial].
   - Pop a chunk from `taskQueue` [S1, unofficial].
   - If the chunk is valid and still in the view/map:
     - Lock `chunk_mutex` [S1, unofficial].
     - **Deserialize/Generate**:
       - Attempt to deserialize chunk data [S1, unofficial].
       - If deserialization fails, generate the voxel map using noise [S1, unofficial].
     - Set state to `BlockArrayInitialized` [S1, unofficial].
     - **Lighting**: Generate the light map [S1, unofficial].
     - Set state to `LightMapGenerated` [S1, unofficial].
     - **Meshing**:
       - Regenerate meshes for the 4 immediate neighbors to update their adjacency [S1, unofficial].
       - Build the mesh for the current chunk [S1, unofficial].
     - Set state to `MeshBuilt` [S1, unofficial].
     - Set state to `Ready` [S1, unofficial].
     - Unlock `chunk_mutex` [S1, unofficial].

4. **Alternative Identification Logic (Variant)**
   - Some implementations use `ChunkPositionsWithinRenderDistance` to populate a `_nearbyPositionsSet` [S2, unofficial].
   - Populate `_chunksAlreadyExist` with positions of chunks currently in the world [S2, unofficial].
   - Iterate existing chunks: if position not in `_nearbyPositionsSet`, delete the chunk, remove from draw calls, and add to `chunksToDelete` [S2, unofficial].
   - Iterate `nearbyPositions`: if chunk does not exist, create `Chunk` object, insert into hashmap, add to `newChunks` [S2, unofficial].
   - Generate terrain for all new chunks using `Chunk::MultithreadGenerateTerrain` [S2, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import threading
import queue

class ChunkState:
    EmptyChunk = 0
    Allocated = 1
    BlockArrayInitialized = 2
    LightMapGenerated = 3
    MeshBuilt = 4
    Ready = 5

class Chunk:
    def __init__(self, pos, manager):
        self.pos = pos
        self.voxel_map = None
        self.light_map = None
        self.state = ChunkState.EmptyChunk
        self.concurrent_use = False
        self.out_of_thread = False
        self.mutex = threading.Lock()
        self.manager = manager

    def generate_voxel_map(self):
        # [G] Generate voxel data using fractal Brownian motion noise with octaves, frequency, amplitude, lacunarity, and persistence
        self.voxel_map = [0] * (16 ** 3)

    def generate_light_map(self):
        # [G] Compute lighting values for the voxel volume
        self.light_map = [0] * (16 ** 3)

    def build_mesh(self):
        # [G] Extract geometry from voxel_map and light_map into GPU buffers
        pass

class ChunkManager:
    def __init__(self, num_threads=1):
        self.chunks = {}
        self.map_mutex = threading.Lock()
        self.task_queue = queue.Queue()
        self.condition = threading.Condition(self.map_mutex)
        self.to_delete = []
        self.undeleted = []
        self.should_terminate = False
        self.camera_pos = (0.0, 0.0, 0.0)
        self.threads = []
        
        for _ in range(num_threads):
            t = threading.Thread(target=self.worker_loop)
            t.start()
            self.threads.append(t)

    def worker_loop(self):
        while not self.should_terminate:
            with self.condition:
                while self.task_queue.empty() and not self.should_terminate:
                    self.condition.wait()
                if self.should_terminate:
                    break
                chunk = self.task_queue.get()
            
            if chunk is None:
                break

            with chunk.mutex:
                with self.map_mutex:
                    if chunk.pos not in self.chunks:
                        continue
                
                if chunk.voxel_map is None:
                    chunk.generate_voxel_map()
                
                chunk.state = ChunkState.BlockArrayInitialized
                
                chunk.generate_light_map()
                chunk.state = ChunkState.LightMapGenerated
                
                self.regenerate_neighbor_meshes(chunk)
                chunk.build_mesh()
                
                chunk.state = ChunkState.MeshBuilt
                chunk.state = ChunkState.Ready

    def regenerate_neighbor_meshes(self, chunk):
        # [G] Find adjacent chunk positions and trigger mesh rebuild if they are in Ready state
        pass

    def world_to_chunk(self, world_pos):
        # [G] Convert world coordinates to chunk grid coordinates
        return (world_pos[0] // 16, world_pos[1] // 16)

    def chunk_distance(self, chunk_pos):
        # [G] Calculate Euclidean distance from camera to chunk center
        center = (chunk_pos[0] * 16.0, chunk_pos[1] * 16.0, 0.0)
        return math.sqrt((center[0] - self.camera_pos[0])**2 + (center[1] - self.camera_pos[1])**2 + (center[2] - self.camera_pos[2])**2)

    def update_queue(self, camera_pos):
        self.camera_pos = camera_pos
        chunk_pos_center = self.world_to_chunk(camera_pos)
        load_range = int(LOAD_DISTANCE)
        
        with self.map_mutex:
            for i in range(-load_range, load_range + 1):
                for j in range(-load_range, load_range + 1):
                    chunk_pos = (chunk_pos_center[0] + i, chunk_pos_center[1] + j)
                    dist = self.chunk_distance(chunk_pos)
                    threshold = LOAD_DISTANCE * CHUNK_SIZE
                    
                    if dist >= threshold:
                        continue
                    
                    if chunk_pos not in self.chunks:
                        new_chunk = Chunk(chunk_pos, self)
                        new_chunk.state = ChunkState.Allocated
                        self.chunks[chunk_pos] = new_chunk
                        self.task_queue.put(new_chunk)
                        self.condition.notify()

    def unload_chunks(self):
        unload_range = int(UNLOAD_DISTANCE)
        to_delete = []
        
        with self.map_mutex:
            for pos, chunk in list(self.chunks.items()):
                dist = self.chunk_distance(pos)
                threshold = UNLOAD_DISTANCE * CHUNK_SIZE
                
                if dist >= threshold:
                    to_delete.append(chunk)
                    del self.chunks[pos]
        
        for chunk in to_delete:
            acquired = chunk.mutex.acquire(blocking=False)
            if acquired:
                # [G] Serialize chunk data to disk if modified
                chunk.manager.return_to_dealer(chunk)
                chunk.mutex.release()
            else:
                self.undeleted.append(chunk)
                to_delete.append(chunk)

    def return_to_dealer(self, chunk):
        # [G] Free memory or write serialized data to storage
        pass
```

**Parameters**
- **Number of threads**: Set to 1 in constructor by default in the reference implementation [S1, unofficial].
- **Load Distance**: Radius threshold for loading chunks, scaled by `Chunk::chunk_size.x` [S1, unofficial].
- **Unload Distance**: Radius threshold for unloading chunks, scaled by `Chunk::chunk_size.x` [S1, unofficial].

**Edge Cases and Pitfalls**
- **Concurrency**: `ChunkManager` uses `map_mutex` for global map access and `chunk_mutex` for individual chunk access [S1, unofficial]. Unloading must handle chunks still in use by retrying later, as locking may fail [S1, unofficial].
- **Deserialization Failure**: If chunk data is missing or corrupted, the system must fall back to procedural generation (noise) to ensure the chunk is valid [S1, unofficial].
- **Neighbor Consistency**: When a chunk becomes `Ready`, its neighbors' meshes must be regenerated to reflect the new geometry, ensuring seamless transitions [S1, unofficial].

## Subtopics

### [Dynamic Chunk Generation with Radius](4002-dynamic-chunk-generation-with-radius.md)
Manages instantiation and removal based on a spherical render distance, solving contiguous world maintenance. It calculates the set difference between a spherical volume and loaded chunks, differing from queue-based scanners by focusing on spatial radius and lifecycle states (`KEEP`, `DRAW`, `DONE`) rather than computational cost limits.

### [Chunk Loading/Unloading Scanner](4404-chunk-loading-unloading-scanner.md)
Identifies chunks to load/unload based on camera position and previous chunk, using offset grids. It sorts chunks by distance to optimize loading order, differing from visibility culling by operating on spatial proximity rather than frustum intersection.

### [Budget Plans](5497-budget-plans.md)
Replaces rigid loading policies with configurable presets (exploration, whole-volume, frame-rate stability). It allows mid-session switching of strategies without undoing detail limits, solving suboptimal streaming for non-exploration use cases.

## Operating characteristics
Not given in the sources.

## Background
Chunk Lifecycle Management originated in voxel game development, specifically in open-source projects like `StormCreeper/Voxel_Game` and `gabkhanfig/Cube` [S1, unofficial][S2, unofficial].

## Sources
[S1] StormCreeper/Voxel_Game, https://github.com/StormCreeper/Voxel_Game, fetched 2026-10-27 (unofficial)
[S2] gabkhanfig/Cube, https://github.com/gabkhanfig/Cube, fetched 2026-10-27 (unofficial)
