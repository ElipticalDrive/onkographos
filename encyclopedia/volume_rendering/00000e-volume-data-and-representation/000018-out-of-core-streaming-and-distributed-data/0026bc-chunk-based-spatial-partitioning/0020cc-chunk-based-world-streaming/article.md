# Chunk-based World Streaming

Also called: Chunk Streaming, Chunk System, Chunk-based World Management and Streaming, Voxel Chunk Manager, World Streaming, dynamic chunk loading

## Overview
Chunk-based World Streaming divides a 3D voxel world into fixed-size spatial blocks (chunks) to manage memory, generation, and rendering efficiently by loading only those near the viewer [S1, unofficial][S2, unofficial]. It sets itself apart from [Chunk-based Training](3168-chunk-based-training.md) by focusing on runtime spatial culling and I/O pipelines rather than data partitioning for parallel training, and from [Moving Walls Algorithm](9715-moving-walls-algorithm.md) by using a dynamic, distance-based queue system rather than a fixed sliding window [S2, S4, unofficial]. Builds on the shared principles of [Out-of-core, streaming and distributed data](8-out-of-core-streaming-and-distributed-data.md).

## How it works
**Inputs and Outputs:**
*   **Input:** Player/Camera world position $(P_x, P_y, P_z)$, chunk size $C_{size}$, render/load/unload radii ($R_{load}, R_{unload}$), and maximum chunks to load per frame ($L_{limit}$) [S2, S3, unofficial].
*   **Output:** A set of active `Chunk` objects in memory, with generated geometry and voxel data, ready for rendering [S1, unofficial].

**Data Structures:**
*   **Chunk Map:** A hash map (e.g., `unordered_map<glm::ivec2, Chunk*>`) mapping 2D chunk coordinates $(x, z)$ to `Chunk` pointers [S2, unofficial].
*   **Chunk Object:** Contains state flags (e.g., `UNLOADED`, `GENERATED`, `MESHED`, `IN_GENERATION_QUEUE`, `IN_DELETING_QUEUE`, `OUTOFVISION`), voxel data buffers, mesh buffers, and neighbor references [S1, unofficial].
*   **Queues:** Separate queues for chunks to generate (`chunks_to_generate_queue`) and chunks to delete (`chunks_todelete`) [S1, unofficial].

**Parameters:**
*   $C_{size}$: World units per chunk dimension. Common values are 16 [S2, unofficial] or 1024 [S1, unofficial].
*   $R_{load}$: Radius in chunks within which chunks are loaded. Default: 3–8 chunks [S2, S3, unofficial].
*   $R_{unload}$: Radius in chunks beyond which chunks are unloaded. Default: 4 chunks [S3, unofficial].
*   $L_{limit}$: Max chunks loaded per frame to prevent spikes. Default: 4 [S2, unofficial].
*   $T_{unload}$: Time in seconds a chunk remains `OUTOFVISION` before deletion. Default: varies [S1, unofficial].

**Algorithm Steps:**
1.  **Identify Center:** Determine the active streaming center (player, debug camera, or node in 'streaming_center' group) [S3, unofficial].
2.  **Calculate Coordinates:** Compute the player's chunk coordinates:
    $$x_{player} = \lfloor P_x / C_{size} \rfloor, \quad z_{player} = \lfloor P_z / C_{size} \rfloor$$ [S2, unofficial].
3.  **Define Bounds:** Calculate the view bounds for loading/unloading:
    $$x_{min} = x_{player} - R_{load}, \quad x_{max} = x_{player} + R_{load}$$
    $$z_{min} = z_{player} - R_{load}, \quad z_{max} = z_{player} + R_{load}$$ [S2, unofficial].
4.  **Unload Distant Chunks:** Iterate through existing chunks in the map. If a chunk's $(x, z)$ is outside $[x_{min}, x_{max}] \times [z_{min}, z_{max}]$, mark it for deletion or delete immediately depending on implementation [S2, unofficial]. Some implementations first mark chunks as `OUTOFVISION` and start a timer; if $T_{current} - T_{last\_seen} \ge T_{unload}$, they are added to the delete queue [S1, unofficial].
5.  **Load New Chunks:** Iterate through the grid defined by $[x_{min}, x_{max}]$ and $[z_{min}, z_{max}]$. For each coordinate, if the chunk is not in the map:
    *   Create a new `Chunk` object.
    *   Insert into the map.
    *   Increment loaded count.
    *   If loaded count $\ge L_{limit}$, break loops [S2, unofficial].
6.  **Trigger Generation:** For newly loaded or existing chunks within $R_{load}$:
    *   If not generated, mark as `IN_GENERATION_QUEUE` and push to generation queue [S1, unofficial].
    *   Generation is typically handled by worker threads [S3, unofficial].
7.  **Trigger Meshing:** Once a chunk is generated:
    *   Check if all 6 neighbors are generated (or out of bounds/distance) [S1, unofficial].
    *   If so, send to meshing thread [S1, unofficial].
8.  **Process Deletions:** Pop from `chunks_todelete`. Erase from map, push index to renderer delete queue, and delete object [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_streaming(player_pos, chunk_size, load_radius, unload_radius, load_limit, unload_timeout):
    # Global state definitions (assumed initialized elsewhere)
    # chunk_map: dict mapping (x, z) -> Chunk
    # renderer_delete_queue: list for renderer
    # generation_queue: list for worker threads
    # current_time(): returns current simulation time
    # create_chunk(x, z): allocates a new Chunk object
    # is_within_distance(coord, center, radius): returns True if dist <= radius
    
    # 1. Calculate player chunk coordinates
    px = int(player_pos.x) // chunk_size
    pz = int(player_pos.z) // chunk_size
    
    # 2. Define view bounds
    min_x = px - load_radius
    max_x = px + load_radius
    min_z = pz - load_radius
    max_z = pz + load_radius
    
    # 3. Unload chunks outside bounds
    chunks_to_delete = []
    for chunk_coord, chunk in chunk_map.items():
        cx, cz = chunk_coord
        if cx < min_x or cx > max_x or cz < min_z or cz > max_z:
            if chunk.state == "OUTOFVISION":
                if current_time() - chunk.unload_timer >= unload_timeout:
                    chunks_to_delete.append(chunk)
            else:
                chunk.state = "OUTOFVISION"
                chunk.unload_timer = current_time()
    
    for chunk in chunks_to_delete:
        chunk_map.pop(chunk.coord)
        renderer_delete_queue.append(chunk)
        del chunk

    # 4. Load new chunks
    loaded_count = 0
    for x in range(min_x, max_x + 1):
        for z in range(min_z, max_z + 1):
            if loaded_count >= load_limit:
                break
            if (x, z) not in chunk_map:
                new_chunk = create_chunk(x, z)
                chunk_map[(x, z)] = new_chunk
                loaded_count += 1
        if loaded_count >= load_limit:
            break

    # 5. Trigger generation for new chunks
    for chunk in chunk_map.values():
        if chunk.state == "UNLOADED" and is_within_distance(chunk.coord, (px, pz), load_radius):
            if not chunk.is_generated:
                chunk.state = "IN_GENERATION_QUEUE"
                generation_queue.append(chunk)
```

## Subtopics

### [Synchronous Chunk Loading](3904-synchronous-chunk-loading.md)
Synchronous Chunk Loading is a method that synchronously generates and applies a 3x3 grid of chunks around a given world position. It ensures local geometry and collision are ready before returning, differing from asynchronous streaming variants by executing all generation and mesh preparation on the calling thread [G].

### [Chunk Lifecycle Management](3987-chunk-lifecycle-management.md)
Chunk Lifecycle Management is a system for managing the instantiation, loading, unloading, and generation of voxel chunks using a task queue and thread pool, handling the serialization and deserialization of chunk data. It solves the problem of maintaining a contiguous, procedurally generated world in memory by loading new chunks as the player approaches and unloading distant ones to free resources. Unlike [Synchronous Chunk Loading](3904-synchronous-chunk-loading.md), which blocks the main thread, this method decouples chunk state transitions from the render loop via asynchronous task processing. It differs from [Chunk-Based World Management & Asynchronous Loading](6440-chunk-based-world-management-asynchronous-loading.md) by explicitly defining a granular state machine (`EmptyChunk` to `Ready`) and managing neighbor mesh regeneration upon state completion.

### [Chunk-Based World Management & Asynchronous Loading](6440-chunk-based-world-management-asynchronous-loading.md)
Chunk-Based World Management & Asynchronous Loading manages voxel worlds by dividing them into fixed-size chunks and dynamically loading or unloading them based on camera proximity. It solves memory and rendering load issues by removing distant chunks and requesting missing ones. It sets itself apart from [Synchronous Chunk Loading](3904-synchronous-chunk-loading.md) by throttling generation to prevent frame spikes, and from [Chunk Lifecycle Management](3987-chunk-lifecycle-management.md) by focusing on spatial culling and the asynchronous I/O/generation pipeline.

### [Dynamic Channel & Timepoint Switching](8814-dynamic-channel-timepoint-switching.md)
Dynamic Channel & Timepoint Switching allows changing the active source channels or timepoint of an OME-Zarr dataset without reopening the file or resetting the camera and display settings. It distinguishes itself from sibling methods by selectively reloading only the bricks associated with changed channels or all bricks if the timepoint changes, while handling the structural rebuild of the GPU atlas when the channel count changes.

### [Extent-based Spatial Streaming](16936-extent-based-spatial-streaming.md)
Extent-based spatial streaming is a technique for processing large datasets by dividing the spatial domain into multiple chunks, where each pipeline execution processes a specific spatial subset (extent) of the data. It differs from piece-based streaming by explicitly calculating and requesting the spatial bounds (`UPDATE_EXTENT`) via an extent translator, rather than relying on the executive to map piece indices to extents.

### [Streaming Volume Chunking](18233-streaming-volume-chunking.md)
Streaming Volume Chunking is a technique for rendering large 3D volumes by splitting them into smaller chunks along the Z-axis to fit within GPU texture size limits (specifically `max3DTextureSize`), processing them sequentially, and combining them for rendering. It addresses the problem of GPU memory constraints when handling datasets larger than the maximum supported 3D texture dimensions. Unlike [Synchronous Chunk Loading](3904-synchronous-chunk-loading.md) which may load chunks on-demand during rendering, this method typically pre-processes or iterates through chunks in a fixed order, and differs from [Extent-based Spatial Streaming](16936-extent-based-spatial-streaming.md) by strictly partitioning along a single axis (Z) rather than arbitrary spatial extents.

### Paged Volume
Paged Volume initializes a pager instance with a memory limit and chunk side length [S4, unofficial]. It loads chunks near the player up to a max height and number of chunks, using materials and marching cubes flags [S4, unofficial]. It uses a fixed-size array (`TArray<APagedChunk*>`, size 65536) as a hash table for storage [S4, unofficial]. The target memory usage defaults to 256 MiB [S4, unofficial]. Pitfalls include hash-table load factors exceeding 50% causing conflicts, and the need for bounds checking in index calculations [S4, unofficial].

### Ray-Guided Streaming Initialization
Ray-Guided Streaming Initialization sets up the streaming manager to load bricks on-demand, optionally using ray-guided visibility tracking to prioritize bricks along active rays [S5, unofficial]. It registers callbacks to update renderer data ranges and reset accumulation when base LOD derives ranges [S5, unofficial].

### On-demand streaming with BSP tree
On-demand streaming with BSP tree addresses datasets exceeding GPU memory limits by dividing the volume into sub-blocks that fit in GPU memory, organized in a BSP tree, and loading only visible blocks from external storage [S6]. It avoids memory-related failures caused by large datasets exceeding GPU memory limits, which occur when greedy packing overhead is too high [S6].

### Quality-Scaled Chunk Streaming
Quality-Scaled Chunk Streaming streams chunks around the camera using a ring-nearest strategy. It applies a quality-scaled view radius (2–5 chunks), throttles worldgen and meshing by budget, and unloads far chunks while preserving edited data [S7, unofficial].

### Hierarchical Streaming with Pre-filtering
Hierarchical Streaming with Pre-filtering uses voxel order and hierarchical filtering before loading complete attributes [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** Loading is $O(N)$ where $N$ is the number of chunks in the view radius, but throttled by $L_{limit}$ per frame [S2, unofficial]. Generation and meshing are typically $O(V)$ where $V$ is the volume of the chunk, performed asynchronously [S3, unofficial].
*   **Memory Complexity:** $O(K \cdot V)$ where $K$ is the number of loaded chunks and $V$ is the chunk volume [S1, unofficial].
*   **Performance:** Prevents frame spikes by limiting chunks loaded per frame ($L_{limit}$) [S2, unofficial]. Asynchronous generation keeps the main thread responsive [S3, unofficial].
*   **Strengths:** Efficient memory usage for large worlds; smooth streaming experience; decoupled generation [S1, unofficial][S3, unofficial].
*   **Limitations:** Potential for pop-in if generation is slow; complexity in managing chunk states and neighbor dependencies [S1, unofficial][S2, unofficial].
*   **When to use:** Large open-world voxel games or simulations where the world is larger than available RAM/VRAM [S1, unofficial][S2, unofficial].

## Background

## Sources
[S1] EmaMaker/voxel-engine, https://github.com/EmaMaker/voxel-engine, fetched 2026-10-26 (unofficial)
[S2] Kaefaell/VoxelDemo, https://github.com/Kaefaell/VoxelDemo, fetched 2026-10-27 (unofficial)
[S3] TsokasGit/primitive-voxels-godot, https://github.com/TsokasGit/primitive-voxels-godot, fetched 2026-10-27 (unofficial)
[S4] Jay2645/VoxelGenerator, https://github.com/Jay2645/VoxelGenerator, fetched 2026-10-27 (unofficial)
[S5] Show HN: Kiln – WebGPU-native out-of-core volume rendering for multi-GB datasets, https://github.com/MPanknin/kiln-render, fetched 2026-10-26 (unofficial)
[S6] A Hybrid CPU-GPU Approach for Memory-Efficient Volume Rendering of Medical Image Data, https://doi.org/10.24132/csrn.2026-d53, fetched 2026-10-26
[S7] Phase 9: Voxel Surface Exploration, https://github.com/LundstedtAdam/SolarSystem/pull/4, fetched 2026-10-28 (unofficial)
[S8] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
